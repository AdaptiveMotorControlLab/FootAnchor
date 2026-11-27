#!/usr/bin/env python3
"""Open a finished FootAnchor run in the browser."""

import argparse
import math
from pathlib import Path
import threading
import time

from ..assets import checkout_root, default_assets_root


DISPLAY_MODES = ("Pose trail", "Single frame")
VIEWPOINTS = ("Overview", "Video camera")
BODY_COLOR = (255, 170, 51)
CAMERA_COLOR = (74, 81, 96)


def find_runs(folder):
    configs = [folder / "run_config.json"] if (folder / "run_config.json").is_file() else folder.rglob("run_config.json")
    return sorted(path.parent for path in configs if (path.parent / "timing" / "summary.json").is_file())


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    root = checkout_root() or Path.cwd()
    default_runs = root / "demo/runs" if (root / "demo/run_demo.sh").is_file() else root / "runs"
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=default_runs, help="a run or directory containing finished runs")
    parser.add_argument("--smpl-root", type=Path, default=default_assets_root() / "data/smpl", help="directory containing SMPL_NEUTRAL.pkl")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)

    import numpy as np
    import viser
    from viser.transforms import SO3
    from .world import load_run

    folder = args.run_dir.resolve()
    runs = find_runs(folder)
    if not runs:
        parser.error(f"No finished runs under {folder}")
    if not (args.smpl_root / "SMPL_NEUTRAL.pkl").is_file():
        parser.error(f"SMPL_NEUTRAL.pkl was not found in {args.smpl_root}")
    labels = {str(path.relative_to(folder)) if path != folder else path.name: path for path in runs}
    latest = max(labels, key=lambda key: (labels[key] / "timing" / "summary.json").stat().st_mtime)
    run = load_run(labels[latest], args.smpl_root)

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.set_up_direction("+y")
    lock = threading.RLock()
    body_handles, camera_handles = {}, {}
    path_handle = scene_handle = None

    chooser = server.gui.add_dropdown("Run", options=tuple(labels), initial_value=latest)
    display = server.gui.add_dropdown("Display", options=DISPLAY_MODES, initial_value=DISPLAY_MODES[0])
    interval = server.gui.add_slider("Pose interval (frames)", min=1, max=2, step=1, initial_value=1)
    frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    show_camera = server.gui.add_checkbox("Show camera", False)
    show_scene = server.gui.add_checkbox("Show scene", False)
    viewpoint = server.gui.add_dropdown("Viewpoint", options=VIEWPOINTS, initial_value=VIEWPOINTS[0])

    def add_body(row):
        return server.scene.add_mesh_simple(f"/human/{row}", run.vertices[row], run.faces,
                                            color=BODY_COLOR, side="double")

    def add_camera(row):
        fov = 2 * math.atan(run.height / (2 * run.focal))
        return server.scene.add_camera_frustum(
            f"/camera/frusta/{row}", fov=fov, aspect=run.width / run.height, scale=0.25,
            color=CAMERA_COLOR, wxyz=SO3.from_matrix(run.camera_rotations[row]).wxyz,
            position=run.camera_centers[row],
        )

    def update_frames(_=None):
        with lock, server.atomic():
            count = len(run.vertices)
            active = min(max(0, int(frame.value)), count - 1)
            rows = {active} if display.value == "Single frame" else set(range(0, count, max(1, int(interval.value))))
            for handles, wanted, add in ((body_handles, rows, add_body),
                                         (camera_handles, rows if show_camera.value else set(), add_camera)):
                for row in handles.keys() - wanted:
                    handles.pop(row).remove()
                for row in sorted(wanted - handles.keys()):
                    handles[row] = add(row)
            frame.disabled = display.value != "Single frame"
            interval.disabled = display.value == "Single frame"
            if path_handle is not None:
                path_handle.visible = show_camera.value

    def update_scene(_=None):
        nonlocal scene_handle
        with lock, server.atomic():
            if scene_handle is not None:
                scene_handle.remove()
                scene_handle = None
            if show_scene.value and run.scene is not None:
                points, colors, voxel = run.scene
                center = points.mean(axis=0)
                scene_handle = server.scene.add_point_cloud(
                    "/scene/points", points=points - center, colors=colors, point_size=voxel,
                    point_shape="rounded", position=center,
                )

    def update_view(_=None):
        with lock:
            if viewpoint.value == "Video camera":
                position, rotation = run.camera_centers[0], run.camera_rotations[0]
                forward, up = rotation[:, 2], -rotation[:, 1]
                depth = max(1.0, float((run.vertices[0].mean(axis=0) - position) @ forward))
                aim = position + depth * forward
                fov = 2 * math.atan(max(run.height, run.width / (16 / 9)) / (2 * run.focal))
            else:
                low, high = run.vertices.min(axis=(0, 1)), run.vertices.max(axis=(0, 1))
                aim = (low + high) * 0.5
                direction = np.array([0.75, 0.45, 1.0])
                position = aim + max(2.0, np.linalg.norm(high - low)) * direction
                up, fov = (0.0, 1.0, 0.0), math.radians(42)
            initial = server.initial_camera
            initial.position, initial.look_at, initial.up, initial.fov = position, aim, up, fov
            for client in server.get_clients().values():
                client.camera.up_direction = up
                client.camera.position, client.camera.look_at, client.camera.fov = position, aim, fov

    def display_run():
        nonlocal path_handle
        with lock, server.atomic():
            for handles in (body_handles, camera_handles):
                for handle in handles.values():
                    handle.remove()
                handles.clear()
            if path_handle is not None:
                path_handle.remove()
                path_handle = None
            if len(run.camera_centers) > 1:
                path_handle = server.scene.add_line_segments(
                    "/camera/path", points=np.stack([run.camera_centers[:-1], run.camera_centers[1:]], axis=1),
                    colors=CAMERA_COLOR, line_width=1.5, visible=show_camera.value,
                )
            # Short clips can show every pose without crowding the trail.
            first_interval = 1 if len(run.vertices) <= 100 else max(1, round(run.fps))
            interval.max, interval.value = max(len(run.vertices), first_interval), first_interval
            frame.max, frame.value = max(len(run.vertices) - 1, 1), 0
            show_scene.disabled = run.scene is None
            server.gui.set_panel_label(run.name)
            update_frames()
            update_scene()
            update_view()

    @chooser.on_update
    def choose_run(event):
        nonlocal run
        name = chooser.value
        try:
            selected = load_run(labels[name], args.smpl_root)
        except (OSError, ValueError, KeyError) as error:
            if event.client is not None:
                event.client.add_notification("Cannot open run", str(error), color="red")
            return
        with lock:
            if chooser.value == name:
                run = selected
                display_run()

    display_run()
    for control in (display, interval, frame, show_camera):
        control.on_update(update_frames)
    show_scene.on_update(update_scene)
    viewpoint.on_update(update_view)
    print(f"Open http://{server.get_host()}:{server.get_port()}/ to view {run.name}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
