# View a FootAnchor demo

## Open the latest result

Activate the FootAnchor environment and run this command from the `demo/` directory. The browser viewer runs on CPU and opens the most recently completed run under `demo/runs/`.

```bash
./view_demo.sh
```

Open the address printed in the terminal (usually `http://127.0.0.1:8080/`). Keep the terminal open while viewing. Press Ctrl+C to stop the server.

The viewer needs `SMPL_NEUTRAL.pkl`. If your models are stored outside the checkout, use the same `FOOTANCHOR_ASSETS` setting as for inference, or pass the directory that directly contains that file.

```bash
./view_demo.sh --smpl-root /path/to/data/smpl
```

## Select a run and inspect the motion

Use **Run** to switch between completed runs. To open a specific result directly, copy the viewer command printed by `./run_demo.sh` when inference finishes. Its `--run-dir` points to the run's `output/` folder.

| Control | What it shows |
| --- | --- |
| **Display → Single frame** | Drag **Frame** to inspect one body pose at a time. |
| **Display → Pose trail** | Clips of up to 100 frames start with every pose visible. Longer clips start at about one pose per second. Adjust **Pose interval (frames)** to change the spacing. |
| **Show camera** | Show the camera trajectory and camera frusta. |
| **Show scene** | Show the reconstructed point cloud. The shell demo saves the scene by default. |
| **Viewpoint → Video camera** | View the scene from the first video frame's camera. Choose **Overview** to return to the external view. |

If the viewer reports “No finished runs”, run `./run_demo.sh` on a GPU and wait for it to finish, or point `--run-dir` to an existing output containing `run_config.json` and `timing/summary.json`. See the [environment and model setup guide](../docs/INSTALL.md) for dependencies.

## View from a remote machine

Start the viewer on the remote host that can read the results and SMPL files. In a second terminal **on your own computer**, forward its port over SSH. Replace `user@host` with that host's SSH login.

```bash
ssh -N -L 8080:127.0.0.1:8080 user@host
```

Open `http://127.0.0.1:8080/` in your local browser. If the viewer prints a different port, use that port on the remote side of the tunnel. For example, for remote port 8081 use `-L 8080:127.0.0.1:8081` and open local port 8080.
