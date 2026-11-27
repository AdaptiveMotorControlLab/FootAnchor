"""Train MotionAdapter from HMR2.0b initialization or a full training checkpoint."""

from datetime import datetime
from importlib.resources import files
import json
import logging
import os
from pathlib import Path
import random
import shlex
import shutil
import sys
from uuid import uuid4

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .. import __version__
from ..assets import checkout_root
from ..models.hmr import MotionAdapterHMR
from .data import WINDOW, WARMUP_FRAMES, MixedVideos, PreparedVideos
from .objective import train_loss, validate


def packaged_config(filename):
    return yaml.safe_load(files("footanchor.resources").joinpath(filename).read_text(encoding="utf-8"))


def new_run(requested, seed):
    if requested is not None:
        directory = requested.expanduser().resolve()
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()
        return directory
    now = datetime.now()
    root = checkout_root() or Path.cwd()
    family = root / "training" / "runs" / f"motion_adapter_{now:%m%d}"
    family.mkdir(parents=True, exist_ok=True)
    suffix = now.strftime("%Y-%m-%d_%H%M%S")
    directory = family / f"seed{seed}_{suffix}"
    try:
        directory.mkdir()
    except FileExistsError:
        directory = family / f"seed{seed}_{uuid4().hex[:8]}_{suffix}"
        directory.mkdir()
    return directory


def write_records(run_dir, settings, argv):
    (run_dir / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    invocation = [sys.executable, "-m", "footanchor.training", *(sys.argv[1:] if argv is None else argv)]
    (run_dir / "invocation.txt").write_text(
        f"Working directory: {Path.cwd()}\n{shlex.join(invocation)}\n", encoding="utf-8",
    )

    replay = [sys.executable, "-m", "footanchor.training"]
    for key in ("dataset_root", "assets_root", "hmr_init", "resume", "seed", "max_steps",
                "batch_size", "workers", "validation_windows"):
        if settings[key] is not None:
            replay.extend(("--" + key.replace("_", "-"), str(settings[key])))
    if settings["skip_initial_validation"]:
        replay.append("--skip-initial-validation")
    (run_dir / "command.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'run_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"\n'
        'export PYTHONPATH="$run_dir/source${PYTHONPATH:+:$PYTHONPATH}"\n'
        f'exec {shlex.join(replay)} "$@"\n',
        encoding="utf-8",
    )
    shutil.copytree(
        Path(__file__).resolve().parents[1], run_dir / "source" / "footanchor",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def initialize(model, checkpoint):
    # HMR2.0b is an upstream training checkpoint and must come from a trusted source.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    for module, prefix in ((model.backbone, "backbone."), (model.smpl_decoder.smpl_head, "smpl_head.")):
        module.load_state_dict({key.removeprefix(prefix): tensor for key, tensor in payload.items()
                                if key.startswith(prefix)}, strict=True)


def make_optimizer(model, settings):
    head = list(model.smpl_decoder.smpl_head.parameters())
    head_ids = {id(parameter) for parameter in head}
    fresh = [parameter for parameter in model.smpl_decoder.parameters() if id(parameter) not in head_ids]
    groups = [
        {"params": fresh, "lr": settings["decoder_learning_rate"], "name": "decoder_fresh"},
        {"params": head, "lr": settings["head_learning_rate"], "name": "hmr2_head"},
        {"params": model.backbone.parameters(), "lr": settings["backbone_learning_rate"], "name": "backbone"},
    ]
    optimizer = torch.optim.AdamW(groups, lr=settings["decoder_learning_rate"], weight_decay=settings["weight_decay"])
    warmup = settings["warmup_steps"]

    def rate(step):
        if step < warmup:
            fraction = float(step) / warmup
            return (1 / warmup) * (1 - fraction) + fraction
        return settings["lr_decay"] ** sum(step >= milestone for milestone in settings["lr_milestones"])

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def checkpoint_file(run_dir, name, payload):
    destination = run_dir / name
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def train(args, argv):
    settings = packaged_config("motion_adapter_training.yaml")
    for key in ("seed", "max_steps", "batch_size", "workers", "validation_windows"):
        option = getattr(args, key)
        if option is not None:
            settings[key] = option
    if args.seed is not None:
        settings["data_seed"] = args.seed
    if min(settings["seed"], settings["workers"]) < 0:
        raise ValueError("Seed and workers must be nonnegative")
    if min(settings["max_steps"], settings["batch_size"], settings["validation_windows"]) < 1:
        raise ValueError("Steps, batch size, and validation windows must be positive")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not torch.cuda.is_available():
        raise RuntimeError("MotionAdapter training requires a CUDA GPU")
    device = torch.device("cuda:0")
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    dataset_root = args.dataset_root.expanduser().resolve()
    assets_root = args.assets_root.expanduser().resolve()
    smpl_root = assets_root / "data/smpl"
    hmr_init = (args.hmr_init or assets_root / "data/pretrain/hmr2b/epoch=35-step=1000000.ckpt").expanduser().resolve()
    resume_path = args.resume.expanduser().resolve() if args.resume else None
    if not (resume_path or hmr_init).is_file():
        raise FileNotFoundError(resume_path or hmr_init)

    run_dir = new_run(args.run_dir, settings["seed"])
    architecture = packaged_config("motion_adapter.yaml")["decoder"]
    settings.update(
        dataset_root=str(dataset_root), assets_root=str(assets_root), hmr_init=str(hmr_init),
        resume=str(resume_path) if resume_path else None, run_dir=str(run_dir), decoder=architecture,
        source_version=__version__, sequence_length=WINDOW, warmup_frames=WARMUP_FRAMES,
        gpu=torch.cuda.get_device_name(device), skip_initial_validation=args.skip_initial_validation,
    )
    write_records(run_dir, settings, argv)
    log = logging.getLogger("footanchor.training")
    log.setLevel(logging.INFO)
    for handler in (logging.FileHandler(run_dir / "run.log"), logging.StreamHandler()):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)

    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        def note(step, label, values):
            record = {"step": step, "phase": label, **values}
            log.info("%s", json.dumps(record))
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()

        log.info("Training on %s in %s", settings["gpu"], run_dir)
        occluders = joblib.load(assets_root / "data/pascal_occluders.pkl")
        datasets = [PreparedVideos(dataset_root, name, occluders=occluders) for name in ("3dpw", "human36m", "bedlam")]
        mixed = MixedVideos(datasets)
        val_data = PreparedVideos(dataset_root, "3dpw_test", smpl_root=smpl_root,
                                  validation_windows=settings["validation_windows"])
        log.info("Prepared training windows %s, validation windows %d", [len(dataset) for dataset in datasets], len(val_data))
        train_generator = torch.Generator().manual_seed(settings["data_seed"])
        val_generator = torch.Generator().manual_seed(settings["data_seed"] + 1)
        sampler_generator = torch.Generator().manual_seed(settings["data_seed"] + 2)
        val_loader = DataLoader(val_data, batch_size=settings["validation_batch_size"], num_workers=settings["workers"],
                                generator=val_generator)
        model = MotionAdapterHMR(smpl_root, **architecture)
        if resume_path is None:
            initialize(model, hmr_init)
        model.to(device)
        optimizer, scheduler = make_optimizer(model, settings)
        epoch = step = next_batch = 0
        best = None
        restored_order = None
        if resume_path is not None:
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
            if len(checkpoint["dataperm"]) != len(mixed) or checkpoint["batch_size"] != settings["batch_size"]:
                raise ValueError("Resume requires the same dataset size and training batch size")
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["lr_scheduler"])
            step, epoch = checkpoint["global_step"], checkpoint["epoch"]
            best = checkpoint["best_performance"]
            next_batch = checkpoint["batch"] + 1
            restored_order = checkpoint["dataperm"]
            sampler_generator.set_state(checkpoint["sampler_rng"])
            train_generator.set_state(checkpoint["worker_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            random.setstate(checkpoint["python_rng"])
            np_kind, np_keys, np_pos, np_gauss, np_cached = checkpoint["numpy_rng"]
            np.random.set_state((np_kind, np_keys.numpy().astype(np.uint32), np_pos, np_gauss, np_cached))
            del checkpoint
            if step >= settings["max_steps"]:
                raise ValueError(f"Resume step {step} must precede --max-steps")
            log.info("Resumed after step %d", step)

        if resume_path is None and not args.skip_initial_validation:
            note(step, "validation", validate(model, val_loader, device))

        for current_epoch in range(epoch, settings["max_epochs"]):
            order = restored_order if restored_order is not None else torch.randperm(len(mixed), generator=sampler_generator).tolist()
            offset = next_batch if restored_order is not None else 0
            restored_order = None
            loader = DataLoader(mixed, batch_size=settings["batch_size"], num_workers=settings["workers"],
                                sampler=order[offset * settings["batch_size"]:], generator=train_generator)
            model.train()
            for batch_index, batch in enumerate(loader, start=offset):
                if len(batch["img"]) != settings["batch_size"]:
                    continue
                batch = {name: tensor.to(device) for name, tensor in batch.items()}
                optimizer.zero_grad()
                loss, losses = train_loss(model, batch, settings["loss_weights"], settings["smpl_beta_weight"])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at step {step + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
                optimizer.step()
                scheduler.step()
                step += 1
                final = step == settings["max_steps"]
                if step == 1 or final or step % settings["summary_every"] == 0:
                    note(step, "train", {**{key: float(value.detach()) for key, value in losses.items()},
                                         "loss": float(loss.detach()), "learning_rate": optimizer.param_groups[0]["lr"]})
                performance = None
                is_best = False
                if final or step % settings["validate_every"] == 0:
                    result = validate(model, val_loader, device)
                    note(step, "validation", result)
                    performance = result["pa_mpjpe_mm"]
                    if not np.isfinite(performance):
                        raise RuntimeError(f"Non-finite validation error at step {step}")
                    is_best = best is None or performance < best
                    if is_best:
                        best = performance
                    model.train()
                if is_best and step >= settings["save_best_from"]:
                    checkpoint_file(run_dir, "checkpoint_best.pth.tar", {
                        "model": model.state_dict(), "global_step": step, "performance": performance,
                    })
                if final or step % settings["save_every"] == 0:
                    np_kind, np_keys, np_pos, np_gauss, np_cached = np.random.get_state()
                    checkpoint_file(run_dir, "checkpoint.pth.tar", {
                        "model": model.state_dict(), "global_step": step, "performance": performance,
                        "best_performance": best, "epoch": current_epoch, "batch": batch_index,
                        "batch_size": settings["batch_size"], "dataperm": order,
                        "optimizer": optimizer.state_dict(), "lr_scheduler": scheduler.state_dict(),
                        "sampler_rng": sampler_generator.get_state(), "worker_rng": train_generator.get_state(),
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device),
                        "python_rng": random.getstate(),
                        "numpy_rng": (np_kind, torch.from_numpy(np_keys.astype(np.int64)), np_pos, np_gauss, np_cached),
                    })
                if final:
                    log.info("Saved step %d checkpoint", step)
                    return
        raise RuntimeError(f"Reached the epoch limit at step {step} of {settings['max_steps']}")
