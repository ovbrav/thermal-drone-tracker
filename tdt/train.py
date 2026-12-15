"""Fine-tune RF-DETR (Apache-2.0 sizes only) as a one-class thermal drone detector, on the Mac Studio.

    python -m tdt.train --data ~/datasets/thermal-drone-tracker/coco/a410_s10 --name a410_s10
    python -m tdt.train --data ... --name a410_s10 --resume     # continue from the newest checkpoint

Same recipe and Apple-MPS fixes as aerial-awareness's train_core, which ran 30+ hour jobs cleanly:
  * --multi-scale off: on MPS every new input shape builds graphs that are never freed
  * --clear-cache-every 200: synchronise and empty the MPS cache (and graph cache on PyTorch >= 2.13)
  * a checkpoint every epoch, so a crash or reboot loses at most one epoch; --resume picks it up
  * early stopping on the EMA model with long patience, and --skip-best to ignore warm-up epochs
Defaults lean to small targets: 896 px input for 640x512 frames (upsampling helps the 3-8 px drones),
batch 2 with 8-step gradient accumulation (effective 16), and thermal photometric augmentation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

ROOT = Path.home() / "datasets/thermal-drone-tracker"
SIZES = ("nano", "small", "medium", "large")  # Apache-2.0 only; never rfdetr[plus]

# Thermal photometric augmentation, from aerial-awareness (frozen there 2026-12-13). Drones can be
# warmer OR colder than the sky (thermal crossover), so here we also allow a rare polarity flip.
THERMAL_AUG = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {"brightness_limit": [-0.3, 0.2], "contrast_limit": 0.3, "p": 0.6},
    "RandomGamma": {"gamma_limit": [70, 150], "p": 0.3},
    "GaussianBlur": {"blur_limit": [3, 5], "p": 0.1},
    "GaussNoise": {"std_range": [0.01, 0.05], "p": 0.2},
    "ImageCompression": {"quality_range": [60, 95], "p": 0.2},
    "InvertImg": {"p": 0.05},
}


def newest_checkpoint(run_dir: Path) -> Path | None:
    cks = sorted(run_dir.glob("checkpoint*.ckpt"), key=lambda p: p.stat().st_mtime)
    return cks[-1] if cks else None


def build_settings(a, device: str, classes: list[str], run_dir: Path) -> dict:
    s = dict(
        dataset_dir=str(a.data), output_dir=str(run_dir), class_names=classes,
        epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.grad_accum, lr=a.lr,
        warmup_epochs=1.0, device=device, num_workers=a.workers,
        early_stopping=True, early_stopping_patience=a.patience, early_stopping_use_ema=True,
        checkpoint_interval=1, eval_max_dets=100, tensorboard=False, progress_bar="tqdm", seed=a.seed,
        multi_scale=a.multi_scale, lr_scheduler=a.scheduler, skip_best_epochs=a.skip_best,
    )
    if a.aug == "thermal":
        s["aug_config"] = THERMAL_AUG
        s["augmentation_backend"] = "albumentations"
    if a.lr_encoder is not None:
        s["lr_encoder"] = a.lr_encoder
    if a.lr_drop:
        s["lr_scheduler_kwargs"] = {"lr_drop": a.lr_drop}
    return s


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "coco/a410_s10")
    ap.add_argument("--name", default="a410_s10")
    ap.add_argument("--size", default="large", choices=SIZES)
    ap.add_argument("--resolution", type=int, default=896)
    ap.add_argument("--weights", type=Path, default=Path.home() / "datasets/aerial-awareness/weights/rf-detr-large-2026.pth",
                    help="starting weights (default: COCO-pretrained RF-DETR Large, same file aerial-awareness uses)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-encoder", type=float, default=None, help="backbone LR (rfdetr default 1.5e-4); set it too when lowering --lr")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-root", type=Path, default=ROOT / "runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--multi-scale", default="off", choices=("off", "per-batch", "per-sample"))
    ap.add_argument("--scheduler", default="step", choices=("step", "cosine"))
    ap.add_argument("--lr-drop", type=int, default=15)
    ap.add_argument("--skip-best", type=int, default=1)
    ap.add_argument("--clear-cache-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", default="thermal", choices=("none", "thermal"))
    ap.add_argument("--dry-run", action="store_true", help="print the settings and exit (no rfdetr import)")
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    classes = json.loads((a.data / "stats.json").read_text())["classes"]
    run_dir = a.run_root / a.name
    if a.dry_run:
        print(json.dumps(build_settings(a, a.device or "mps", classes, run_dir), indent=1, default=str))
        return

    import rfdetr
    import torch

    if a.clear_cache_every and torch.backends.mps.is_available():
        from torch.optim.optimizer import register_optimizer_step_post_hook
        steps = [0]

        def _clear(opt, args, kwargs):
            steps[0] += 1
            if steps[0] % a.clear_cache_every == 0:
                torch.mps.synchronize()
                torch.mps.empty_cache()
                if hasattr(torch.mps, "clear_graph_cache"):
                    torch.mps.clear_graph_cache()

        register_optimizer_step_post_hook(_clear)

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    run_dir.mkdir(parents=True, exist_ok=True)
    model = getattr(rfdetr, f"RFDETR{a.size.capitalize()}")(
        resolution=a.resolution, pretrain_weights=str(a.weights), num_classes=len(classes))
    settings = build_settings(a, device, classes, run_dir)
    resume = newest_checkpoint(run_dir) if a.resume else None
    if resume:
        settings["resume"] = str(resume)
        print(f"resuming from {resume}")
    meta = dict(settings) | {"architecture": f"RF-DETR {a.size}", "licence": "Apache-2.0 (code and base weights)",
                             "start_weights": str(a.weights), "torch": torch.__version__, "started": time.strftime("%F %T")}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    t0 = time.time()
    model.train(**settings)
    best = next((p for p in (run_dir / "checkpoint_best_ema.pth", run_dir / "checkpoint_best_total.pth") if p.exists()), None)
    out = ROOT / "models" / f"{a.name}-rfdetr-{a.size}.pth"
    out.parent.mkdir(parents=True, exist_ok=True)
    if best:
        shutil.copy2(best, out)
    meta |= {"train_hours": round((time.time() - t0) / 3600, 2), "best_checkpoint": str(best), "model": str(out),
             "finished": time.strftime("%F %T")}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"TRAINING DONE {out}")


if __name__ == "__main__":
    main()
