"""Train a JPEG corrector from scratch with an existing B2 or B3 held frozen."""

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from correction import Corrector, apply_correction, edge_error_bins, edge_protection, pixel_confidence
from data_pipeline import PatchDataset
from evaluate_transfer import MODES, load_conditioned


SELECTION_GROUPS = ("jpeg_q45_85", "jpeg_q25", "mixed_q45_85", "mixed_q25")
METHODS = ("direct", "learned_soft")
BIN_KEYS = ("lt16", "16_31", "32_63", "64_plus")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda handle: handle.write(payload))


@contextmanager
def output_lock(directory):
    """Kernel-owned advisory lock, released automatically even after a killed process."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def psnr_per_crop(prediction, target):
    """8-bit output, two HR pixels shaved on every side, perfect score capped at 120 dB."""
    prediction = prediction[..., 2:-2, 2:-2].double()
    target = target[..., 2:-2, 2:-2].double()
    return -10 * (prediction - target).square().flatten(1).mean(1).clamp_min(1e-12).log10()


@torch.inference_mode()
def evaluate(model, backbone, loader, device):
    model.eval()
    # Average PSNR per original before group means. Pool edge errors by sampled edge count.
    images = defaultdict(lambda: defaultdict(list))
    edges = defaultdict(lambda: {method: {key: [0.0, 0] for key in BIN_KEYS} for method in METHODS})
    for batch in loader:
        x, hr, phase = (batch[k].to(device) for k in ("x", "hr", "phase"))
        confidence = pixel_confidence(x)
        corrected = apply_correction(x, model(x), confidence)
        predictions = [backbone(x)[0], backbone(corrected)[0]]
        if not all(torch.isfinite(pred).all() for pred in predictions):
            raise FloatingPointError("Nonfinite validation output")
        quantized = [v.clamp(0, 1).mul(255).round().div(255) for v in predictions]
        psnrs = torch.stack([psnr_per_crop(v, hr) for v in quantized], 1).cpu().tolist()
        conf_values = confidence.flatten().cpu().tolist()
        for i, (group, image_id) in enumerate(zip(batch["group"], batch["image_id"].tolist())):
            images[group][image_id].append((*psnrs[i], conf_values[i]))
        for group in set(batch["group"]):
            ids = [i for i, g in enumerate(batch["group"]) if g == group]
            for method, pred in zip(METHODS, quantized):
                bins = edge_error_bins(pred[ids], hr[ids], phase[ids])
                numbers = torch.stack([torch.stack((s.double(), n.double())) for s, n in
                                       (bins[key] for key in BIN_KEYS)]).cpu().tolist()
                for key, (error, count) in zip(BIN_KEYS, numbers):
                    edges[group][method][key][0] += error
                    edges[group][method][key][1] += int(count)
    groups = {}
    for group, originals in images.items():
        means = np.mean([np.mean(crops, axis=0) for crops in originals.values()], axis=0)
        row = {"images": len(originals), "crops": sum(map(len, originals.values())),
               "direct_psnr_y": float(means[0]), "learned_soft_psnr_y": float(means[1]),
               "delta_psnr_y_db": float(means[1] - means[0]), "mean_confidence": float(means[2])}
        for method in METHODS:
            bins = edges[group][method]
            row[method + "_edge_bins"] = {
                key: {"count": n, "mae_y_255": 255 * total / n if n else None}
                for key, (total, n) in bins.items()}
        groups[group] = row
    missing = set(SELECTION_GROUPS) - groups.keys()
    if missing:
        raise ValueError(f"Missing required development strata: {sorted(missing)}")
    score = sum(groups[g]["delta_psnr_y_db"] for g in SELECTION_GROUPS) / len(SELECTION_GROUPS)
    return {"selection_score_db": score, "groups": groups}


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--variant", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--sr-weight", type=float, default=0.25)
    parser.add_argument("--edge-weight", type=float, default=0.10)
    parser.add_argument("--edge-start", type=int, default=501,
                        help="First step with the extra HR edge loss; fixed across restarts")
    parser.add_argument("--jpeg-pairs-only", action="store_true",
                        help="Train the front end on JPEG and blur-plus-JPEG pairs; validate all groups")
    parser.add_argument("--corrector-variant", choices=("relu", "scaled_leaky"), default="relu")
    parser.add_argument("--resume", nargs="?", const="latest.pt", metavar="CHECKPOINT",
                        help="Continue this output directory from its latest.pt")
    return parser


def run(args):
    if min(args.steps, args.batch_size, args.eval_every, args.save_every, args.log_every,
           args.edge_start) < 1 or args.workers < 0:
        raise ValueError("Steps, batch size and intervals must be positive")
    if not all(math.isfinite(v) for v in (args.lr, args.sr_weight, args.edge_weight)) or (
            args.lr <= 0 or min(args.sr_weight, args.edge_weight) < 0):
        raise ValueError("Invalid loss or Adam setting")
    output = args.output.resolve()
    latest_path, best_path = output / "latest.pt", output / "best.pt"
    if args.resume is None and any(output.glob("*.pt")):
        raise FileExistsError(f"Checkpoint exists in {output}; use --resume or a fresh output")
    if args.resume is None and any(output.glob("*.json")):
        raise FileExistsError(f"Run metadata exists in {output}; use a fresh output")
    device = torch.device(args.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sample_count = args.steps * args.batch_size
    train = PatchDataset(args.cache, "train", seed=args.seed,
                         length=sample_count * (2 if args.jpeg_pairs_only else 1))
    dev = PatchDataset(args.cache, "dev")
    model = Corrector(args.corrector_variant).to(device)
    backbone, backbone_step = load_conditioned(args.backbone, args.variant, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {"format": 2, "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
              "variant": args.variant, "conditioning": MODES[args.variant], "backbone_step": backbone_step,
              "optimizer": "Adam", "sr_weight": args.sr_weight, "edge_weight": args.edge_weight,
              "adam_betas": [0.9, 0.999], "adam_eps": 1e-8, "max_grad_norm": 1.0,
              "lr_target": "signed Y difference before minus after compression, including zero targets",
              "edge_supervision": "JPEG samples only; HR contrast thresholds 16, 32, 64; weights 0,1,2,4",
              "selection_metric": "unweighted mean of four group-wise learned_soft minus direct PSNR-Y deltas",
              "edge_start": args.edge_start, "backbone_sha256": sha256(args.backbone),
              "train_contexts_sha256": train.contexts_sha256, "dev_contexts_sha256": dev.contexts_sha256,
              "train_manifest_sha256": sha256(args.cache / "train.json"),
              "dev_manifest_sha256": sha256(args.cache / "dev.json"),
              "selection_groups": list(SELECTION_GROUPS), "eval_every": args.eval_every,
              "corrector_parameters": sum(p.numel() for p in model.parameters())}
    if args.jpeg_pairs_only:
        config["training_views"] = ["jpeg", "mixed"]
    if args.corrector_variant != "relu":
        config["corrector_variant"] = args.corrector_variant
    step, best_step, best_score = 0, 0, None
    train_history, dev_history = [], []
    resume_checkpoint = args.resume is not None
    if resume_checkpoint:
        checkpoint_path = Path(args.resume)
        if checkpoint_path.name == str(checkpoint_path):
            checkpoint_path = output / checkpoint_path
        if checkpoint_path.resolve() != latest_path:
            raise ValueError("Continue from this directory's latest.pt to preserve its recorded history")
        if not latest_path.exists():
            # The run may have stopped between creating config.json and its initial snapshot.
            has_history = any(path.is_file() and json.loads(path.read_bytes())
                              for path in (output / "train_history.json", output / "dev_history.json"))
            if (best_path.exists() or has_history or not (output / "config.json").is_file() or
                    json.loads((output / "config.json").read_bytes()) != config):
                raise FileNotFoundError(f"No matching initial run or latest checkpoint: {latest_path}")
            resume_checkpoint = False
    if resume_checkpoint:
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Training configuration, data fingerprint or frozen backbone has changed")
        model.load_state_dict(state["corrector"])
        optimizer.load_state_dict(state["optimizer"])
        step, best_step, best_score = state["step"], state["best_step"], state["best_score_db"]
        train_history, dev_history = state["train_history"], state["dev_history"]
        if args.steps < step:
            raise ValueError(f"Requested steps precede checkpoint at {step}")
        if best_step == step and step > 0:
            # latest is committed first. Repair best if interrupted between the two renames.
            atomic_write(best_path, lambda handle: torch.save(state, handle))
        elif best_step and not best_path.is_file():
            raise FileNotFoundError(f"Missing companion best checkpoint: {best_path}")
    else:
        write_json(output / "config.json", config)

    def persist(new_best=False):
        state = {"config": config, "step": step, "corrector": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "best_step": best_step,
                 "best_score_db": best_score, "train_history": train_history, "dev_history": dev_history}
        atomic_write(latest_path, lambda handle: torch.save(state, handle))
        if new_best:
            atomic_write(best_path, lambda handle: torch.save(state, handle))
        write_json(output / "train_history.json", train_history)
        write_json(output / "dev_history.json", dev_history)

    if not resume_checkpoint:
        persist()
    if step == args.steps:
        persist()
        print(f"Already complete at step {step}", flush=True)
        return
    loader_args = {"num_workers": args.workers, "batch_size": args.batch_size,
                   "pin_memory": device.type == "cuda"}
    dev_loader = DataLoader(dev, **loader_args, persistent_workers=args.workers > 0)
    indices = range(step * args.batch_size, sample_count)
    if args.jpeg_pairs_only:
        # Each deterministic quartet is clean, blur, JPEG, blur + JPEG from the same context.
        indices = [4 * (i // 2) + 2 + i % 2 for i in indices]
    stream = Subset(train, indices)
    train_loader = DataLoader(stream, **loader_args)
    totals = torch.zeros(4, device=device)
    log_count = 0
    for batch in train_loader:
        step += 1
        model.train()
        x, pre, hr = (batch[k].to(device, non_blocking=True) for k in ("x", "pre", "hr"))
        residual = model(x)
        corrected = apply_correction(x, residual, torch.ones_like(x[:, :, :1, :1]))
        sr, _ = backbone(corrected)
        lr_loss = F.l1_loss(residual, pre - x)
        sr_loss = F.l1_loss(sr, hr)
        edge_loss = sr.new_zeros(())
        if step >= args.edge_start and args.edge_weight:
            jpeg = batch["jpeg"].to(device)
            if jpeg.any():
                edge_loss = edge_protection(sr[jpeg], hr[jpeg], batch["phase"].to(device)[jpeg])
        loss = lr_loss + args.sr_weight * sr_loss + args.edge_weight * edge_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        totals += torch.stack((loss, lr_loss, sr_loss, edge_loss)).detach()
        log_count += 1
        should_eval = step % args.eval_every == 0 or step == args.steps
        should_save = step % args.save_every == 0 or should_eval
        if step % args.log_every == 0 or should_save:
            values = (totals / log_count).cpu().tolist()
            train_history.append(dict(zip(("loss", "lr_l1", "sr_l1", "edge_loss"), values),
                                      step=step, interval_steps=log_count))
            print(f"step={step} loss={values[0]:.7f} lr_l1={values[1]:.7f}", flush=True)
            totals.zero_()
            log_count = 0
        new_best = False
        if should_eval:
            record = evaluate(model, backbone, dev_loader, device)
            score = record["selection_score_db"]
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite development score at step {step}")
            dev_history.append(dict(record, step=step))
            if best_score is None or score > best_score:
                best_step, best_score, new_best = step, score, True
            print(f"dev step={step} mean_jpeg_delta={score:+.5f} dB best_step={best_step}", flush=True)
        if should_save:
            persist(new_best)


if __name__ == "__main__":
    args = argument_parser().parse_args()
    with output_lock(args.output):
        run(args)
