"""Train and evaluate the two early conditioning branches for ESPCN."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import PIL
import torch
import torch.nn.functional as F

from baseline_common import COMMIT, experiment_device, save_checkpoint
from paired_data import GROUPS, LABELS, RECIPE, SPLITS, atomic_json, guard_splits, load_cache, paired_batch, prepare, read_hash
from condition_model import BRANCH_NAMES, VARIANTS, ConditionESPCN, correction_targets


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def code_fingerprint():
    root = Path(__file__).resolve().parent
    paths = (Path(__file__).name, "paired_data.py", "condition_model.py", "baseline_common.py",
             "vendor/espcn_upstream.py", "vendor/condition.py")
    return {p: read_hash(root / p) for p in paths}


def cli_device(name):
    device = experiment_device(name)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return device


def image_scores(output, target, kernel):
    output = output[..., 2:-2, 2:-2].clamp(0, 1).mul(255).round().div(255).double()
    target = target[..., 2:-2, 2:-2].mul(255).round().div(255).double()
    mse = (output - target).square().mean(dim=(1, 2, 3))
    psnr = -10 * torch.log10(mse)
    ux, uy, exx, eyy, exy = F.conv2d(
        torch.cat((output, target, output.square(), target.square(), output * target)), kernel
    ).chunk(5)
    vx, vy, vxy = exx - ux.square(), eyy - uy.square(), exy - ux * uy
    ssim = ((2 * ux * uy + 0.01**2) * (2 * vxy + 0.03**2)
            / ((ux.square() + uy.square() + 0.01**2) * (vx + vy + 0.03**2)))
    return psnr.cpu().tolist(), ssim.mean(dim=(1, 2, 3)).cpu().tolist()


@torch.inference_mode()
def measure(model, dataset, device, disabled=None):
    contexts, manifest = dataset
    model.eval()
    rows = []
    coords = torch.arange(-5, 6, device=device, dtype=torch.float64)
    axis = torch.exp(-coords.square() / (2 * 1.5**2))
    axis /= axis.sum()
    kernel = (axis[:, None] * axis[None, :])[None, None]
    rng = random.Random(90801)
    for start in range(0, len(contexts), 4):
        indices = list(range(start, min(start + 4, len(contexts))))
        low, high, mid_target, flags, recipes = paired_batch(contexts, indices, rng)
        low, high, mid_target, flags = (x.to(device) for x in (low, high, mid_target, flags))
        output, auxiliary = model(low, disabled)
        predicted_correction = auxiliary.get("corrections") if disabled is None else None
        for tensor in (output, predicted_correction):
            if tensor is not None and not torch.isfinite(tensor).all():
                raise FloatingPointError("Non-finite evaluation output")
        psnr, ssim = image_scores(output, high, kernel)
        if predicted_correction is not None:
            target = correction_targets(low, mid_target)
            before = target.abs().mean(dim=(2, 3)).tolist()
            after = (predicted_correction - target).abs().mean(dim=(2, 3)).tolist()
        for j, index in enumerate(indices):
            source = manifest["records"][index]
            sigma, quality = recipes[j]
            for k, (group, (blur, jpeg)) in enumerate(zip(GROUPS, LABELS.tolist())):
                i = j * len(GROUPS) + k
                row = {"image": source["image"], "left": source["left"], "top": source["top"],
                       "group": group, "sigma": sigma if blur else None,
                       "jpeg_q": quality if jpeg else None, "psnr_y": psnr[i], "ssim_y": ssim[i]}
                if predicted_correction is not None:
                    for j_branch, name in enumerate(BRANCH_NAMES):
                        row[f"{name}_mae_zero"] = before[i][j_branch]
                        row[f"{name}_mae_prediction"] = after[i][j_branch]
                rows.append(row)
    grouped = {}
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group]
        metrics = {name: mean(r[name] for r in selected) for name in ("psnr_y", "ssim_y")}
        for key in selected[0]:
            if "_mae_" in key:
                metrics[key] = mean(row[key] for row in selected)
        grouped[group] = metrics
    return rows, {"images": manifest["sources"], "crops_per_image": manifest["crops_per_source"],
                  "groups": grouped, "mean_group_psnr_y": mean(v["psnr_y"] for v in grouped.values())}


def persist_csv(path, rows):
    temp = path.with_suffix(".csv.part")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train(args):
    if args.batch % len(GROUPS):
        raise ValueError("Batch size must be a multiple of four")
    last = args.steps if args.stop_at is None else args.stop_at
    if last > args.steps:
        raise ValueError("--stop-at cannot exceed --steps")
    (contexts, train_meta), dev = (load_cache(args.cache, name) for name in ("train", "dev"))
    guard_splits(train_meta, dev[1])
    device = cli_device(args.device)
    torch.manual_seed(args.seed)
    data_rng = random.Random(args.seed + 1963)
    model = ConditionESPCN(args.variant).to(device)
    config = {"variant": args.variant, "seed": args.seed, "steps": args.steps, "batch": args.batch,
              "dev_every": args.dev_every, "correction_weight": args.correction_weight, "recipe": RECIPE,
              "train_sha256": train_meta["contexts_sha256"], "dev_sha256": dev[1]["contexts_sha256"],
              "train_images": train_meta["sources"], "dev_images": dev[1]["sources"],
              "train_crops_per_image": train_meta["crops_per_source"],
              "dev_crops_per_image": dev[1]["crops_per_source"],
              "complete_train_split": train_meta["complete_split"], "upstream": COMMIT,
              "pillow": PIL.__version__, "pytorch": str(torch.__version__), "code": code_fingerprint(),
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.steps, eta_min=0.00001)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "latest.pt"
    best = args.output / "best.pt"
    if args.resume != checkpoint.exists():
        raise ValueError("Choose a new output directory or use --resume with an existing latest.pt")
    start, accumulator, n_accumulated, history = 0, [0.0, 0.0], 0, []
    best_score = -math.inf
    best_step = None
    route_signature = "0" * 64
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Resume experiment, environment or data fingerprint differs")
        if best.exists():
            best_saved = torch.load(best, map_location="cpu", weights_only=True)
            if best_saved["config"] != config or best_saved["best_step"] != best_saved["step"]:
                raise ValueError("Best checkpoint does not match this experiment")
            if best_saved["step"] > state["step"]:
                state = best_saved
                save_checkpoint(state, checkpoint)
        if state["best_step"] is not None and (not best.exists() or best_saved["step"] != state["best_step"]):
            raise ValueError("Best checkpoint and resume history disagree")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        data_rng.setstate(state["data_rng"])
        start, history = state["step"], state["history"]
        best_score, best_step = state["best_score"], state["best_step"]
        accumulator, n_accumulated = state["accumulator"], state["n_accumulated"]
        route_signature = state["route_signature"]
    if start >= last:
        if start == args.steps:
            return
        raise ValueError(f"Requested stop {last} is at or before the latest step {start}")

    train_started = perf_counter()
    model.train()
    for step in range(start + 1, last + 1):
        indices = [data_rng.randrange(len(contexts)) for _ in range(args.batch // len(GROUPS))]
        low, high, mid_target, flags, recipes = paired_batch(contexts, indices, data_rng)
        route_signature = sha256(f"{route_signature}:{indices}:{recipes}".encode()).hexdigest()
        low, high, mid_target, flags = (x.to(device) for x in (low, high, mid_target, flags))
        optim.zero_grad(set_to_none=True)
        output, auxiliary = model(low)
        reconstruction = F.l1_loss(output, high)
        auxiliary_loss = reconstruction.new_zeros(())
        weight = args.correction_weight
        if "logits" in auxiliary:
            auxiliary_loss = F.binary_cross_entropy_with_logits(auxiliary["logits"], flags)
            weight = 0.05
        elif "corrections" in auxiliary:
            auxiliary_loss = F.l1_loss(auxiliary["corrections"], correction_targets(low, mid_target))
        loss = reconstruction + weight * auxiliary_loss
        losses = torch.stack((reconstruction.detach(), auxiliary_loss.detach(), loss.detach())).tolist()
        if not all(map(math.isfinite, losses)):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        loss.backward()
        optim.step()
        schedule.step()
        accumulator = [a + b for a, b in zip(accumulator, losses[:2])]
        n_accumulated += 1
        improved = False
        if step % args.dev_every == 0 or step == args.steps:
            _, metrics = measure(model, dev, device)
            model.train()
            score = metrics["mean_group_psnr_y"]
            if score > best_score:
                best_score, best_step = score, step
                improved = True
            result = {"step": step, "train_l1": accumulator[0] / n_accumulated,
                      "train_auxiliary_loss": accumulator[1] / n_accumulated,
                      "dev": metrics, "best_step": best_step, "route_signature": route_signature}
            history.append(result)
            accumulator, n_accumulated = [0.0, 0.0], 0
            print(json.dumps(result), flush=True)
        if improved or step % 500 == 0 or step == last:
            state = {"model": model.state_dict(), "optimizer": optim.state_dict(),
                     "scheduler": schedule.state_dict(), "data_rng": data_rng.getstate(),
                     "step": step, "history": history, "best_score": best_score, "best_step": best_step,
                     "config": config, "accumulator": accumulator, "n_accumulated": n_accumulated,
                     "route_signature": route_signature}
            if improved:
                save_checkpoint(state, best)
            save_checkpoint(state, checkpoint)
            atomic_json(args.output / "progress.json",
                        {"step": step, "params_inference": model.inference_parameters(),
                         "params_training": sum(p.numel() for p in model.parameters()), "config": config,
                         "history": history, "wall_this_invocation_s": perf_counter() - train_started})


def evaluate(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    data = load_cache(args.cache, args.split)
    provenance = [load_cache(args.cache, name)[1] for name in ("train", "dev")]
    if any(meta["contexts_sha256"] != config[f"{meta['split']}_sha256"] for meta in provenance):
        raise ValueError("Supplied data cache does not match the run data fingerprint")
    guard_splits(*provenance, *([data[1]] if args.split == "test" else []))
    if config["code"] != code_fingerprint():
        raise ValueError("Code fingerprint differs from the checkpoint")
    if args.disabled and config["variant"] != "split":
        raise ValueError("Ablating a branch requires a split checkpoint")
    device = cli_device(args.device)
    model = ConditionESPCN(config["variant"]).to(device)
    model.load_state_dict(state["model"])
    rows, metrics = measure(model, data, device, args.disabled)
    metrics.update({"split": args.split, "variant": config["variant"], "step": state["step"],
                    "seed": config["seed"], "disabled": args.disabled,
                    "checkpoint_sha256": read_hash(args.checkpoint),
                    "contexts_sha256": data[1]["contexts_sha256"],
                    "parameters_inference": model.inference_parameters(),
                    "complete_split": data[1]["complete_split"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    persist_csv(args.output.with_suffix(".csv"), rows)
    atomic_json(args.output.with_suffix(".json"), metrics)
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("prepare")
    job.add_argument("--hr-root", type=Path, required=True)
    job.add_argument("--cache", type=Path, required=True)
    job.add_argument("--split", choices=SPLITS, required=True)
    job.add_argument("--crops", type=positive, required=True)
    job.add_argument("--allow-subset", action="store_true")
    job = sub.add_parser("train")
    job.add_argument("--variant", choices=VARIANTS, required=True)
    job.add_argument("--cache", type=Path, required=True)
    job.add_argument("--output", type=Path, required=True)
    job.add_argument("--seed", type=int, default=100)
    job.add_argument("--steps", type=positive, default=2000)
    job.add_argument("--stop-at", type=positive)
    job.add_argument("--batch", type=positive, default=16)
    job.add_argument("--dev-every", type=positive, default=500)
    job.add_argument("--correction-weight", type=float, default=0.5)
    job.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    job.add_argument("--resume", action="store_true")
    job = sub.add_parser("evaluate")
    job.add_argument("--checkpoint", type=Path, required=True)
    job.add_argument("--cache", type=Path, required=True)
    job.add_argument("--output", type=Path, required=True)
    job.add_argument("--split", choices=("dev", "test"), required=True)
    job.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    job.add_argument("--disabled", choices=("jpeg", "blur"))
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.hr_root, args.cache, args.split, args.crops, args.allow_subset)
        print(json.dumps({k: v for k, v in manifest.items() if k != "records"}), flush=True)
    elif args.command == "train":
        if not math.isfinite(args.correction_weight) or args.correction_weight < 0:
            raise ValueError("Correction objective weight must be finite and nonnegative")
        run_lock = args.output / "running.lock"
        args.output.mkdir(parents=True, exist_ok=True)
        with run_lock.open("x"):
            pass
        try:
            train(args)
        finally:
            run_lock.unlink()
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
