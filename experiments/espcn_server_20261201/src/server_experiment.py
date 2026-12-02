"""Train matched ESPCN ×2 variants with full DIV2K and evaluate fixed checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import PIL
import torch
from torch.nn import functional as F

import gradient_pilot as gp
import pilot


ARMS = ("base", "random", "grid", "uniform", "jpeg_weighted")
CONDITIONED = {"random", "grid"}
SEEDS = (100, 101, 102)


def initialize(seed, device):
    models = {}
    for name in ARMS:
        torch.manual_seed(seed)
        models[name] = pilot.GridESPCN(conditioned=name in CONDITIONED).to(device)
    return models


def verify_batch(models, contexts, device):
    low, hr, pre, offsets, placebo, _ = pilot.batch(contexts, [0], random.Random(100), random.Random(101))
    assert low.shape == pre.shape == (4, 1, 48, 48) and hr.shape == (4, 1, 96, 96)
    assert torch.equal(low[:2], pre[:2])
    assert not torch.equal(low[2:], pre[2:])
    torch.testing.assert_close(hr, hr[:1].expand_as(hr), atol=0, rtol=0)
    weights = gp.gradient_weights(low - pre)
    torch.testing.assert_close(weights[0][:2], torch.ones_like(weights[0][:2]))
    for error, weight in zip(gp.aligned_gradient_error(hr), weights):
        assert error.shape == weight.shape
        assert weight.amin() > 0
        torch.testing.assert_close(weight.mean((1, 2, 3)), torch.ones(4))
    inputs = (low.to(device), offsets.to(device))
    for model in models.values():
        torch.testing.assert_close(model(*inputs), models["base"](*inputs), atol=0, rtol=0)
    assert sum(p.numel() for p in models["base"].parameters()) == 58212
    assert sum(p.numel() for p in models["grid"].parameters()) == 58340
    assert offsets.min() >= 4 and offsets.max() < 12 and placebo.max() < 8
    if device.type == "cuda":
        torch.cuda.synchronize()


def source_fingerprint():
    root = Path(__file__).resolve().parent
    return {path.relative_to(root).as_posix(): pilot.read_hash(path) for path in sorted(root.rglob("*.py"))}


def train_seed(args, dataset, dev, device, seed):
    contexts, meta = dataset
    output = args.output / str(seed)
    output.mkdir(exist_ok=True)
    latest = output / "latest.pt"
    models = initialize(seed, device)
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=0.001) for name, model in models.items()}
    schedulers = {name: torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00001)
                  for name, opt in optimizers.items()}
    config = {"seed": seed, "train_sha256": meta["contexts_sha256"], "dev_sha256": dev[1]["contexts_sha256"],
              "steps": args.steps, "training_images": meta["sources"], "train_contexts": len(contexts),
              "batch": 16, "gradient_weight": gp.GRADIENT_WEIGHT, "recipe": pilot.RECIPE,
              "code": source_fingerprint(), "torch": str(torch.__version__), "pillow": PIL.__version__,
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}}
    rng, placebo_rng = random.Random(seed + 1963), random.Random(seed + 65091)
    shuffle_rng = random.Random(seed + 72641)
    order = []
    cursor = 0
    observed_sources = set()
    completed = 0
    route = "0" * 64
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Run configuration changed for seed {seed}")
        completed, order, cursor, route = (state[k] for k in ("step", "order", "cursor", "route"))
        observed_sources = set(state["observed_sources"])
        rng.setstate(state["rng"])
        placebo_rng.setstate(state["placebo_rng"])
        shuffle_rng.setstate(state["shuffle_rng"])
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
            schedulers[name].load_state_dict(state["schedulers"][name])
    started = perf_counter()
    for step in range(completed + 1, args.steps + 1):
        if cursor == len(order):
            order = list(range(len(contexts)))
            shuffle_rng.shuffle(order)
            cursor = 0
        indices = order[cursor:cursor + 4]
        cursor += 4
        low, high, before, offsets, placebo, settings = pilot.batch(contexts, indices, rng, placebo_rng)
        observed_sources.update(meta["records"][index]["image"] for index in indices)
        route = sha256((route + repr((indices, settings, placebo.tolist()))).encode()).hexdigest()
        low, high, before, offsets, placebo = (x.to(device) for x in (low, high, before, offsets, placebo))
        weights = gp.gradient_weights(low - before)
        losses = []
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(low, placebo if name == "random" else offsets)
            loss = F.l1_loss(prediction, high)
            if name in ("uniform", "jpeg_weighted"):
                errors = gp.aligned_gradient_error(prediction - high)
                if name == "uniform":
                    extra = (errors[0].mean() + errors[1].mean()) / 2
                else:
                    extra = gp.mean_per_patch(errors, weights).mean()
                loss = loss + gp.GRADIENT_WEIGHT * extra
            losses.append(loss.detach())
            loss.backward()
            optimizer.step()
            schedulers[name].step()
        if step % 1000 == 0 or step == args.steps:
            if not torch.isfinite(torch.stack(losses)).all():
                raise FloatingPointError(f"Non-finite training loss at seed={seed}, step={step}")
            state = {"config": config, "step": step, "order": order, "cursor": cursor, "route": route,
                     "observed_sources": sorted(observed_sources), "rng": rng.getstate(),
                     "placebo_rng": placebo_rng.getstate(), "shuffle_rng": shuffle_rng.getstate(),
                     "models": {name: model.state_dict() for name, model in models.items()},
                     "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                     "schedulers": {name: scheduler.state_dict() for name, scheduler in schedulers.items()}}
            pilot.save_checkpoint(state, latest)
            print(json.dumps({"seed": seed, "step": step, "images_seen": len(observed_sources), "device": config["device"],
                              "seconds": round(perf_counter() - started, 2)}), flush=True)
    if args.steps >= len(contexts) // 4 and len(observed_sources) != meta["sources"]:
        raise ValueError(f"Unexpected training coverage: {len(observed_sources)}")
    final = {"config": config, "step": args.steps, "route": route, "images_seen": len(observed_sources),
             "models": {name: model.state_dict() for name, model in models.items()}}
    pilot.save_checkpoint(final, output / "weights.pt")


def score(args, dataset, device, split, training, dev, seed):
    output = args.output / str(seed)
    path = output / "weights.pt"
    state = torch.load(path, map_location=device, weights_only=True)
    config = state["config"]
    if (config["code"] != source_fingerprint() or config["train_sha256"] != training["contexts_sha256"]
            or config["dev_sha256"] != dev["contexts_sha256"] or state["step"] != args.steps
            or config["seed"] != seed or state["images_seen"] != training["sources"]):
        raise ValueError(f"Checkpoint provenance or coverage mismatch for seed {seed}")
    if split == "test":
        prior = json.loads((output / "dev.json").read_text(encoding="utf-8"))
        if prior["weights_sha256"] != pilot.read_hash(path):
            raise ValueError(f"Development and test must use the same weights for seed {seed}")
    models = initialize(seed, device)
    for name, model in models.items():
        model.load_state_dict(state["models"][name])
    grid_rows = pilot.measure({name: models[name] for name in ("base", "random", "grid")}, dataset, device)
    grad_rows = gp.evaluate({name: models[name] for name in gp.ARMS}, dataset, device)
    row_keys = ("image", "context_left", "context_top", "offset_x", "offset_y", "group", "q", "sigma", "base_psnr_y")
    for grid_row, grad_row in zip(grid_rows, grad_rows, strict=True):
        if any(grid_row[key] != grad_row[key] for key in row_keys):
            raise ValueError(f"Non-matching evaluation cases at seed {seed}")
        grid_row.update({key: val for key, val in grad_row.items() if key not in grid_row})
    pilot.persist_csv(output / f"{split}.csv", grid_rows)
    pilot.atomic_json(output / f"{split}.json",
                      {"images": dataset[1]["sources"], "contexts_sha256": dataset[1]["contexts_sha256"],
                       "rows": len(grid_rows), "weights_sha256": pilot.read_hash(path),
                       "grid": pilot.summarize(grid_rows), "gradient": gp.summarize(grad_rows)})
    print(json.dumps({"seed": seed, "scored": split, "rows": len(grid_rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "dev", "test"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    train = pilot.load_cache(args.cache, "train")
    dev = pilot.load_cache(args.cache, "dev")
    if not train[1]["complete_split"] or train[1]["sources"] != 800 or len(train[0]) % 4 != 0:
        raise ValueError("Expected the full 800-image DIV2K training split and full batches")
    pilot.guard_splits(train[1], dev[1])
    device = pilot.cli_device("cuda")
    if args.stage == "smoke":
        verify_batch(initialize(SEEDS[0], device), train[0], device)
        print(f"Smoke passed: {train[1]['sources']} train images, {len(train[0])} contexts, {dev[1]['sources']} dev images",
              flush=True)
        return
    if args.steps < len(train[0]) // 4:
        raise ValueError("Use enough updates to cover the full training cache")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        for seed in SEEDS:
            train_seed(args, train, dev, device, seed)
    else:
        dataset = dev
        if args.stage == "test":
            dataset = pilot.load_cache(args.cache, "test")
            if dataset[1]["sources"] != 80:
                raise ValueError("Expected the full 80-image test split")
            pilot.guard_splits(train[1], dev[1], dataset[1])
        for seed in SEEDS:
            score(args, dataset, device, args.stage, train[1], dev[1], seed)


if __name__ == "__main__":
    main()
