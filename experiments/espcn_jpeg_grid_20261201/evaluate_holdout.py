"""Evaluate frozen JPEG-grid and gradient-loss pilots on the 80-image split."""
import argparse
import json
from pathlib import Path

import torch

import gradient_pilot
import pilot


def load_models(weight_file, device, kinds):
    checkpoint = torch.load(weight_file, map_location="cpu", weights_only=True)
    if set(checkpoint["models"]) != set(kinds):
        raise ValueError(f"Unexpected model arms in {weight_file}")
    models = {}
    for name, conditioned in kinds.items():
        model = pilot.GridESPCN(conditioned=conditioned).to(device)
        model.load_state_dict(checkpoint["models"][name])
        models[name] = model
    return models, checkpoint["config"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=pilot.PREVIOUS / "pilot_cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    _, train = pilot.load_cache(args.cache, "train")
    _, dev = pilot.load_cache(args.cache, "dev")
    holdout = pilot.load_cache(args.cache, "test")
    pilot.guard_splits(train, dev, holdout[1])
    device = pilot.cli_device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)

    runs = [("grid", root / "dev_seed100" / "weights.pt", {"base": False, "random": True, "grid": True},
             pilot.measure, pilot.summarize)]
    for seed in (100, 101, 102):
        runs.append((f"gradient_{seed}", root / "gradient_dev" / str(seed) / "weights.pt",
                     dict.fromkeys(gradient_pilot.ARMS, False), gradient_pilot.evaluate, gradient_pilot.summarize))

    results = {}
    for name, path, kinds, evaluate, summarize in runs:
        models, config = load_models(path, device, kinds)
        if (config["train_sha256"] != train["contexts_sha256"] or config["dev_sha256"] != dev["contexts_sha256"]):
            raise ValueError(f"Model training provenance differs from supplied data cache: {path}")
        rows = evaluate(models, holdout, device)
        pilot.persist_csv(args.output / f"{name}.csv", rows)
        results[name] = {"weights_sha256": pilot.read_hash(path), "config": config, "groups": summarize(rows)}
        print(json.dumps({"completed": name, "rows": len(rows)}), flush=True)
    pilot.atomic_json(args.output / "result.json",
                      {"images": holdout[1]["sources"], "crops_per_image": holdout[1]["crops_per_source"],
                       "contexts_sha256": holdout[1]["contexts_sha256"], "results": results})


if __name__ == "__main__":
    main()

