"""Run the four matched seed-100 ESPCN baselines on one AutoDL GPU."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np
import PIL
import torch

from baseline_common import experiment_device
from fetch_data import expected_hashes, sha256
from formal_dev import DEV_INTERVAL, FINAL_STEP
from paired_data import atomic_json


CODE = Path(__file__).resolve().parent
VARIANTS = ("B0", "B1", "B2", "B3")
SEED = 100
BATCH_SIZE = 16


def read_json(path):
    return json.loads(path.read_bytes())


def status(results, phase, variant=None, error=None):
    record = {"phase": phase, "variant": variant, "time": datetime.now().astimezone().isoformat()}
    if error:
        record["error"] = str(error)
    atomic_json(results / "status.json", record)
    print(f"{record['time']} {phase} {variant or ''}", flush=True)


def run_train(data, results, variant):
    output = results / variant
    output.mkdir(exist_ok=True)
    checkpoint = output / "latest.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        start = saved["step"]
        if not 0 < start <= FINAL_STEP or start % 500:
            raise ValueError(f"Invalid latest checkpoint step for {variant}: {start}")
        if start < FINAL_STEP:
            snapshot = checkpoint.with_suffix(f".step{start:06d}.pt")
            if not snapshot.exists():
                from formal_dev import copy_checkpoint

                copy_checkpoint(checkpoint, snapshot)
    if start == FINAL_STEP:
        return
    training_log = output / f"train_from_{start:06d}.json"
    partial = training_log.with_suffix(".json.part")
    if training_log.exists():
        raise FileExistsError(f"Existing log without matching latest checkpoint: {training_log}")
    arguments = [
        sys.executable, str(CODE / "run_baselines.py"), f"train-{variant.lower()}",
        "--hr-dir", str(data / "DIV2K_train_HR"), "--checkpoint", str(checkpoint),
        "--steps", str(FINAL_STEP - start), "--schedule-steps", str(FINAL_STEP),
        "--batch-size", str(BATCH_SIZE), "--seed", str(SEED), "--device", "cuda",
        "--keep-checkpoints", "--cache-hr",
    ]
    if start:
        arguments.append("--resume")
    print(f"{variant}: training updates {start + 1}–{FINAL_STEP}", flush=True)
    with partial.open("wb") as standard_out, (output / "train_stderr.log").open("ab") as standard_err:
        subprocess.run(arguments, check=True, stdout=standard_out, stderr=standard_err)
    log = read_json(partial)
    if (log["status"], log["experiment"], log["start_step"], log["end_step"]) != (
            "passed", variant, start, FINAL_STEP):
        raise ValueError(f"Unexpected training log for {variant}: {partial}")
    partial.replace(training_log)


def final_states(data, results):
    sampler = None
    mixed_rng = None
    train_labels = {}
    initial = {}
    fingerprints = {}
    for variant in VARIANTS:
        folder = results / variant
        files = {name: folder / f"{name}.pt" for name in ("latest", "previous", "best")}
        selection = read_json(folder / "dev_selection.json")
        expected_steps = {"latest": FINAL_STEP, "previous": FINAL_STEP - 500,
                          "best": selection["best"]["step"]}
        for name, path in files.items():
            state = torch.load(path, map_location="cpu", weights_only=True)
            step = expected_steps[name]
            conf = state["config"]
            if state["step"] != step or state["scheduler"]["last_epoch"] != step:
                raise ValueError(f"{variant} {name} contains inconsistent step state")
            if conf["image_names"] != [f"{i:04d}.png" for i in range(1, 801)]:
                raise ValueError(f"{variant} {name} has the wrong training image IDs")
            if (conf["seed"], conf["batch_size"], conf["schedule_steps"], conf["hr_dir"]) != (
                    SEED, BATCH_SIZE, FINAL_STEP, str(data / "DIV2K_train_HR")):
                raise ValueError(f"{variant} {name} has mismatched training configuration")
            if not state["optimizer"]["state"] or state["cuda_rng"] is None:
                raise ValueError(f"{variant} {name} does not preserve optimizer and CUDA RNG state")
            if name == "latest":
                if sampler is None:
                    sampler = state["sampler"]
                elif sampler != state["sampler"]:
                    raise ValueError("Training sampler differs between variants")
                if variant != "B0":
                    if mixed_rng is None:
                        mixed_rng = state["degradation_rng"]
                    elif mixed_rng != state["degradation_rng"]:
                        raise ValueError("Degradation RNG differs between mixed-data variants")
        paths = sorted(folder.glob("train_from_*.json"))
        logs = [read_json(path) for path in paths]
        completed = 0
        losses = []
        for record in logs:
            if record["start_step"] != completed:
                break
            losses.extend(record["l1_by_step"])
            completed = record["end_step"]
        whole = completed == FINAL_STEP and len(losses) == FINAL_STEP
        train_labels[variant] = {
            "completed_steps": FINAL_STEP,
            "training_log_has_all_steps": whole,
            "train_logs": [path.name for path in paths],
            "checkpoint_steps": expected_steps,
            "checkpoint_sha256": {name: sha256(path) for name, path in files.items()},
            "training_loop_wall_s": sum(log["training_loop_wall_s"] for log in logs),
            "l1_first_100_mean": mean(losses[:100]) if whole else None,
            "l1_last_100_mean": mean(losses[-100:]) if whole else None,
        }
        if whole and variant != "B0":
            signature = hashlib.sha256()
            for record in logs:
                for key in ("hr_batch_sha256", "degradation_batch_sha256"):
                    for value in record[key]:
                        signature.update(bytes.fromhex(value))
            fingerprints[variant] = signature.hexdigest()
            if variant in ("B2", "B3"):
                initial[variant] = logs[0]["initial_model_sha256"]
    if len(set(fingerprints.values())) > 1 or len(set(initial.values())) > 1:
        raise ValueError("Matched mixed-variant batches or initial conditioned weights differ")
    return train_labels, fingerprints, initial


def run(data, results):
    train_hashes = expected_hashes(CODE, "train")
    dev_hashes = expected_hashes(CODE, "dev")
    for split, expected in (("train", train_hashes), ("dev", dev_hashes)):
        if read_json(data / f"{split}_verified.json")["images_sha256"] != expected:
            raise ValueError(f"Unexpected verification receipt for {split}")
    if set(train_hashes.values()).intersection(dev_hashes.values()):
        raise ValueError("A source image appears in both train and development")
    device = experiment_device("cuda")
    details = {
        "device": torch.cuda.get_device_name(device), "vram_mib": round(torch.cuda.get_device_properties(device).total_memory / 2**20),
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "pillow": PIL.__version__, "numpy": np.__version__,
        "schedule_steps": FINAL_STEP, "dev_interval": DEV_INTERVAL, "seed": SEED, "batch_size": BATCH_SIZE,
        "training_sources": len(train_hashes), "development_sources": len(dev_hashes),
        "train_manifest_sha256": sha256(CODE / "train_fingerprints.json"),
        "dev_manifest_sha256": sha256(CODE / "dev_manifest.json"),
        "code_sha256": {
            p.relative_to(CODE).as_posix(): sha256(p)
            for p in sorted(CODE.rglob("*")) if p.suffix in {".py", ".json"}
        },
    }
    atomic_json(results / "run_config.json", details)
    current = None
    try:
        for variant in VARIANTS:
            current = variant
            status(results, "training", variant)
            run_train(data, results, variant)
            status(results, "development evaluation", variant)
            subprocess.run([sys.executable, str(CODE / "formal_dev.py"), str(data), str(results), variant], check=True)
        current = "Bicubic"
        status(results, "development evaluation", current)
        subprocess.run([sys.executable, str(CODE / "formal_dev.py"), str(data), str(results), current], check=True)
        train, fingerprint, initial = final_states(data, results)
        public_results = {variant: read_json(results / variant / "dev_selection.json")
                          for variant in ("Bicubic", *VARIANTS)}
        atomic_json(results / "formal_summary.json", {
            "configuration": details, "training": train, "development": public_results,
            "hr_sampler_state_matched": True, "mixed_rng_state_matched": True,
            "mixed_batch_trace_sha256": fingerprint, "conditioned_initial_model_sha256": initial,
        })
        status(results, "completed")
    except Exception as error:
        status(results, "failed", current, error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    target = args.results.resolve()
    target.mkdir(parents=True, exist_ok=True)
    run(args.data.resolve(), target)
