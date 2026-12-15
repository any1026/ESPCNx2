from pathlib import Path
import os
import sys
from argparse import Namespace

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "FourSR"))
import torch
import train as engine

def run(folder):
    engine.train(Namespace(mode="smoke", vimeo=None, div=Path(os.environ["DIV2K"]),
                           out=root / "resume_check" / folder, steps=501,
                           device="cuda", seeds=[100], arms=["full"]))

class PlannedStop(Exception):
    pass

save = engine.save
def stop_after_checkpoint(obj, path):
    save(obj, path)
    if obj.get("step") == 500:
        raise PlannedStop()

run("continuous")
engine.save = stop_after_checkpoint
try:
    run("resumed")
except PlannedStop:
    print("Saved step 500; testing restart", flush=True)
finally:
    engine.save = save
run("resumed")
def verify(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            verify(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            verify(a, b)
    elif isinstance(x, torch.Tensor):
        assert torch.equal(x, y)
    else:
        assert x == y
for file in ("full.pt", "full.resume"):
    def load(folder):
        return engine.read(root / "resume_check" / folder / "100" / file)
    verify(load("continuous"), load("resumed"))
print("PASS exact resume, step 501 weights and Adam state", flush=True)
