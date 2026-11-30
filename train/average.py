"""Average the vocoder and the acoustic stack of several saves of a joint fine-tune (hift.joint) into one state.

Usage (in train/): python average.py --run runs/joint-noise --steps 12500,13000,13500 --name joint-noise-avg
Reads runs/<run>/g-STEP.pt and student-STEP.pt, takes the other fields (channels, noise head, frame state) from
runs/<run>/last.pt, and writes runs/<name>/last.pt. `python -m hift.joint --output runs/<name> --render DIR` renders
it, `python -m hift.export --run runs/<name>/last.pt ...` exports it. Weight averaging of late GAN saves often removes
the noise from step to step at no cost; it gave the best model (AUDIT 44).
"""
import argparse
from pathlib import Path
import torch

PARTS = ("frame_position.", "frame_voices.", "prosody_stack.", "prosody_projection.", "acoustic_stack.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", required=True, help="comma-separated save steps, for example 12500,13000,13500")
    p.add_argument("--name", required=True, help="the output run: runs/NAME/last.pt, next to --run")
    a = p.parse_args()
    steps = [int(x) for x in a.steps.split(",")]
    base = torch.load(a.run / "last.pt", map_location="cpu", weights_only=False)
    gs = [torch.load(a.run / f"g-{k}.pt", map_location="cpu", weights_only=False)["g"] for k in steps]
    students = [torch.load(a.run / f"student-{k}.pt", map_location="cpu", weights_only=True)["model"] for k in steps]
    mean = lambda dicts, key: torch.stack([d[key].float() for d in dicts]).mean(0).to(dicts[0][key].dtype)
    g = {k: mean(gs, k) for k in gs[0]}
    acoustic = {k.removeprefix("acoustic_stack."): mean(students, k) for k in students[0] if k.startswith("acoustic_stack.")}
    extra = {"frames_state": {k: mean(students, k) for k in students[0] if k.startswith(PARTS)}} if "frames_state" in base else {}
    out = a.run.parent / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"g": g, "acoustic": acoustic, "step": steps[-1], "channels": base["channels"], "resblock": base["resblock"],
                "student": base["student"], "annotations": base["annotations"],
                **({"noise": base["noise"]} if "noise" in base else {}), **extra}, out / "last.pt")
    print("averaged", steps, "->", out / "last.pt")


if __name__ == "__main__":
    main()
