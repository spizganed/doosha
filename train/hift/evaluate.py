"""Render the 60 validation and test clips with HiFTNet checkpoints, next to the teacher and the student's Vocos head.

Usage (in train/): python -m hift.evaluate OUT_DIR runs/hift-small/g-32000.pt ...
A checkpoint trained with --aperiodicity can take another aperiodicity directory: CHECKPOINT@DIR.
Writes OUT_DIR/<i>-teacher.flac, <i>-vocos.wav and <i>-<run>-<step>.wav (the file names of hnr.py, crackle.py and gap.py),
and prints, for each source, the mel error against the teacher (the training loss, 0 to 12 kHz) and the
multi-resolution log-magnitude STFT error (windows 512, 1024, 2048).
Input: features-gta/ (gta.py), which holds the Vocos head output of the student for these clips; a checkpoint
trained with --aperiodicity also reads its aperiodicity directory, and one trained with --voicing its voicing directory.
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from .models import Generator
from .train import BANDS, INPUTS, SR, LossMel, config, frame_input, frame_source, synthesize


def stft_error(a, b):
    total = 0.0
    for n in (512, 1024, 2048):
        w = torch.hann_window(n, device=a.device)
        sa, sb = (torch.stft(x, n, n // 4, n, w, return_complex=True).abs().clamp(min=1e-5).log() for x in (a, b))
        total += F.l1_loss(sa, sb).item()
    return total / 3


def main():
    out, checkpoints = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lmel = LossMel().to(dev)
    clips = [json.loads(l)["path"] for s in ("validation", "test") for l in open(f"features-gta/{s}.jsonl")]
    models = {}
    for arg in checkpoints:
        p, _, other = arg.partition("@")          # CHECKPOINT@DIR: read the aperiodicity from DIR instead
        p = Path(p)
        c = torch.load(p, map_location=dev, weights_only=False)
        ap = other or c.get("aperiodicity")
        g = Generator(config(c["channels"], c["resblock"], INPUTS[c["input"]][0] + (BANDS if ap else 0))).to(dev)
        g.load_state_dict(c["g"])
        name = f"{p.parent.name.removeprefix('hift-')}-{c['step']}" + (f"-{Path(other).name}" if other else "")
        models[name] = (g.eval(), ap and Path(ap), c.get("voicing") and Path(c["voicing"]))
    errors = {name: [] for name in ["vocos", *models]}
    with torch.no_grad():
        for i, path in enumerate(clips):
            d = torch.load(Path("features-gta") / path, map_location=dev, weights_only=True)
            y = d["wave"].float()
            sf.write(out / f"{i}-teacher.flac", y.cpu().numpy(), SR)
            outputs = {"vocos": d["vocos"].float()}
            for name, (g, ap_root, voicing_root) in models.items():
                ap = torch.load(ap_root / path, map_location=dev, weights_only=True) if ap_root else None
                v = torch.load(voicing_root / path, map_location=dev, weights_only=True) if voicing_root else None
                f0, voiced = frame_source(d["prosody"], v)
                outputs[name] = synthesize(g, frame_input(d, "hidden", ap).T[None], f0[None], voiced[None])[0]
            for name, yg in outputs.items():
                n = min(len(y), len(yg))
                errors[name].append((F.l1_loss(lmel(yg[None, :n]), lmel(y[None, :n])).item(), stft_error(yg[:n], y[:n])))
                sf.write(out / f"{i}-{name}.wav", yg.clamp(-1, 1).cpu().numpy(), SR)
    for name, e in errors.items():
        e = np.array(e)
        print(f"{name:14s} mel error {e[:, 0].mean():.4f}  stft error {e[:, 1].mean():.4f}  ({len(e)} clips)")


if __name__ == "__main__":
    main()
