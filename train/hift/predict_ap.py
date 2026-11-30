"""Predict the band aperiodicity (hift.aperiodicity) from the student features, as the student must at synthesis.

Usage (in train/): python -m hift.predict_ap features-gta features-ap runs/ap-predictor features-appred
Trains a small convolution stack (192 features -> 5 bands, L1 loss) on the train split, saves it to
runs/ap-predictor/model.pt, prints the validation error against a constant guess (the mean of each band), and writes
the predictions for all clips to features-appred/ (the same layout as features-ap/), so a vocoder can train on them.
"""
import json, random, sys
from pathlib import Path
import torch
import torch.nn.functional as F


class Predictor(torch.nn.Module):
    def __init__(self, features=192, channels=256, bands=5):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(features, channels, 5, padding=2), torch.nn.GELU(),
            torch.nn.Conv1d(channels, channels, 5, padding=2), torch.nn.GELU(),
            torch.nn.Conv1d(channels, channels, 5, padding=2), torch.nn.GELU(),
            torch.nn.Conv1d(channels, bands, 1))

    def forward(self, hidden, voiced):
        """hidden [B, T, 192], voiced [B, T] -> [B, T, 5] in -1 .. 0, 0 in unvoiced frames (as the targets)."""
        out = -torch.sigmoid(self.net(hidden.transpose(1, 2))).transpose(1, 2)
        return out * voiced[..., None]


def load(features, target, path, dev):
    d = torch.load(features / path, map_location=dev, weights_only=True)
    voiced = (d["prosody"][:, 1] > 0.5).float()
    return d["hidden"].float(), voiced, torch.load(target / path, map_location=dev, weights_only=True).float()


def main():
    features, target, out, pred = (Path(p) for p in sys.argv[1:5])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {s: [json.loads(l)["path"] for l in open(features / f"{s}.jsonl")] for s in ("train", "validation", "test")}
    m = Predictor().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for step in range(1, 6001):
        batch = [load(features, target, p, dev) for p in random.sample(rows["train"], 16)]
        loss = sum(F.l1_loss(m(h[None], v[None])[0], y) for h, v, y in batch) / len(batch)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            print(f"step {step} train L1 {loss.item():.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), out / "model.pt")
    m.eval()
    with torch.no_grad():
        held = [load(features, target, p, dev) for s in ("validation", "test") for p in rows[s]]
        voiced = torch.cat([y[v > 0] for _, v, y in held])
        mean = voiced.mean(0)
        err = torch.cat([(m(h[None], v[None])[0] - y)[v > 0].abs() for h, v, y in held]).mean(0)
        base = (voiced - mean).abs().mean(0)
        print("validation L1 per band (voiced frames), predictor:", [round(x * 30, 2) for x in err.tolist()],
              "dB; constant mean:", [round(x * 30, 2) for x in base.tolist()], "dB", flush=True)
        for s in ("validation", "test", "train"):
            (pred / s).mkdir(parents=True, exist_ok=True)
            for p in rows[s]:
                h, v, _ = load(features, target, p, dev)
                torch.save(m(h[None], v[None])[0].half().cpu(), pred / p)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
