"""Time one training step of the vocoder (generator, two discriminators, mel and feature-matching losses) on this machine.

Usage: PYTHONPATH=train python scripts/bench_train_step.py [--device cpu|cuda|mps] [--steps 5] [--batch 16] [--frames 96]
Synthetic input, the shapes of `hift.joint`: batch of 16 windows of 96 frames (24,576 samples each), 197 feature channels,
the small generator (256 channels, resblock 2). The WavLM loss and the student are not in this number: `--wavlm`
adds the WavLM feature loss (downloads microsoft/wavlm-base-plus). It tells how long the fine-tune of a size
takes on your hardware: multiply the seconds per step by the steps (the best model used about 13,500 steps of the joint
fine-tune on top of 10,500 steps of the first part).
"""
import argparse, time
import torch
import torch.nn.functional as F
from hift.models import (Generator, MultiPeriodDiscriminator, MultiResSpecDiscriminator, discriminator_loss,
                         feature_loss, generator_loss)
from hift.train import LossMel, config

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--steps", type=int, default=5)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--frames", type=int, default=96)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--wavlm", action="store_true")
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
dev = torch.device(a.device)
g = Generator(config(256, "2", 197)).to(dev)
mpd, mrd, lmel = MultiPeriodDiscriminator().to(dev), MultiResSpecDiscriminator().to(dev), LossMel().to(dev)
wavlm = None
if a.wavlm:
    from hift.train import WavLMLoss
    wavlm = WavLMLoss().to(dev)
og = torch.optim.AdamW(g.parameters(), 2e-5, betas=(0.8, 0.99))
od = torch.optim.AdamW([*mpd.parameters(), *mrd.parameters()], 2e-5, betas=(0.8, 0.99))
print("parameters: generator %.2f M, discriminators %.2f M" % (sum(q.numel() for q in g.parameters()) / 1e6,
      sum(q.numel() for q in [*mpd.parameters(), *mrd.parameters()]) / 1e6), flush=True)
times = []
for step in range(a.steps + 1):
    x = torch.randn(a.batch, 197, a.frames, device=dev) * 0.2
    f0 = 150 + 30 * torch.rand(a.batch, a.frames, device=dev)
    voiced = (torch.rand(a.batch, a.frames, device=dev) > 0.3).float()
    y = torch.randn(a.batch, a.frames * 256, device=dev) * 0.05
    t0 = time.perf_counter()
    spec, phase = g(x, f0, voiced)
    yg = g.stft.inverse(spec, phase)[:, 0]
    y1, yg1 = y[:, None], yg[:, None]
    od.zero_grad()
    r, f, _, _ = mpd(y1, yg1.detach())
    ld = discriminator_loss(r, f)[0]
    r, f, _, _ = mrd(y1, yg1.detach())
    (ld + discriminator_loss(r, f)[0]).backward()
    od.step()
    og.zero_grad()
    lg = 45 * F.l1_loss(lmel(yg), lmel(y))
    _, fg, fmr, fmg = mpd(y1, yg1)
    lg = lg + feature_loss(fmr, fmg) + generator_loss(fg)[0]
    _, fg, fmr, fmg = mrd(y1, yg1)
    lg = lg + feature_loss(fmr, fmg) + generator_loss(fg)[0]
    if wavlm is not None:
        lg = lg + 10 * wavlm(yg, y)
    lg.backward()
    og.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if step:                                    # the first step warms up
        times.append(elapsed)
    print(f"step {step} {elapsed:.2f} s", flush=True)
print(f"{a.device}: {sum(times) / len(times):.2f} s per step (batch {a.batch} x {a.frames} frames, threads {torch.get_num_threads()})")
