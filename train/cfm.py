"""Swap test for a generative frame decoder: does flow matching close the stop and nasal gaps that regression leaves?

The student's frame features (features-gta, "hidden" [T, 192]) and the recorded pitch and voicing give the
condition. A small network makes the 100-band log mel of the recording (the mel of BigVGAN-base 24 kHz) in two ways:
  --mode regress  one pass, L1 loss (what the student's acoustic stack does: it averages the random part),
  --mode flow     conditional flow matching (Matcha-TTS, arXiv 2309.03199): the network predicts the velocity from
                  noise to mel; sampling with N Euler steps.
Both mels go through BigVGAN-base. Time-aligned wavs then go to patterns.py, silence.py and ears.py, with BigVGAN
rebuilding the teacher as the reference. If flow gets closer to that reference than regress, the idea is worth a
vocoder of our own on top of it.

Usage (in train/, on a GPU):
  python cfm.py train --mode flow --out RUN --steps 20000
  python cfm.py render --mode flow --out RUN --steps-euler 4 --eval-dir DIR
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, HOP, MELS = 24000, 256, 100
CROP = 160


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.film = nn.Linear(width, 2 * width)
        self.conv = nn.Conv1d(width, 2 * width, 5, padding=2 * dilation, dilation=dilation)
        self.out = nn.Conv1d(width, width, 1)

    def forward(self, x, t):
        scale, shift = self.film(t)[:, :, None].chunk(2, 1)
        a, b = self.conv(self.norm(x) * (1 + scale) + shift).chunk(2, 1)
        return x + self.out(torch.tanh(a) * torch.sigmoid(b))


class Decoder(nn.Module):
    """x [B, 100, T] (noisy mel or zeros), cond [B, 194, T] (hidden + pitch + voicing), t [B] -> [B, 100, T]."""
    def __init__(self, width=256, blocks=8):
        super().__init__()
        self.inp = nn.Conv1d(MELS + 194, width, 1)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, 2 ** (i % 4)) for i in range(blocks))
        self.out = nn.Conv1d(width, MELS, 1)

    def forward(self, x, cond, t):
        half = torch.arange(32, device=x.device)
        freq = torch.exp(-math.log(10000) * half / 32)
        emb = torch.cat([torch.sin(t[:, None] * 1000 * freq), torch.cos(t[:, None] * 1000 * freq)], 1)
        te = self.time(emb)
        h = self.inp(torch.cat([x, cond], 1))
        for b in self.blocks:
            h = b(h, te)
        return self.out(h)


def bigvgan_modules(repo):
    sys.path.insert(0, repo)
    import bigvgan
    from meldataset import get_mel_spectrogram
    return bigvgan, get_mel_spectrogram


class Clips(torch.utils.data.Dataset):
    def __init__(self, root, split, wave_root=None):
        self.root = Path(root)
        self.wave_root = Path(wave_root) if wave_root else None
        self.paths = [json.loads(l)["path"] for l in open(self.root / f"{split}.jsonl") if l.strip()]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = torch.load(self.root / self.paths[i], map_location="cpu", weights_only=True)
        wave = d["wave"] if self.wave_root is None else torch.load(self.wave_root / self.paths[i], map_location="cpu", weights_only=True)["wave"]
        return d["hidden"].float(), d["prosody"].float(), wave.float()


def condition(hidden, prosody):
    """[T, 192], [T, 2] -> [194, T]."""
    return torch.cat([hidden, prosody], 1).T


def build_cache(data, mel_fn, dev, threads=64):
    """All clips in memory as (cond [T, 194] fp16, mel [T, 100] fp16). The volume is slow per file but fast in
    parallel: many threads read it, the GPU makes the mel."""
    from concurrent.futures import ThreadPoolExecutor
    cache = []
    with ThreadPoolExecutor(threads) as pool:
        for first in range(0, len(data), 256):                          # a bounded window: pool.map alone reads ahead without limit
            for hidden, prosody, wave in pool.map(data.__getitem__, range(first, min(first + 256, len(data)))):
                mel = mel_fn(wave[None].to(dev))[0].T                  # [frames, 100]
                T = min(len(hidden), len(mel))
                cache.append((torch.cat([hidden[:T], prosody[:T]], 1).half(), mel[:T].half().cpu()))
            if (first // 256) % 8 == 0:
                print(f"cache {len(cache)} of {len(data)}", flush=True)
    return cache


def batch_from(cache, size, dev):
    conds, mels = [], []
    for i in random.sample(range(len(cache)), size):
        c, m = cache[i]
        start = random.randint(0, max(0, len(c) - CROP))
        conds.append(c[start:start + CROP]); mels.append(m[start:start + CROP])
    n = min(len(c) for c in conds)
    cond = torch.stack([c[:n] for c in conds]).to(dev).float().transpose(1, 2)
    mel = torch.stack([m[:n] for m in mels]).to(dev).float().transpose(1, 2)
    return cond, mel


def model_step(net, mode, mel_n, cond):
    if mode == "regress":
        zero = torch.zeros_like(mel_n)
        return F.l1_loss(net(zero, cond, torch.zeros(len(mel_n), device=mel_n.device)), mel_n)
    t = torch.rand(len(mel_n), device=mel_n.device)
    x0 = torch.randn_like(mel_n)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * mel_n
    return F.mse_loss(net(xt, cond, t), mel_n - x0)


@torch.no_grad()
def generate(net, mode, cond, steps, temperature=1.0):
    B, _, T = cond.shape
    if mode == "regress":
        return net(torch.zeros(B, MELS, T, device=cond.device), cond, torch.zeros(B, device=cond.device))
    x = torch.randn(B, MELS, T, device=cond.device) * temperature
    for k in range(steps):
        t = torch.full((B,), k / steps, device=cond.device)
        x = x + net(x, cond, t) / steps
    return x


def train(a):
    dev = torch.device("cuda")
    _, get_mel = bigvgan_modules(a.bigvgan_repo)
    bigvgan, _ = bigvgan_modules(a.bigvgan_repo)
    voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_base_24khz_100band", use_cuda_kernel=False)
    h = voc.h
    mel_fn = lambda w: get_mel(w, h)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net = Decoder().to(dev)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.8, 0.99))
    step = 0
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location=dev)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); step = c["step"]
        stats = c["stats"]
    else:
        stats = None
    data = Clips(a.features, "train", a.wave_root)
    cache = build_cache(data, mel_fn, dev)
    if stats is None:                                              # mean and std of each mel band
        m = torch.cat([cache[i][1] for i in random.sample(range(len(cache)), 64)], 0).float()
        stats = (m.mean(0)[:, None], m.std(0)[:, None])
    mean, std = stats[0].to(dev), stats[1].to(dev)
    start, t0 = step, time.time()
    while step < a.steps and time.time() - t0 < a.hours * 3600:
        cond, mel = batch_from(cache, a.batch, dev)
        loss = model_step(net, a.mode, (mel - mean) / std, cond)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / (step - start):.2f} s/step", flush=True)
        if step % 2000 == 0 or step >= a.steps:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "stats": stats}, out / "last.pt")
            print("save", step, flush=True)
    print("DONE", step, flush=True)


def render(a):
    dev = torch.device("cuda")
    bigvgan, get_mel = bigvgan_modules(a.bigvgan_repo)
    voc = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_base_24khz_100band", use_cuda_kernel=False)
    voc.remove_weight_norm(); voc = voc.eval().to(dev)
    c = torch.load(Path(a.out) / "last.pt", map_location=dev)
    net = Decoder().to(dev); net.load_state_dict(c["net"]); net.eval()
    mean, std = c["stats"][0].to(dev), c["stats"][1].to(dev)
    eval_dir = Path(a.eval_dir); eval_dir.mkdir(parents=True, exist_ok=True)
    clips = [json.loads(l)["path"] for s in ("validation", "test") for l in open(Path(a.features) / f"{s}.jsonl")]
    torch.manual_seed(0)
    for i, path in enumerate(clips):
        d = torch.load(Path(a.features) / path, map_location="cpu", weights_only=True)
        cond = condition(d["hidden"].float(), d["prosody"].float())[None].to(dev)
        mel = generate(net, a.mode, cond, a.steps_euler, a.temperature) * std + mean
        with torch.no_grad():
            y = voc(mel)[0, 0].clamp(-1, 1).cpu().numpy()
        sf.write(eval_dir / f"{i}-{a.name}.wav", y, SR)
    print("DONE", len(clips), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("train", "render"))
    p.add_argument("--mode", choices=("regress", "flow"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--features", default="features-gta")
    p.add_argument("--wave-root", default=None, help="features-gta, when --features holds only hidden and prosody (gta.py --pre)")
    p.add_argument("--bigvgan-repo", default="../ext/BigVGAN")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps-euler", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--eval-dir", default="eval-cfm")
    p.add_argument("--name", default="cfm")
    a = p.parse_args()
    train(a) if a.cmd == "train" else render(a)
