"""Train a HiFTNet vocoder on the prepared features (mel, pitch and wave of each clip).

Usage (in train/): python -m hift.train --features features-v2 --output runs/hift-256 --channels 256
A second call with the same --output resumes from last.pt.
The generator gets the frame features and the pitch of each frame (0 in unvoiced frames).
--input mel: the stored log-mel (24 kHz, hop 256, 80 bands) of features-v2 (copy-synthesis).
--input hidden: the 192 student features of gta.py (features-gta). At synthesis the student supplies them.
--aperiodicity DIR: add the 5 band aperiodicity values of each frame (hift.aperiodicity) to the input.
--voicing DIR: drive the sine source with the soft predicted voicing of gta.py --voicing (0 .. 1 per frame)
  instead of the recorded voiced flag, so the vocoder learns on the voicing errors that the student makes.
--wavlm-weight W: add a perceptual loss, the L1 distance of the WavLM convolution features (FINALLY, arXiv 2410.05920).
"""
import argparse, json, random, time
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .env import AttrDict
from .mel100 import Mel100
from .models import (Generator, MultiPeriodDiscriminator, MultiResSpecDiscriminator, discriminator_loss,
                     discriminator_TPRLS_loss, feature_loss, generator_loss, generator_TPRLS_loss)

SR, HOP = 24000, 256


INPUTS = {"mel": (80, -11.5129), "mel100": (100, -11.5129), "hidden": (192, 0.0)}    # channels, pad value (log(1e-5) for the mel)
BANDS = 5                                                   # aperiodicity channels (hift.aperiodicity)


def frame_input(d, key, ap=None):
    """[T, C] generator input of one clip: the features, then the aperiodicity bands when given."""
    x = d[key].float()
    return torch.cat([x, ap.float()], 1) if ap is not None else x


def config(channels, resblock="1", features=80):
    """resblock "1": 3 convolution pairs per block (HiFTNet); "2": 2 single convolutions (lighter)."""
    dilations = [[1, 3, 5]] * 3 if resblock == "1" else [[1, 3]] * 3
    return AttrDict({"resblock": resblock, "upsample_rates": [8, 8], "upsample_kernel_sizes": [16, 16],
                     "upsample_initial_channel": channels, "resblock_kernel_sizes": [3, 7, 11],
                     "resblock_dilation_sizes": dilations, "gen_istft_n_fft": 16, "gen_istft_hop_size": 4,
                     "sampling_rate": SR, "num_mels": features})


def frame_source(prosody, voicing=None):
    """Stored prosody (log(f0 / 200), voiced, log rms) -> f0 in Hz (continuous) and the voicing 0 .. 1 of each frame:
    the soft predicted voicing when given, else the recorded voiced flag."""
    voiced = voicing.float() if voicing is not None else (prosody[..., 1] > 0.5).float()
    return 200 * torch.exp(prosody[..., 0].float()), voiced


class Clips(Dataset):
    def __init__(self, root, split, frames, key, ap_root=None, voicing_root=None):
        self.paths = [json.loads(l)["path"] for l in open(root / f"{split}.jsonl") if l.strip()]
        self.root, self.frames, self.key, self.ap_root, self.voicing_root = root, frames, key, ap_root, voicing_root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = torch.load(self.root / self.paths[i], map_location="cpu", weights_only=True)
        v = torch.load(self.voicing_root / self.paths[i], weights_only=True) if self.voicing_root else None
        (f0, voiced), wave = frame_source(d["prosody"], v), d["wave"].float()
        n = self.frames
        if self.key == "mel100":
            frames = len(f0)
            if frames < n:
                pad = n - frames
                f0, voiced, wave = F.pad(f0, (0, pad)), F.pad(voiced, (0, pad)), F.pad(wave, (0, pad * HOP))
                frames = n
            s = random.randint(0, frames - n)
            w = wave[s * HOP:(s + n) * HOP]
            if len(w) < n * HOP:
                w = F.pad(w, (0, n * HOP - len(w)))
            return torch.empty(0), f0[s:s + n], voiced[s:s + n], w
        mel = d[self.key].float()
        ap = torch.load(self.ap_root / self.paths[i], weights_only=True).float() if self.ap_root else None
        if len(mel) < n:
            pad = n - len(mel)
            mel = F.pad(mel, (0, 0, 0, pad), value=INPUTS[self.key][1])
            f0, voiced, wave = F.pad(f0, (0, pad)), F.pad(voiced, (0, pad)), F.pad(wave, (0, pad * HOP))
            ap = F.pad(ap, (0, 0, 0, pad)) if ap is not None else None
        mel = torch.cat([mel, ap], 1) if ap is not None else mel
        s = random.randint(0, len(mel) - n)
        return mel[s:s + n].T, f0[s:s + n], voiced[s:s + n], wave[s * HOP:(s + n) * HOP]


class LossMel(torch.nn.Module):
    """Log-magnitude mel of a wave, for the L1 loss (full band to 12 kHz)."""
    def __init__(self, n_fft=1024, hop=HOP, n_mels=80):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("basis", torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=n_fft, n_mels=n_mels)).float())
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, y):
        s = torch.stft(y, self.n_fft, self.hop, self.n_fft, self.window, center=True, return_complex=True).abs()
        return torch.log(torch.clamp(self.basis @ s, min=1e-5))


class MultiScaleMelLoss(torch.nn.Module):
    """Multi-scale log-mel L1 loss (5 scales from 5.3 ms to 85 ms) for sharp speech edges, stops and harmonics."""
    SCALES = ((128, 32, 20), (256, 64, 40), (512, 128, 80), (1024, 256, 120), (2048, 512, 160))

    def __init__(self):
        super().__init__()
        self.mels = torch.nn.ModuleList(LossMel(n, h, m) for n, h, m in self.SCALES)

    def forward(self, fake, real):
        loss = 0.0
        for mel in self.mels:
            with torch.no_grad():
                mt = mel(real)
            loss = loss + F.l1_loss(mel(fake), mt)
        return loss / len(self.mels)


class WavLMLoss(torch.nn.Module):
    """L1 distance between the convolution feature maps of WavLM (frozen), each layer scaled by the target's mean size."""
    def __init__(self):
        super().__init__()
        import torchaudio
        from transformers import WavLMModel
        self.resample = torchaudio.transforms.Resample(SR, 16000)
        self.convs = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").feature_extractor.eval()
        for q in self.convs.parameters():
            q.requires_grad_(False)

    def forward(self, fake, real):
        x = self.resample(fake)
        with torch.no_grad():
            y = self.resample(real)
        loss = 0.0
        for layer in self.convs.conv_layers:
            x = layer(x[:, None] if x.dim() == 2 else x)
            with torch.no_grad():
                y = layer(y[:, None] if y.dim() == 2 else y)
            loss = loss + F.l1_loss(x, y) / (y.abs().mean() + 1e-5)
        return loss / len(self.convs.conv_layers)


def synthesize(g, mel, f0, voiced):
    spec, phase = g(mel, f0, voiced)
    return g.stft.inverse(spec, phase)[:, 0]



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input", choices=tuple(INPUTS), default="mel")
    p.add_argument("--channels", type=int, default=256)
    p.add_argument("--resblock", choices=("1", "2"), default="1")
    p.add_argument("--init", type=Path, help="Generator checkpoint to start from: HiFTNet ('generator') or ours ('g')")
    p.add_argument("--wavlm-weight", type=float, default=0.0, help="Weight of the WavLM feature loss (0: off)")
    p.add_argument("--aperiodicity", type=Path, help="Directory of hift.aperiodicity: add the 5 bands to the input")
    p.add_argument("--voicing", type=Path, help="Directory of gta.py --voicing: soft predicted voicing for the sine source")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--lr-half-life", type=float, default=40000, help="steps")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--max-seconds", type=float, default=6 * 3600)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--samples", type=Path, help="JSON list of texts: render these validation/test clips at each save")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--multi-scale-mel", action="store_true", help="Use 5-scale log-mel L1 loss (128..2048)")
    p.add_argument("--eval-render", type=Path, help="Render the 60 validation+test clips from last.pt into DIR and exit")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    mel100_fn = Mel100().to(dev) if a.input == "mel100" else None
    if a.eval_render:
        c = torch.load(a.output / "last.pt", map_location=dev, weights_only=False)
        inp_key = c.get("input", a.input)
        h = config(c["channels"], c["resblock"], INPUTS[inp_key][0])
        g = Generator(h).to(dev).eval()
        g.load_state_dict(c["g"])
        a.eval_render.mkdir(parents=True, exist_ok=True)
        name = f"{a.output.name}-{c['step']}"
        mel_eval = Mel100().to(dev) if inp_key == "mel100" else None
        lmel_eval = LossMel().to(dev)
        errors, i = [], 0
        with torch.no_grad():
            for split in ("validation", "test"):
                for line in open(a.features / f"{split}.jsonl"):
                    r = json.loads(line)
                    d = torch.load(a.features / r["path"], map_location=dev, weights_only=True)
                    f0, voiced = frame_source(d["prosody"])
                    w = d["wave"].float()
                    if inp_key == "mel100":
                        m = mel_eval(w[None])[:, :, :len(f0)]
                    else:
                        m = d[inp_key].float().T[None]
                    y = synthesize(g, m, f0[None], voiced[None])[0]
                    k = min(len(y), len(w))
                    errors.append(F.l1_loss(lmel_eval(y[None, :k]), lmel_eval(w[None, :k])).item())
                    sf.write(a.eval_render / f"{i}-{name}.wav", y.clamp(-1, 1).cpu().numpy(), SR)
                    i += 1
        print(f"{name} mel error {np.mean(errors):.4f} ({i} clips)", flush=True)
        return
    a.output.mkdir(parents=True, exist_ok=True)
    h = config(a.channels, a.resblock, INPUTS[a.input][0] + (BANDS if a.aperiodicity else 0))
    g, mpd, mrd = Generator(h).to(dev), MultiPeriodDiscriminator().to(dev), MultiResSpecDiscriminator().to(dev)
    lmel = MultiScaleMelLoss().to(dev) if a.multi_scale_mel else LossMel().to(dev)
    wavlm = WavLMLoss().to(dev) if a.wavlm_weight else None
    og = torch.optim.AdamW(g.parameters(), a.learning_rate, betas=(0.8, 0.99))
    od = torch.optim.AdamW([*mpd.parameters(), *mrd.parameters()], a.learning_rate, betas=(0.8, 0.99))
    step, last = 0, a.output / "last.pt"
    if last.exists():
        c = torch.load(last, map_location=dev, weights_only=False)
        for m, k in ((g, "g"), (mpd, "mpd"), (mrd, "mrd"), (og, "og"), (od, "od")):
            m.load_state_dict(c[k])
        step = c["step"]
        print("resumed at step", step, flush=True)
    elif a.init:
        own = g.state_dict()
        c = torch.load(a.init, map_location=dev, weights_only=False)
        src = c["generator"] if "generator" in c else c["g"]
        keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        # New input channels (the aperiodicity bands): old weights for the old channels, zero for the new ones,
        # so the generator starts as the source model.
        for k, v in src.items():
            if k in own and k not in keep and v.dim() == 3 and own[k].shape[0] == v.shape[0] and own[k].shape[2] == v.shape[2]:
                w = torch.zeros_like(own[k])
                w[:, :v.shape[1]] = v
                keep[k] = w
        g.load_state_dict(keep, strict=False)
        if "mpd" in c:                                  # our checkpoint: keep its trained discriminators
            mpd.load_state_dict(c["mpd"]); mrd.load_state_dict(c["mrd"])
        print(f"init: {len(keep)} of {len(own)} tensors from {a.init}", flush=True)
    json.dump({**vars(a), "features": str(a.features), "output": str(a.output), "init": str(a.init),
               "samples": str(a.samples), "aperiodicity": str(a.aperiodicity), "voicing": str(a.voicing)}, open(a.output / "recipe.json", "w"), indent=1)
    print(f"generator {sum(x.numel() for x in g.parameters()) / 1e6:.2f} M parameters", flush=True)

    # Clips to listen to: the --samples texts, from the validation and test splits.
    listen = []
    if a.samples:
        want = json.load(open(a.samples))
        rows = {}
        for split in ("validation", "test"):
            for l in open(a.features / f"{split}.jsonl"):
                r = json.loads(l); rows[r["text"]] = r["path"]
        listen = [rows[t] for t in want if t in rows]
        print(f"samples: {len(listen)} of {len(want)} texts found", flush=True)
        # The baseline: the Vocos head of the student on the same features (features-gta only).
        (a.output / "samples").mkdir(exist_ok=True)
        errors = []
        for i, path in enumerate(listen):
            d = torch.load(a.features / path, map_location=dev, weights_only=True)
            if "vocos" in d:
                errors.append(F.l1_loss(lmel(d["vocos"][None]), lmel(d["wave"][None])).item())
                sf.write(a.output / "samples" / f"vocos-{i}.wav", d["vocos"].clamp(-1, 1).cpu().numpy(), SR)
        if errors:
            print(f"baseline (student Vocos head): sample mel error {np.mean(errors):.4f}", flush=True)

    loader = DataLoader(Clips(a.features, "train", a.frames, a.input, a.aperiodicity, a.voicing), batch_size=a.batch, shuffle=True, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    start, t0 = time.time(), time.time()
    while step < a.steps:
        for mel, f0, voiced, y in loader:
            lr = a.learning_rate * 0.5 ** (step / a.lr_half_life)
            for o in (og, od):
                for q in o.param_groups:
                    q["lr"] = lr
            f0, voiced, y = f0.to(dev, non_blocking=True), voiced.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if mel100_fn is not None:
                with torch.no_grad():
                    mel = mel100_fn(y)[:, :, :a.frames]
            else:
                mel = mel.to(dev, non_blocking=True)
            yg = synthesize(g, mel, f0, voiced)
            y1, yg1 = y[:, None], yg[:, None]

            od.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                r, f, _, _ = mpd(y1, yg1.detach())
                ld = discriminator_loss(r, f)[0] + discriminator_TPRLS_loss(r, f)
                r, f, _, _ = mrd(y1, yg1.detach())
                ld = ld + discriminator_loss(r, f)[0] + discriminator_TPRLS_loss(r, f)
            ld.backward()
            od.step()

            og.zero_grad()
            lm = lmel(yg, y) if a.multi_scale_mel else F.l1_loss(lmel(yg), lmel(y))
            lg = 45 * lm
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if wavlm is not None:
                    lw = wavlm(yg, y)
                    lg = lg + a.wavlm_weight * lw
                for d in (mpd, mrd):
                    r, f, fr, fg = d(y1, yg1)
                    lg = lg + feature_loss(fr, fg) + generator_loss(f)[0] + generator_TPRLS_loss(r, f)
            lg.backward()
            og.step()
            step += 1

            if step % 100 == 0:
                print(f"step {step} mel {lm.item():.4f} gen {lg.item():.2f} disc {ld.item():.3f} "
                      + (f"wavlm {lw.item():.4f} " if wavlm is not None else "")
                      + f"lr {lr:.2e} {(time.time() - t0) / 100:.3f} s/step", flush=True)
                t0 = time.time()
            done = step >= a.steps or time.time() - start > a.max_seconds
            if step % a.save_every == 0 or done:
                torch.save({"g": g.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(),
                            "og": og.state_dict(), "od": od.state_dict(), "step": step, "channels": a.channels, "resblock": a.resblock, "input": a.input,
                            "aperiodicity": str(a.aperiodicity) if a.aperiodicity else None,
                            "voicing": str(a.voicing) if a.voicing else None},
                           a.output / "last.tmp")
                (a.output / "last.tmp").replace(last)
                torch.save({"g": g.state_dict(), "step": step, "channels": a.channels, "resblock": a.resblock, "input": a.input,
                            "aperiodicity": str(a.aperiodicity) if a.aperiodicity else None,
                            "voicing": str(a.voicing) if a.voicing else None},
                           a.output / f"g-{step}.pt")
                if listen:
                    g.eval()
                    (a.output / "samples").mkdir(exist_ok=True)
                    errors = []
                    with torch.no_grad():
                        for i, path in enumerate(listen):
                            d = torch.load(a.features / path, map_location=dev, weights_only=True)
                            ap = torch.load(a.aperiodicity / path, map_location=dev, weights_only=True) if a.aperiodicity else None
                            v = torch.load(a.voicing / path, map_location=dev, weights_only=True) if a.voicing else None
                            f0, voiced = frame_source(d["prosody"], v)
                            out = synthesize(g, frame_input(d, a.input, ap).T[None], f0[None], voiced[None])
                            errors.append(F.l1_loss(lmel(out), lmel(d["wave"][None])).item())
                            sf.write(a.output / "samples" / f"{step}-{i}.wav", out[0].clamp(-1, 1).cpu().numpy(), SR)
                    print(f"save {step}: sample mel error {np.mean(errors):.4f}", flush=True)
                    g.train()
            if done:
                print("DONE", step, flush=True)
                return


if __name__ == "__main__":
    main()
