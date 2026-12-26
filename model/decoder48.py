"""48 kHz decoder for frozen Pocket TTS Mimi latents (32-dim, 12.5 Hz): chunk-causal ConvNeXt + iSTFT.

Replaces Mimi's 24 kHz decoder. Geometry (fixed): one latent frame = 80 ms = 3840 samples at 48 kHz
= 8 STFT hops of 480. Window: periodic Hann 1920 (75% overlap, COLA), zero-padded to n_fft 2048.
Causality: across latent frames strictly causal (the Mimi round trip has zero lag, so frame t carries
frame t); inside one 80 ms chunk the 8 sub-frames see each other, since the TTS emits them together.
iSTFT with center=True adds 20 ms (960 samples) of look-ahead at chunk ends when streaming.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, FRAME, HOP, WIN, NFFT = 48000, 3840, 480, 1920, 2048
UP = FRAME // HOP  # 8 sub-frames per latent frame
BINS = NFFT // 2 + 1


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, groups=1):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(cin, cout, k, groups=groups)

    def forward(self, x):  # [B, C, T]
        return self.conv(F.pad(x, (self.k - 1, 0)))


class ChunkDW(nn.Module):
    """Depthwise conv with a centred kernel that never reads past the end of the current chunk
    (chunk = sub-frames per latent frame at this rate: 8 at 100 Hz, 4 at 50 Hz, 2 at 25 Hz)."""

    def __init__(self, c, k=7, chunk=UP):
        super().__init__()
        self.k, self.chunk = k, chunk
        self.weight = nn.Parameter(torch.randn(c, k) / k)
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):  # [B, C, T], T a multiple of UP
        h, T = self.k // 2, x.shape[-1]
        win = F.pad(x, (h, h)).unfold(2, self.k, 1)                       # [B, C, T, k]: tap i reads t - h + i
        t = torch.arange(T, device=x.device)[:, None]
        q = t - h + torch.arange(self.k, device=x.device)[None]
        mask = (q <= (t // self.chunk + 1) * self.chunk - 1).to(x.dtype)                  # no taps into the next chunk
        return torch.einsum("bctk,ck,tk->bct", win, self.weight, mask) + self.bias[:, None]


class Block(nn.Module):
    """ConvNeXt block with a chunk-causal depthwise conv."""

    def __init__(self, c, k=7, mult=3, chunk=UP):
        super().__init__()
        self.dw = ChunkDW(c, k, chunk)
        self.norm = nn.LayerNorm(c)
        self.pw1, self.pw2 = nn.Linear(c, c * mult), nn.Linear(c * mult, c)
        self.gamma = nn.Parameter(torch.full((c,), 1e-2))

    def forward(self, x):
        y = self.dw(x).transpose(1, 2)
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class LatentContext(nn.Module):
    """Causal transformer at the 12.5 Hz latent rate (cheap: 12.5 steps per second). Adds long-range context
    (pitch continuity) as a residual; the output projection starts at zero, so a fresh one changes nothing."""

    def __init__(self, c, layers, d=256, heads=4, window=64):
        super().__init__()
        self.window = window  # frames of look-back (64 = 5.1 s)
        self.inp = nn.Linear(c, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        self.out = nn.Linear(d, c)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):  # [B, T, c]
        T = x.shape[1]
        i = torch.arange(T, device=x.device)
        mask = (i[None, :] > i[:, None]) | (i[:, None] - i[None, :] >= self.window)  # True = blocked
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return x + self.out(h)


class Decoder48(nn.Module):
    """Default size matches a Vocos backbone (dim 512, intermediate 1536, 8 blocks) so the trunk and head can
    start from a pretrained Vocos (load_vocos); only ctx/up (the latent input) are new.
    ctx_layers > 0 adds a causal latent-rate transformer (LatentContext) after ctx.
    hier=1 replaces the one-shot 12.5 -> 100 Hz `up` with 2x -> 2x -> 2x steps and one chunk-causal block
    at 25 Hz and at 50 Hz, so pitch is refined at coarse rates before the 100 Hz trunk."""

    def __init__(self, latent=32, c=512, blocks=8, mult=3, ctx_layers=0, hier=0):
        super().__init__()
        self.cfg = dict(latent=latent, c=c, blocks=blocks, mult=mult, ctx_layers=ctx_layers, hier=hier)
        self.register_buffer("mean", torch.zeros(latent))
        self.register_buffer("std", torch.ones(latent))
        self.ctx = CausalConv(latent, c, 3)          # context over the last 3 latent frames
        self.ctxformer = LatentContext(c, ctx_layers) if ctx_layers else None
        if hier:
            self.ups = nn.ModuleList([nn.Linear(c, 2 * c) for _ in range(3)])   # 12.5 -> 25 -> 50 -> 100 Hz
            self.stages = nn.ModuleList([Block(c, mult=mult, chunk=2), Block(c, mult=mult, chunk=4)])
        else:
            self.up = nn.Linear(c, c * UP)           # each latent frame -> its own 8 sub-frames
        self.in_norm = nn.LayerNorm(c)               # = Vocos backbone.norm (after its input embedding)
        self.blocks = nn.Sequential(*[Block(c, mult=mult) for _ in range(blocks)])
        self.norm = nn.LayerNorm(c)                  # = Vocos backbone.final_layer_norm
        self.head = nn.Linear(c, 2 * BINS)           # log-magnitude + phase per bin
        self.register_buffer("window", torch.hann_window(WIN), persistent=False)

    def spec(self, z):
        """z: [B, T, 32] raw Mimi latents -> complex STFT [B, BINS, 8T] and phase."""
        with torch.autocast(z.device.type, dtype=amp_dtype(), enabled=z.is_cuda and self.training):  # trunk in bf16
            x = ((z - self.mean) / self.std).transpose(1, 2)
            x = F.gelu(self.ctx(x)).transpose(1, 2)                  # [B, T, c]
            if self.ctxformer is not None:
                x = self.ctxformer(x)
            B, T, c = x.shape
            if self.cfg["hier"]:
                for i, up in enumerate(self.ups):
                    x = up(x).reshape(B, -1, c)                      # each step doubles the rate
                    if i < 2:
                        x = self.stages[i](x.transpose(1, 2)).transpose(1, 2)
            else:
                x = self.up(x).reshape(B, T * UP, c)
            x = self.in_norm(x).transpose(1, 2)                      # [B, c, 8T]
            x = self.norm(self.blocks(x).transpose(1, 2))
        logmag, phase = self.head(x.float()).transpose(1, 2).chunk(2, dim=1)  # head, exp, phase, iSTFT, losses: fp32
        mag = torch.exp(logmag.clamp(max=6.0))  # ~400; real speech peaks at 277 (VCTK, n_fft 2048)
        return torch.polar(mag, phase), phase

    def load_vocos(self, path):
        """Copy a Vocos generator (backbone ConvNeXt blocks, norms, ISTFT head) into the trunk and head.
        Vocos' head also outputs [log-magnitude | phase] for n_fft // 2 + 1 bins, so it maps 1:1."""
        sd = torch.load(path, map_location="cpu")
        m = {"in_norm.weight": "backbone.norm.weight", "in_norm.bias": "backbone.norm.bias",
             "norm.weight": "backbone.final_layer_norm.weight", "norm.bias": "backbone.final_layer_norm.bias",
             "head.weight": "head.out.weight", "head.bias": "head.out.bias"}
        for i in range(len(self.blocks)):
            v = f"backbone.convnext.{i}."
            m.update({f"blocks.{i}.dw.weight": v + "dwconv.weight", f"blocks.{i}.dw.bias": v + "dwconv.bias",
                      f"blocks.{i}.norm.weight": v + "norm.weight", f"blocks.{i}.norm.bias": v + "norm.bias",
                      f"blocks.{i}.pw1.weight": v + "pwconv1.weight", f"blocks.{i}.pw1.bias": v + "pwconv1.bias",
                      f"blocks.{i}.pw2.weight": v + "pwconv2.weight", f"blocks.{i}.pw2.bias": v + "pwconv2.bias",
                      f"blocks.{i}.gamma": v + "gamma"})
        own = self.state_dict()
        with torch.no_grad():
            for k, src in m.items():
                own[k].copy_(sd[src].reshape(own[k].shape))
        return sorted(m)

    def forward(self, z):
        S, phase = self.spec(z)
        win = F.pad(self.window, ((NFFT - WIN) // 2, (NFFT - WIN) - (NFFT - WIN) // 2))
        y = torch.istft(S, NFFT, HOP, NFFT, window=win, center=True, length=z.shape[1] * FRAME)
        return y, phase


# ---------- losses ----------

def _log(x):
    """log(clamp(x, 1e-5)): zero gradient below the floor. log(x + eps) gives gradients up to 1/eps in
    near-silent bins; on cleaned audio (-82 dBFS pauses) that blew training up after ~1k-8k steps."""
    return torch.log(torch.clamp(x, min=1e-5))


def _stft(y, n, hop, win):
    w = torch.hann_window(win, device=y.device)
    return torch.stft(y, n, hop, win, window=w, center=True, return_complex=True)


def mrstft_loss(y, t, res=((512, 120, 480), (1024, 240, 960), (2048, 480, 1920), (4096, 960, 3840))):
    """Spectral convergence + log-magnitude L1 at 4 resolutions (covers 12-24 kHz detail and pitch)."""
    sc = lm = 0.0
    for n, h, w in res:
        Y, Tt = _stft(y, n, h, w).abs(), _stft(t, n, h, w).abs()
        sc = sc + torch.linalg.norm(Tt - Y) / (torch.linalg.norm(Tt) + 1e-7)
        lm = lm + F.l1_loss(_log(Y), _log(Tt))
    return sc / len(res), lm / len(res)


def lowband_loss(y, t, hz=6000, res=(1024, 2048, 4096)):
    """0-6 kHz only, where pitch lives: spectral convergence (linear magnitude, led by loud harmonics) and
    L1 on power-compressed magnitude (|S| + 1e-3)^0.3, which also sees quiet breathy harmonics; its largest
    gradient is ~38 at |S| = 0, so silent bins cannot blow up the way log(|S| + eps) does."""
    sc = pw = 0.0
    for n in res:
        k = n * hz // SR + 1
        Y, Tt = _stft(y, n, n // 4, n).abs()[:, :k], _stft(t, n, n // 4, n).abs()[:, :k]
        sc = sc + torch.linalg.norm(Tt - Y) / (torch.linalg.norm(Tt) + 1e-5)
        pw = pw + F.l1_loss((Y + 1e-3) ** 0.3, (Tt + 1e-3) ** 0.3)
    return sc / len(res), pw / len(res)


def flutter_loss(y, t, edges=(80, 500, 1500, 4000, 8000)):
    """Wobble: the ~4-25 Hz part of the level difference (dB) to the target, L1, for the full 80-8000 Hz band and 4 sub-bands.
    5 ms hop, 20 ms window as in eval flutter_db. Uses only frames where the target band stays within 25 dB of its peak and
    above 0 dB (speech peaks near 38) for 100 ms. The filter is a difference of two Gaussian means over these frames alone,
    so onsets and pauses cannot leak in."""
    n, hop = 2048, 240
    Y, T = _stft(y, n, hop, 960).abs() ** 2, _stft(t, n, hop, 960).abs() ** 2
    k = [round(e * n / SR) for e in edges]
    cut = [(k[0], k[-1])] + list(zip(k[:-1], k[1:]))
    ey, et = (torch.stack([10 * torch.log10(P[:, a:b].sum(1) + 1e-2) for a, b in cut], 1).flatten(0, 1)[:, None] for P in (Y, T))  # [B * band, 1, frames]
    on = (et > (et.amax(-1, keepdim=True) - 25).clamp(min=0)).to(et.dtype)
    on = -F.max_pool1d(-on, 21, 1, 10)
    x = torch.arange(-24, 25, device=y.device, dtype=et.dtype) * hop / SR
    def mean(fc):  # Gaussian mean over the counted frames, -3 dB at fc Hz
        g = torch.exp(-0.5 * (x * fc / 0.1325) ** 2)[None, None]
        return F.conv1d((ey - et) * on, g, padding=24) / F.conv1d(on, g, padding=24).clamp(min=1e-3)
    return ((mean(25) - mean(4)).abs() * on).sum() / on.sum().clamp(min=1)


def phase_step_loss(y, t, hz=4000, hop=240):
    """Pitch detail: how far the phase of each 0-4 kHz bin turns in 5 ms, against the target. Absolute phase is free.
    1 - cos of the difference (turns back only past a 100 Hz error), weighted by the target magnitude ^ 0.5."""
    k = NFFT * hz // SR + 1
    Y, T = _stft(y, NFFT, hop, WIN)[:, :k], _stft(t, NFFT, hop, WIN)[:, :k]
    w = (T[..., 1:].abs() * T[..., :-1].abs()) ** 0.25
    Y, T = Y / Y.abs().clamp(min=1e-3), T / T.abs().clamp(min=1e-3)  # unit phasors; the floor bounds the gradient in silence
    c = (Y[..., 1:] * Y[..., :-1].conj() * (T[..., 1:] * T[..., :-1].conj()).conj()).real
    return (w * (1 - c)).sum() / w.sum().clamp(min=1e-6)


def pump_loss(y, t):
    """80 ms pumping: the level error (dB, 80-8000 Hz) averaged per 10 ms slot of the latent frame over the whole batch,
    L1 around its mean. Each slot sees a different amount of future (ChunkDW), which bakes in a 12.5 Hz ripple.
    Crops must start on a latent frame."""
    ey, et = (10 * torch.log10((_stft(x, NFFT, HOP, WIN).abs()[:, 4:342] ** 2).sum(1) + 1e-2) for x in (y, t))
    n = ey.shape[-1] // UP * UP
    on = (et > (et.amax(-1, keepdim=True) - 25).clamp(min=0))[:, :n].to(et.dtype).reshape(-1, UP)
    d = (ey - et)[:, :n].clamp(-10, 10).reshape(-1, UP)
    p = (d * on).sum(0) / on.sum(0).clamp(min=1)
    return (p - p.mean()).abs().mean()


def buzz_loss(y, t, edges=(500, 1000, 2000, 4000, 8000, 16000)):
    """Hop-rate buzz: the level error (dB) per octave averaged on 8 slots of the 10 ms hop over the whole batch, L1 around its
    mean. The iSTFT output dips on a fixed place of every hop (ft_v6: 0.9 dB peak to peak in 1-8 kHz, real speech 0.2)."""
    ey, et = (torch.stack([10 * torch.log10(P[:, round(a * 512 / SR):round(b * 512 / SR)].sum(1) + 1e-3) for a, b in zip(edges[:-1], edges[1:])], 1)
              for P in (_stft(x, 512, HOP // 8, 240).abs() ** 2 for x in (y, t)))  # [B, band, frames]
    n, c = ey.shape[-1] // 8 * 8, len(edges) - 1
    fold = lambda x: x[..., :n].transpose(0, 1).reshape(c, -1, 8)
    on = fold((et > (et.amax(-1, keepdim=True) - 25).clamp(min=-20)).to(et.dtype))
    p = (fold(ey - et).clamp(-10, 10) * on).sum(1) / on.sum(1).clamp(min=1)
    return (p - p.mean(1, keepdim=True)).abs().mean()


def harm_loss(y, t):
    """Metallic sound: noise between the 1-6 kHz harmonics. Spectral flatness error plus half the L1 of the level-free log
    spectrum, only in frames where the target itself is clearly harmonic (flatness < -10 dB), so s and sh do not count."""
    Y, T = (_stft(x, NFFT, HOP, WIN).abs()[:, 43:256] ** 2 + 1e-6 for x in (y, t))
    by, bt = torch.log(Y), torch.log(T)
    fy, ft = by.mean(1) - torch.log(Y.mean(1)), bt.mean(1) - torch.log(T.mean(1))
    e = T.sum(1)
    on = ((e > e.amax(-1, keepdim=True) * 3e-3) & (e > 1) & (ft < -2.3)).to(e.dtype)
    comb = (by - by.mean(1, keepdim=True) - bt + bt.mean(1, keepdim=True)).abs().mean(1)
    return (((fy - ft).abs() + 0.5 * comb) * on).sum() / on.sum().clamp(min=1)


def presence_loss(y, t, lo=2000, hi=5000):
    """2-5 kHz presence & consonant clarity: power-compressed magnitude L1 plus active-frame band-level dB L1
    (scaled by 0.1). Prevents the 2-5 kHz dip (-0.5 to -1.1 dB) that makes voices sound slightly veiled."""
    k0, k1 = round(lo * NFFT / SR), round(hi * NFFT / SR) + 1
    Y, T = _stft(y, NFFT, HOP, WIN).abs()[:, k0:k1], _stft(t, NFFT, HOP, WIN).abs()[:, k0:k1]
    pw = F.l1_loss((Y + 1e-3) ** 0.3, (T + 1e-3) ** 0.3)
    ey = 10 * torch.log10((Y ** 2).sum(1) + 1e-3)
    et = 10 * torch.log10((T ** 2).sum(1) + 1e-3)
    on = (et > (et.amax(-1, keepdim=True) - 25).clamp(min=-10)).to(et.dtype)
    db = ((ey - et).abs() * on).sum() / on.sum().clamp(min=1)
    return pw + 0.1 * db


def hiss_cap_loss(y, t, edges=(10000, 13000, 16000, 20000, 24000)):
    """One-sided >10 kHz spectral-envelope hiss cap: penalizes excess dB energy above the target across
    4 high-frequency sub-bands (both during speech and pauses) without pushing energy up when below target."""
    Py, Pt = _stft(y, NFFT, HOP, WIN).abs() ** 2, _stft(t, NFFT, HOP, WIN).abs() ** 2
    loss = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        k0, k1 = round(a * NFFT / SR), min(round(b * NFFT / SR) + 1, BINS)
        ey = 10 * torch.log10(Py[:, k0:k1].sum(1) + 1e-3)
        et = 10 * torch.log10(Pt[:, k0:k1].sum(1) + 1e-3)
        loss = loss + F.relu(ey - et).mean()
    return loss / (len(edges) - 1)


def mel_filters(sr=SR, n_fft=2048, n_mels=128):
    """Slaney-scale, Slaney-normalised mel filterbank (same as librosa.filters.mel defaults)."""
    import numpy as np
    def hz2mel(f):
        f = np.asarray(f, float); m = f / (200 / 3)
        return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), m)
    def mel2hz(m):
        m = np.asarray(m, float); f = m * (200 / 3)
        return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), f)
    hz = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    fft = np.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, ce, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    fb = np.maximum(0, np.minimum((fft - lo) / (ce - lo), (hi - fft) / (hi - ce)))
    return fb * (2.0 / (hi - lo))


class Mel(nn.Module):
    def __init__(self, n_mels=128):
        super().__init__()
        self.register_buffer("fb", torch.tensor(mel_filters(n_mels=n_mels)).float())

    def forward(self, y):
        return _log(self.fb @ _stft(y, 2048, 480, 1920).abs())


def _aw(x):  # anti-wrapping: distance to the nearest multiple of 2*pi
    return torch.abs(x - 2 * torch.pi * torch.round(x / (2 * torch.pi)))


def phase_loss(pred_phase, t):
    """Instantaneous phase, group delay and instantaneous-frequency losses (AP-BWE) at the model geometry."""
    win = F.pad(torch.hann_window(WIN, device=t.device), ((NFFT - WIN) // 2, (NFFT - WIN) - (NFFT - WIN) // 2))
    Tt = torch.stft(t, NFFT, HOP, NFFT, window=win, center=True, return_complex=True)[..., : pred_phase.shape[-1]]
    pt, p = torch.angle(Tt), pred_phase
    ip = _aw(p - pt).mean()
    gd = _aw(torch.diff(p, dim=1) - torch.diff(pt, dim=1)).mean()
    iaf = _aw(torch.diff(p, dim=2) - torch.diff(pt, dim=2)).mean()
    return ip + gd + iaf


# ---------- training-time discriminators (no inference cost) ----------

def amp_dtype():
    """bf16 where the GPU supports it (L4, A100); fp16 otherwise (T4), which needs a GradScaler in training."""
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


class SpecDisc(nn.Module):
    """One MRD scale: 2-D convs over the log-magnitude spectrogram."""

    def __init__(self, n, hop, win, ch=32):
        super().__init__()
        self.n, self.hop, self.win = n, hop, win
        self.convs = nn.ModuleList([
            nn.Conv2d(1, ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 3), padding=(1, 1)),
        ])
        self.out = nn.Conv2d(ch, 1, (3, 3), padding=(1, 1))

    def forward(self, y):
        x = _log(_stft(y.float(), self.n, self.hop, self.win).abs()).transpose(1, 2)[:, None]  # [B,1,T,F], fp32
        with torch.autocast(y.device.type, dtype=amp_dtype(), enabled=y.is_cuda):
            feats = []
            for c in self.convs:
                x = F.leaky_relu(c(x), 0.1); feats.append(x)
            x = self.out(x)
        return x.float(), [f.float() for f in feats]


class PeriodDisc(nn.Module):
    """One MPD period (HiFi-GAN): the waveform folded into [T/p, p], 2-D convs along time."""

    def __init__(self, p, ch=(32, 64, 128, 256)):
        super().__init__()
        self.p = p
        cs = (1,) + ch
        self.convs = nn.ModuleList([nn.Conv2d(cs[i], cs[i + 1], (5, 1), (3, 1), padding=(2, 0)) for i in range(len(ch))]
                                   + [nn.Conv2d(ch[-1], ch[-1], (5, 1), 1, padding=(2, 0))])
        self.out = nn.Conv2d(ch[-1], 1, (3, 1), 1, padding=(1, 0))

    def forward(self, y):
        B, T = y.shape
        y = F.pad(y, (0, (-T) % self.p), mode="reflect")
        x = y.view(B, 1, -1, self.p)
        with torch.autocast(y.device.type, dtype=amp_dtype(), enabled=y.is_cuda):
            feats = []
            for c in self.convs:
                x = F.leaky_relu(c(x), 0.1); feats.append(x)
            x = self.out(x)
        return x.float(), [f.float() for f in feats]


def half_kernel():
    """63-tap Kaiser-windowed sinc low-pass (cutoff 10.8 kHz at 48 kHz) for the 2x downsample to 24 kHz.
    Short support: no circular wrap and no long brick-wall pre-ringing before plosives."""
    t = torch.arange(-31, 32, dtype=torch.float32)
    k = torch.sinc(0.45 * t) * torch.kaiser_window(63, periodic=False, beta=8.0)
    return (k / k.sum()).view(1, 1, -1)


def half_rate(y, k):
    """[B, N] at 48 kHz -> [B, N // 2] at 24 kHz."""
    return F.conv1d(F.pad(y.float()[:, None], (31, 31), mode="reflect"), k, stride=2)[:, 0, : y.shape[-1] // 2]


class Discriminators(nn.Module):
    """Convs run in bf16 autocast on GPU (2.4x faster at 48 kHz; spectrograms stay fp32). MPD + MRD (4 scales up
    to n_fft 4096, so one window spans 8 hops and sees 100 Hz hop-rate sidebands).
    mpd24=False: MPD at 48 kHz, periods 2-17 (v4). mpd24=True: MPD on a 24 kHz copy, periods 3, 5, 7, 11
    (half the samples, 4 discriminators instead of 6; the MRD still covers 12-24 kHz)."""

    def __init__(self, mpd24=False):
        super().__init__()
        self.mpd24 = mpd24
        periods = (3, 5, 7, 11) if mpd24 else (2, 3, 5, 7, 11, 17)
        self.ds = nn.ModuleList([PeriodDisc(p) for p in periods]
                                + [SpecDisc(512, 120, 480), SpecDisc(1024, 240, 960), SpecDisc(2048, 480, 1920), SpecDisc(4096, 960, 3840)])
        self.n_mpd = len(periods)
        self.register_buffer("lp", half_kernel(), persistent=False)

    def forward(self, y):
        y24 = half_rate(y, self.lp) if self.mpd24 else y
        return [d(y24 if i < self.n_mpd else y) for i, d in enumerate(self.ds)]


def d_loss(disc, y, t):
    loss = 0.0
    for (r, _), (g, _) in zip(disc(t), disc(y.detach())):
        loss = loss + F.relu(1 - r).mean() + F.relu(1 + g).mean()
    return loss


def g_adv_loss(disc, y, t):
    """Hinge adversarial loss and feature matching, both summed over all sub-discriminators and layers."""
    adv = fm = 0.0
    with torch.no_grad():
        real = disc(t)
    for (g, gf), (_, rf) in zip(disc(y), real):
        adv = adv + F.relu(1 - g).mean()
        fm = fm + sum(F.l1_loss(a, b) for a, b in zip(gf, rf))
    return adv, fm
