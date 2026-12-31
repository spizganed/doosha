"""Clone any voice into a Doosha 48 kHz model.bin in seconds (zero training).

Replaces only the precomputed voice-prompt KV cache tensor inside an existing
Doosha `model.bin` using Pocket TTS's Mimi encoder + FlowLM prompt pass.

Usage:
    python tools/make_voice.py --base model.bin --out custom.bin --voice ref1.wav [ref2.wav ...]

Requirements:
    pip install pocket-tts soundfile scipy numpy pyloudnorm torch
"""
import argparse, os, struct
import numpy as np, pyloudnorm as pyln, soundfile as sf, torch
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft
from pocket_tts.models.tts_model import TTSModel

MAGIC = 0x34485344  # "DSH4"
VMAGIC = 0x31305644  # "DV01" standalone .voice file
PMAGIC = 0x32305644  # "DV02" multi-mood .voice pack
KV_INDEX = 111 + 106 + 1  # 111 FlowLM + 106 Decoder48 + 1 token_embed -> kv is tensor #218


def kv_of(state) -> np.ndarray:
    """Extract (8, 2, T, 8, 64) KV cache array from Pocket TTS model_state."""
    layers = sorted((k, v) for k, v in state.items() if "cache" in v)
    out = []
    for _, v in layers:
        c = v["cache"]
        t = int(v["current_end"].shape[0]) if hasattr(v.get("current_end"), "shape") else c.shape[2]
        out.append(c[:, 0, :t].detach().cpu().float().numpy())
    return np.stack(out, axis=0)


def load_and_join(paths, gap_sec: float = 0.15, clean: bool = True, spectral_gate: bool = True) -> np.ndarray:
    meter = pyln.Meter(48000)
    rng = np.random.default_rng(0)
    sos_hp = butter(4, 75, "hp", fs=48000, output="sos")
    parts = []
    for p in paths:
        x, sr = sf.read(p, always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        x = x.astype(np.float64)
        if sr != 48000:
            x = resample_poly(x, 48000, sr)
        if clean:
            # 1. 75 Hz high-pass kills hum/rumble while keeping baritone F0
            x = sosfiltfilt(sos_hp, x)
            if spectral_gate:
                # 2. Gentle spectral noise gate (subtracts quietest 15% frame floor)
                _, _, Z = stft(x, fs=48000, nperseg=1024, noverlap=768)
                mag = np.abs(Z)
                noise = np.percentile(mag, 15, axis=1, keepdims=True)
                gain = np.clip((mag - 1.3 * noise) / (mag + 1e-9), 0.12, 1.0)
                _, x = istft(Z * gain, fs=48000, nperseg=1024, noverlap=768)
        x = x * 10 ** ((-23.0 - meter.integrated_loudness(x)) / 20.0)
        if clean:
            # 3. Suppress unvoiced inhale/breath-only pauses (low RMS + high-freq dominance)
            hop = 960  # 20 ms
            nf = len(x) // hop
            if nf > 4:
                g_win = np.ones(nf, dtype=np.float64)
                for fi in range(nf):
                    seg = x[fi * hop : (fi + 1) * hop]
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    if rms < 0.022:
                        g_win[fi] = 0.05
                    elif rms < 0.055:
                        # Breath signature: >45% of spectral energy above 2.5 kHz
                        spec = np.abs(np.fft.rfft(seg)) ** 2
                        hf = spec[int(2500 * hop / 48000) :].sum() / (spec.sum() + 1e-12)
                        if hf > 0.45:
                            g_win[fi] = 0.08
                # Smooth gain curve over 3 frames (60 ms) so voiced consonants are never clipped
                g_win = np.convolve(g_win, np.ones(3) / 3.0, "same")
                g_smp = np.interp(np.arange(len(x)), (np.arange(nf) + 0.5) * hop, g_win)
                x = x * g_smp
        env = np.convolve(np.abs(x), np.ones(480) / 480.0, "same")
        thr = 0.025 if clean else 0.01
        idx = np.where(env > thr)[0]
        if len(idx):
            lead = 1440 if clean else 4800
            trail = 2400 if clean else 4800
            x = x[max(0, idx[0] - lead) : idx[-1] + trail].copy()
        fade = min(1200 if clean else 720, len(x) // 4)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade)
            x[:fade] *= ramp
            x[-fade:] *= ramp[::-1]
        parts.append(x)
        if gap_sec > 0:
            parts.append(rng.standard_normal(int(48000 * gap_sec)) * 10 ** (-78.0 / 20.0))
    return np.concatenate(parts)


def pack_voices(specs, out_path):
    """Pack multiple DV01 .voice files into a single DV02 multi-mood .voice file."""
    entries = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = os.path.splitext(os.path.basename(path))[0]
        raw = open(path, "rb").read()
        assert len(raw) >= 12 and struct.unpack_from("<i", raw, 0)[0] == VMAGIC, f"{path} is not a DV01 .voice"
        entries.append((name.encode("utf-8"), raw))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", PMAGIC, len(entries)))
        for nb, raw in entries:
            f.write(struct.pack("<H", len(nb)) + nb + struct.pack("<I", len(raw)) + raw)
    names = ", ".join(n.decode("utf-8") for n, _ in entries)
    print(f"Packed {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB, {len(entries)} moods: {names})")


def main():
    ap = argparse.ArgumentParser(description="Swap the voice prompt inside a Doosha model.bin, export a .voice file, or pack moods into a DV02 .voice.")
    ap.add_argument("--base", help="Input model.bin (omit with --voice-only to export a standalone ~2 MB .voice file)")
    ap.add_argument("--out", required=True, help="Output custom model.bin or .voice file")
    ap.add_argument("--voice", nargs="+", help="One or more 5-20 s reference audio files")
    ap.add_argument("--pack", nargs="+", help="Pack DV01 .voice files into one DV02 multi-mood .voice (format: name=path.voice or path.voice)")
    ap.add_argument("--voice-only", action="store_true", help="Write a compact standalone .voice (DV01) file instead of a full model.bin")
    ap.add_argument("--studio", action="store_true", help="Studio-clean mode: 75 Hz high-pass + breath suppression without spectral noise gate")
    ap.add_argument("--no-clean", action="store_true", help="Skip 75 Hz high-pass and spectral noise reduction on reference audio")
    ap.add_argument("--gap", type=float, default=0.15, help="Quiet room-noise gap between clips in seconds")
    args = ap.parse_args()
    if args.pack:
        pack_voices(args.pack, args.out)
        return
    if not args.voice:
        ap.error("--voice is required unless --pack is set")
    if not args.voice_only and not args.base:
        ap.error("--base is required unless --voice-only is set")

    torch.set_grad_enabled(False)
    wav48 = load_and_join(args.voice, gap_sec=args.gap, clean=not args.no_clean, spectral_gate=not args.studio)
    wav24 = resample_poly(wav48, 1, 2).astype(np.float32)

    m = TTSModel.load_model(language="english_18m_2026-10")
    st = m.get_state_for_audio_prompt(torch.from_numpy(wav24)[None])
    kv = kv_of(st).astype(np.float16).ravel()
    assert np.isfinite(kv).all(), "non-finite KV values"

    if args.voice_only:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        b = kv.tobytes()
        with open(args.out, "wb") as f:
            f.write(struct.pack("<iii", VMAGIC, 1, kv.size) + b)
        print(f"Wrote {args.out} ({(12 + len(b)) / 1e6:.2f} MB, {len(wav48)/48000:.1f} s prompt -> {kv.size // (8*2*8*64)} frames)")
        return

    raw = open(args.base, "rb").read()
    magic = struct.unpack_from("<i", raw, 0)[0]
    assert magic == MAGIC, f"bad magic {magic:#x}, expected DSH4 ({MAGIC:#x})"

    pos = 4
    out = bytearray(struct.pack("<i", MAGIC))
    idx = 0
    replaced = False
    while pos < len(raw):
        ty, cnt = struct.unpack_from("<ii", raw, pos)
        pos += 8
        nbytes = cnt * (2 if ty else 4)
        padded = (nbytes + 3) & ~3
        if idx == KV_INDEX:
            b = kv.tobytes()
            out += struct.pack("<ii", 1, kv.size) + b + b"\0" * (-len(b) % 4)
            replaced = True
        else:
            out += struct.pack("<ii", ty, cnt) + raw[pos : pos + padded]
        pos += padded
        idx += 1

    assert replaced, f"input model.bin had only {idx} tensors (expected > {KV_INDEX})"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"Wrote {args.out} ({len(out) >> 20} MB, {len(wav48)/48000:.1f} s prompt -> {kv.size // (8*2*8*64)} frames)")


if __name__ == "__main__":
    main()
