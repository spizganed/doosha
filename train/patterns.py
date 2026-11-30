"""Where the faults sit: each system against the teacher, per phoneme and context.

Usage (bench venv, in train/): python patterns.py eval-small SYSTEM... [--ref bigvgan]
The 60 clips of eval-small/<i>-<system>.wav are time-aligned with <i>-teacher.flac. The annotations
(annotations-v2, matched by text through ../compare/eval/texts.json) give the phoneme of each frame.
Per phoneme segment: the level difference in dB in 6 bands, the change of spectral flatness at
4-12 kHz (more = hissier), and the log-mel distance. Groups: phoneme, phoneme class, and context
(after a pause, before a pause, last phoneme of the clip, stressed vowel). The table lists the groups
where SYSTEM is far from the teacher but REF (BigVGAN rebuilding the teacher) is close: these faults
are reachable. Writes patterns-<system>.json with every group.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf

SR, HOP, N = 24000, 256, 1024
BANDS = ((0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000))
NAMES = [f"{lo / 1000:g}-{hi / 1000:g}k" for lo, hi in BANDS]
CLASS = {}
for group, symbols in {"stop-": "p t k", "stop+": "b d ɡ", "fric-": "f θ s ʃ h", "fric+": "v ð z ʒ",
                       "affric": "tʃ dʒ", "nasal": "m n ŋ", "liquid": "l ɹ", "glide": "w j"}.items():
    for s in symbols.split():
        CLASS[s] = group
SILENT = {"<bos>", "<eos>", "<sp>", ".", ",", "?", "!", ";", ":", "—", "…"}


def spectrum(path, frames):
    y, sr = sf.read(path, dtype="float32")
    assert sr == SR, path
    y = y.mean(1) if y.ndim > 1 else y
    y = np.pad(y, (N // 2, N // 2 + frames * HOP))
    idx = np.arange(frames)[:, None] * HOP + np.arange(N)[None]
    return np.abs(np.fft.rfft(y[idx] * np.hanning(N), axis=1)) ** 2


def segment_stats(S, a, b, f):
    seg = S[a:b] + 1e-10
    out = [10 * np.log10(seg[:, (f >= lo) & (f < hi)].sum()) for lo, hi in BANDS]
    hi = seg[:, (f >= 4000) & (f < 12000)]
    flat = float(np.mean(np.exp(np.log(hi).mean(1)) / hi.mean(1)))
    return np.array(out), flat, np.log(seg)


def segments(row, frames):
    """(symbol, start, end, context tags) per phoneme, in clip frames."""
    symbols = row["symbols"].split()
    d = list(row["durations"])
    cut = sum(d) - frames
    assert cut >= 0 and cut <= d[0], (row["id"], cut)
    d[0] -= cut
    edges = np.concatenate([[0], np.cumsum(d)])
    stress = row.get("stress", [0] * len(symbols))
    out = []
    for k, s in enumerate(symbols):
        a, b = int(edges[k]), int(edges[k + 1])
        if b - a < 2 or s in SILENT:
            continue
        prev = next((symbols[j] for j in range(k - 1, -1, -1)), "<bos>")
        nxt = next((symbols[j] for j in range(k + 1, len(symbols))), "<eos>")
        tags = []
        if prev in SILENT:
            tags.append("after pause")
        if nxt in SILENT:
            tags.append("before pause")
        if all(x in SILENT for x in symbols[k + 1:]):
            tags.append("clip end")
        cls = CLASS.get(s, "vowel")
        if cls == "vowel" and stress[k] == 1:
            tags.append("stressed vowel")
        out.append((s, cls, a, b, tags))
    return out


def main():
    args = sys.argv[1:]
    ref = "bigvgan"
    if "--ref" in args:
        i = args.index("--ref"); ref = args[i + 1]; del args[i:i + 2]
    ev, systems = Path(args[0]), args[1:]
    here = Path(__file__).resolve().parent
    rows = {}
    for split in ("validation", "test"):
        for line in open(here / f"annotations-v2/{split}.jsonl"):
            r = json.loads(line); rows[r["text"]] = r
    texts = json.load(open(here.parent / "compare/eval/texts.json"))
    f = np.linspace(0, SR / 2, N // 2 + 1)
    groups = {name: defaultdict(list) for name in systems + [ref]}
    for i, text in enumerate(texts):
        frames = len(sf.read(ev / f"{i}-teacher.flac")[0]) // HOP
        T = spectrum(ev / f"{i}-teacher.flac", frames)
        specs = {name: spectrum(ev / f"{i}-{name}.wav", frames) for name in systems + [ref]}
        for s, cls, a, b, tags in segments(rows[text], frames):
            bt, ft, lt = segment_stats(T, a, b, f)
            for name, S in specs.items():
                bs, fs, ls = segment_stats(S, a, b, f)
                v = np.concatenate([bs - bt, [fs - ft, np.abs(ls - lt).mean()]])
                for key in [f"phoneme {s}", f"class {cls}"] + [f"{cls} {t}" for t in tags] + [f"all {t}" for t in tags]:
                    groups[name][key].append(v)
    cols = NAMES + ["flat 4-12k", "mel dist"]
    for name in systems:
        table = {}
        for key, vs in groups[name].items():
            if len(vs) < 8:
                continue
            m, r = np.mean(vs, 0), np.mean(groups[ref][key], 0)
            table[key] = {"n": len(vs), **{c: float(x) for c, x in zip(cols, m)}, **{f"ref {c}": float(x) for c, x in zip(cols, r)}}
        json.dump(table, open(here / f"patterns-{name}.json", "w"), indent=1, ensure_ascii=False)
        print(f"\n== {name} (ref {ref}): worst band gaps, |system| - |ref| in dB")
        found = []
        for key, t in table.items():
            for c in NAMES:
                found.append((abs(t[c]) - abs(t[f"ref {c}"]), key, c, t[c], t[f"ref {c}"], t["n"]))
        for gap, key, c, v, r, n in sorted(found, reverse=True)[:20]:
            print(f"  {key:28s} {c:8s} {v:+6.2f} dB (ref {r:+6.2f})  n={n}")
        print(f"== {name}: largest mel distance over ref, and hiss (flatness 4-12k change)")
        rank = sorted(table.items(), key=lambda kv: kv[1]["mel dist"] - kv[1]["ref mel dist"], reverse=True)[:12]
        for key, t in rank:
            print(f"  {key:28s} mel {t['mel dist']:.3f} (ref {t['ref mel dist']:.3f})  flat {t['flat 4-12k']:+.3f} "
                  f"(ref {t['ref flat 4-12k']:+.3f})  n={t['n']}")


if __name__ == "__main__":
    main()
