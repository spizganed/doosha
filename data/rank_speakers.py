"""Filter scored readers, add Distill-MOS on their clips, rank by expressiveness, export the top N to an audition page.

usage: rank_speakers.py scored_dir audition_dir [top_n] [snr_min] [f0_lo] [f0_hi] [exclude,ids]
Round 1 (snr 25, F0 180-255) let buzz and static through; round 2 used snr 58, F0 195-255.
"""
import html, json, os, shutil, sys
import numpy as np
import soundfile as sf



def load_mos():
    """Distill-MOS (pip install distillmos) on CPU; returns score(x16k) -> float."""
    import torch
    try:
        import torchaudio  # noqa: F401  distillmos imports it but only needs it for file loading
    except OSError:  # wheel built for another torch: stub the two names distillmos touches
        import types
        for k in [k for k in sys.modules if k.startswith("torchaudio")]:
            del sys.modules[k]
        ta = types.ModuleType("torchaudio"); ta.transforms = types.ModuleType("torchaudio.transforms"); ta.transforms.MFCC = object
        sys.modules["torchaudio"], sys.modules["torchaudio.transforms"] = ta, ta.transforms
    from distillmos import ConvTransformerSQAModel
    m = ConvTransformerSQAModel().eval()

    def score(x16):
        with torch.no_grad():
            return float(m(torch.from_numpy(x16)[None]))
    return score


def z(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / (a.std() + 1e-9)


def main(scored, aud, top_n="10", snr_min="25", f0_lo="180", f0_hi="255", exclude=""):
    rows = [json.loads(l) for l in open(os.path.join(scored, "scores.jsonl"))]
    skip = set(exclude.split(","))
    ok = [r for r in rows if "error" not in r and float(f0_lo) <= r["f0_med"] <= float(f0_hi) and r["snr"] >= float(snr_min) and r["spk"] not in skip
          and os.path.isdir(os.path.join(scored, "clips", r["spk"]))]
    sib_cut = min(-3.0, float(np.percentile([r["sib"] for r in ok], 75)))
    ok = [r for r in ok if r["sib"] <= sib_cut]
    print(f"{len(rows)} scored, {len(ok)} pass F0 {f0_lo}-{f0_hi} / SNR >= {snr_min} / sibilance <= p75 ({sib_cut:.1f} dB)")
    mos = load_mos()
    import librosa
    for r in ok:
        cl = sorted(os.listdir(os.path.join(scored, "clips", r["spk"])))
        m = []
        for c in cl:
            x, sr = sf.read(os.path.join(scored, "clips", r["spk"], c), dtype="float32")
            m.append(mos(librosa.resample(x, orig_sr=sr, target_sr=16000)))
        r["mos"] = round(float(np.mean(m)), 2)
    mos_cut = 4.3
    ok = [r for r in ok if r["mos"] >= mos_cut]
    print(f"{len(ok)} pass Distill-MOS >= {mos_cut:.2f}")
    for r, e in zip(ok, z([r["f0_sd_st"] for r in ok]) + z([r["f0_range_st"] for r in ok]) + 0.5 * z([r["rate_cv"] for r in ok])):
        r["expr"] = round(float(e), 2)
    ok.sort(key=lambda r: -r["expr"])
    json.dump(ok, open(os.path.join(scored, "ranked.json"), "w"), indent=1)
    shutil.rmtree(aud, ignore_errors=True)
    os.makedirs(aud)
    cards = []
    for i, r in enumerate(ok[: int(top_n)], 1):
        cl = sorted(os.listdir(os.path.join(scored, "clips", r["spk"])))
        auds = ""
        for j, c in enumerate(cl, 1):
            name = f"v{i:02d}_spk{r['spk']}_{j}.flac"
            shutil.copy(os.path.join(scored, "clips", r["spk"], c), os.path.join(aud, name))
            auds += f'<audio controls preload="none" src="{name}"></audio>'
        stats = f"F0 {r['f0_med']:.0f} Hz · pitch move {r['f0_sd_st']} st · range {r['f0_range_st']} st · tempo var {r['rate_cv']} · SNR {r['snr']} dB · MOS {r['mos']} · {r['hours']} h"
        cards.append(f'<div class=c><h2>Voice {i} <small>reader {html.escape(r["spk"])}</small></h2><p>{stats}</p>{auds}'
                     f'<button onclick="pick(\'{r["spk"]}\',{i})">Pick voice {i}</button></div>')
    page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Doosha audition</title>
<style>body{font:15px sans-serif;margin:12px;background:#111;color:#eee}.c{border:1px solid #444;border-radius:10px;padding:10px;margin:10px 0}
audio{width:100%;margin:4px 0}h2{margin:0 0 4px;font-size:18px}small{color:#999;font-weight:normal}p{color:#aaa;font-size:12px;margin:0 0 6px}
button{width:100%;padding:12px;font-size:16px;border-radius:8px;border:0;background:#3a6;color:#fff;margin-top:6px}#s{position:sticky;top:0;background:#111;padding:6px 0}</style>
<h1>Doosha voice audition</h1><div id=s>Ranked by expressiveness (pitch movement + tempo variation) after quality filters.</div>
""" + "\n".join(cards) + """
<script>function pick(spk,i){const note=prompt('Voice '+i+' picked. Any note? (optional)')||'';
fetch('save',{method:'POST',body:JSON.stringify({pick:spk,voice:i,note})}).then(r=>r.text()).then(t=>{document.getElementById('s').textContent='Saved: voice '+i+' (reader '+spk+') -> '+t})}</script>"""
    open(os.path.join(aud, "index.html"), "w").write(page)
    for r in ok[: int(top_n)]:
        print(r["spk"], r["gender"], r["f0_med"], r["f0_sd_st"], r["f0_range_st"], r["rate_cv"], r["snr"], r["sib"], r["mos"], r["expr"])


if __name__ == "__main__":
    main(*sys.argv[1:])
