"""Render the held-out p307 clips for an A/B page: clean 48 kHz vs 48 kHz decoder vs Mimi decoders (24 kHz).

usage: render_decoder48.py CKPT ENC_DIR HOLDOUT_TXT CLEAN_DIR OUT_DIR [n]
Writes OUT_DIR/cards.json for local/tools/label_page.py. All versions are level matched to the clean clip.
"""
import json, os, sys
import numpy as np, soundfile as sf, torch, pyloudnorm as pyln
sys.path.insert(0, os.path.dirname(__file__))
from decoder48 import FRAME, Decoder48


def main(ckpt, enc, holdout, clean, out, n="10"):
    os.makedirs(out, exist_ok=True)
    c = torch.load(ckpt, map_location="cpu"); dec = Decoder48(**c.get("cfg", {})); dec.load_state_dict(c["model"]); dec.eval()
    from pocket_tts.models.tts_model import TTSModel
    import pocket_tts.models.tts_model as T
    mimis = {"Mimi 10.3M (100M model), 24 kHz": TTSModel.load_model().mimi.eval(),
             "Mimi 2.6M (18M model), 24 kHz": TTSModel.load_model(language="english_18m_2026-10").mimi.eval()}
    z_all = np.memmap(f"{enc}/latents.f16", np.float16, "r").reshape(-1, 32)
    idx = {r["id"]: r for r in map(json.loads, open(f"{enc}/index.jsonl"))}
    ids = [l.split("\t")[0] for l in open(holdout) if l.strip()][: int(n)]
    cards = []
    for cid in ids:
        r = idx[cid]
        z = torch.from_numpy(np.array(z_all[r["f_off"]: r["f_off"] + r["frames"]], np.float32))[None]
        ref, sr = sf.read(f"{clean}/{cid}.flac", dtype="float32")
        L = pyln.Meter(sr).integrated_loudness(ref.astype(np.float64))
        vers = {"clean 48 kHz (target)": (ref, sr)}
        with torch.no_grad():
            vers["NEW 48 kHz decoder"] = (dec(z)[0][0].numpy()[: len(ref)], 48000)
            for name, m in mimis.items():
                y = m.decode_from_latent(z, T.init_states(m, batch_size=1, sequence_length=10000))[0, 0].numpy()
                vers[name] = (y[: len(ref) // 2], 24000)
        for k, (name, (a, rate)) in enumerate(vers.items()):
            a =(a * 10 ** ((L - pyln.Meter(rate).integrated_loudness(a.astype(np.float64))) / 20)).astype(np.float32)
            f = f"{out}/{cid}_{k}.flac"; sf.write(f, a, rate)
            cards.append({"id": f"{cid}-{k}", "file": os.path.abspath(f), "note": f"{cid} · {name}"})
        print(cid, "done", flush=True)
    json.dump(cards, open(f"{out}/cards.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
