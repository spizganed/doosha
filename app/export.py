"""Write app/build/assets/model.bin and tokens.txt. usage: export.py DECODER_CKPT   (p307 voice prompt, 18M Pocket voice model)"""
import os, struct, sys
R = "/root/projects/doosha"; sys.path[:0] = [R + "/local/engine", R + "/model"]
import numpy as np, pyloudnorm as pyln, soundfile as sf, torch
from scipy.signal import resample_poly
from pocket_tts.models.tts_model import TTSModel
from decoder48 import Decoder48
from voice import kv_of, weights
torch.set_grad_enabled(False); torch.set_num_threads(3); torch.backends.mkldnn.enabled = False
O = R + "/app/build/assets"; os.makedirs(O, exist_ok=True)
held = {l.split("\t")[0] for l in open(R + "/data/p307_holdout.txt")}
prompt_ids = ("p307_024", "p307_086", "p307_382")
assert all(p not in held for p in prompt_ids)
pr, g = [], np.random.default_rng(0)
for pid in prompt_ids:  # level-matched, faded, 0.15 s quiet room noise between clips (not digital zeros)
    x, sr = sf.read(f"{R}/local/mine/p307/clean/{pid}.flac")
    if sr != 48000: x = resample_poly(x, 48000, sr)
    x = x * 10 ** ((-23 - pyln.Meter(48000).integrated_loudness(x)) / 20)
    e = np.where(np.convolve(np.abs(x), np.ones(480) / 480, "same") > .01)[0]
    x = x[max(0, e[0] - 4800): e[-1] + 4800].copy()
    f = np.linspace(0, 1, 720); x[:720] *= f; x[-720:] *= f[::-1]
    pr += [x, g.standard_normal(7200) * 10 ** (-72 / 20)]
m = TTSModel.load_model(language="english_18m_2026-10"); f = m.flow_lm
kv = kv_of(m.get_state_for_audio_prompt(torch.from_numpy(resample_poly(np.concatenate(pr), 1, 2).astype(np.float32))[None]))
c = torch.load(sys.argv[1], map_location="cpu"); d = Decoder48(**c["cfg"]); d.load_state_dict(c["model"]); assert d.ctxformer is None and c["cfg"]["hier"], "native/decoder.c has no latent transformer (v7) yet"
dec = [d.mean, d.std, d.ctx.conv.weight.reshape(512, 96), d.ctx.conv.bias] + [x for u in d.ups for x in (u.weight, u.bias)]; half = set()
for b in list(d.stages) + list(d.blocks):
    half |= {111 + len(dec) + 4, 111 + len(dec) + 6}  # pw1, pw2 run in fp16
    dec += [b.dw.weight, b.dw.bias, b.norm.weight, b.norm.bias, b.pw1.weight, b.pw1.bias, b.pw2.weight, b.pw2.bias, b.gamma]
dec += [d.in_norm.weight, d.in_norm.bias, d.norm.weight, d.norm.bias, d.head.weight, d.head.bias]
v = weights(f); half |= {8 * l + k for l in range(8) for k in (2, 3, 6, 7)} | {len(v) + len(dec) + 1}; assert (len(v), len(dec)) == (111, 106)
with open(O + "/model.bin", "wb") as o:
    o.write(struct.pack("<i", 0x34485344))
    for i, x in enumerate(v + dec + [f.conditioner.embed.weight, kv, f.emb_mean, f.emb_std]):
        x = np.asarray(x.detach() if isinstance(x, torch.Tensor) else x, np.float32).ravel(); h = i in half; y = x.astype(np.float16) if h else x; assert np.isfinite(y).all()
        b = y.tobytes(); o.write(struct.pack("<ii", h, x.size) + b + b"\0" * (-len(b) % 4))
s = f.conditioner.tokenizer.sp  # unigram pieces: score, piece; byte pieces are <0x..>
with open(O + "/tokens.txt", "w", encoding="utf-8", newline="\n") as o:
    for i in range(len(s)): o.write(f"{s.get_score(i)!r}\t{s.id_to_piece(i)}\n")
print(sys.argv[1], "step", c.get("step"), "| prompt", kv.shape[2], "frames |", os.path.getsize(O + "/model.bin") >> 20, "MB")
