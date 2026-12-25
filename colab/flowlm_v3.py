"""Colab VM job: Anchored gentle FlowLM LoRA v3 (p307 + nytopop/expresso-improv + eustlb/dailytalk).
Fixes Stage 2 slurring by:
  1. Using nytopop/expresso-improv (conversational, real laughs/sighs) instead of read speech.
  2. Gentle LoRA (r=8, alpha=8, lr=2e-5, 800 steps) on transformer only (flow_net frozen).
  3. Base-model anchor loss: 0.3 * MSE(c_lora, c_base_detached) so articulation stays 100% sharp.
Uploads merged weights to HF spizganed/doosha-data under flowlm/flowlm_lora_v3.pt.
"""
import copy, json, math, os, random, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "spizganed/doosha-data"
OUT = "/content/runs/flowlm_v3"
CACHE = "/content/runs/flowlm_v3_cache.pt"
LOG = None


def log(msg):
    if LOG is not None:
        LOG.write(f"[flowlm_v3] {msg}\n")
    print(f"[flowlm_v3] {msg}", flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * (1.0 / math.sqrt(base.in_features)))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merge(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight.add_((self.B @ self.A) * self.scale)
        return self.base


def attach_lora(transformer: nn.Module, r: int = 8, alpha: float = 8.0):
    params = []
    for layer in transformer.layers:
        for attr in ("in_proj", "out_proj"):
            m = getattr(layer.self_attn, attr)
            if isinstance(m, nn.Linear):
                w = LoRALinear(m, r, alpha)
                setattr(layer.self_attn, attr, w)
                params += [w.A, w.B]
        for attr in ("linear1", "linear2"):
            m = getattr(layer, attr)
            if isinstance(m, nn.Linear):
                w = LoRALinear(m, r, alpha)
                setattr(layer, attr, w)
                params += [w.A, w.B]
    return params


def merge_lora(transformer: nn.Module):
    for layer in transformer.layers:
        for attr in ("in_proj", "out_proj"):
            m = getattr(layer.self_attn, attr)
            if isinstance(m, LoRALinear):
                setattr(layer.self_attn, attr, m.merge())
        for attr in ("linear1", "linear2"):
            m = getattr(layer, attr)
            if isinstance(m, LoRALinear):
                setattr(layer, attr, m.merge())


def get_c(flm, prompt_lat, text: str, target_lat):
    dev = flm.bos_emb.device
    p_cond = F.linear(prompt_lat, flm.speaker_proj_weight)
    if flm.insert_bos_before_voice:
        p_cond = torch.cat([flm.bos_before_voice, p_cond], dim=1)
    t_emb = flm.conditioner(flm.conditioner.prepare(text)).to(dev)
    tgt = (target_lat.to(dev) - flm.emb_mean) / flm.emb_std
    Ta = tgt.shape[1]
    bos = flm.bos_emb.view(1, 1, -1)
    a_in = flm.input_linear(torch.cat([bos, tgt[:, :-1]], dim=1))
    h = flm.transformer(torch.cat([p_cond, t_emb, a_in], dim=1), model_state=None)
    h = flm.out_norm(h)[:, -Ta:]
    c = flm.z_proj(h) if flm.z_proj is not None else h
    return c, tgt


def anchored_loss(flm, flm_ref, prompt_lat, text: str, target_lat, K: int = 8, temp: float = 0.3):
    dev = flm.bos_emb.device
    c, tgt = get_c(flm, prompt_lat, text, target_lat)
    with torch.no_grad():
        c_ref, _ = get_c(flm_ref, prompt_lat, text, target_lat)
    Ta = tgt.shape[1]

    # Energy Score on frozen 1-step drifting flow_net
    c_flat = c.squeeze(0).unsqueeze(0).expand(K, -1, -1).reshape(K * Ta, -1)
    z = torch.randn(K, Ta, 32, device=dev) * (temp ** 0.5)
    x_hat = flm.flow_net(c_flat, z.reshape(K * Ta, 32)).reshape(K, Ta, 32)
    d_tgt = (x_hat - tgt.squeeze(0).unsqueeze(0)).norm(dim=-1).mean(dim=0)
    diff = x_hat.unsqueeze(1) - x_hat.unsqueeze(0)
    d_pair = (diff.square().sum(dim=-1) + 1e-8).sqrt()
    mask = ~torch.eye(K, dtype=torch.bool, device=dev).unsqueeze(-1)
    rep = (d_pair * mask).sum(dim=(0, 1)) / (K * (K - 1))
    loss_es = (d_tgt - 0.5 * rep).mean()

    # Anchor loss to frozen base transformer conditioning (prevents slurring)
    loss_anc = F.mse_loss(c, c_ref)

    # EOS BCE
    eos_logits = flm.out_eos(c).squeeze(0).squeeze(-1)
    eos_tgt = torch.zeros(Ta, device=dev); eos_tgt[-1] = 1.0
    loss_eos = F.binary_cross_entropy_with_logits(eos_logits, eos_tgt, pos_weight=torch.tensor(10.0, device=dev))
    return loss_es, loss_anc, loss_eos


@torch.no_grad()
def encode_hf_dataset(mimi, ds_name, config, split, max_clips, spk_key, text_key, dev):
    import io, soundfile as sf
    from datasets import Audio, load_dataset
    from scipy.signal import resample_poly
    ds = load_dataset(ds_name, config, split=split, streaming=True).cast_column("audio", Audio(decode=False))
    items = []
    for ex in ds:
        txt = (ex.get(text_key) or "").strip()
        if not txt or len(txt) < 3:
            continue
        aud = ex["audio"]
        raw_bytes = aud.get("bytes")
        if raw_bytes is not None:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        else:
            wav, sr = sf.read(aud["path"], dtype="float32")
        wav = np.asarray(wav, np.float32)
        sr = int(sr)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        dur = len(wav) / sr
        if dur < 1.0 or dur > 12.0:
            continue
        if sr != 24000:
            g = math.gcd(24000, sr)
            wav = resample_poly(wav, 24000 // g, sr // g).astype(np.float32)
        lat = mimi.encode_to_latent(torch.from_numpy(wav)[None, None].to(dev))[0]
        if lat.shape[-1] != 32:
            lat = lat.transpose(0, 1)
        lat = lat.to(torch.float16).cpu().contiguous()
        if lat.shape[0] < 8:
            continue
        spk = f"{ds_name}:{ex.get(spk_key, '0')}"
        items.append({"lat": lat, "text": txt, "spk": spk})
        if len(items) >= max_clips:
            break
    log(f"encoded {len(items)} clips from {ds_name} ({config})")
    return items


def main():
    os.makedirs(OUT, exist_ok=True)
    subprocess.run("pip install -q pocket-tts datasets scipy soundfile", shell=True, check=False)
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from pocket_tts.models.tts_model import TTSModel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = TTSModel.load_model(language="english_18m_2026-10").to(dev)
    flm = m.flow_lm
    flm.eval()
    for p in flm.parameters():
        p.requires_grad_(False)
    flm_ref = copy.deepcopy(flm).eval()

    if os.path.exists(CACHE):
        data = torch.load(CACHE, map_location="cpu", weights_only=False)
        log(f"loaded cache: p307={len(data['p307'])}, improv={len(data['improv'])}, dailytalk={len(data['dailytalk'])}")
    else:
        p307_dir = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
        texts = json.load(open(f"{p307_dir}/texts.json"))
        lat_mm = np.memmap(f"{p307_dir}/latents.f16", dtype=np.float16, mode="r").reshape(-1, 32)
        p307 = []
        for line in open(f"{p307_dir}/index.jsonl"):
            r = json.loads(line)
            cid = r["id"]
            if cid not in texts or r["frames"] < 10:
                continue
            # Trim 2 trailing frames (~160 ms) to drop trailing breath noise
            lat = torch.from_numpy(np.array(lat_mm[r["f_off"] : r["f_off"] + r["frames"] - 2], copy=True))
            p307.append({"id": cid, "lat": lat, "text": texts[cid], "spk": "p307"})
        log(f"loaded {len(p307)} tail-trimmed p307 clips")
        m.mimi.eval()
        improv = encode_hf_dataset(m.mimi, "nytopop/expresso-improv", "conversational", "train", 1500, "speaker_id", "text", dev)
        dailytalk = encode_hf_dataset(m.mimi, "eustlb/dailytalk", "default", "train", 1200, "speaker_id", "text", dev)
        data = {"p307": p307, "improv": improv, "dailytalk": dailytalk}
        torch.save(data, CACHE)

    p307 = data["p307"]
    by_spk = {}
    for src in (data["improv"], data["dailytalk"]):
        for ex in src:
            by_spk.setdefault(ex["spk"], []).append(ex)
    imp_list = [x for x in data["improv"] if len(by_spk[x["spk"]]) >= 2]
    dt_list = [x for x in data["dailytalk"] if len(by_spk[x["spk"]]) >= 2]
    log(f"pools: p307={len(p307)}, improv={len(imp_list)}, dailytalk={len(dt_list)}")

    lora_params = attach_lora(flm.transformer, r=8, alpha=8.0)
    opt = torch.optim.AdamW(lora_params, lr=2e-5, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=2e-6)
    rng = random.Random(42)
    t0 = time.time()
    for step in range(1, 801):
        opt.zero_grad()
        acc_es = acc_anc = acc_eos = 0.0
        for _ in range(8):
            u = rng.random()
            if u < 0.50:
                ex = rng.choice(p307)
                p_ex = rng.choice(p307)
            elif u < 0.80 and imp_list:
                ex = rng.choice(imp_list)
                p_ex = rng.choice(by_spk[ex["spk"]])
            else:
                ex = rng.choice(dt_list)
                p_ex = rng.choice(by_spk[ex["spk"]])
            pr = p_ex["lat"].float().unsqueeze(0).to(dev)
            es, anc, eos = anchored_loss(flm, flm_ref, pr, ex["text"], ex["lat"].float().unsqueeze(0))
            ((es + 0.3 * anc + 0.1 * eos) / 8).backward()
            acc_es += es.item() / 8; acc_anc += anc.item() / 8; acc_eos += eos.item() / 8
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            log(f"step {step}/800 lr={sched.get_last_lr()[0]:.2e} es={acc_es:.4f} anc={acc_anc:.4f} eos={acc_eos:.4f} ({time.time()-t0:.0f}s)")

    merge_lora(flm.transformer)
    torch.save({"flow_lm": flm.state_dict()}, f"{OUT}/flowlm_lora_v3.pt")
    HfApi().upload_file(path_or_fileobj=f"{OUT}/flowlm_lora_v3.pt", path_in_repo="flowlm/flowlm_lora_v3.pt", repo_id=REPO)
    log("FLOWLM_V3 DONE")


if __name__ == "__main__":
    LOG = open("/content/job.log", "a", buffering=1)
    try:
        main()
    except BaseException as e:
        LOG.write(f"FAILED flowlm_v3: {e!r}\n")
        raise
