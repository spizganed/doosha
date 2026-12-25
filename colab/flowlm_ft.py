"""Colab VM job: FlowLM 400-clip p307 teacher prompt distillation + Expressive LoRA (Expresso + DailyTalk + p307).
Uses Energy Score on frozen 1-step drifting flow_net (preserves stochastic expressiveness, avoids mean collapse).
Outputs merged weights + distilled KV prompt to HF spizganed/doosha-data under flowlm/ (100% model.bin compatible).
"""
import json, math, os, random, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "spizganed/doosha-data"
OUT = "/content/runs/flowlm_ft"
CACHE = "/content/runs/flowlm_cache.pt"
LOG = None


def log(msg):
    if LOG is not None:
        LOG.write(f"[flowlm] {msg}\n")
    print(f"[flowlm] {msg}", flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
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


def attach_lora(transformer: nn.Module, r: int = 16, alpha: float = 16.0):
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


def forward_loss(flm, prompt_lat, text: str, target_lat, K: int = 8, temp: float = 0.3):
    """Teacher-forced FlowLM forward with Energy Score on frozen drifting flow_net + EOS BCE."""
    dev = flm.bos_emb.device
    # 1. Audio prompt conditioning
    p_cond = F.linear(prompt_lat, flm.speaker_proj_weight)  # (1, Tp, 512)
    if flm.insert_bos_before_voice:
        p_cond = torch.cat([flm.bos_before_voice, p_cond], dim=1)

    # 2. Text conditioning
    tok = flm.conditioner.prepare(text)
    t_emb = flm.conditioner(tok).to(dev)  # (1, Tt, 512)

    # 3. Shifted audio latents (normalized)
    tgt = (target_lat.to(dev) - flm.emb_mean) / flm.emb_std  # (1, Ta, 32)
    Ta = tgt.shape[1]
    bos = flm.bos_emb.view(1, 1, -1)
    a_in = flm.input_linear(torch.cat([bos, tgt[:, :-1]], dim=1))  # (1, Ta, 512)

    # 4. Stateless causal transformer forward
    x = torch.cat([p_cond, t_emb, a_in], dim=1)
    h = flm.transformer(x, model_state=None)
    h = flm.out_norm(h)[:, -Ta:]
    c = flm.z_proj(h) if flm.z_proj is not None else h  # (1, Ta, 64)

    # 5. Energy Score on frozen 1-step drifting flow_net
    c_flat = c.squeeze(0).unsqueeze(0).expand(K, -1, -1).reshape(K * Ta, -1)
    z = torch.randn(K, Ta, 32, device=dev) * (temp ** 0.5)
    x_hat = flm.flow_net(c_flat, z.reshape(K * Ta, 32)).reshape(K, Ta, 32)
    d_tgt = (x_hat - tgt.squeeze(0).unsqueeze(0)).norm(dim=-1).mean(dim=0)  # (Ta,)
    # Pairwise distance among K samples (repulsive term prevents collapse)
    diff = x_hat.unsqueeze(1) - x_hat.unsqueeze(0)  # (K, K, Ta, 32)
    d_pair = (diff.square().sum(dim=-1) + 1e-8).sqrt()
    mask = ~torch.eye(K, dtype=torch.bool, device=dev).unsqueeze(-1)
    rep = (d_pair * mask).sum(dim=(0, 1)) / (K * (K - 1))
    loss_es = (d_tgt - 0.5 * rep).mean()

    # 6. EOS BCE loss (final frame = 1, earlier frames = 0)
    eos_logits = flm.out_eos(c).squeeze(0).squeeze(-1)  # (Ta,)
    eos_tgt = torch.zeros(Ta, device=dev)
    eos_tgt[-1] = 1.0
    loss_eos = F.binary_cross_entropy_with_logits(eos_logits, eos_tgt, pos_weight=torch.tensor(10.0, device=dev))
    return loss_es, loss_eos


@torch.no_grad()
def encode_hf_dataset(mimi, ds_name, config, split, max_clips, spk_key, text_key, dev):
    from datasets import load_dataset
    from scipy.signal import resample_poly
    ds = load_dataset(ds_name, config, split=split, streaming=True)
    items = []
    for ex in ds:
        txt = (ex.get(text_key) or "").strip()
        if not txt or len(txt) < 3:
            continue
        aud = ex["audio"]
        wav = np.asarray(aud["array"], np.float32)
        sr = int(aud["sampling_rate"])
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
        lat = lat.to(torch.float16).cpu()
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
    from huggingface_hub import HfApi, snapshot_download
    from pocket_tts.models.tts_model import TTSModel
    from pocket_tts.modules.stateful_module import init_states

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = TTSModel.load_model(language="english_18m_2026-10").to(dev)
    flm = m.flow_lm
    flm.eval()
    for p in flm.parameters():
        p.requires_grad_(False)

    # 1. Load / build cached latents for p307 + Expresso + DailyTalk
    if os.path.exists(CACHE):
        data = torch.load(CACHE, map_location="cpu", weights_only=False)
        for k in ("expresso", "dailytalk"):
            for x in data[k]:
                if x["lat"].shape[-1] != 32:
                    x["lat"] = x["lat"].transpose(0, 1).contiguous()
        log(f"loaded cache: p307={len(data['p307'])}, expresso={len(data['expresso'])}, dailytalk={len(data['dailytalk'])}")
    else:
        p307_dir = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
        texts = json.load(open(f"{p307_dir}/texts.json"))
        held = set()
        hpath = "/content/arms3/doosha/data/p307_holdout.txt"
        if os.path.exists(hpath):
            held = {l.split("\t")[0] for l in open(hpath) if l.strip()}
        lat_mm = np.memmap(f"{p307_dir}/latents.f16", dtype=np.float16, mode="r").reshape(-1, 32)
        p307 = []
        for line in open(f"{p307_dir}/index.jsonl"):
            r = json.loads(line)
            cid = r["id"]
            if cid in held or cid not in texts or r["frames"] < 8:
                continue
            lat = torch.from_numpy(np.array(lat_mm[r["f_off"] : r["f_off"] + r["frames"]], copy=True))
            p307.append({"id": cid, "lat": lat, "text": texts[cid], "spk": "p307"})
        log(f"loaded {len(p307)} p307 training clips")
        m.mimi.eval()
        expresso = encode_hf_dataset(m.mimi, "ylacombe/expresso", "read", "train", 1200, "speaker_id", "text", dev)
        dailytalk = encode_hf_dataset(m.mimi, "eustlb/dailytalk", "default", "train", 1200, "speaker_id", "text", dev)
        data = {"p307": p307, "expresso": expresso, "dailytalk": dailytalk}
        torch.save(data, CACHE)

    p307 = data["p307"]
    # Initialize virtual 160-frame (~12.8s) p307 prompt from warm clips (024 + 086 + 382 if present)
    by_id = {x["id"]: x["lat"] for x in p307}
    seed_lats = [by_id[k] for k in ("p307_024", "p307_086", "p307_382") if k in by_id]
    if not seed_lats:
        seed_lats = [x["lat"] for x in p307[:3]]
    init_p = torch.cat(seed_lats, dim=0)[:160].float()
    if init_p.shape[0] < 160:
        init_p = F.pad(init_p, (0, 0, 0, 160 - init_p.shape[0]))

    # ---- STAGE 1: 400-clip p307 teacher prompt distillation (FlowLM completely frozen) ----
    if os.path.exists(f"{OUT}/prompt_distilled.pt"):
        distilled_prompt = torch.load(f"{OUT}/prompt_distilled.pt", map_location="cpu")["prompt_lat"]
        log("loaded existing prompt_distilled.pt, skipping stage 1")
    else:
        prompt_lat = nn.Parameter(init_p.unsqueeze(0).to(dev))  # (1, 160, 32)
        opt_p = torch.optim.AdamW([prompt_lat], lr=3e-3, weight_decay=1e-4)
        rng = random.Random(42)
        t0 = time.time()
        for step in range(1, 401):
            opt_p.zero_grad()
            acc_es = acc_eos = 0.0
            for _ in range(8):
                ex = rng.choice(p307)
                es, eos = forward_loss(flm, prompt_lat, ex["text"], ex["lat"].float().unsqueeze(0))
                ((es + 0.1 * eos) / 8).backward()
                acc_es += es.item() / 8; acc_eos += eos.item() / 8
            torch.nn.utils.clip_grad_norm_([prompt_lat], 1.0)
            opt_p.step()
            if step % 50 == 0:
                log(f"stage1 step {step}/400 es={acc_es:.4f} eos={acc_eos:.4f} ({time.time()-t0:.0f}s)")

        distilled_prompt = prompt_lat.detach().cpu()
        torch.save({"prompt_lat": distilled_prompt}, f"{OUT}/prompt_distilled.pt")
        HfApi().upload_file(path_or_fileobj=f"{OUT}/prompt_distilled.pt", path_in_repo="flowlm/prompt_distilled.pt", repo_id=REPO)
        log("uploaded flowlm/prompt_distilled.pt")

    rng = random.Random(42)

    # ---- STAGE 2: Expressive FlowLM LoRA (50% p307, 25% Expresso, 25% DailyTalk) ----
    lora_params = attach_lora(flm.transformer, r=16, alpha=16.0)
    flm.out_eos.weight.requires_grad_(True)
    flm.out_eos.bias.requires_grad_(True)
    lora_params += [flm.out_eos.weight, flm.out_eos.bias]

    by_spk = {}
    for src in (data["expresso"], data["dailytalk"]):
        for ex in src:
            by_spk.setdefault(ex["spk"], []).append(ex)
    exp_list = [x for x in data["expresso"] if len(by_spk[x["spk"]]) >= 2]
    dt_list = [x for x in data["dailytalk"] if len(by_spk[x["spk"]]) >= 2]
    log(f"stage2 pools: p307={len(p307)}, expresso={len(exp_list)}, dailytalk={len(dt_list)}")

    opt = torch.optim.AdamW(lora_params, lr=1e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1200, eta_min=1e-5)
    prompt_fixed = distilled_prompt.to(dev)
    t0 = time.time()
    for step in range(1, 1201):
        opt.zero_grad()
        acc_es = acc_eos = 0.0
        for _ in range(8):
            u = rng.random()
            if u < 0.50:
                ex = rng.choice(p307)
                # half distilled prompt, half random other p307 clip so zero-shot stays sharp
                if rng.random() < 0.5:
                    pr = prompt_fixed
                else:
                    p_ex = rng.choice(p307)
                    pr = p_ex["lat"].float().unsqueeze(0).to(dev)
            elif u < 0.75 and exp_list:
                ex = rng.choice(exp_list)
                p_ex = rng.choice(by_spk[ex["spk"]])
                pr = p_ex["lat"].float().unsqueeze(0).to(dev)
            else:
                ex = rng.choice(dt_list)
                p_ex = rng.choice(by_spk[ex["spk"]])
                pr = p_ex["lat"].float().unsqueeze(0).to(dev)
            es, eos = forward_loss(flm, pr, ex["text"], ex["lat"].float().unsqueeze(0))
            ((es + 0.1 * eos) / 8).backward()
            acc_es += es.item() / 8; acc_eos += eos.item() / 8
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()
        if step % 100 == 0:
            log(f"stage2 step {step}/1200 lr={sched.get_last_lr()[0]:.2e} es={acc_es:.4f} eos={acc_eos:.4f} ({time.time()-t0:.0f}s)")

    merge_lora(flm.transformer)
    torch.save({"flow_lm": flm.state_dict(), "prompt_lat": distilled_prompt}, f"{OUT}/flowlm_lora.pt")
    HfApi().upload_file(path_or_fileobj=f"{OUT}/flowlm_lora.pt", path_in_repo="flowlm/flowlm_lora.pt", repo_id=REPO)
    log("FLOWLM DONE")


if __name__ == "__main__":
    LOG = open("/content/job.log", "a", buffering=1)
    try:
        main()
    except BaseException as e:
        LOG.write(f"FAILED flowlm: {e!r}\n")
        raise
