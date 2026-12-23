"""Colab VM job, decoder v2 (log-clamp fix). Needs /content/enc_vctk from decoder48_job.py and fresh code in
/content/doosha. Pretrain on VCTK, score every 1000-step checkpoint on the 25 held-out p307 clips, fine-tune
p307 from the best (lowest mel), score again. Scores: /content/job.log and decoder48/<run>/scores.txt on HF.
"""
import os, re, subprocess

REPO = "spizganed/doosha-data"
PRE, FT = int(os.environ.get("PRE_STEPS", "15000")), int(os.environ.get("FT_STEPS", "4000"))
LOG = open("/content/job.log", "a", buffering=1)


def sh(cmd):
    LOG.write(f"\n$ {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd="/content/doosha", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    LOG.write(r.stdout)
    if r.returncode:
        LOG.write(f"FAILED ({r.returncode})\n"); raise SystemExit(r.returncode)
    return r.stdout


def score(run):
    cks = sorted((f for f in os.listdir(run) if re.fullmatch(r"step\d+\.pt", f)), key=lambda f: int(f[4:-3]))
    out = sh("python model/eval_decoder48.py /content/doosha/enc_p307 data/p307_holdout.txt " + " ".join(f"{run}/{c}" for c in cks))
    open(f"{run}/scores.txt", "w").write(out)
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=f"{run}/scores.txt", path_in_repo=f"decoder48/{os.path.basename(run)}/scores.txt", repo_id=REPO)
    best = min((float(m.group(2)), m.group(1)) for m in re.finditer(r"(step\d+\.pt)\s.*?mel ([\d.]+)", out))
    LOG.write(f"best {run}: {best}\n")
    return f"{run}/{best[1]}"


T = "python model/train_decoder48.py"
sh(f"{T} --data /content/enc_vctk --out /content/runs/pre_v2 --steps {PRE} --hf-repo {REPO}")
base = score("/content/runs/pre_v2")
sh(f"{T} --data /content/doosha/enc_p307 --out /content/runs/ft_v2 --init {base} --exclude-ids data/p307_holdout.txt "
   f"--steps {FT} --lr 5e-5 --hf-repo {REPO}")
score("/content/runs/ft_v2")
LOG.write("V2 DONE\n")
