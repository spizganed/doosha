"""Colab VM job, decoder v3 = v2 + training-time MRD discriminator (the only change). Queue it behind v2.
Starts from v2's best pretrain checkpoint (lowest held-out mel), adversarial on VCTK, then on p307.
"""
import os, re, subprocess

REPO = "spizganed/doosha-data"
PRE, FT = int(os.environ.get("PRE_STEPS", "6000")), int(os.environ.get("FT_STEPS", "3000"))
LOG = open("/content/job.log", "a", buffering=1)


def sh(cmd):
    LOG.write(f"\n$ {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd="/content/doosha", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    LOG.write(r.stdout)
    if r.returncode:
        LOG.write(f"FAILED ({r.returncode})\n"); raise SystemExit(r.returncode)
    return r.stdout


def best(run, out=None):
    out = out or open(f"{run}/scores.txt").read()
    b = min((float(m.group(2)), m.group(1)) for m in re.finditer(r"(step\d+\.pt)\s.*?mel ([\d.]+)", out))
    LOG.write(f"best {run}: {b}\n")
    return f"{run}/{b[1]}"


def score(run):
    cks = sorted((f for f in os.listdir(run) if re.fullmatch(r"step\d+\.pt", f)), key=lambda f: int(f[4:-3]))
    out = sh("python model/eval_decoder48.py /content/doosha/enc_p307 data/p307_holdout.txt " + " ".join(f"{run}/{c}" for c in cks))
    open(f"{run}/scores.txt", "w").write(out)
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=f"{run}/scores.txt", path_in_repo=f"decoder48/{os.path.basename(run)}/scores.txt", repo_id=REPO)
    return best(run, out)


T = "python model/train_decoder48.py"
base = best("/content/runs/pre_v2")
sh(f"{T} --data /content/enc_vctk --out /content/runs/pre_v3_mrd --init {base} --mrd --steps {PRE} --lr 1e-4 --hf-repo {REPO}")
b = score("/content/runs/pre_v3_mrd")
sh(f"{T} --data /content/doosha/enc_p307 --out /content/runs/ft_v3_mrd --init {b} --mrd --exclude-ids data/p307_holdout.txt "
   f"--steps {FT} --lr 5e-5 --hf-repo {REPO}")
score("/content/runs/ft_v3_mrd")
LOG.write("V3 DONE\n")
