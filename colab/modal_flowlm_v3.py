"""Run anchored FlowLM LoRA v3 on Modal L4 (~10 min, ~$0.15).
Hard-capped at 15 min timeout so it stays well within ~$0.55 remaining free credit.
Usage: modal run colab/modal_flowlm_v3.py
"""
import os
import modal

app = modal.App("doosha-flowlm-v3")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("torch", "numpy", "scipy", "soundfile", "datasets", "huggingface_hub", "pocket-tts")
    .add_local_file("colab/flowlm_v3.py", "/root/flowlm_v3.py")
)

hf_token = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip() if modal.is_local() else ""


@app.function(
    image=image,
    gpu="L4",
    timeout=900,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": hf_token})],
)
def run_flowlm_v3():
    import subprocess
    os.makedirs("/content/runs", exist_ok=True)
    rc = subprocess.run(["python", "/root/flowlm_v3.py"], check=False).returncode
    if rc != 0:
        raise RuntimeError(f"flowlm_v3 exited {rc}")
    return "FLOWLM_V3 DONE"


@app.local_entrypoint()
def main():
    print(run_flowlm_v3.remote())
