"""Upload the model folder (release/hf: model files, samples and the model card README.md) to a Hugging Face model repo.

Usage: hf auth login   (once, with a token that can write)
       python scripts/upload_hf.py [USER/NAME]      (default: your account name / doosha)
"""
import sys
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo = sys.argv[1] if len(sys.argv) > 1 else f"{api.whoami()['name']}/doosha"
api.create_repo(repo, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=str(Path(__file__).resolve().parent.parent / "release" / "hf"), repo_id=repo, repo_type="model",
                  commit_message="Doosha v0.1.0")
print("uploaded: https://huggingface.co/" + repo)
