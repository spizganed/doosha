"""Download the phonemizer data (the "own" front end, package dizione) into bench/phonemizer.

Usage: python scripts/fetch_phonemizer.py
The data belongs to the dizione project of Muhammed Nazeem (with CMUdict and homograph data, see the LICENSE files
in the folder). It is not part of this repository. Set DIZIONE_DATA to the folder, as the scripts do.
"""
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(__file__).resolve().parent.parent / "bench"
cache = snapshot_download("n4ze3m/tiny-voca", allow_patterns=["phonemizer/*"], local_dir=target / ".phonemizer-download")
shutil.copytree(Path(cache) / "phonemizer", target / "phonemizer", dirs_exist_ok=True)
shutil.rmtree(target / ".phonemizer-download", ignore_errors=True)
print("phonemizer data in", target / "phonemizer")
