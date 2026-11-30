"""Write a blind round of A/B tests to compare/tests.json from the 60 rendered clips of hift.evaluate.

Usage: python3 compare/make_round.py ROUND "NAME A=SUFFIX" "NAME B=SUFFIX" [--clips 16] [--catch 4] [--dir train/eval-small] [--pick worst]
--pick worst: the clips where the two systems differ most and sit far from the teacher (log-mel distance), not random
ones: the listener hears the faults, not the decent clips. Needs the bench venv (librosa).
SUFFIX names the files DIR/<i>-SUFFIX.wav (for example smallw-88800 or vocos). The round has --clips pairs A
against B, on clips in a random order, and --catch pairs where A and B are the same file (the placebo check:
a listener who hears no difference there answers "Same"). Score it with compare/score.py.
"""
import argparse, json, random, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LISTEN = "which one is closer to the teacher: warmth, clean breaths and pauses, no fizz in the highs, studio quality"


def worst(directory, systems, count, size):
    """The `size` clips with the largest score: the log-mel distance between A and B plus the mean distance of A and B
    to the teacher. The catch pairs take the last ones, so the first `clips` of the list are the worst."""
    import librosa, numpy as np, soundfile as sf
    mel = lambda path: np.log(np.maximum(librosa.feature.melspectrogram(y=sf.read(path)[0], sr=24000, n_fft=1024, hop_length=256, n_mels=80), 1e-5))
    scores = []
    for i in range(count):
        t = mel(directory / f"{i}-teacher.flac")
        a, b = (mel(directory / f"{i}-{s['suffix']}.wav") for s in systems)
        n = min(t.shape[1], a.shape[1], b.shape[1])
        d = lambda x, y: float(np.abs(x[:, :n] - y[:, :n]).mean())
        scores.append((d(a, b) + (d(a, t) + d(b, t)) / 2, i))
    return [i for _, i in sorted(scores, reverse=True)[:size]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("round")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--clips", type=int, default=16)
    p.add_argument("--catch", type=int, default=4)
    p.add_argument("--dir", type=Path, default=ROOT.parent / "train/eval-small")
    p.add_argument("--pick", choices=("random", "worst"), default="random")
    a = p.parse_args()
    texts = json.load(open(ROOT / "eval/texts.json"))
    systems = [dict(zip(("name", "suffix"), s.split("=", 1))) for s in (a.a, a.b)]
    rng = random.Random(a.round)
    clips = rng.sample(range(len(texts)), a.clips + a.catch) if a.pick == "random" else worst(a.dir, systems, len(texts), a.clips + a.catch)

    def sample(system, i):
        name = f"eval-{i}-{system['suffix']}.wav"
        shutil.copy(a.dir / f"{i}-{system['suffix']}.wav", ROOT / "samples" / name)
        return {"name": system["name"], "file": name, "stage": "file"}

    tests = []
    for k, i in enumerate(clips):
        if k < a.clips:
            x, y = sample(systems[0], i), sample(systems[1], i)
            if rng.random() < 0.5:
                x, y = y, x
            kind = "pair"
        else:
            x = sample(systems[rng.random() < 0.5], i)
            y = dict(x)
            kind = "catch"
        tests.append({"id": f"{a.round}-{kind}-{i}", "title": "", "listen": LISTEN, "text": texts[i], "a": x, "b": y})
    json.dump({"round": a.round,
               "intro": f"Blind round, {len(tests)} tests in a random order. Some pairs can be the same file: then answer "
                        "Same. The names stay hidden; the first answer of each test counts. Use Teacher as the reference.",
               "tests": tests}, open(ROOT / "tests.json", "w"), indent=1)
    print(f"round {a.round}: {a.clips} pairs, {a.catch} catch pairs")


if __name__ == "__main__":
    main()
