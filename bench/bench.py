"""Time a TTS model on the 100 lines as if each line plays as soon as it is made.

Usage: bench.py ENGINE [--threads N] [--out DIR]
ENGINE: piper | kitten | kokoro, or a folder in models/ with onnx/model.onnx (a Doosha export, such as p4)
"""
import argparse, json, os, time
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "models")
GAP = 0.25  # seconds of silence between lines, as a player would add


def doosha(threads, path=os.path.join(M, "tiny-voca")):
    os.environ.setdefault("DIZIONE_DATA", os.path.join(HERE, "phonemizer"))
    import dizione, onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(os.path.join(path, "onnx", "model.onnx"), so)
    one = lambda v: np.array([v], dtype=np.float32)

    def say(text):
        p = dizione.phonemize(text)
        audio = sess.run(None, {
            "tokens": np.array([p.ids], dtype=np.int64),
            "stress": np.array([p.stress], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64),
            "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0),
        })[0][0]
        return audio * min(1.0, 0.99 / max(np.abs(audio).max(), 1e-9)), 24000
    return say


def sherpa(kind, threads):
    import sherpa_onnx as so
    d = {"piper": "vits-piper-en_US-lessac-medium", "kitten": "kitten-nano-en-v0_2-fp16",
         "kokoro": "kokoro-int8-en-v0_19"}[kind]
    d = os.path.join(M, d)
    f = lambda n: os.path.join(d, n)
    mc = so.OfflineTtsModelConfig(num_threads=threads, provider="cpu")
    if kind == "piper":
        mc.vits = so.OfflineTtsVitsModelConfig(model=f("en_US-lessac-medium.onnx"), tokens=f("tokens.txt"),
                                               data_dir=f("espeak-ng-data"))
    elif kind == "kitten":
        mc.kitten = so.OfflineTtsKittenModelConfig(model=f("model.fp16.onnx"), voices=f("voices.bin"),
                                                   tokens=f("tokens.txt"), data_dir=f("espeak-ng-data"))
    else:
        mc.kokoro = so.OfflineTtsKokoroModelConfig(model=f("model.int8.onnx"), voices=f("voices.bin"),
                                                   tokens=f("tokens.txt"), data_dir=f("espeak-ng-data"))
    tts = so.OfflineTts(so.OfflineTtsConfig(model=mc))

    def say(text):
        a = tts.generate(text, sid=0, speed=1.0)
        return np.asarray(a.samples, dtype=np.float32), a.sample_rate
    return say


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--lines", default=os.path.join(HERE, "lines.txt"))
    args = ap.parse_args()

    lines = [l.strip() for l in open(args.lines) if l.strip()]
    t0 = time.perf_counter()
    if os.path.isfile(os.path.join(M, args.engine, "onnx", "model.onnx")):
        say = doosha(args.threads, os.path.join(M, args.engine))
    else:
        say = sherpa(args.engine, args.threads)
    load = time.perf_counter() - t0
    say("Warm up.")

    rows, clips, sr = [], [], 24000
    start = time.perf_counter()
    for i, text in enumerate(lines):
        t = time.perf_counter()
        audio, sr = say(text)
        done = time.perf_counter()
        rows.append({"i": i, "synth": done - t, "audio": len(audio) / sr, "ready": done - start})
        clips.append(audio)

    # Player: line i starts when it is ready and line i-1 (plus GAP) has ended.
    stalls, stall_time, play_end = [], 0.0, None
    for r in rows:
        begin = r["ready"] if play_end is None else max(play_end + GAP, r["ready"])
        if play_end is not None and begin > play_end + GAP:
            stalls.append(r["i"]); stall_time += begin - play_end - GAP
        play_end = begin + r["audio"]

    synth = sum(r["synth"] for r in rows); audio_s = sum(r["audio"] for r in rows)
    res = {
        "engine": args.engine, "threads": args.threads, "load_s": round(load, 2),
        "first_audio_s": round(rows[0]["synth"], 3),
        "x_realtime": round(audio_s / synth, 1),
        "worst_line_x_realtime": round(min(r["audio"] / r["synth"] for r in rows), 1),
        "audio_s": round(audio_s, 1), "synth_s": round(synth, 1),
        "stalls": len(stalls), "stall_s": round(stall_time, 2),
    }
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.engine}-t{args.threads}"
    gap = np.zeros(int(GAP * sr), dtype=np.float32)
    sf.write(os.path.join(args.out, name + ".wav"), np.concatenate([x for c in clips for x in (c, gap)]), sr)
    json.dump({"summary": res, "lines": rows}, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
