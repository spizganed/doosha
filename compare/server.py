"""Local page to compare the teacher with each student stage on the same text.

Run with the bench venv: python compare/server.py [PORT] (default 48790).
Stages are the folders in bench/models/ that hold onnx/model.onnx; a folder
NAME-int8 is the phone (int8) build of NAME. The teacher exists only for the
held-out sentences (train/test.jsonl, train/validation.jsonl), because its
clips were made on the GPU.
"""
import io, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "bench" / "models"
os.environ.setdefault("DIZIONE_DATA", str(ROOT / "bench" / "phonemizer"))
import dizione                      # noqa: E402
from doosha.splitting import finished, sentences as split_sentences, shorter   # noqa: E402
import onnxruntime as ort           # noqa: E402

SR = 24000
# Known stages in training order, with a short story for each. Other folders are listed after them.
# UTMOS against the teacher's 4.49 on 20 test sentences (train/SCORES.md); 5-sentence values marked "5 s.".
STAGES = {
    "p4": "1 test run · UTMOS 3.74 (5 s.)",
    "full48k": "2 full data · 3.75 (5 s.)",
    "harm53k": "3 harmonic input · 3.99 (5 s.)",
    "phase64k": "4 phase prior · 4.32 (5 s.)",
    "deep93k": "5 deeper head · 4.37",
    "anneal110k": "6 lower learning rate · 4.42 (best on test text)",
    "final162k": "7 assistant speech data · 4.40",
    "final162kt03": "7b same, calmer prosody sampling (questions rise)",
    "labels203k": "8a label fixes (word ends, breathy edges, short lead-in) · best by ear",
    "labels203kgate": "8a-g 8a, no pulses in breaths and pauses (voicing gate)",
    "labels203kj": "8a-j 8a + natural pitch jitter (0.25 st): less over-regular buzz",
    "labels203kgj": "8a-gj 8a + voicing gate + pitch jitter",
    "windowonly172k": "8b label fixes + 21 ms window (more buzz by ear)",
    "window190k": "8c 8b + high-band critics (more buzz by ear)",
    "doosha-avg13500": "9 Doosha: student and HiFTNet fine-tuned together, average of 12500-13500",
    "doosha-avg13500-eq": "9b same, the matched EQ built in (best now)",
}
SKIP = {"tiny-voca", "kitten-nano-en-v0_2-fp16", "kokoro-int8-en-v0_19", "vits-piper-en_US-lessac-medium"}


def stages():
    found = sorted(p.name for p in MODELS.iterdir() if (p / "onnx" / "model.onnx").is_file() and p.name not in SKIP)
    base = [n for n in found if not n.endswith(("-int8", "-dft", "-pf"))]
    order = [n for n in STAGES if n in base] + [n for n in base if n not in STAGES]
    # NAME-int8 is the phone build. NAME-pf folders hold the old in-model pulse post-filter; the page does not use them.
    return [{"id": n, "label": STAGES.get(n, n), "int8": f"{n}-int8" in found} for n in order]


def sentences():
    rows = []
    for name in ("test.jsonl", "validation.jsonl"):
        for line in open(ROOT / "train" / name, encoding="utf-8"):
            r = json.loads(line)
            if (ROOT / "train" / r["audio"]).is_file():
                rows.append({"text": r["text"], "audio": r["audio"]})
    return rows


TEACHER = {r["text"]: r["audio"] for r in sentences()}
EQ = json.loads((Path(__file__).parent / "eq.json").read_text())
_sessions, _lock = {}, threading.Lock()


def session(name):
    with _lock:
        if name not in _sessions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            _sessions[name] = ort.InferenceSession(str(MODELS / name / "onnx" / "model.onnx"), options)
        return _sessions[name]


def equalize(wave):
    """The matched EQ (fit on validation sentences): gains over log frequency."""
    spectrum = np.fft.rfft(wave)
    hz = np.fft.rfftfreq(len(wave), 1 / SR)
    points = np.array(EQ)
    db = np.interp(np.log(np.clip(hz, points[0, 0], points[-1, 0])), np.log(points[:, 0]), points[:, 1])
    return np.fft.irfft(spectrum * 10 ** (db / 20), n=len(wave))


sys.path.insert(0, str(ROOT / "train"))
from cleanfloor import clean_floor   # noqa: E402


PAUSE_IDS = set(range(1, 3)) | set(range(5, 17))     # <bos>, <eos> and the punctuation marks of doosha.text


def soften_breaths(wave, durations, ids, depth=10.0, hop=256):
    """Turn down the frames of pause tokens (the breaths at commas, the lead-in and the tail) by
    ``depth`` dB, faded over about 40 ms. The durations come from the model, so the frames are known."""
    owner = np.repeat(np.arange(len(durations)), durations)
    pause = np.array([ids[i] in PAUSE_IDS for i in owner], dtype=float)
    if not len(pause):
        return wave
    kernel = np.hanning(9)[1:-1]
    pause = np.convolve(np.pad(pause, 3, mode="edge"), kernel / kernel.sum(), mode="valid")
    gain = 10 ** (-depth * pause / 20)
    centres = np.arange(len(gain)) * hop
    return wave * np.interp(np.arange(len(wave)), centres, gain)


def band(wave, keep):
    """Listening test of where a fault sits: keep only the part "low" (below 5 kHz) or "high"
    (above 5 kHz) of the spectrum, with a 500 Hz crossfade; anything else keeps all."""
    if keep not in ("low", "high"):
        return wave
    spectrum = np.fft.rfft(wave)
    hz = np.fft.rfftfreq(len(wave), 1 / SR)
    low = np.clip((5250 - hz) / 500, 0, 1)
    return np.fft.irfft(spectrum * (low if keep == "low" else 1 - low), n=len(wave))


def tone(wave, warmth, highs):
    """Warmth: a bell of ``warmth`` dB around 120 to 450 Hz. Highs: a shelf of ``highs`` dB that
    starts at 3 kHz and is full above 6 kHz. Both in the frequency domain, like the matched EQ."""
    spectrum = np.fft.rfft(wave)
    hz = np.fft.rfftfreq(len(wave), 1 / SR)
    octaves = np.log2(np.maximum(hz, 1) / 230)
    db = warmth * np.exp(-0.5 * (octaves / 0.6) ** 2)
    db += highs * np.clip(np.log2(np.maximum(hz, 1) / 3000), 0, 1)
    return np.fft.irfft(spectrum * 10 ** (db / 20), n=len(wave))


def synthesize(text, stage, int8, eq, pitch_range, speed, warmth=0.0, highs=0.0, clean=False, breaths=False):
    p = dizione.phonemize(text)
    one = lambda v: np.array([v], dtype=np.float32)
    name = stage + ("-int8" if int8 else "")
    wave, durations = session(name).run(None, {"tokens": np.array([p.ids], dtype=np.int64), "stress": np.array([p.stress], dtype=np.int64),
                                               "voice": np.array([0], dtype=np.int64), "speed": one(speed), "pitch_shift": one(0.0),
                                               "pitch_range": one(pitch_range)})
    wave, durations = wave[0], durations[0].astype(int)
    if breaths:
        wave = soften_breaths(wave, durations, list(p.ids))
    if eq:
        wave = equalize(wave)
    if warmth or highs:
        wave = tone(wave, warmth, highs)
    if clean:
        wave = clean_floor(wave, SR)
    return wave


def chunks(text, limit=240):
    """A long text as the sentences a player speaks one after the other (the model takes up to 512 tokens), with the
    splitting of `doosha.splitting` (no break after Dr. or inside a number). A sentence longer than `limit`
    characters splits at its commas."""
    out = []

    def add(piece):
        parts = shorter(piece) if len(piece) > limit else []
        if parts:
            for part in parts:
                add(part)
        else:
            out.append(piece)

    for sentence in split_sentences(finished(text)):
        add(sentence)
    return out


def synthesize_long(text, gap=0.3, **options):
    """Each chunk of the text through the model, a gap of silence between them. Returns the wave, the seconds the
    synthesis took in all, and the seconds until the first chunk was ready (the wait before the first word)."""
    waves, first, start = [], None, time.perf_counter()
    for chunk in chunks(text):
        waves.append(synthesize(chunk, **options))
        if first is None:
            first = time.perf_counter() - start
        waves.append(np.zeros(int(gap * SR), dtype=np.float32))
    return np.concatenate(waves[:-1]), time.perf_counter() - start, first, len(waves) // 2 + 1


def wav_bytes(wave):
    wave = wave * min(1.0, 0.95 / max(float(np.abs(wave).max()), 1e-9))
    buffer = io.BytesIO()
    sf.write(buffer, wave.astype(np.float32), SR, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self._send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/tests":
            return self._send(200, (Path(__file__).parent / "tests.json").read_bytes(), "application/json")
        if self.path == "/api/long":
            return self._send(200, (Path(__file__).parent / "long-texts.json").read_bytes(), "application/json")
        if self.path == "/api/options":
            body = json.dumps({"stages": stages(), "sentences": [r["text"] for r in sentences()]})
            return self._send(200, body.encode(), "application/json")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path == "/api/verdict":
            # The user's verdicts of the A/B tests, one JSON line each (git-ignored, read by the agent).
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            record = {k: str(q.get(k, ""))[:500] for k in ("round", "test", "better", "a", "b", "note")}
            record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(Path(__file__).parent / "verdicts.jsonl", "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            return self._send(200, b"saved", "text/plain")
        if self.path != "/api/say":
            return self._send(404, b"not found", "text/plain")
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text = q["text"].strip()
            if not text:
                raise ValueError("Type a sentence first.")
            if q.get("file"):
                # A pre-rendered clip of compare/samples/ (copy-synthesis by other vocoders).
                path = Path(__file__).parent / "samples" / Path(str(q["file"])).name
                if not path.is_file():
                    raise ValueError("That sample file is missing.")
                return self._send(200, path.read_bytes(), "audio/wav")
            if q["stage"] == "teacher":
                if text not in TEACHER:
                    raise ValueError("The teacher exists only for the listed sentences. Pick one from the list.")
                wave, sr = sf.read(ROOT / "train" / TEACHER[text], dtype="float32")
                if wave.ndim > 1:
                    wave = wave.mean(1)
            else:
                options = dict(stage=q["stage"], int8=bool(q.get("int8")), eq=bool(q.get("eq")),
                               pitch_range=float(q.get("pitch_range", 1.0)), speed=float(q.get("speed", 1.0)),
                               warmth=float(q.get("warmth", 0.0)), highs=float(q.get("highs", 0.0)),
                               clean=bool(q.get("clean")), breaths=bool(q.get("breaths")))
                if q.get("split"):
                    # A long text: the timing goes to the page in headers, the way a player would see it.
                    wave, seconds, first, count = synthesize_long(text, **options)
                    headers = [("X-Synth-Seconds", f"{seconds:.2f}"), ("X-First-Seconds", f"{first:.2f}"),
                               ("X-Audio-Seconds", f"{len(wave) / SR:.2f}"), ("X-Chunks", str(count))]
                    return self._send(200, wav_bytes(band(wave, q.get("band"))), "audio/wav", headers)
                wave = synthesize(text, **options)
            self._send(200, wav_bytes(band(wave, q.get("band"))), "audio/wav")
        except Exception as error:          # the page shows the message
            self._send(400, str(error).encode(), "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 48790
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
