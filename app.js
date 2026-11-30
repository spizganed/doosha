// The page: loads the voice on request, speaks a text sentence by sentence, moves the ghost with the loudness,
// and lists the audio samples. The model and the text front end run in worker.js.
const $ = (id) => document.getElementById(id);

// Dark is the default. The choice of the reader is kept in the browser.
function theme(name) {
  if (name === "light") document.documentElement.dataset.theme = "light"; else delete document.documentElement.dataset.theme;
  $("theme").textContent = name === "light" ? "Dark" : "Light";
  document.querySelector('meta[name="theme-color"]').content = name === "light" ? "#fbf4f7" : "#1a1319";
  try { localStorage.setItem("theme", name); } catch (e) {}
}
theme(document.documentElement.dataset.theme === "light" ? "light" : "dark");
$("theme").addEventListener("click", () => theme(document.documentElement.dataset.theme === "light" ? "dark" : "light"));
const demo = $("demo"), speak = $("speak"), stop = $("stop"), bar = $("bar"), statusLine = $("status");
const worker = new Worker("worker.js");
let ready = false, loading = null, nextId = 0, activeId = 0, player = null, context = null, analyser = null, meter = 0;

function state(name) {
  demo.dataset.state = name;
  speak.disabled = name === "loading" || name === "speaking";
  stop.hidden = name !== "speaking";
  speak.textContent = name === "speaking" ? "Speaking…" : name === "loading" ? "Loading…" : ready ? "Speak" : "Load the voice and speak";
}
function say(text, progress) {
  statusLine.textContent = text + (progress == null ? "" : ` ${Math.round(progress * 100)} %`);
  bar.hidden = progress == null; if (progress != null) bar.value = progress;
}

// The ghost: the loudness of what plays sets --voice (0 to 1).
function watch() {
  const data = new Uint8Array(analyser.fftSize);
  const tick = () => {
    analyser.getByteTimeDomainData(data);
    let sum = 0; for (const v of data) sum += ((v - 128) / 128) ** 2;
    const level = Math.min(1, Math.sqrt(sum / data.length) * 5);
    meter += (level - meter) * 0.3;
    document.documentElement.style.setProperty("--voice", meter.toFixed(3));
    requestAnimationFrame(tick);
  };
  tick();
}
function audioStart() {
  if (context) return;
  context = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
  analyser = context.createAnalyser(); analyser.fftSize = 1024; analyser.connect(context.destination);
  player = livePlayer(context, () => { if (!player.playing && demo.dataset.state === "speaking" && done) finish(); }, analyser);
  watch();
}

let done = false, lastClip = null;
function finish() { state("ready"); }

function wav(samples, rate) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); out.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt ");
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  text(36, "data"); out.setUint32(40, samples.length * 2, true);
  samples.forEach((v, i) => out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 32767, true));
  return new Blob([out], { type: "audio/wav" });
}

worker.onmessage = ({ data }) => {
  if (data.type === "status") say(data.text, data.progress);
  else if (data.type === "ready") { ready = true; loading && loading.resolve(); }
  else if (data.type === "sentence" && data.id === activeId) {
    player.add(data.audio, data.sampleRate);
    say(`Sentence ${data.index + 1} of ${data.total}`);
  } else if (data.type === "done" && data.id === activeId) {
    done = true;
    const seconds = data.audio.length / data.sampleRate, took = data.totalTime / 1000;
    $("result").hidden = false;
    $("result").textContent = `${seconds.toFixed(1)} s of speech made in ${took.toFixed(1)} s on this device: ${(seconds / took).toFixed(1)} times real time.`;
    if (lastClip) URL.revokeObjectURL(lastClip);
    lastClip = URL.createObjectURL(wav(data.audio, data.sampleRate));
    $("download").href = lastClip; $("download").hidden = false;
    say("");
    if (!player.end()) finish();
    else if (!player.playing) finish();
  } else if (data.type === "error") {
    if (loading) loading.reject(new Error(data.message));
    else { state(ready ? "ready" : "error"); say(data.plain ? data.message : "Something went wrong: " + data.message); bar.hidden = true; }
  }
};

function load() {
  if (ready) return Promise.resolve();
  if (!loading) {
    loading = {}; loading.promise = new Promise((resolve, reject) => { loading.resolve = resolve; loading.reject = reject; });
    worker.postMessage({ type: "load" });
  }
  return loading.promise;
}

speak.addEventListener("click", async () => {
  const text = $("text").value.trim();
  if (!text) { say("Type a text first."); return; }
  audioStart();
  await context.resume();
  try {
    if (!ready) { state("loading"); await load(); say("The voice is ready."); }
  } catch (error) {
    loading = null; state("error"); bar.hidden = true;
    say("The voice could not load: " + error.message + ". Reload the page to try again.");
    return;
  }
  state("speaking"); done = false; $("result").hidden = true; $("download").hidden = true;
  activeId = ++nextId; player.begin();
  worker.postMessage({ type: "speak", id: activeId, text, voice: 0, speed: 1 });
});
stop.addEventListener("click", () => { player.stop(); activeId = 0; say("Stopped."); state("ready"); });

// Longer texts and the audio samples come from samples/samples.json.
fetch("samples/samples.json").then((r) => r.json()).then((samples) => {
  for (const item of samples.long) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = item.title;
    b.addEventListener("click", () => { $("text").value = item.text; $("text").focus(); });
    $("presets").append(b);
  }
  for (const pair of samples.pairs) {
    const figure = document.createElement("figure");
    figure.innerHTML = `<figcaption></figcaption>
      <div class="row"><span>Teacher</span><audio controls preload="none"></audio></div>
      <div class="row"><span>Doosha</span><audio controls preload="none"></audio></div>`;
    figure.querySelector("figcaption").textContent = pair.text;
    const players = figure.querySelectorAll("audio");
    players[0].src = "samples/" + pair.teacher; players[1].src = "samples/" + pair.doosha;
    $("pairs").append(figure);
  }
  for (const item of samples.long) {
    const details = document.createElement("details");
    details.innerHTML = `<summary></summary><audio controls preload="none"></audio><p></p>`;
    details.querySelector("summary").textContent = `${item.title}, ${Math.round(item.seconds)} s`;
    details.querySelector("audio").src = "samples/" + item.file;
    details.querySelector("p").textContent = item.text;
    $("longs").append(details);
  }
  // One sample at a time.
  document.addEventListener("play", (event) => { document.querySelectorAll("audio").forEach((a) => { if (a !== event.target) a.pause(); }); }, true);
}).catch(() => {});
state("idle");
