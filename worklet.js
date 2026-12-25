// Real-time 48 kHz PCM streaming AudioWorkletProcessor for Doosha.
class DooshaPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.queued = 0;
    this.cur = null;
    this.off = 0;
    this.playing = false;
    this.done = false;
    this.prebuf = 2 * 3840; // 160 ms (two 80 ms frames) before starting playback

    this.port.onmessage = ({ data }) => {
      if (data.type === 'chunk') {
        this.queue.push(data.pcm);
        this.queued += data.pcm.length;
        if (!this.playing && this.queued >= this.prebuf) this.playing = true;
      } else if (data.type === 'done') {
        this.done = true;
        if (!this.playing && this.queued > 0) this.playing = true;
        if (!this.queued && !this.cur) this.port.postMessage({ type: 'ended' });
      } else if (data.type === 'stop') {
        this.queue.length = 0;
        this.queued = 0;
        this.cur = null;
        this.off = 0;
        this.playing = false;
        this.done = false;
      }
    };
  }

  process(_, outputs) {
    const out = outputs[0][0];
    if (!this.playing) { out.fill(0); return true; }

    let i = 0;
    while (i < out.length) {
      if (!this.cur || this.off >= this.cur.length) {
        if (!this.queue.length) {
          out.fill(0, i);
          if (this.done) {
            this.playing = false;
            this.done = false;
            this.cur = null;
            this.port.postMessage({ type: 'ended' });
          }
          return true;
        }
        this.cur = this.queue.shift();
        this.off = 0;
      }
      const take = Math.min(out.length - i, this.cur.length - this.off);
      for (let k = 0; k < take; k++) out[i + k] = this.cur[this.off + k] * (1 / 32768);
      this.off += take;
      this.queued -= take;
      i += take;
    }
    return true;
  }
}

registerProcessor('doosha-player', DooshaPlayer);
