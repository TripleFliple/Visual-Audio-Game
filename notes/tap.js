// Passes the sound straight from the audio thread to the note worker, stamped with its time.
registerProcessor('note-tap', class extends AudioWorkletProcessor {
  constructor() {
    super(); this.b = new Float32Array(1024); this.n = 0; this.out = null;
    this.port.onmessage = (e) => { this.out = e.data.port; };
  }
  process(inputs) {
    const x = inputs[0][0];
    if (x) this.b.set(x, this.n); else this.b.fill(0, this.n, this.n + 128);
    this.n += 128;
    if (this.n === 1024) {
      if (this.out) this.out.postMessage({ x: this.b, end: currentTime + 128 / sampleRate });
      this.n = 0;
    }
    return true;
  }
});
