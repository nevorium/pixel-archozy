/**
 * AudioWorklet: ubah audio mikrofon apa pun sample rate-nya
 * menjadi PCM16 mono 16 kHz (format yang dipakai Whisper).
 * Dikirim per 100 ms agar hemat bandwidth dan latensi tetap kecil.
 */
class PCM16Worklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // biasanya 48000/16000 = 3
    this.chunk = new Float32Array(1600); // 100 ms @16 kHz
    this.fill = 0;
    this.phase = 0;
    this.acc = 0;
    this.accN = 0;
    this.silence = 0;
  }

  _emit() {
    const out = new Int16Array(this.fill);
    for (let i = 0; i < this.fill; i++) {
      let s = this.chunk[i];
      if (s > 1) s = 1;
      if (s < -1) s = -1;
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    this.port.postMessage(out.buffer, [out.buffer]);
    this.fill = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch = input[0];
    if (!ch) return true;
    const n = ch.length;
    let i = 0;
    while (i < n) {
      const need = this.ratio - this.phase;
      const take = Math.min(need, n - i);
      for (let k = 0; k < take; k++) this.acc += ch[i + k];
      this.accN += take;
      this.phase += take;
      i += take;
      if (this.phase >= this.ratio - 1e-9) {
        this.chunk[this.fill++] = this.acc / Math.max(1, this.accN);
        this.acc = 0;
        this.accN = 0;
        this.phase = 0;
        if (this.fill >= this.chunk.length) this._emit();
      }
    }
    return true;
  }
}

registerProcessor('pcm16', PCM16Worklet);
