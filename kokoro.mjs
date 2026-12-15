// Copyright 2026 dacert
// SPDX-License-Identifier: Apache-2.0
//
// Kokoro-82M speech synthesis from phonemes, with onnxruntime (web or node) and the ONNX export
// onnx-community/Kokoro-82M-v1.0-ONNX (Apache-2.0). It takes phonemes in Kokoro notation (the
// output of yunque) and does no phonemisation of its own: no espeak-ng or misaki is involved.
//
// It follows the reference implementation (hexgrad's `kokoro` package, KPipeline.infer):
//   input_ids = [0, ids of the known phoneme symbols…, 0]
//   style     = voice[len(phonemes) - 1]   (a 256-value row of the voice table)
//   speed     = 1.0 by default
// and returns 24 kHz mono audio.

export const SAMPLE_RATE = 24000;
export const MAX_PHONEMES = 510;
const STYLE_DIM = 256;

export class Kokoro {
  /**
   * @param ort onnxruntime module
   * @param model ArrayBuffer|Uint8Array|string: the ONNX file
   * @param tokenizer the model repo's tokenizer.json (parsed)
   */
  static async create(ort, model, tokenizer) {
    const k = new Kokoro();
    k.ort = ort;
    k.vocab = new Map(Object.entries(tokenizer.model.vocab).filter(([sym]) => sym !== "$"));
    k.session = await ort.InferenceSession.create(model);
    return k;
  }

  /** Token ids for a phoneme string (unknown symbols are dropped, as in the reference). */
  ids(phonemes) {
    const out = [];
    for (const ch of phonemes) if (this.vocab.has(ch)) out.push(this.vocab.get(ch));
    return out;
  }

  /**
   * @param phonemes Kokoro-notation phonemes (e.g. from yunque)
   * @param voice Float32Array with the voice table (rows of 256 values)
   * @returns {audio: Float32Array, ids: number[]}
   */
  async speak(phonemes, voice, speed = 1) {
    const n = Array.from(phonemes).length;
    if (!n) throw new Error("no phonemes");
    if (n > MAX_PHONEMES) throw new Error(`too many phonemes: ${n} (max ${MAX_PHONEMES})`);
    const ids = this.ids(phonemes);
    const T = this.ort.Tensor;
    const inputIds = BigInt64Array.from([0, ...ids, 0].map(BigInt));
    const rows = voice.length / STYLE_DIM;
    const row = Math.min(n - 1, rows - 1);
    const style = voice.slice(row * STYLE_DIM, (row + 1) * STYLE_DIM);
    const res = await this.session.run({
      input_ids: new T("int64", inputIds, [1, inputIds.length]),
      style: new T("float32", style, [1, STYLE_DIM]),
      speed: new T("float32", Float32Array.from([speed]), [1]),
    });
    return { audio: res.waveform.data, ids };
  }
}

/** 16-bit PCM WAV file for a mono Float32 signal. */
export function toWav(samples, sampleRate = SAMPLE_RATE) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, 36 + samples.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}
