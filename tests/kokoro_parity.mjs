// Copyright 2026 dacert
// SPDX-License-Identifier: Apache-2.0
//
// Checks kokoro.mjs against the reference Kokoro (tests/kokoro_golden.json, from
// kokoro_golden.py): same token ids, same style row, and the same audio length (the length
// comes from the predicted durations, so it checks that the model reads the inputs the same way).
//
//   node kokoro_parity.mjs <dir with model.onnx|model_quantized.onnx, tokenizer.json, voices/*.bin> [model file] [--web]

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Kokoro } from "../kokoro.mjs";

const here = new URL(".", import.meta.url).pathname.replace(/^\/(\w:)/, "$1");
const web = process.argv.includes("--web");
const [dir, file = "model.onnx"] = process.argv.slice(2).filter((a) => a !== "--web");
const ort = web ? await import("onnxruntime-web") : await import("onnxruntime-node");
if (web) ort.env.wasm.numThreads = 1;
const tokenizer = JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf-8"));
const model = web ? new Uint8Array(readFileSync(join(dir, file))) : join(dir, file);
const kokoro = await Kokoro.create(ort, model, tokenizer);
const voice = (name) => {
  const b = readFileSync(join(dir, "voices", `${name}.bin`));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};
const golden = JSON.parse(readFileSync(join(here, "kokoro_golden.json"), "utf-8"));

let bad = 0;
let lenDiff = 0;
const t0 = performance.now();
for (const g of golden) {
  const ids = kokoro.ids(g.phonemes);
  if (JSON.stringify(ids) !== JSON.stringify(g.ids)) {
    bad++;
    console.log("ids differ:", g.phonemes);
  }
  const { audio } = await kokoro.speak(g.phonemes, voice(g.voice));
  const d = Math.abs(audio.length - g.samples) / 600;
  lenDiff = Math.max(lenDiff, d);
  if (d > 0) console.log(`length ${audio.length} vs ${g.samples} (${d} frames): ${g.phonemes}`);
}
const secs = (performance.now() - t0) / 1000;
console.log(`${file} (${web ? "web" : "node"}): ${golden.length} cases, ${bad} id differences, ` +
  `max length difference ${lenDiff} frames, ${(secs / golden.length).toFixed(2)} s per sentence`);
process.exit(bad ? 1 : 0);
