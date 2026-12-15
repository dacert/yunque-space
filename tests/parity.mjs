// Copyright 2026 dacert
// SPDX-License-Identifier: Apache-2.0
//
// Checks that the JavaScript port (yunque.mjs) gives exactly the Python package's output
// (tests/golden.json, written by make_golden.py), and that data/ matches the package's tables.
//
//   cd tests && npm install && node parity.mjs <onnx folder> [<yunque-g2p repo>] [--web]
//
// With --web it uses onnxruntime-web (the WebAssembly build the page uses) instead of
// onnxruntime-node.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Model, loadTables, phonemize } from "../yunque.mjs";

const here = new URL(".", import.meta.url).pathname.replace(/^\/(\w:)/, "$1");
const web = process.argv.includes("--web");
const [modelDir, pkgRepo] = process.argv.slice(2).filter((a) => a !== "--web");
const ort = web ? await import("onnxruntime-web") : await import("onnxruntime-node");
if (web) ort.env.wasm.numThreads = 1;
const read = (p) => readFileSync(p, "utf-8");

let failures = 0;
const fail = (msg) => {
  failures++;
  if (failures <= 20) console.log("DIFF", msg);
};

if (pkgRepo) {
  for (const f of ["overrides.tsv", "en_heteronyms.tsv", "es_atonic.txt"]) {
    const a = read(join(here, "..", "data", f)).replace(/\r\n/g, "\n");
    const b = read(join(pkgRepo, "src", "yunque_g2p", "data", f)).replace(/\r\n/g, "\n");
    if (a !== b) fail(`data/${f} differs from the package's copy`);
  }
}

const bytes = (f) => new Uint8Array(readFileSync(join(modelDir, f)));
const model = await Model.create(ort, {
  encoder: web ? bytes("encoder.onnx") : join(modelDir, "encoder.onnx"),
  decoder: web ? bytes("decoder.onnx") : join(modelDir, "decoder.onnx"),
  vocab: JSON.parse(read(join(modelDir, "vocab.json"))),
  config: JSON.parse(read(join(modelDir, "config.json"))),
});
const tables = loadTables(
  read(join(here, "..", "data", "overrides.tsv")),
  read(join(here, "..", "data", "en_heteronyms.tsv")),
  read(join(here, "..", "data", "es_atonic.txt")),
);
const golden = JSON.parse(read(join(here, "golden.json")));

let n = 0;
for (const g of golden.words) {
  for (let i = 0; i < g.words.length; i += 256) {
    const out = await model.words(g.words.slice(i, i + 256), g.dialect, g.fmt);
    out.forEach((o, k) => {
      n++;
      if (o !== g.out[i + k]) fail(`word ${g.words[i + k]} ${g.dialect} ${g.fmt}: ${o} != ${g.out[i + k]}`);
    });
  }
}
for (const g of golden.sentences) {
  n++;
  const { sentence } = await phonemize(model, tables, g.text, g.dialect, g.fmt);
  if (sentence !== g.out) fail(`${JSON.stringify(g.text)} ${g.dialect} ${g.fmt}:\n  js: ${sentence}\n  py: ${g.out}`);
}
console.log(`${web ? "onnxruntime-web" : "onnxruntime-node"}: ${n} cases, ${failures} differences`);
process.exit(failures ? 1 : 0);
