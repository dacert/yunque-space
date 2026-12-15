---
title: yunque G2P
emoji: 🔨
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - dacert/yunque-g2p
short_description: Grapheme-to-phoneme for Spanish and English (IPA and Kokoro)
---

# yunque G2P demo

Try [yunque-g2p](https://github.com/dacert/yunque-g2p): grapheme-to-phoneme conversion for
Spanish (`es-ES`, `es-419`) and English (`en-US`), with canonical IPA output or output in the
phoneme notation of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

The page runs the [dacert/yunque-g2p](https://huggingface.co/dacert/yunque-g2p) ONNX model in the
browser with ONNX Runtime Web. `yunque.mjs` is a JavaScript port of the Python package's
inference and sentence assembly; `tests/parity.mjs` checks that it gives exactly the same output
as the Python package. The text must be normalised: write numbers, abbreviations and symbols out
in words.

## Files

| File | Content |
| --- | --- |
| `index.html` | The page |
| `yunque.mjs` | Inference (ONNX Runtime) and sentence assembly, ported from `yunque_g2p` |
| `data/` | Sentence-assembly tables, copied from the package |
| `tests/` | Parity test against outputs generated with the Python package (not part of the page) |

To run the parity test: `cd tests && npm install && node parity.mjs <onnx folder> <yunque-g2p repo>`.
