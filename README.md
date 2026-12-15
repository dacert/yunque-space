---
title: yunque G2P + Kokoro
emoji: 🔨
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
models:
  - dacert/yunque-g2p
  - onnx-community/Kokoro-82M-v1.0-ONNX
short_description: Spanish and English G2P, then Kokoro speech, in the browser
---

# yunque G2P demo

Try [yunque-g2p](https://github.com/dacert/yunque-g2p): grapheme-to-phoneme conversion for
Spanish (`es-ES`, `es-419`) and English (`en-US`), with canonical IPA output or output in the
phoneme notation of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

The page has two steps, each shown on its own:

1. **Text → phonemes** with the [dacert/yunque-g2p](https://huggingface.co/dacert/yunque-g2p)
   ONNX model.
2. **Phonemes → speech** with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (its
   [ONNX export](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)). The phonemes are
   editable, so you can tell a G2P error from a synthesis one. No other phonemiser is used.

Both models run in the browser with ONNX Runtime Web; Kokoro is only downloaded when you first
press *Speak*. The text must be normalised: write numbers, abbreviations and symbols out in
words.

## Files

| File | Content |
| --- | --- |
| `index.html` | The page |
| `yunque.mjs` | Inference (ONNX Runtime) and sentence assembly, ported from `yunque_g2p` |
| `kokoro.mjs` | Kokoro synthesis from phonemes, following the reference `kokoro` package |
| `data/` | Sentence-assembly tables, copied from the package |
| `tests/` | Parity tests (not part of the page) |

Parity tests (`cd tests && npm install`; add `--web` to use onnxruntime-web):

- `node parity.mjs <yunque onnx folder> <yunque-g2p repo>`: `yunque.mjs` against the Python
  package (`golden.json`, from `make_golden.py`). 0 differences in 11,034 cases.
- `node kokoro_parity.mjs <Kokoro ONNX folder> [model.onnx|model_quantized.onnx]`: `kokoro.mjs`
  against the reference PyTorch Kokoro (`kokoro_golden.json`, from `kokoro_golden.py`): same token
  ids, style row and audio length (exact with `model.onnx`; the 8-bit model differs by at most
  4 frames, ~0.1 s).
