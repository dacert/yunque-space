# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0
"""Writes tests/kokoro_golden.json: what the reference Kokoro (hexgrad's `kokoro`, PyTorch) does
with yunque's phonemes, for kokoro.mjs to match: token ids, style row and audio length.

Run with an environment that has `kokoro` and its weights, e.g. yunque's examples/kokoro:

    python tests/kokoro_golden.py --weights <dir with config.json, kokoro-v1_0.pth, voices/>
"""

import argparse
import json
from pathlib import Path

import torch
from kokoro import KModel

HERE = Path(__file__).resolve().parent
VOICES = {"es": "ef_dora", "en": "af_heart"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=12, help="sentences per language")
    args = ap.parse_args()
    w = Path(args.weights)
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(w / "config.json"),
                   model=str(w / "kokoro-v1_0.pth")).eval()
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    picked = {"es": [], "en": []}
    for s in golden["sentences"]:
        lang = s["dialect"][:2]
        if s["fmt"] == "kokoro" and s["out"] and len(picked[lang]) < args.n and s["dialect"] != "es-419":
            picked[lang].append(s["out"])
    cases = []
    for lang, phs in picked.items():
        pack = torch.load(w / "voices" / f"{VOICES[lang]}.pt", weights_only=True)
        for ps in phs:
            ids = [i for i in (model.vocab.get(p) for p in ps) if i is not None]
            ref_s = pack[len(ps) - 1]
            torch.manual_seed(0)
            with torch.no_grad():
                out = model(ps, ref_s, 1.0, return_output=True)
            cases.append({"phonemes": ps, "voice": VOICES[lang], "ids": ids, "style_row": len(ps) - 1,
                          "frames": int(out.pred_dur.sum()), "samples": int(out.audio.shape[-1])})
    (HERE / "kokoro_golden.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(cases)} cases → {HERE / 'kokoro_golden.json'}")


if __name__ == "__main__":
    main()
