# Copyright 2026 dacert
# SPDX-License-Identifier: Apache-2.0
"""Writes tests/golden.json: what the Python package outputs, for the JavaScript port to match.

Run from the yunque repo's environment (it has yunque-g2p and the dataset):

    python ../yunque-space/tests/make_golden.py --model <onnx folder> --data <dataset.parquet>
"""

import argparse
import csv
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from yunque_g2p import G2P

HERE = Path(__file__).resolve().parent
EXTRA = [
    "", "...", "¡Hola!", "«Comillas» y (paréntesis).", "Don't stop, I can't!", "x", "Ñandú y pingüino",
    "Texas, Oaxaca y México.", "The the the.", "I read; you read? They read yesterday.",
    "Supercalifragilisticexpialidocious antidisestablishmentarianism", "123 casas", "jazz rock blues",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sentences", required=True, help="scripts/kokoro/sentences.tsv")
    ap.add_argument("--cv-es", required=True)
    ap.add_argument("--cv-en", required=True)
    ap.add_argument("--n-sentences", type=int, default=300)
    ap.add_argument("--n-words", type=int, default=1500)
    args = ap.parse_args()
    g2p = G2P.load(args.model)
    rng = random.Random(0)

    texts = {"es": [], "en": []}
    for r in csv.DictReader(open(args.sentences, encoding="utf-8"), delimiter="\t"):
        texts[r["lang"]].append(r["text"])
    for lang, path in (("es", args.cv_es), ("en", args.cv_en)):
        lines = [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]
        lines = [ln for ln in lines if 3 <= len(ln.split()) <= 25]
        texts[lang] += rng.sample(lines, args.n_sentences)
    sentences = []
    for lang, dialects in (("es", ["es-ES", "es-419"]), ("en", ["en-US"])):
        for text in texts[lang] + EXTRA:
            for d in dialects:
                for f in ("kokoro", "ipa"):
                    sentences.append({"text": text, "dialect": d, "fmt": f,
                                      "out": g2p.phonemize(text, dialect=d, fmt=f)})

    rows = pq.read_table(args.data, columns=["word", "dialect", "split"]).to_pylist()
    words = []
    for d in ("es-ES", "es-419", "en-US"):
        ws = sorted({r["word"] for r in rows if r["dialect"] == d and r["split"] in ("test", "test_oov")})
        ws = rng.sample(ws, args.n_words)
        for f in ("kokoro", "ipa"):
            words.append({"dialect": d, "fmt": f, "words": ws, "out": g2p.words(ws, d, f)})

    out = HERE / "golden.json"
    out.write_text(json.dumps({"sentences": sentences, "words": words}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(sentences)} sentences, {sum(len(w['words']) for w in words)} words → {out}")


if __name__ == "__main__":
    main()
