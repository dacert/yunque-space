// Copyright 2026 dacert
// SPDX-License-Identifier: Apache-2.0
//
// JavaScript port of the yunque-g2p package (https://github.com/dacert/yunque-g2p): ONNX inference
// with onnxruntime (web or node) and sentence assembly. It must give exactly the same output as
// the Python package; tests/parity.mjs checks it against outputs generated in Python.

const SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"];

// --- Model -------------------------------------------------------------------------------------

export class Model {
  /**
   * @param ort onnxruntime module (onnxruntime-web or onnxruntime-node)
   * @param files {encoder, decoder: ArrayBuffer|Uint8Array|string, vocab, config: object}
   */
  static async create(ort, files) {
    const m = new Model();
    m.ort = ort;
    const { vocab, config } = files;
    m.dialects = config.dialects;
    m.formats = config.formats;
    m.maxSrc = config.max_src;
    m.maxTgt = config.max_tgt;
    m.cache = [config.cache.layers, config.cache.heads, config.cache.head_dim];
    m.input = vocab.input;
    m.output = vocab.output;
    m.inIndex = new Map(vocab.input.map((t, i) => [t, i]));
    const outIndex = new Map(vocab.output.map((t, i) => [t, i]));
    m.bos = outIndex.get("<bos>");
    m.eos = outIndex.get("<eos>");
    m.special = new Set(SPECIAL.map((t) => outIndex.get(t)));
    m.allowed = {};
    for (const [key, tokens] of Object.entries(vocab.allowed)) {
      const mask = new Uint8Array(vocab.output.length);
      for (const t of tokens) mask[outIndex.get(t)] = 1;
      mask[m.eos] = 1;
      m.allowed[key] = mask;
    }
    m.enc = await ort.InferenceSession.create(files.encoder);
    m.dec = await ort.InferenceSession.create(files.decoder);
    return m;
  }

  encode(word, dialect, fmt) {
    const unk = this.inIndex.get("<unk>");
    const ids = [this.inIndex.get(`<${dialect}>`), this.inIndex.get(`<${fmt}>`)];
    for (const ch of word) ids.push(this.inIndex.has(ch) ? this.inIndex.get(ch) : unk);
    ids.push(this.inIndex.get("<eos>"));
    return ids;
  }

  check(dialect, fmt) {
    if (!this.dialects.includes(dialect)) throw new Error(`unsupported dialect: ${dialect}`);
    if (!this.formats.includes(fmt)) throw new Error(`unsupported format: ${fmt}`);
  }

  /** Pronunciation of each word (lowercased), in one batch. */
  async words(words, dialect, fmt = "kokoro") {
    this.check(dialect, fmt);
    if (!words.length) return [];
    const T = this.ort.Tensor;
    // Words longer than the model allows are truncated (tags and <eos> take 3 positions).
    const seqs = words.map((w) =>
      this.encode(Array.from(w.toLowerCase()).slice(0, this.maxSrc - 3).join(""), dialect, fmt),
    );
    const b = seqs.length;
    const s = Math.max(...seqs.map((x) => x.length));
    const src = new BigInt64Array(b * s);
    seqs.forEach((seq, i) => seq.forEach((id, j) => (src[i * s + j] = BigInt(id))));
    const enc = await this.enc.run({ src: new T("int64", src, [b, s]) });
    const [layers, heads, headDim] = this.cache;
    let selfK = new T("float32", new Float32Array(0), [layers, b, heads, 0, headDim]);
    let selfV = selfK;
    const allowed = this.allowed[`${dialect}|${fmt}`];
    const nOut = this.output.length;
    const token = new BigInt64Array(b).fill(BigInt(this.bos));
    const done = new Uint8Array(b);
    const out = Array.from({ length: b }, () => []);
    for (let step = 0; step < this.maxTgt - 1; step++) {
      const res = await this.dec.run({
        token: new T("int64", token, [b, 1]),
        step: new T("int64", BigInt64Array.from([BigInt(step)]), []),
        self_k: selfK,
        self_v: selfV,
        cross_k: enc.cross_k,
        cross_v: enc.cross_v,
        src_bias: enc.src_bias,
      });
      selfK = res.new_self_k;
      selfV = res.new_self_v;
      const logits = res.logits.data;
      for (let i = 0; i < b; i++) {
        let best = -1;
        let bestV = -Infinity;
        for (let t = 0; t < nOut; t++) {
          if (!allowed[t] || (step === 0 && t === this.eos)) continue; // at least one symbol
          const v = logits[i * nOut + t];
          if (v > bestV) {
            bestV = v;
            best = t;
          }
        }
        if (!done[i]) out[i].push(best);
        if (best === this.eos) done[i] = 1;
        token[i] = BigInt(best);
      }
      if (done.every((x) => x)) break;
    }
    return out.map((ids) => this.decode(ids));
  }

  decode(ids) {
    let s = "";
    for (const i of ids) {
      if (i === this.eos) break;
      if (!this.special.has(i)) s += this.output[i];
    }
    return s;
  }
}

// --- Sentence assembly (port of yunque_g2p/sentence.py) -----------------------------------------

const TOKEN = /[\p{L}\p{Nl}\p{No}]+(?:'[\p{L}\p{Nl}\p{No}]+)*|[.,;:!?…—"()“”]/gu;
const PUNCT = new Set([".", ",", ";", ":", "!", "?", "…", "—", '"', "(", ")", "“", "”"]);
const STRESS = new Set(["ˈ", "ˌ"]);

const ES_APPROX = { b: "β", d: "ð", ɡ: "ɣ" };
const ES_NASALS = new Set([..."mnɲŋ"]);
const ES_FUNC_SKIP = new Set(["un", "una", "unos", "unas"]);
const ES_NUCLEI = new Set([..."aeiouɛIAWOYQ"]);
const EN_VOWELS = new Set([..."AIWYOæɑɔəɛɜɪʊʌiuᵻᵊa"]);
const words_ = (s) => new Set(s.trim().split(/\s+/));
const EN_UNSTRESSED = words_(`
  the a an and of to for or but at from as than that can have has had was were are do does
  must shall them her his him us some your
  in on by with into onto upon is am be been being will would could should may might
  it its my our their me you he she we they i nor if so`);
const EN_PRONOUNS = words_("i you he she we they me");
const EN_VERB_BEFORE = words_(`
  to will would can could shall should may might must do does did don't doesn't didn't won't
  can't couldn't wouldn't shouldn't i you we they he she please let's also always never often`);
const EN_NOUN_BEFORE = words_(`
  the a an this that these those my your his her its our their every each no any some new old
  first last one world`);
const EN_PERFECT = words_("have has had having");
const EN_ADJ_BEFORE = words_("is are was were be been being am very so too quite more most");
const EN_PAST_MARKERS = words_("yesterday ago last earlier already once was were");
export const DEFAULT_DIALECT = { es: "es-ES", en: "en-US" };

/** Parses the package's data tables (overrides.tsv, en_heteronyms.tsv, es_atonic.txt). */
export function loadTables(overridesTsv, heteronymsTsv, atonicTxt) {
  const overrides = new Map();
  for (const line of overridesTsv.split(/\r?\n/)) {
    if (!line || line.startsWith("#") || line.startsWith("lang\t")) continue;
    const [lang, dialect, word, ipa, kok] = line.split("\t");
    overrides.set(`${lang}|${dialect}|${word}`, [ipa, kok]);
  }
  const heteronyms = { kokoro: new Map(), ipa: new Map() };
  for (const line of heteronymsTsv.split(/\r?\n/).slice(1)) {
    if (!line) continue;
    const [word, kind, a, b, ia, ib] = line.split("\t");
    heteronyms.kokoro.set(word, [kind, a, b]);
    heteronyms.ipa.set(word, [kind, ia, ib]);
  }
  const atonic = new Set(
    atonicTxt
      .split(/\r?\n/)
      .map((w) => w.trim())
      .filter((w) => w && !w.startsWith("#")),
  );
  return { overrides, heteronyms, atonic };
}

export function tokenize(text) {
  return text.match(TOKEN) || [];
}

export function wordsOf(tokens) {
  return tokens.filter((t) => !PUNCT.has(t));
}

function firstPhone(p) {
  for (let k = 0; k < p.length; k++) if (!STRESS.has(p[k])) return [k, p[k]];
  return [-1, ""];
}

function firstVowel(p) {
  for (let k = 0; k < p.length; k++) if (EN_VOWELS.has(p[k])) return [k, p[k]];
  return [-1, ""];
}

const stripStress = (p) => p.replaceAll("ˈ", "").replaceAll("ˌ", "");

function override(tables, lang, dialect, word) {
  const w = word.toLowerCase();
  return tables.overrides.get(`${lang}|${dialect}|${w}`) || tables.overrides.get(`${lang}|*|${w}`);
}

function enHeteronym(tables, i, words, pron, fmt) {
  const w = words[i].toLowerCase();
  const entry = tables.heteronyms[fmt === "kokoro" ? "kokoro" : "ipa"].get(w);
  if (!entry) return pron;
  const [kind, a, b] = entry;
  const prev = i ? words[i - 1].toLowerCase() : "";
  if (kind === "present/past") {
    if (EN_PERFECT.has(prev)) return b;
    if (EN_VERB_BEFORE.has(prev) && !EN_PRONOUNS.has(prev)) return a;
    if (words.some((x) => EN_PAST_MARKERS.has(x.toLowerCase()))) return b;
    return pron;
  }
  if (kind === "verb/adj" && EN_ADJ_BEFORE.has(prev)) return b;
  if (EN_VERB_BEFORE.has(prev)) return kind === "noun/verb" ? b : a;
  if (EN_NOUN_BEFORE.has(prev) || (kind === "verb/metal" && prev === "of")) {
    return kind === "noun/verb" ? a : b;
  }
  return pron;
}

function esFunctionWord(tables, word, pron) {
  const w = word.toLowerCase();
  if (!tables.atonic.has(w) || ES_FUNC_SKIP.has(w)) return pron;
  const bare = stripStress(pron).replaceAll("ɛ", "e");
  const nuclei = [];
  for (let k = 0; k < bare.length; k++) if (ES_NUCLEI.has(bare[k])) nuclei.push(k);
  if (nuclei.length < 2) return bare;
  const accented = [..."áéíóú"].some((ch) => w.includes(ch));
  const llana = !accented && "aeiouns".includes(w[w.length - 1]);
  const k = llana ? nuclei[nuclei.length - 2] : nuclei[nuclei.length - 1];
  return bare.slice(0, k) + "ˌ" + bare.slice(k);
}

function esPair(prev, cur) {
  const [k, first] = firstPhone(cur);
  const last = prev ? prev[prev.length - 1] : "";
  if (last === "n") {
    if (first === "p" || first === "b" || first === "m") prev = prev.slice(0, -1) + "m";
    else if (first === "ɡ") prev = prev.slice(0, -1) + "ŋ";
  }
  if (Object.hasOwn(ES_APPROX, first) && last && !ES_NASALS.has(last)) {
    cur = cur.slice(0, k) + ES_APPROX[first] + cur.slice(k + 1);
  }
  return [prev, cur];
}

function enWord(word, pron, nextPron) {
  const w = word.toLowerCase();
  if (w === "the") {
    const [, nxt] = firstPhone(nextPron || "");
    return EN_VOWELS.has(nxt) ? "ði" : "ðə";
  }
  if (EN_UNSTRESSED.has(w)) {
    const bare = stripStress(pron);
    if (EN_PRONOUNS.has(w)) {
      const [k] = firstVowel(bare);
      return k >= 0 ? bare.slice(0, k) + "ˌ" + bare.slice(k) : bare;
    }
    return bare;
  }
  return pron;
}

function join(tokens, prons) {
  const out = [];
  let i = 0;
  for (const t of tokens) {
    if (PUNCT.has(t)) {
      if (out.length) out[out.length - 1] += t;
      else out.push(t);
    } else out.push(prons[i++]);
  }
  return out.join(" ");
}

/** Joins the sentence: `prons` is the pronunciation of each word in `tokens`, in `fmt`. */
export function assemble(tables, tokens, prons, lang, dialect, fmt = "kokoro") {
  dialect = dialect || DEFAULT_DIALECT[lang];
  const words = wordsOf(tokens);
  if (words.length !== prons.length) throw new Error("one pronunciation per word is required");
  const col = fmt === "kokoro" ? 1 : 0;
  prons = words.map((w, i) => {
    const o = override(tables, lang, dialect, w);
    return o ? o[col] : prons[i];
  });
  if (fmt !== "kokoro") {
    if (lang === "en") prons = prons.map((p, i) => enHeteronym(tables, i, words, p, fmt));
    return join(tokens, prons);
  }
  const pauseBefore = [];
  let seenPunct = true;
  for (const t of tokens) {
    if (PUNCT.has(t)) seenPunct = true;
    else {
      pauseBefore.push(seenPunct);
      seenPunct = false;
    }
  }
  if (lang === "es") {
    prons = prons.map((p, i) => esFunctionWord(tables, words[i], p));
    for (let i = 1; i < prons.length; i++) {
      if (!pauseBefore[i]) [prons[i - 1], prons[i]] = esPair(prons[i - 1], prons[i]);
    }
  } else if (lang === "en") {
    prons = prons.map((p, i) => enHeteronym(tables, i, words, p, "kokoro"));
    prons = prons.map((p, i) => enWord(words[i], p, i + 1 < prons.length ? prons[i + 1] : null));
  }
  return join(tokens, prons);
}

/** Model plus sentence assembly, like `yunque_g2p.G2P.phonemize`. */
export async function phonemize(model, tables, text, dialect, fmt = "kokoro") {
  const lang = dialect.split("-")[0];
  const tokens = tokenize(text);
  const words = wordsOf(tokens);
  const prons = await model.words(words, dialect, fmt);
  return { sentence: assemble(tables, tokens, prons, lang, dialect, fmt), words, prons };
}
