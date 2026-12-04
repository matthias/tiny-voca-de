// German text front end of tiny-voca-de in JavaScript: a line-by-line port of tiny_voca.text (normalize_text,
// chunks, parse_espeak, canonical, tokenize), tiny_voca.text_de (normalize_de) and the sentence splitting of
// tiny_voca.infer (sentences, finished, shorter). eSpeak NG itself runs in espeak.js; this file has no I/O.
// Python's \b and \w are Unicode-aware, JavaScript's are not, so they are spelled out with \p{L}\p{N}_.

const W = "[\\p{L}\\p{N}_]";
const B = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`;           // Python's Unicode \b
const re = (source, flags = "") => new RegExp(source.replaceAll("\\b", B), "u" + flags);

// --- tiny_voca.text_de.normalize_de ------------------------------------------------------------------------------

const ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn",
  "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"];
const TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"];

export function cardinal(n) {
  if (n < 0) return "minus " + cardinal(-n);
  if (n < 20) return ONES[n];
  if (n < 100) {
    const ones = n % 10, tens = Math.floor(n / 10);
    return (ones ? (ones === 1 ? "ein" : ONES[ones]) + "und" : "") + TENS[tens];
  }
  if (n < 1000) {
    const hundreds = Math.floor(n / 100), rest = n % 100;
    return (hundreds === 1 ? "ein" : ONES[hundreds]) + "hundert" + (rest ? cardinal(rest) : "");
  }
  if (n < 1_000_000) {
    const thousands = Math.floor(n / 1000), rest = n % 1000;
    return (thousands === 1 ? "ein" : cardinal(thousands)) + "tausend" + (rest ? cardinal(rest) : "");
  }
  return String(n);
}

export function ordinal(n, ending = "ten") {
  const words = cardinal(n);
  const irregular = [["eins", "ers"], ["drei", "drit"], ["sieben", "sieb"], ["acht", "ach"]];
  for (const [tail, stem] of irregular) {
    if (n % 100 < 20 && words.endsWith(tail)) return words.slice(0, -tail.length) + stem + ending;
  }
  if (n % 100 < 20 && n % 100 !== 0) return words + ending;
  return words + "s" + ending;
}

const MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
  "November", "Dezember", "Jan", "Feb", "Mär", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Okt", "Nov", "Dez"];
const MONTH_NAMES = MONTHS.slice(0, 12);

const ABBREVIATIONS = [
  ["z. B.", "zum Beispiel"], ["z.B.", "zum Beispiel"], ["d. h.", "das heißt"], ["d.h.", "das heißt"],
  ["u. a.", "unter anderem"], ["u.a.", "unter anderem"], ["v. a.", "vor allem"], ["v.a.", "vor allem"],
  ["o. Ä.", "oder Ähnliches"], ["o.Ä.", "oder Ähnliches"], ["u. U.", "unter Umständen"], ["u.U.", "unter Umständen"],
  ["bzw.", "beziehungsweise"], ["usw.", "und so weiter"], ["etc.", "et cetera"], ["ca.", "circa"],
  ["evtl.", "eventuell"], ["ggf.", "gegebenenfalls"], ["inkl.", "inklusive"], ["exkl.", "exklusive"],
  ["zzgl.", "zuzüglich"], ["vgl.", "vergleiche"], ["Nr.", "Nummer"], ["Str.", "Straße"], ["Tel.", "Telefon"],
  ["Dr.", "Doktor"], ["Prof.", "Professor"], ["Hr.", "Herr"], ["Fr.", "Frau"], ["St.", "Sankt"],
  ["Mio.", "Millionen"], ["Mrd.", "Milliarden"], ["Tsd.", "Tausend"], ["max.", "maximal"], ["min.", "minimal"],
  ["bspw.", "beispielsweise"], ["sog.", "sogenannte"], ["u.", "und"],
];
const UNITS = {km: "Kilometer", m: "Meter", cm: "Zentimeter", mm: "Millimeter", kg: "Kilogramm", g: "Gramm",
  l: "Liter", ml: "Milliliter", h: "Stunden", min: "Minuten", s: "Sekunden", ms: "Millisekunden",
  px: "Pixel", pt: "Punkt", MB: "Megabyte", GB: "Gigabyte", KB: "Kilobyte", TB: "Terabyte",
  kHz: "Kilohertz", Hz: "Hertz", "km/h": "Kilometer pro Stunde"};
const SYMBOLS = [["%", " Prozent"], ["€", " Euro"], ["$", " Dollar"], ["£", " Pfund"], ["°C", " Grad Celsius"],
  ["°", " Grad"], ["&", " und "], ["+", " plus "], ["§", " Paragraf "], ["#", " Nummer "], ["@", " at "]];

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
const NOT_WORD_DE = "[\\p{L}\\p{N}_ÄÖÜäöüß]";
const ABBREVIATION_RES = ABBREVIATIONS.map(([short, long]) =>
  [re(`(?<!${NOT_WORD_DE})${escape(short)}(?!${NOT_WORD_DE})`, "g"), long]);
const ORDINAL_DATE = re(`\\b(\\d{1,2})\\.\\s?(${MONTHS.join("|")})\\b\\.?`, "g");
const NUMERIC_DATE = re("\\b(\\d{1,2})\\.(\\d{1,2})\\.(\\d{2,4})?\\b", "g");
const TIME = re("\\b(\\d{1,2}):(\\d{2})(\\s?Uhr)?\\b", "g");
const UNIT = re(`(\\d)\\s?(${Object.keys(UNITS).sort((a, b) => b.length - a.length).map(escape).join("|")})(?!${NOT_WORD_DE})`, "g");
const DIGIT_GROUP = re("\\b(\\d{1,3}(?:\\.\\d{3})+)\\b", "g");
const EURO_AFTER = re("\\b(\\d+)[,.](\\d\\d|[-–—])\\s?(?:€|EUR\\b|Euro\\b)", "g");
const EURO_BEFORE = re("(?:€|\\bEUR\\b)\\s?(\\d+)(?:[,.](\\d\\d|[-–—]))?(?!\\d|[,.]\\d)", "g");

function euro(_, e, c) {
  const euros = Number(e), cents = c && /^\d+$/.test(c) ? Number(c) : 0;
  if (euros === 0 && cents) return (cents === 1 ? "ein" : String(cents)) + " Cent";
  return (euros === 1 ? "ein" : String(euros)) + " Euro" + (cents ? ` ${cents}` : "");
}

const month = (name) => MONTH_NAMES.find((full) => full.startsWith(name)) ?? name;

export function normalizeDe(text) {
  for (const [pattern, long] of ABBREVIATION_RES) text = text.replace(pattern, () => long);
  text = text.replace(ORDINAL_DATE, (_, day, name) => ordinal(Number(day)) + " " + month(name));
  text = text.replace(NUMERIC_DATE, (all, d, m, y) => {
    const day = Number(d), mon = Number(m);
    if (!(day >= 1 && day <= 31 && mon >= 1 && mon <= 12)) return all;
    return `${ordinal(day)} ${MONTH_NAMES[mon - 1]}${y ? " " + y : ""}`;
  });
  text = text.replace(TIME, (all, h, m) => {
    const hours = Number(h), minutes = Number(m);
    if (hours > 24 || minutes > 59) return all;
    return `${cardinal(hours)} Uhr` + (minutes ? ` ${cardinal(minutes)}` : "");
  });
  text = text.replace(DIGIT_GROUP, (_, group) => group.replaceAll(".", ""));
  text = text.replace(EURO_AFTER, euro);
  text = text.replace(EURO_BEFORE, euro);
  text = text.replace(UNIT, (_, digit, unit) => digit + " " + UNITS[unit]);
  for (const [symbol, word] of SYMBOLS) text = text.replaceAll(symbol, word);
  return text.replace(/\s+/gu, " ").trim();
}

// --- tiny_voca.text ----------------------------------------------------------------------------------------------

export const PAD = "<pad>", BOS = "<bos>", EOS = "<eos>", SP = "<sp>", UNK = "<unk>";
const PUNCTUATION = new Set([",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"]);
const QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'", "“": '"', "”": '"', "„": '"', "‟": '"',
  "«": '"', "»": '"', "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")"};
const ENGLISH_ABBREVIATIONS = new Set(["mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc"]);
const LANGUAGE_TAG = /\((?:_?[a-z0-9]_?){2,3}(?:-(?:_?[a-z0-9]_?)+)*\)/g;

export class NothingToPronounce extends Error {}

export function normalizeText(text) {
  text = text.normalize("NFKC").replace(/./gsu, (c) => QUOTES[c] ?? c);
  text = text.replace(/\.{3,}/g, "…");
  text = text.replace(/-{2,}|\s-\s/gu, "—");
  return text.replace(/\s+/gu, " ").trim();
}

const isAlnum = (c) => /^[\p{L}\p{N}]$/u.test(c);
const isAlpha = (c) => /^\p{L}$/u.test(c);
const isDigit = (c) => /^\p{Nd}$/u.test(c);

/** [isPunctuation, piece] pairs, as tiny_voca.text.chunks. */
export function chunks(text) {
  const out = [];
  const chars = [...text];        // code points, as Python indexes strings
  let start = 0;
  for (let i = 0; i < chars.length; i++) {
    const char = chars[i];
    if (!PUNCTUATION.has(char)) continue;
    const previous = i ? chars[i - 1] : "", following = i + 1 < chars.length ? chars[i + 1] : "";
    if (char === "'" && isAlnum(previous) && isAlnum(following)) continue;
    if (".,:".includes(char) && isDigit(previous) && isDigit(following)) continue;
    if (char === ".") {
      const word = /([A-Za-z]+)$/.exec(chars.slice(0, i).join(""));
      if (word && ENGLISH_ABBREVIATIONS.has(word[1].toLowerCase())) continue;
      if (isAlpha(previous) && isAlpha(following)) continue;
    }
    const piece = chars.slice(start, i).join("").trim();
    if (piece) out.push([false, piece]);
    out.push([true, char]);
    start = i + 1;
  }
  const rest = chars.slice(start).join("").trim();
  if (rest) out.push([false, rest]);
  return out;
}

export function parseEspeak(output) {
  const words = [];
  for (const word of output.replace(LANGUAGE_TAG, "").split(/\s+/u).filter(Boolean)) {
    const units = [];
    for (let unit of word.split("_")) {
      let stress = 0;
      for (const [mark, level] of [["ˈ", 1], ["ˌ", 2]]) {
        if (unit.includes(mark)) { stress = stress || level; unit = unit.replaceAll(mark, ""); }
      }
      unit = [...unit].filter((c) => !/\p{Cf}/u.test(c) && c !== "(" && c !== ")").join("");
      if (unit) units.push([unit, stress]);
    }
    if (units.length) words.push(units);
  }
  return words;
}

export class Inventory {
  /** meta: the model's JSON (symbols); symbols: de_symbols.json (consonants, vowels, fallback). */
  constructor(modelSymbols, deSymbols) {
    this.symbols = modelSymbols;
    this.id = new Map(modelSymbols.map((s, i) => [s, i]));
    this.phones = new Set([...deSymbols.consonants, ...deSymbols.vowels]);
    this.vowels = new Set(deSymbols.vowels);
    this.fallback = deSymbols.fallback;
    const expected = [PAD, BOS, EOS, SP, UNK, ...PUNCTUATION, ...deSymbols.consonants, ...deSymbols.vowels];
    if (expected.join("\u0000") !== modelSymbols.join("\u0000")) throw new Error("symbol table differs from the model's");
  }

  canonical(phone) {
    if (this.phones.has(phone)) return [phone];
    if (phone in this.fallback) return this.fallback[phone];
    const stripped = phone.normalize("NFD").replace(/\p{M}/gu, "");
    for (const candidate of [stripped, stripped.replaceAll("ː", ""), stripped + "ː"]) {
      if (candidate !== phone && this.phones.has(candidate)) return [candidate];
      if (candidate !== phone && candidate in this.fallback) return this.fallback[candidate];
    }
    return null;
  }

  /** pieces: [isPunctuation, value], value a punctuation mark or parseEspeak's word list. */
  tokenize(pieces) {
    const symbols = [BOS], stress = [0], unknown = [];
    const isPhone = (s) => this.phones.has(s) || s === UNK;
    for (const [punctuation, value] of pieces) {
      if (punctuation) {
        if (symbols[symbols.length - 1] !== value) { symbols.push(value); stress.push(0); }
        continue;
      }
      for (const word of value) {
        if (isPhone(symbols[symbols.length - 1])) { symbols.push(SP); stress.push(0); }
        for (const [phone, level] of word) {
          let mapped = this.canonical(phone);
          if (mapped === null) { unknown.push(phone); mapped = [UNK]; }
          let carrier = mapped.findIndex((item) => this.vowels.has(item));
          if (carrier < 0) carrier = 0;
          mapped.forEach((item, index) => { symbols.push(item); stress.push(index === carrier ? level : 0); });
        }
      }
    }
    symbols.push(EOS); stress.push(0);
    if (!symbols.some(isPhone)) throw new NothingToPronounce("the text has nothing to pronounce");
    return {symbols, ids: symbols.map((s) => this.id.get(s)), stress, unknown};
  }

  /** tiny_voca.text.phonemize for the German front end; espeakMany(pieces) -> IPA strings. */
  async phonemize(text, espeakMany) {
    if (typeof text !== "string" || !text.trim()) throw new Error("text must not be empty");
    text = normalizeDe(normalizeText(text));
    const parts = chunks(normalizeText(text));
    const ipas = await espeakMany(parts.filter(([p]) => !p).map(([, piece]) => piece));
    let k = 0;
    return this.tokenize(parts.map(([p, piece]) => (p ? [true, piece] : [false, parseEspeak(ipas[k++])])));
  }
}

// --- tiny_voca.infer: sentences, finished, shorter ---------------------------------------------------------------

const SPACE = /[\s﻿]+/gu;
const SENTENCE_END = /(?:(?<=[.!?…])|(?<=[.!?…]["')\]“»]))\s+(?=["'(\[„»]?[A-ZÄÖÜ0-9])/u;
const NOT_AN_END_DE = /(?:(?:^|(?<=[\s(]))(?:ca|bzw|usw|vgl|ggf|evtl|inkl|exkl|zzgl|bspw|sog|nr|str|tel|abs|hr|fr|dr|prof|st|mio|mrd|jh|jan|feb|mär|apr|jun|jul|aug|sep|sept|okt|nov|dez|[a-zäöü])|\d)\.$/iu;
const CLAUSE_END = /(?<=[,;:—])\s+/u;
const CLOSING = "\"'”’)]»";

export function sentences(text) {
  const parts = [];
  let current = "";
  for (const piece of text.replace(SPACE, " ").trim().split(SENTENCE_END)) {
    current = current ? `${current} ${piece}` : piece;
    if (!NOT_AN_END_DE.test(current)) { parts.push(current); current = ""; }
  }
  if (current) parts.push(current);
  return parts.filter((part) => /[\p{L}\p{N}]/u.test(part));
}

export function finished(text) {
  const body = text.replace(/[\s﻿]+$/u, "");
  if (!body) return text;
  const last = body.split(SPACE).pop();
  let marked;
  if (/[\p{L}\p{N}]/u.test(last)) {
    let stripped = last;
    while (stripped && CLOSING.includes(stripped[stripped.length - 1])) stripped = stripped.slice(0, -1);
    marked = stripped !== "" && ".!?…,;:".includes(stripped[stripped.length - 1]);
  } else {
    marked = [...".!?…"].some((c) => last.includes(c)) || [",", ";", ":"].includes(last);
  }
  return marked ? text : body + ".";
}

export function shorter(text) {
  const pieces = text.split(CLAUSE_END);
  if (pieces.length > 1) return pieces;
  const words = text.split(" ");
  if (words.length < 2) return [];
  const half = Math.ceil(words.length / 2);
  return [words.slice(0, half).join(" "), words.slice(half).join(" ")];
}
