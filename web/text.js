// Doosha text pipeline and SentencePiece unigram tokenizer (native ES module).
// Port of app/java/com/spizganed/doosha/{Chat,Numbers,Text,Tokens}.java.

const UTF8 = new TextEncoder();
const RX_CACHE = new Map();
const rx = (src, flags = 'gu') => {
  const k = flags + '\0' + src;
  let r = RX_CACHE.get(k);
  if (!r) { r = new RegExp(src, flags); RX_CACHE.set(k, r); }
  return r;
};
const re = (text, src, fn, flags = 'gu') =>
  text.replace(rx(src, flags), (...a) => {
    const r = fn(...a);
    return r == null ? a[0] : r;
  });
const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const isUpper = ch => /^\p{Lu}$/u.test(ch);
const isDigit = ch => ch >= '0' && ch <= '9';

// --- Tokens (SentencePiece unigram Viterbi with byte fallback) ---
let piece = new Map();
let score = new Float32Array(0);
let bytePiece = new Int32Array(256);
let longest = 0;
let unkScore = Infinity;

function loadTokens(text) {
  piece = new Map();
  bytePiece = new Int32Array(256);
  longest = 0;
  unkScore = Infinity;
  const scores = [];
  for (const l of text.split(/\r?\n/)) {
    const tab = l.indexOf('\t');
    if (tab < 0) continue;
    const id = scores.length;
    const sc = Math.fround(parseFloat(l.slice(0, tab)));
    const p = l.slice(tab + 1);
    scores.push(sc);
    if (/^<0x[0-9A-F]{2}>$/.test(p)) {
      bytePiece[parseInt(p.slice(3, 5), 16)] = id;
    } else if (id > 3) {
      piece.set(p, id);
      if (p.length > longest) longest = p.length;
      if (sc < unkScore) unkScore = sc;
    }
  }
  score = Float32Array.from(scores);
  unkScore = Math.fround(unkScore - 10);
}

export function encode(text) {
  const t = '\u2581' + text.replaceAll(' ', '\u2581');
  const n = t.length;
  const best = new Float32Array(n + 1).fill(-Infinity);
  const from = new Int32Array(n + 1);
  const id = new Int32Array(n + 1);
  best[0] = 0;
  for (let i = 0; i < n; ) {
    const ch = t.codePointAt(i) > 0xFFFF ? 2 : 1;
    let single = false;
    const lim = Math.min(n, i + longest);
    for (let j = i + ch; j <= lim; j++) {
      const p = piece.get(t.slice(i, j));
      if (p === undefined) continue;
      if (j === i + ch) single = true;
      const cand = Math.fround(best[i] + score[p]);
      if (cand > best[j]) { best[j] = cand; from[j] = i; id[j] = p; }
    }
    if (!single) {
      const cand = Math.fround(best[i] + unkScore);
      if (cand > best[i + ch]) { best[i + ch] = cand; from[i + ch] = i; id[i + ch] = -1; }
    }
    i += ch;
  }
  const out = [];
  for (let j = n; j > 0; j = from[j]) {
    if (id[j] >= 0) { out.push(id[j]); continue; }
    const b = UTF8.encode(t.slice(from[j], j));
    for (let k = b.length - 1; k >= 0; k--) out.push(bytePiece[b[k]]);
  }
  out.reverse();
  return Int32Array.from(out);
}

// --- Numbers ---
const ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const TENS = ',,twenty,thirty,forty,fifty,sixty,seventy,eighty,ninety'.split(',');
const MONTHS = 'January February March April May June July August September October November December'.split(' ');
const UNITS = new Map();
let UNIT = '()';

function loadUnits(text) {
  UNITS.clear();
  for (const l of text.split(/\r?\n/)) {
    if (!l || l.startsWith('#')) continue;
    const p = l.split('|');
    UNITS.set(p[0], [p[1], p.length > 2 ? p[2] : p[1] + 's']);
  }
  const k = [...UNITS.keys()].sort((a, b) => b.length - a.length);
  UNIT = '(' + k.map(escRe).join('|') + ')(?![\\p{L}\\p{N}_/²³])';
}

const N = '\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?';
const PRE = '(?<![\\p{L}\\p{N}_./:-])';
const END = '(?![\\p{L}\\p{N}_]|[.,:/-]\\d)';
const MON = '(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\\.(?= ))?';

const SIGN = new Map();
for (const x of (
  '$ dollar dollars cent|US$ US_dollar US_dollars cent|A$ Australian_dollar Australian_dollars cent|C$ Canadian_dollar Canadian_dollars cent|CA$ Canadian_dollar Canadian_dollars cent|NZ$ New_Zealand_dollar New_Zealand_dollars cent|HK$ Hong_Kong_dollar Hong_Kong_dollars cent|R$ real reais centavo'
  + '|€ euro euros cent|£ pound pounds penny|¥ yen yen|₹ rupee rupees paisa|₩ won won|₽ ruble rubles kopeck|₺ lira lira|₴ hryvnia hryvnias|₫ dong dong|฿ baht baht|₪ shekel shekels|₱ peso pesos centavo|₦ naira naira|₿ bitcoin bitcoins|zł zloty zlotys grosz|Kč koruna korunas'
).split('|')) {
  const p = x.replaceAll('_', '~').split(' ').map(s => s.replaceAll('~', ' '));
  SIGN.set(p[0], p.slice(1));
}

const CURRENCY_DN = new Intl.DisplayNames(['en'], { type: 'currency' });
const EXCL_CODES = new Set('ALL TOP CUP SOS AMD PHP PEN CVE STD GIP CRC MOP TRY LAK BAM GEL MAD COP ANG BOB RON LSL MGA KIP XXX XTS USS USN CHE CHW COU UYI BOV MXV SVC ZWL TJS DOP'.split(' '));
const ALL_CODES = Intl.supportedValuesOf('currency').filter(c => !EXCL_CODES.has(c));
const CODES = '(' + [...ALL_CODES, 'BTC', 'ETH', 'USDT', 'TRY', 'RON'].join('|') + ')';

function coin(c) {
  if (SIGN.has(c)) return SIGN.get(c);
  if (c === 'EUR') return SIGN.get('€');
  if (c === 'GBP') return SIGN.get('£');
  if (c === 'BTC') return SIGN.get('₿');
  if (c === 'ETH') return ['ether', 'ether'];
  if (c === 'USDT') return ['tether', 'tether'];
  let n = CURRENCY_DN.of(c) || c;
  const k = n.lastIndexOf(' ') + 1;
  n = n.slice(0, k) + n.slice(k).toLowerCase();
  if (/(?:yuan|yen|won|baht|rand|dong|ringgit|kwacha|naira|birr|riyal|s)$/.test(n)) return [n, n];
  return [n, n.endsWith('krone') ? n + 'r' : n.endsWith('krona') ? n.slice(0, -1) + 'or' : n + 's'];
}

function say(n) {
  if (n < 20) return ONES[n];
  if (n < 100) return TENS[Math.trunc(n / 10)] + (n % 10 === 0 ? '' : '-' + ONES[n % 10]);
  const size = [1_000_000_000, 1_000_000, 1000, 100];
  const name = ['billion', 'million', 'thousand', 'hundred'];
  for (let i = 0; ; i++) {
    if (n >= size[i]) return say(Math.trunc(n / size[i])) + ' ' + name[i] + (n % size[i] === 0 ? '' : ' ' + say(n % size[i]));
  }
}

function ordinal(n) {
  const s = say(n);
  const i = Math.max(s.lastIndexOf(' '), s.lastIndexOf('-')) + 1;
  const w = s.slice(i);
  const map = { one: 'first', two: 'second', three: 'third', five: 'fifth', eight: 'eighth', nine: 'ninth', twelve: 'twelfth' };
  const r = map[w] ?? (w.endsWith('y') ? w.slice(0, -1) + 'ieth' : w + 'th');
  return s.slice(0, i) + r;
}

function year(y) {
  const a = Math.trunc(y / 100), b = y % 100;
  if (y < 1100 || y > 2099 || (y >= 2000 && y < 2010)) return say(y);
  return say(a) + ' ' + (b === 0 ? 'hundred' : (b < 10 ? 'oh ' : '') + say(b));
}

function digits(s) {
  let out = '';
  for (let i = 0; i < s.length; i++) out += (i ? ' ' : '') + ONES[s.charCodeAt(i) - 48];
  return out;
}

function num(s) {
  s = s.replaceAll(',', '');
  const dot = s.indexOf('.');
  const i = dot < 0 ? s : s.slice(0, dot);
  const o = i.length > 12 || (i.length > 1 && i[0] === '0') ? digits(i) : say(Number(i));
  return dot < 0 ? o : o + ' point ' + digits(s.slice(dot + 1));
}

function spell(s) {
  let out = '';
  const u = s.toUpperCase();
  for (let i = 0; i < u.length; i++) {
    const c = u[i];
    out += (i ? ' ' : '') + (isDigit(c) ? ONES[c.charCodeAt(0) - 48] : c);
  }
  return out;
}

const anyNum = n => /^(?:1[1-9]\d\d|20\d\d)$/.test(n) ? year(+n) : num(n);
const pair = n => n.length === 4 && !n.endsWith('00') ? say(+n.slice(0, 2)) + ' ' + (n[2] === '0' ? 'oh ' : '') + say(+n.slice(2)) : num(n);
const decade = d => d === '0' ? 'hundreds' : d === '1' ? 'tens' : TENS[+d].replace(/y$/, 'ies');
const scale = s => ({ k: 'thousand', K: 'thousand', m: 'million', mn: 'million', mm: 'million', M: 'million', bn: 'billion', B: 'billion', tn: 'trillion', T: 'trillion' }[s] ?? s);

function fraction(a, b) {
  const n = +a, d = +b;
  if (d === 2 && n === 1) return 'one half';
  if (!(d === 3 || d === 4 || ((d === 5 || d === 6 || d === 8 || d === 10) && n === 1)) || n < 1 || n >= d) return null;
  return say(n) + ' ' + (d === 4 ? 'quarter' : ordinal(d)) + (n > 1 ? 's' : '');
}

const month = mon => MONTHS.find(x => x.startsWith(mon.slice(0, 3))) ?? mon;

function date(d, mon, y) {
  const day = +d;
  let k = -1;
  if (isDigit(mon[0])) k = +mon - 1;
  else k = MONTHS.findIndex(x => x.startsWith(mon.slice(0, 3)));
  if (day < 1 || day > 31 || k < 0 || k > 11) return null;
  return MONTHS[k] + ' ' + ordinal(day) + (y == null ? '' : ', ' + year(+y));
}

function time(g1, g2, g3, g4) {
  const h = +g1, min = +g2, ap = g4;
  if (h > 24 || (h === 24 && min > 0)) return null;
  if (g3 != null) return say(h) + ' ' + (min < 10 ? 'oh ' : '') + say(min) + ' and ' + say(+g3) + ' seconds' + (ap == null ? '' : ' ' + ap.toLowerCase() + '.m.');
  const end = ap != null ? ' ' + ap.toLowerCase() + '.m.' : h > 12 && h < 24 ? ' p.m.' : h === 0 || h === 24 ? ' a.m.' : '';
  return say(h % 12 === 0 ? 12 : h % 12) + (min === 0 ? (end === '' ? " o'clock" : '') : (min < 10 ? ' oh ' : ' ') + say(min)) + end;
}

function money(c, n, sc) {
  const w = coin(c);
  const p = n.replaceAll(',', '').split('.');
  if (sc != null) return num(n) + ' ' + scale(sc) + ' ' + w[1];
  if (p.length === 1) return num(n) + ' ' + w[n === '1' ? 0 : 1];
  if (p[1].length !== 2 || w.length < 3) return num(n.replace(/\.?0+$/, '')) + ' ' + w[1];
  const small = +p[1];
  const many = w[2] === 'penny' ? 'pence' : w[2] === 'grosz' ? 'groszy' : w[2] === 'paisa' ? 'paise' : w[2] + 's';
  const s = say(small) + ' ' + (small === 1 ? w[2] : many);
  const b = num(p[0]) + ' ' + w[p[0] === '1' ? 0 : 1];
  return small === 0 ? b : p[0] === '0' ? s : b + ' and ' + s;
}

export function words(t) {
  t = t.replaceAll('½', ' 1/2').replaceAll('¼', ' 1/4').replaceAll('¾', ' 3/4').replaceAll('⅓', ' 1/3').replaceAll('⅔', ' 2/3')
    .replace(/(?<!\d) (?=\d\/\d)/gu, ' ').replaceAll('\u2212', '-');
  t = re(t, '\\b0x([0-9a-fA-F]{1,16})\\b', (_, g1) => 'zero X ' + spell(g1));
  t = re(t, '(\\bbetween \\S*\\d\\S*?) ?[-\u2013] ?(?=\\S?\\d)', (_, g1) => g1 + ' and ', 'giu');
  t = re(t, '(?<=\\b(?:in|took|time of) )(\\d{1,2}):([0-5]\\d)(?! ?[ap]\\.?m)' + END, (_, g1, g2) => num(g1) + ' minutes ' + num(g2.replace(/^0(?=\d)/, '')), 'giu');
  // phone numbers
  t = re(t, '(?<![\\p{L}\\p{N}.-])(\\+\\d{1,3}[ .-]?)?\\(?(\\d{3})\\)?[ .-](\\d{3})[ .-](\\d{4})' + END,
    (_, g1, g2, g3, g4) => (g1 == null ? '' : 'plus ' + digits(g1.replace(/\D/g, '')) + ', ') + digits(g2) + ', ' + digits(g3) + ', ' + digits(g4));
  t = re(t, '(?<![\\p{L}\\p{N}.-])\\+(\\d{2,3}(?: \\d{2,4}){2,5})' + END, (_, g1) => 'plus ' + g1.split(' ').map(digits).join(', '));
  t = re(t, '(?<=\\b(?:call|dial|phone|text|number|tel|ring|fax)[:.]? (?:is |me at |us at |at )?)(\\d{3})-(\\d{4})' + END, (_, g1, g2) => digits(g1) + ', ' + digits(g2), 'giu');
  t = re(t, PRE + '(' + N + ') - (' + N + ')(?=\\s*=|\\s*equals)', (_, g1, g2) => num(g1) + ' minus ' + num(g2));
  t = re(t, PRE + '([1-9]0{1,3})s(?= of\\b)', (_, g1) => g1.length === 2 ? 'tens' : g1.length === 3 ? 'hundreds' : 'thousands');
  t = re(t, PRE + '(\\d+) ?h(?:rs?)? ?(\\d{1,2}) ?m(?:ins?)?(?: ?(\\d{1,2}) ?s)?\\b',
    (_, g1, g2, g3) => num(g1) + (g1 === '1' ? ' hour ' : ' hours ') + num(g2) + (g2 === '1' ? ' minute' : ' minutes') + (g3 == null ? '' : ' ' + num(g3) + ' seconds'));
  t = re(t, PRE + '(\\d+)m(?= (?:ago|left|later|\\d+ ?s)\\b)', (_, g1) => num(g1) + (g1 === '1' ? ' minute' : ' minutes'));
  t = re(t, PRE + '401\\(?k\\)?(?![\\p{L}\\p{N}])', () => 'four oh one K');
  t = re(t, PRE + '([23])[dD]\\b(?! (?:ago|left|later))', (_, g1) => num(g1) + ' D');
  t = re(t, PRE + '([2-6])[gG]\\b(?! of\\b)', (_, g1) => num(g1) + ' G');
  t = re(t, PRE + '([248])K\\b', (_, g1) => num(g1) + ' K');
  t = re(t, PRE + '(\\d+) ([NSEW])\\.? (?=\\p{Lu}\\p{Ll}|\\d+(?:st|nd|rd|th))',
    (_, g1, g2) => num(g1) + (g2 === 'N' ? ' North ' : g2 === 'S' ? ' South ' : g2 === 'E' ? ' East ' : ' West '));
  t = re(t, PRE + '(' + N + ') min\\b(?=.{0,12}\\bmax\\b)', (_, g1) => num(g1) + ' minimum');
  t = re(t, PRE + '(\\d{4,}) bps\\b', (_, g1) => num(g1) + ' bits per second');
  t = re(t, PRE + '(?:(16):(9|10)|(21):(9)|(4):(3))\\b(?! ?[aApP]\\.?[mM])', (_, g1, g2, g3, g4, g5, g6) => g1 != null ? num(g1) + ' to ' + num(g2) : g3 != null ? num(g3) + ' to ' + num(g4) : num(g5) + ' to ' + num(g6));
  t = re(t, PRE + '0:([0-5]\\d)' + END, (_, g1) => 'zero ' + num(g1));
  // dates
  t = re(t, PRE + '(\\d{4}-\\d{2}-\\d{2})[T ](\\d{2}:\\d{2}(?::\\d{2})?)(?:\\.\\d+)?(Z|[+-]\\d{2}:?\\d{2})?(?![\\p{L}\\p{N}])',
    (_, g1, g2, g3) => g1 + ' at ' + g2 + (g3 === 'Z' ? ' U T C' : ''));
  t = re(t, PRE + '(\\d{4})[-/](\\d{1,2})[-/](\\d{1,2})' + END, (_, g1, g2, g3) => date(g3, g2, g1));
  t = re(t, PRE + '((?:19|20)\\d\\d)-(0[1-9]|1[0-2])' + END, (_, g1, g2) => MONTHS[+g2 - 1] + ' ' + year(+g1));
  t = re(t, PRE + '(\\d{1,2})\\.(\\d{1,2})\\.(\\d{4})' + END, (_, g1, g2, g3) => date(g1, g2, g3));
  t = re(t, PRE + '(\\d{1,2})/(\\d{1,2})/(\\d{4})' + END, (_, g1, g2, g3) => +g1 > 12 ? date(g1, g2, g3) : date(g2, g1, g3));
  t = re(t, '\\b' + MON + ' (\\d{1,2})(?:st|nd|rd|th)? ?[-\u2013] ?(\\d{1,2})(?:st|nd|rd|th)?(?:,? (\\d{4}))?' + END, (_, g1, g2, g3, g4) => {
    const a = date(g2, g1, null);
    return a == null || +g3 > 31 ? null : a + ' to ' + ordinal(+g3) + (g4 == null ? '' : ', ' + year(+g4));
  });
  t = re(t, '\\b' + MON + ' (\\d{1,2})(?:st|nd|rd|th)?(?:,? (\\d{4}))?' + END, (_, g1, g2, g3) => date(g2, g1, g3));
  t = re(t, '\\b([Tt]he) (\\d{1,2})(?:st|nd|rd|th) (?:of )?' + MON + '(?![\\p{L}])(?:,? (\\d{4})' + END + ')?',
    (_, g1, g2, g3, g4) => +g2 > 31 ? null : g1 + ' ' + ordinal(+g2) + ' of ' + month(g3) + (g4 == null ? '' : ', ' + year(+g4)));
  t = re(t, PRE + '(\\d{1,2})(?:st|nd|rd|th)? (?:of )?' + MON + '(?![\\p{L}])(?:,? (\\d{4})' + END + ')?', (_, g1, g2, g3) => date(g1, g2, g3));
  t = re(t, '\\b' + MON + ',? ((?:19|20)\\d\\d)' + END, (_, g1, g2) => month(g1) + ' ' + year(+g2));
  t = re(t, PRE + '(1[1-9]|20)(\\d)0\'?s\\b', (_, g1, g2) => g1 === '20' && g2 === '0' ? 'two thousands' : say(+g1) + ' ' + decade(g2));
  t = re(t, '\\b(the|my|his|her|their|your|our|early|late|mid|and|to)([ -])\'?([1-9])0\'?s\\b', (_, g1, _g2, g3) => g1 + ' ' + decade(g3), 'giu');
  t = re(t, '(?<!\\S)\'([2-9])0s\\b', (_, g1) => decade(g1));
  // times
  t = re(t, PRE + '(\\d{1,2}:[0-5]\\d) ?[-\u2013] ?(?=\\d{1,2}:[0-5]\\d)', (_, g1) => g1 + ' to ');
  t = re(t, PRE + '(\\d{1,2}) ?[-\u2013] ?(?=\\d{1,2} ?[aApP]\\.?[mM]\\b)', (_, g1) => num(g1) + ' to ');
  t = re(t, PRE + '(\\d{1,2}):([0-5]\\d)(?::([0-5]\\d))?(?: ?([aApP])\\.?[mM]\\b\\.?)?(?:Z\\b)?' + END, (_, g1, g2, g3, g4) => time(g1, g2, g3, g4));
  t = re(t, PRE + '(1[0-2]|0?[1-9]) ?([aApP])\\.?[mM]\\b\\.?', (_, g1, g2) => say(+g1) + ' ' + g2.toLowerCase() + '.m.');
  t = re(t, PRE + '(\\d{1,3}):(\\d{1,3})' + END, (_, g1, g2) => num(g1) + ' to ' + num(g2));
  // money
  const big = '(?: ?(k|K|m|mn|mm|M|bn|B|tn|T|thousand|million|billion|trillion)\\b)?';
  const sign = '((?:US|CA|NZ|HK|[ACR])?\\$|[€£¥₹₩₽₺₴₫฿₪₱₦₿])';
  t = re(t, '(?<!\\S)-(?=' + sign + '\\d)', () => 'minus ');
  t = re(t, sign + ' ?(' + N + ')' + big + ' ?[-\u2013] ?' + sign + '?(' + N + ')' + big + END,
    (_, g1, g2, g3, _g4, g5, g6) => num(g2) + (g3 == null ? '' : ' ' + scale(g3)) + ' to ' + num(g5) + (g6 == null ? '' : ' ' + scale(g6)) + ' ' + coin(g1)[1]);
  t = re(t, sign + ' ?(' + N + ')' + big + END, (_, g1, g2, g3) => money(g1, g2, g3));
  t = re(t, PRE + '(' + N + ')' + big + ' ?([€£¥₹₩₽₺₴₫฿₪₱₦₿]|zł|Kč)(?![\\p{L}\\p{N}])', (_, g1, g2, g3) => money(g3, g1, g2));
  t = re(t, PRE + '(' + N + ')¢', (_, g1) => num(g1) + (g1 === '1' ? ' cent' : ' cents'));
  t = re(t, '\\b(USD|EUR|GBP|CHF|PLN|JPY|CNY|INR|KRW|SEK|NOK|DKK|CZK|HUF|UAH|BRL|MXN|ZAR|THB|AED|SGD|HKD|AUD|CAD|NZD|ILS|RUB|BTC|ETH) ?(' + N + ')' + big + END,
    (_, g1, g2, g3) => money(g1, g2, g3));
  t = re(t, PRE + '(' + N + ')' + big + ' ?' + CODES + '\\b', (_, g1, g2, g3) => money(g3, g1, g2));
  // versions and addresses
  t = re(t, '(?<![\\p{L}\\p{N}_./:-])(v?)(\\d+(?:\\.\\d+){2,})' + END + '|(?<![\\p{L}\\p{N}_./:-])(v)(\\d+(?:\\.\\d+)?)' + END, (_, g1, g2, _g3, g4) => {
    const a = g2 != null, s = a ? g2 : g4;
    return (a && !g1 ? '' : 'version ') + s.split('.').map(num).join(' point ');
  });
  // status codes
  t = re(t, '\\b(HTTP|error|status|code|exit|returns?|returned|got)( an?| code| error)? ([1-5])0([1-9])' + END,
    (_, g1, g2, g3, g4) => g1 + (g2 ?? '') + ' ' + digits(g3) + ' oh ' + digits(g4), 'giu');
  // fractions with units
  t = re(t, PRE + '(?:(\\d+) )?(\\d{1,2})/(\\d{1,2}) ?' + UNIT, (_, g1, g2, g3, g4) => {
    const f = fraction(g2, g3);
    return f == null ? null : g1 == null ? f + ' ' + UNITS.get(g4)[0] : num(g1) + ' and ' + f.replace(/^one /, 'a ') + ' ' + UNITS.get(g4)[1];
  });
  t = re(t, PRE + '(\\d{1,2}) x (\\d{1,2})' + END, (_, g1, g2) => num(g1) + ' times ' + num(g2));
  // sizes, heights, ranges, measurements
  t = re(t, PRE + '(\\d{1,5}) ?[x\u00d7] ?(\\d{1,5})(?: ?[x\u00d7] ?(\\d{1,5}))?(?![\\p{N}])',
    (_, g1, g2, g3) => pair(g1) + ' by ' + pair(g2) + (g3 == null ? '' : ' by ' + pair(g3)));
  t = re(t, PRE + '(\\d)\'(\\d{1,2})(?:"|\'\')?(?![\\p{L}\\p{N}])', (_, g1, g2) => num(g1) + ' foot ' + num(g2));
  t = re(t, PRE + '(\\d{1,3})"(?=\\s\\p{L})', (_, g1) => num(g1) + ' inch');
  t = re(t, PRE + '(' + N + ')(?: ?' + UNIT + ')? ?[-\u2013] ?(' + N + ')(?: ?' + UNIT + '|' + END + ')', (_, g1, g2, g3, g4) =>
    g4 != null && /^(?:in|A|N|J|us)$/.test(g4)
      ? anyNum(g1) + ' to ' + anyNum(g3) + ' ' + g4
      : anyNum(g1) + (g2 == null || g2 === g4 ? '' : ' ' + UNITS.get(g2)[1]) + ' to ' + anyNum(g3) + (g4 == null ? '' : ' ' + UNITS.get(g4)[1]));
  t = re(t, PRE + '(' + N + ')-(mm|cm|m|km|ft|kg|g|lb|oz|ml|mL|L|MB|GB|TB|ms|min|hr|MP|W|V)\\b(?=[ -]\\p{L})', (_, g1, g2) => num(g1) + ' ' + UNITS.get(g2)[0]);
  t = re(t, '(?<![\\p{L}\\p{N}_./:-])(-?)(' + N + ')( ?)' + UNIT + '( (?:SSD|HDD|NVMe|drive|disk|battery|screen|display|monitor|TV|lens|video|file|page|engine|motor|charger|adapter|cable|limit|bag|box|bottle|can|pack|run|race|drive|walk|flight|context|buffer|window|delay|timeout|chunk|frame)\\b)?',
    (_, g1, g2, g3, g4, g5) => {
      if (g3 === ' ' && (g4 === 'us' || g4 === 'B' || g4 === 'in' || g4 === 'A' || g4 === 'd' || g4 === 'mo' || g4 === 'N' || g4 === 'J')) return null;
      return (g1 ? 'minus ' : '') + num(g2) + ' ' + UNITS.get(g4)[g2 === '1' || g5 != null ? 0 : 1] + (g5 ?? '');
    });
  t = re(t, PRE + '([248])K(?= (?:video|display|TV|screen|monitor|resolution|movie|footage|HDR))', (_, g1) => num(g1) + ' K');
  t = re(t, PRE + '(' + N + ')([kKM]| ?bn| ?mn)(\\+?)(?![\\p{L}\\p{N}/])', (_, g1, g2, g3) => num(g1) + ' ' + scale(g2.trim()) + (g3 ? ' plus' : ''));
  // the rest
  t = re(t, PRE + '(\\d+) (\\d)/(\\d{1,2})' + END, (_, g1, g2, g3) => {
    const f = fraction(g2, g3);
    return f == null ? null : num(g1) + ' and ' + f.replace(/^one /, 'a ');
  });
  t = re(t, PRE + '(\\d{1,2})/(\\d{1,2})' + END, (m, g1, g2) => {
    if (m === '24/7') return 'twenty-four seven';
    if (m === '9/11') return 'nine eleven';
    const f = fraction(g1, g2);
    return f != null ? f : num(g1) + ' out of ' + num(g2);
  });
  t = re(t, PRE + '(\\d+)(?:st|nd|rd|th)\\b', (_, g1) => g1.length > 9 ? null : ordinal(+g1));
  t = re(t, PRE + '(' + N + ')x\\b', (_, g1) => num(g1) + ' times');
  t = re(t, '#(\\d{1,9})' + END, (_, g1) => 'number ' + num(g1));
  t = re(t, PRE + '(1[1-9]\\d\\d|20\\d\\d)' + END, (_, g1) => year(+g1));
  t = re(t, '(?<![\\p{L}\\p{N}_./:-])(-?)(' + N + ')(\\+?)' + END, (_, g1, g2, g3) => (g1 ? 'minus ' : '') + num(g2) + (g3 ? ' plus' : ''));
  t = re(t, '(?<=\\p{L})/(?=(?:month|mo|year|yr|week|wk|day|night|hour|hr|h|minute|min|second|sec|person|user|seat|unit|kg|km|token|request)\\b)', () => ' per ');
  return t.replace(/\b([ap])\.m\.\./g, '$1.m.');
}

// --- Chat ---
const EXT = new Map([
  ['py', 'pie'], ['js', 'J S'], ['ts', 'T S'], ['tsx', 'T S X'], ['jsx', 'J S X'], ['rs', 'R S'], ['sh', 'S H'],
  ['md', 'M D'], ['yml', 'yaml'], ['txt', 'text'], ['cpp', 'C P P'], ['kt', 'K T'], ['css', 'C S S'], ['html', 'H T M L'], ['xml', 'X M L'],
  ['png', 'P N G'], ['svg', 'S V G'], ['wav', 'wave'], ['apk', 'A P K'], ['exe', 'E X E'], ['pt', 'P T'], ['c', 'C'], ['h', 'H'],
  ['json', 'Jason'], ['toml', 'toml'], ['java', 'java'], ['go', 'go'], ['yaml', 'yaml'], ['lock', 'lock'], ['log', 'log'], ['env', 'env'], ['zip', 'zip'], ['tar', 'tar'],
  ['kts', 'K T S'], ['gradle', 'gradle'], ['sql', 'S Q L'], ['csv', 'C S V'], ['pdf', 'P D F'], ['conf', 'conf'], ['bin', 'bin'], ['so', 'S O'],
]);
const FILE = '[\\p{L}\\p{N}_.-]*\\.(?:' + [...EXT.keys()].sort((a, b) => b.length - a.length || (a < b ? -1 : a > b ? 1 : 0)).join('|') + ')';
const FILE_RE = rx('^' + FILE + '$', 'u');
const DAYS = { Mon: 'Monday', Tue: 'Tuesday', Wed: 'Wednesday', Thu: 'Thursday', Fri: 'Friday', Sat: 'Saturday', Sun: 'Sunday' };
const SHORT_FORM = new Set('no so yes hey why please hello what oh ah um uh yea yeah bro lol wow way yo hi go me omg stop nope you love bruh dude man damn fuck shit really very long ok okay wait guys help yay right never same now nice bye whoa ow boring gross'.split(' '));
const DOUBLES = 'hello good cool all well hell too see free sleep food look ass boo sweet need agree goodbye oops smooth kiss miss off really'.split(' ');
const STARTER = '(?:She|He|They|It|We|I|The|This|That|These|Those|But|And|In|On|At|A|An|If|When|There|You|So|My|Then|What|Why|How|Now|No|Yes)\\b(?!\\.)';

const AB = [
  ['e\\.g\\.', 'for example'], ['i\\.e\\.', 'that is'], ['etc\\.(?=\\s+[a-z]|,)', 'et cetera'], ['etc\\.?', 'et cetera.'],
  ['vs\\.?', 'versus'], ['Dr\\.', 'Doctor'], ['Mr\\.', 'Mister'], ['Mrs\\.', 'Missus'], ['Ms\\.', 'Miz'],
  ['approx\\.', 'approximately'], ['Prof\\.', 'Professor'], ['Jr\\.', 'Junior'], ['Sr\\.', 'Senior'],
  ['Inc\\.(?=\\s+' + STARTER + ')', 'Incorporated.'], ['Inc\\.', 'Incorporated'],
  ['Corp\\.(?=\\s+' + STARTER + ')', 'Corporation.'], ['Corp\\.', 'Corporation'],
  ['Co\\.(?=\\s+' + STARTER + ')', 'Company.'], ['Co\\.', 'Company'],
  ['Ltd\\.(?=\\s+' + STARTER + ')', 'Limited.'], ['Ltd\\.', 'Limited'],
  ['Dept\\.', 'Department'], ['dept\\.', 'department'], ['Gov\\.', 'Governor'], ['Sen\\.', 'Senator'],
  ['Rep\\.(?= [A-Z])', 'Representative'], ['Capt\\.', 'Captain'], ['Lt\\.', 'Lieutenant'], ['Sgt\\.', 'Sergeant'],
  ['Gen\\.(?= [A-Z])', 'General'], ['Rev\\.(?= [A-Z])', 'Reverend'], ['Ave\\.', 'Avenue'], ['Blvd\\.?', 'Boulevard'],
  ['Rd\\.', 'Road'], ['Mt\\.', 'Mount'], ['Ft\\.', 'Fort'], ['No\\.(?= \\d)', 'number'], ['nos?\\.(?= \\d)', 'number'],
  ['figs?\\.(?= ?\\d)', 'figure'], ['pp?\\.(?= ?\\d)', 'page'], ['vol\\.(?= ?\\d)', 'volume'], ['ch\\.(?= ?\\d)', 'chapter'],
  ['eq\\.(?= ?\\d)', 'equation'], ['est\\.', 'estimated'], ['max\\.', 'maximum'], ['min\\.(?= [a-z])', 'minimum'],
  ['incl\\.', 'including'], ['esp\\.', 'especially'], ["'cause", 'because'], ["'til", 'till'],
  ["ma'am", 'mam'], ["y'all", 'yall'], ['w/o', 'without'], ['w/', 'with'], ['b/c', 'because'], ['and/or', 'and or'],
];

const OPS = [
  ['!==?', 'is not equal to'], ['===?', 'equals'], ['>=|\u2265', 'is at least'], ['<=|\u2264', 'is at most'],
  ['&&|&', 'and'], ['\\|\\|', 'or'], ['[-=]>|\u2192|\u21d2', 'to'], ['\\+=', 'plus equals'],
  ['\u2248', 'about'], ['\u00d7', 'times'], ['\u00b1', 'plus or minus'],
];

function stretched(w) {
  const l = w.toLowerCase();
  if (w.length < 5 && w === w.toUpperCase()) return w;
  if (/^(?:[ivxlcdm]+|w{3})$/.test(l)) return w;
  if (/^h+m+$/.test(l)) return 'hmm';
  if (/^s+h+$/.test(l)) return 'shh';
  if (/^u+g+h+$/.test(l)) return 'ugh';
  if (/^e+w+$/.test(l)) return 'eww';
  if (/^a+w+$/.test(l)) return 'aww';
  if (/^a+r*g+h+$/.test(l)) return 'argh';
  if (/^z+$/.test(l)) return '';
  let one = l.replace(/(.)\1+/gu, '$1');
  const two = w.replace(/(.)\1{2,}/giu, '$1$1');
  for (const d of DOUBLES) if (d.replace(/(.)\1+/gu, '$1') === one) one = d;
  if (SHORT_FORM.has(one) || /(.)\1/u.test(one)) return isUpper(w[0]) ? one[0].toUpperCase() + one.slice(1) : one;
  return /(?:eee|ooo|lll|sss$)/.test(l) ? two : w.replace(/(.)\1{2,}/giu, '$1');
}

function roman(s) {
  let n = 0, last = 0;
  for (let i = s.length - 1; i >= 0; i--) {
    const v = s[i] === 'I' ? 1 : s[i] === 'V' ? 5 : 10;
    if (v < last) n -= v; else { n += v; last = v; }
  }
  return n;
}

function codeName(s) {
  s = s.replace(/(?<=\p{Ll})(?=\p{Lu})|(?<=\p{L})(?=\p{N})|(?<=\p{N})(?=\p{L})/gu, ' ').replace(/[_.+-]+/g, ' ').trim();
  return s.length > 4 && s === s.toUpperCase() && s.includes(' ') ? s.toLowerCase() : s;
}

function fileName(s) {
  const d = s.lastIndexOf('.');
  return (codeName(s.slice(0, d).replaceAll('.', ' ')) + ' dot ' + EXT.get(s.slice(d + 1))).trim();
}

function pathStr(all, last, line) {
  const f = FILE_RE.test(last);
  if (!f && !/^(?:(?:~|\.{0,2})\/.*|(?:src|app|lib|libs|usr|etc|home|var|bin|docs|tests?|local|model|data|build|config|res|assets|public|node_modules)\/.*\/.*|(?:src|lib|usr|etc|var|node_modules)\/.*|.*[_.0-9].*\/.*\/.*)$/u.test(all)) return all;
  if (!f && /^[\d/]+$/.test(all)) return all;
  return (f ? fileName(last) : codeName(last)) + (line == null ? '' : ', line ' + line);
}

function plain(t) {
  t = t.replaceAll('\u2019', "'").replaceAll('\u2018', "'").replaceAll('\u201c', '"').replaceAll('\u201d', '"').replaceAll('\u00a0', ' ');
  t = t.replaceAll('\u00df', 'ss').replaceAll('\u0142', 'w').replaceAll('\u0141', 'W').replaceAll('\u00f8', 'o').replaceAll('\u00e6', 'ae')
    .normalize('NFD').replace(/(?<=[A-Za-z])\p{Mn}+/gu, '').normalize('NFC');
  t = t
    .replace(/<\/?(?:a|b|i|u|s|p|em|strong|br|hr|div|span|img|h[1-6]|ul|ol|li|table|tr|td|th|thead|tbody|code|pre|kbd|sub|sup|small|details|summary|picture|source|form|input|button|label|html|body|head|title|meta|link|script|style|center|font|section|nav|footer|header|main|article|video|audio|iframe|svg|path)(?:\s[^<>\n]{0,300})?\/?>|<!--.*?-->/gu, ' ')
    .replace(/#include\s*<([^>\s]+)>/gu, 'hash include $1')
    .replace(/(?<=[\p{L}\p{N}])<([\p{L}][\p{L}\p{N}_, ]*)>/gu, ' of $1')
    .replace(/(?<![\p{L}\p{N}/])r\/(?=\p{L})/gu, 'r slash ')
    .replace(/\b([CF])#/g, '$1 sharp')
    .replace(/\bC\+\+/g, 'C plus plus')
    .replace(/\b[kK]8s\b/g, 'Kubernetes')
    .replace(/^\s*[$#%] (?=[a-z./])/gm, '')
    .replace(/^\s*-(?=\d+\/\d)/gm, '')
    .replace(/(?<!\S)-(?=\d+\/\d)/g, 'minus ')
    .replace(/(?<!\S)\.(?=\p{L})/gu, 'dot ');
  t = re(t, '(?<![\\d.,])\\d+(?:,\\d+)+(?![\\d,])', m => /^\d{1,3}(?:,\d{3})+$/.test(m) ? m : m.replaceAll(',', ', '));
  t = t.replaceAll('\u2103', '\u00b0C').replaceAll('\u2109', '\u00b0F').replace(/(?<=\d) ?\u00d7 ?(?=\d)/g, 'x');
  t = t.replace(/[\u00bf\u00a1]/g, '').replace(/\bTL;? ?DR\b:?/gi, "Too long, didn't read:");
  t = re(t, '(?<![\\p{L}\\p{N}&])#([0-9a-fA-F]{6})\\b', (m, g1) => /^\d+$/.test(g1) ? m : 'hex ' + spell(g1));
  t = re(t, '\\b(\\d+) ?(bce?|ad|ce)\\b', (_, g1, g2) => g1 + ' ' + spell(g2));
  t = t.replace(/\bIEEE\b/g, 'I triple E').replace(/\bAAA\b/g, 'triple A').replace(/\bAA(?= batter)/g, 'double A').replace(/\.gg\b/g, ' dot G G');
  t = re(t, '(?<=[\\p{L}\\p{N}.,!?"])\\s*[\\u2014\\u2013]\\s*(?=[\\p{L}"(])', () => ', ');
  // half-hidden swear words
  t = re(t, '\\bf[*#@]{1,2}c?k', () => 'fuck', 'giu');
  t = re(t, '\\bsh[*#@!]t', () => 'shit', 'giu');
  t = re(t, '\\bb[*#@!]tch', () => 'bitch', 'giu');
  t = re(t, '\\ba[*#@]{2}(hole)?\\b', (_, g1) => 'ass' + (g1 == null ? '' : 'hole'), 'giu');
  // Markdown
  t = re(t, '```.*?(?:```|$)', () => '\nCode block.\n', 'gsu');
  t = re(t, '^[ \\t]*\\|?[ :|-]*-{3,}[ :|-]*$', () => '', 'gmu');
  t = re(t, '^[ \\t]*\\|(.*)\\|[ \\t]*$', (_, g1) => g1.trim().replace(/\s*\|\s*/g, ', '), 'gmu');
  t = re(t, '!?\\[([^\\]\\n]*)\\]\\([^)\\s]*\\)', (_, g1) => g1);
  t = re(t, '^[ \\t]*(?:#{1,6} |> ?|[-*+\u2022] (?:\\[[ xX]\\] )?)+', () => '', 'gmu');
  t = re(t, '^[ \\t]*(\\d{1,2})[.)] ', (_, g1) => g1 + ', ', 'gmu');
  t = re(t, '(\\*\\*|__|~~)(?=\\S)(.+?)(?<=\\S)\\1', (_, _g1, g2) => g2);
  t = re(t, '(?<![\\p{L}\\p{N}*])\\*(?=\\S)([^*\\n]+?)(?<=\\S)\\*(?![\\p{L}\\p{N}*])', (_, g1) => g1);
  t = re(t, '^[ \\t]*\\(?([a-zA-Z]|\\d{1,2})\\) ', (_, g1) => g1.toUpperCase() + ', ', 'gmu');
  t = t
    .replace(/(?<=[\p{L}.,]) ?\[\d{1,3}\]|\\[nt]/gu, ' ')
    .replace(/(?<!\S)<3(?!\S)/g, 'love')
    .replace(/(?<!\S)(?:[:;=8]'?-?[()DPpOo/|*3\\]|[xX]D|<\/3|\^_?\^|T_T|-_-|[oO]_[oO]|\u00af\S*_\(\S+\)_\S*)(?=[\s.,!?]|$)/g, '');
  // laughter and stretched words
  t = re(t, '\\ba?(?:ha){3,}h?\\b|\\b(?:ah){3,}a?\\b', () => 'ha ha ha', 'giu');
  t = re(t, '\\b(?:he){3,}h?\\b', () => 'he he he', 'giu');
  t = re(t, '\\b\\p{L}*(\\p{L})\\1{2,}\\p{L}*\\b', m => stretched(m), 'giu');
  t = re(t, '\\.{3,}\\s*(?=\\p{L})|\\u2026\\s*(?=\\p{L})', () => ', ').replace(/\.{3,}|\u2026/g, '.');
  // initials
  t = re(t, '\\b((?:\\p{Lu}\\.){2,})(\\s+' + STARTER + ')?', (_, g1, g2) => g1.replaceAll('.', ' ').trim() + (g2 == null ? '' : '.' + g2));
  t = re(t, '\\b(\\p{Lu})\\.(?=\\s?\\p{Lu}(?:\\.|\\p{Ll}))(?!\\s+' + STARTER + ')', (_, g1) => g1);
  t = re(t, '\\bPh\\.? ?D\\b\\.?', () => 'P H D');
  // short forms with dots
  for (const [pat, rep] of AB) {
    const ci = (pat.startsWith('(') || /^[a-z']/.test(pat)) && !pat.startsWith('vs');
    t = re(t, '(?<![\\p{L}\\p{N}./])' + pat + '(?![\\p{L}\\p{N}])', () => rep, ci ? 'giu' : 'gu');
  }
  t = re(t, '(?<=(?:\\p{Lu}\\p{Ll}{1,20}|\\d(?:st|nd|rd|th)) )St\\.(\\s+' + STARTER + ')?', (_, g1) => g1 == null ? 'Street' : 'Street.' + g1);
  t = re(t, '\\bSt\\. (?=\\p{Lu})', () => 'Saint ');
  t = re(t, '\\b(Mon|Tues?|Wed|Thu(?:rs)?|Fri|Sat|Sun)(?:\\.(?=,| \\p{Lu}\\p{Ll}{2}| \\d)|(?=, (?:\\d|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec))))', (_, g1) => DAYS[g1.slice(0, 3)]);
  t = re(t, '\\b(World War|Part|Chapter|Section|Phase|Type|Volume|Act|Act|Level|Stage|Tier|Class|Super Bowl|Final Fantasy|Rocky|Mark|Title|Article|Book) ([IVX]{1,6})\\b', (m, g1, g2) => {
    const n = roman(g2);
    return n === 1 && g1 !== 'World War' ? m : g1 + ' ' + n;
  });
  t = re(t, '\\b(Henry|Louis|Elizabeth|Charles|George|Edward|James|William|Richard|Philip|Napoleon|Catherine|Benedict|John Paul|Francis|Pius|Leo|Peter|Frederick|Nicholas|Alexander) ([IVX]{1,6})\\b(?!\\.)', (m, g1, g2) => {
    const n = roman(g2);
    return n === 1 ? m : g1 + ' the ' + n + (n === 1 || n === 21 ? 'st' : n === 2 || n === 22 ? 'nd' : n === 3 || n === 23 ? 'rd' : 'th');
  });
  // links, mail, paths, files
  t = re(t, '(?:https?://|www\\.)([^\\s/)>\\]"\'`]+)[^\\s)>\\]"\'`]*?(?=[.,;:!?]*(?:[\\s)>\\]"\'`]|$))', (_, h) => {
    const e = h.replace(/[.,;:!?]+$/, '');
    return e.replace(/^www\./, '').replace(/:\d+$/, '').replaceAll('.', ' dot ') + h.slice(e.length);
  });
  t = re(t, '([\\p{L}\\p{N}_.+-]+)@([\\p{L}\\p{N}-]+(?:\\.[\\p{L}\\p{N}-]+)+)', (_, g1, g2) => codeName(g1) + ' at ' + g2.replaceAll('.', ' dot '));
  t = re(t, '(?<![\\p{L}\\p{N}_./~-])(?:(?:~|\\.{1,2}|/?[\\p{L}\\p{N}_.@+-]+)(?:/[\\p{L}\\p{N}_.@+-]+)*)?/(' + FILE + '|[\\p{L}\\p{N}_.@+-]*[\\p{L}\\p{N}_])(?::(\\d+))?(?![\\p{L}\\p{N}_/])',
    (m, g1, g2) => pathStr(m, g1, g2));
  t = re(t, '(?<![\\p{L}\\p{N}_./-])(' + FILE + ')(?::(\\d+))?(?![\\p{L}\\p{N}_/]|\\.\\p{L})',
    (_, g1, g2) => fileName(g1) + (g2 == null ? '' : ', line ' + g2));
  // names from code
  t = t.replaceAll('`', '');
  t = re(t, '\\b(?=[0-9a-f]*\\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\\b', m => spell(m.slice(0, 4)));
  t = re(t, '(?<!\\S)--([\\p{L}][\\p{L}\\p{N}-]*)', (_, g1) => 'dash dash ' + g1.replaceAll('-', ' '));
  t = re(t, '(?<!\\S)-([a-zA-Z]{1,3})(?![\\p{L}\\p{N}-])', (_, g1) => 'dash ' + spell(g1));
  t = re(t, '\\b([\\p{L}_][\\p{L}\\p{N}_]*)\\(\\)', (_, g1) => g1);
  t = re(t, '(?<![\\p{L}\\p{N}])_*[\\p{L}\\p{N}]+(?:_+[\\p{L}\\p{N}]+)+_*', m => codeName(m));
  t = re(t, '\\b\\p{Ll}{2,}(?:\\p{Lu}\\p{Ll}+)+\\b', m => codeName(m));
  t = re(t, '(?<=\\p{L})(?:::|\\.)(?=\\p{L}[\\p{L}\\p{N}]+\\b)(?![A-Za-z]\\.)', m => m === '.' ? ' dot ' : ' ');
  t = re(t, '(?<=\\p{L})[-](?=\\d)', () => ' ');
  t = re(t, '\\b(Apt\\.?|Apartment|Unit|Room|Flat|Gate|Seat|Section|Exhibit|Bldg) (\\d{1,5})([A-Z])\\b', (_, g1, g2, g3) => g1 + ' ' + num(g2) + ' ' + g3);
  t = re(t, '(?<![$\u20ac\u00a3\\p{L}\\p{N}.])(16|32|64|128|256|512|1024|2048|4096)B\\b', (_, g1) => g1 + ' bytes');
  t = re(t, '(?<![$\u20ac\u00a3\\p{L}\\p{N}.])(\\d+(?:\\.\\d+)?)B(?![\\p{L}\\p{N}/])', (_, g1) => num(g1) + ' B');
  // operators
  for (const [pat, rep] of OPS) {
    t = re(t, (rep.startsWith('is ') ? '(?:\\s+is\\b)?' : '') + '\\s*(?:' + pat + ')\\s*', () => ' ' + rep + ' ');
  }
  t = re(t, '(?<=\\s)(?:is )?([+=<>|*/])(?=\\s)', (_, g1) => ({ '+': 'plus', '=': 'equals', '<': 'is less than', '>': 'is greater than', '/': 'slash', '*': 'times' }[g1] ?? ','));
  t = re(t, '~(?=[$\u20ac\u00a3]?\\d)', () => 'about ');
  t = re(t, '(?<![\\p{L}\\p{N}])@([\\p{L}][\\p{L}\\p{N}_]*)', (_, g1) => 'at ' + codeName(g1));
  t = re(t, '(?<![\\p{L}\\p{N}&])#([\\p{L}][\\p{L}\\p{N}_]*)', (_, g1) => 'hashtag ' + codeName(g1));
  t = re(t, '(?<=\\b[A-Z]{2,6})/(?=[A-Z]{2,6}\\b)', () => ' ');
  t = re(t, '\\b(?!(?:NASA|RAM|ROM|CUDA|JSON|YAML|TOML|NATO|GIF|JPEG|PIN|SIM|BIOS|CRUD|LASER)\\b)([A-Z]{2,5})\'?s\\b', (_, g1) => spell(g1) + "'s");
  t = re(t, '(?<=\\p{L}) slash (?=\\p{L})', m => m === ' slash ' ? ' or ' : m)
    .replace(/\br or (?=\p{L})/gu, 'r slash ')
    .replace(/(?<=\d) slash (?=\d)/g, ' divided by ');
  // emoji and other signs with no sound
  return t
    .replace(/(?:(?!\u00b0)[\p{So}\p{Cs}\p{Co}\u{1F000}-\u{1FAFF}\uFE0F\u200D\u20E3])+/gu, ' ')
    .replace(/[{}[\]\\^*~|<>]+/g, ' ')
    .replace(/[ \t]+/gm, ' ')
    .replace(/ +([.,!?;:])(?=\s|$|[.,!?;:])/g, '$1');
}

function late(t) {
  t = re(t, '(?<=\\p{L})/(?=\\p{L}{2,})', () => ' or ');
  t = re(t, '(?<=\\p{L})(?=\\d)|(?<=\\d)(?=\\p{L})', () => ' ');
  t = re(t, '\\d+', m => num(m)).replace(/\s*=+\s*/g, ' equals ').replace(/[#$_@/{}]+/g, ' ').replace(/  +/g, ' ');
  return re(t, '(?<=\\p{L})\\s*--+\\s*(?=\\p{L})|(?<=[\\p{L}.,!?"])\\s+[-\u2013\u2014]+\\s+', () => ', ')
    .replace(/\s*,(?:\s*,)+/g, ',')
    .replace(/([.!?])\s*,/g, '$1');
}

// --- Text (short forms, pronunciation, sentence splitting) ---
const MAX = 50;

const SHORT = new Map(
  ('ngl=not gonna lie|idk=I don\'t know|idc=I don\'t care|idgaf=I don\'t give a fuck|wtf=what the fuck|wth=what the hell|tf=the fuck|tbh=to be honest|imo=in my opinion'
    + '|imho=in my humble opinion|af=as fuck|asf=as fuck|omg=oh my god|omfg=oh my fucking god|btw=by the way|fyi=for your information|smh=shaking my head|stfu=shut the fuck up|gtfo=get the fuck out'
    + '|lmao=laughing my ass off|lmfao=laughing my fucking ass off|rofl=rolling on the floor laughing|brb=be right back|afaik=as far as I know|iirc=if I remember correctly|ikr=I know, right'
    + '|nvm=never mind|jk=just kidding|rn=right now|fr=for real|istg=I swear to god|ffs=for fuck\'s sake|fml=fuck my life|pls=please|plz=please|thx=thanks|ty=thank you|np=no problem'
    + '|ppl=people|bc=because|cuz=because|tmr=tomorrow|tldr=too long, didn\'t read|bs=bullshit|mf=motherfucker|lgtm=looks good to me|ur=your|yt=YouTube|irl=in real life|tbf=to be fair|lmk=let me know|wdym=what do you mean|hmu=hit me up|wyd=what are you doing|wya=where are you at|smth=something|sth=something|msg=message|msgs=messages|tho=though|thru=through|prolly=probably|obv=obviously|nsfw=not safe for work|wip=work in progress|eod=end of day|afk=away from keyboard|ftw=for the win|ymmv=your mileage may vary|iykyk=if you know, you know|gg=good game|dm=D M|dms=D M\'s|asap=A S A P|ik=I know|ily=I love you|gn=good night|gm=good morning|hbu=how about you|wbu=what about you|ofc=of course|abt=about|kk=okay|pov=point of view|ttyl=talk to you later|tysm=thank you so much|jfc=Jesus fucking Christ|atm=at the moment|bf=boyfriend|gf=girlfriend|bff=best friend|bday=birthday|cya=see you|rly=really|srsly=seriously|cus=because|coz=because|nginx=engine X|kubectl=cube control')
    .split('|').map(x => { const e = x.indexOf('='); return [x.slice(0, e), x.slice(e + 1)]; })
);

const SOUND = new Map(
  ('json=Jason|api=A P I|apis=A P I\'s|cli=C L I|ssh=S S H|sql=sequel|sqlite=sequel light|postgresql=Postgres|mysql=my sequel|readme=read me|stderr=standard error|stdout=standard out|stdin=standard in'
    + '|chmod=change mod|env=environment|oauth=oh auth|enum=ee-num|enums=ee-nums|struct=strukt|structs=strukts|tuple=tupple|tuples=tupples|mutex=mew-tex|ascii=asky|gui=gooey|guis=gooeys|mkdir=make dir|chown=change own|wifi=why fye|deque=deck|ugh=uggh|hmm=hum|hm=hum|hmmm=hum|oops=whoops|shh=shush|facade=fuh-sahd|cliche=klee-shay|segue=segway|gnocchi=nyoki|indict=in-dite|indicted=in-dited|subtle=suttle|subtly=suttly|pwned=pohned'
    + '|asshole=ass hole|assholes=ass holes|asshat=ass hat|asshats=ass hats|dumbass=dumb ass|dumbasses=dumb asses|badass=bad ass|jackass=jack ass|bullshit=bull shit|horseshit=horse shit|dipshit=dip shit|shithole=shit hole'
    + '|motherfucker=mother fucker|clusterfuck=cluster fuck|goddamn=god damn|deadass=dead ass|smartass=smart ass|smartasses=smart asses|halfassed=half assed|shitshow=shit show')
    .split('|').map(x => { const e = x.indexOf('='); return [x.slice(0, e), x.slice(e + 1)]; })
);

const LOUD = new Set('ngl idk idc idgaf wtf wth tbh imho omg omfg btw fyi smh stfu gtfo lmao lmfao rofl brb afaik iirc nvm lgtm ffs fml tldr istg irl nsfw jfc ymmv asap tysm ttyl pls thx'.split(' '));
const CAP2 = new Set('np ty ur ik gn gm yt'.split(' '));

function keep(w) {
  const l = w.toLowerCase();
  if (w === l) return false;
  return w.length > 1 && isUpper(w[1]) ? !LOUD.has(l) : w.length === 2 && !CAP2.has(l);
}

const expand = t => t.replace(/(?<![\p{L}\p{N}_./\\@#$=:'-])(?<!\d |dot )\p{L}{2,7}(?![\p{L}\p{N}_/\\@=:'(-]|\.\p{L})/gu, m => keep(m) ? m : (SHORT.get(m.toLowerCase()) ?? m));
const sound = t => t.replace(/(?<![\p{L}\p{N}]|dot )\p{L}{2,12}(?![\p{L}\p{N}])/gu, m => SOUND.get(m.toLowerCase()) ?? m);

function smaller(s, count) {
  const out = [];
  for (const c of s.split(/(?<=[,;:]) /u)) {
    let cur = '';
    for (const w of c.split(' ')) {
      const len = count(w) <= MAX ? w.length : 12;
      for (let i = 0, e; i < w.length; i = e) {
        e = Math.min(w.length, i + len);
        if (e < w.length) {
          const cc = w.charCodeAt(e);
          if (cc >= 0xDC00 && cc <= 0xDFFF) e++;
        }
        const p = w.slice(i, e);
        if (cur.length > 0 && count(cur + ' ' + p) > MAX) { out.push(cur); cur = ''; }
        cur = cur ? cur + ' ' + p : p;
      }
    }
    if (cur.length > 0) out.push(cur);
  }
  return out;
}

function addSentence(out, c) {
  let s = c.trim();
  if (!/[\p{L}\p{N}]/u.test(s)) return;
  const core = s.replace(/["'\u201d)\]\u00bb ]+$/g, '');
  const close = s.slice(core.length).trim();
  const e = core[core.length - 1];
  if (',;:-'.includes(e)) s = core.replace(/[,;:\- ]+$/, '') + '.' + close;
  else if (!'.!?\u2026'.includes(e)) s += '.';
  out.push(s[0].toUpperCase() + s.slice(1));
}

export function init(pieces, units) {
  loadTokens(pieces);
  loadUnits(units);
}

export function sentences(text) {
  const count = s => encode(s).length;
  text = sound(late(words(expand(plain(text)))))
    .replaceAll('\u2013', ',').replaceAll('\u2014', ',').replaceAll('\u2019', "'").replaceAll('\u2018', "'")
    .replace(/(?:\r\n|[\r\n\u000b\u000c\u0085\u2028\u2029])\s*/g, '\n').trim();
  const out = [];
  for (const line of text.split('\n')) {
    let cur = '';
    for (const s of line.replace(/\s+/g, ' ').split(/(?<=[.!?\u2026]["')\]]?)(?<! [ap]\.m\.) |(?<= [ap]\.m\.) (?=\p{Lu})/u)) {
      if (cur.length > 0 && out.length === 0) { addSentence(out, cur); cur = ''; }
      for (const part of count(s) <= MAX ? [s] : smaller(s, count)) {
        if (cur.length > 0 && count(cur + ' ' + part) > MAX) { addSentence(out, cur); cur = ''; }
        cur = cur ? cur + ' ' + part : part;
      }
    }
    addSentence(out, cur);
  }
  return out;
}
