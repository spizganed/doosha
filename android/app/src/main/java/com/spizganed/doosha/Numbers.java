package com.spizganed.doosha;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.function.Function;
import java.util.regex.*;

/** Digits to English words: dates, times, money, measurements, versions, ranges. The voice model reads bare digits badly. */
final class Numbers {
    private static final String[] ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ");
    private static final String[] TENS = ",,twenty,thirty,forty,fifty,sixty,seventy,eighty,ninety".split(",");
    private static final String[] MONTHS = "January February March April May June July August September October November December".split(" ");
    private static final Map<String, String[]> UNITS = new HashMap<>(); // symbol -> singular, plural
    private static String UNIT; // regex group of all symbols

    /** res/raw/units.txt: symbol|singular|plural; no plural = the first noun + s. Call once before words(). */
    static void load(InputStream in) throws IOException {
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            for (String l; (l = r.readLine()) != null; ) if (!l.startsWith("#") && !l.isEmpty()) { String[] p = l.split("\\|"); UNITS.put(p[0], new String[]{p[1], p.length > 2 ? p[2] : p[1] + "s"}); }
        }
        List<String> k = new ArrayList<>(UNITS.keySet()); k.sort((a, b) -> b.length() - a.length());
        StringBuilder b = new StringBuilder("("); for (int i = 0; i < k.size(); i++) { if (i > 0) b.append('|'); b.append(Pattern.quote(k.get(i))); } UNIT = b.append(")(?![\\p{L}\\p{N}_/²³])").toString();
    }

    private static final String N = "\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?", PRE = "(?<![\\p{L}\\p{N}_./:-])", END = "(?![\\p{L}\\p{N}_]|[.,:/-]\\d)";
    private static final String MON = "(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\\.(?= ))?";
    // money: signs, and every ISO 4217 code with the name that Java knows (CLDR)
    private static final Map<String, String[]> SIGN = new HashMap<>(); // sign -> one, many, small coin
    private static final String CODES;
    static {
        for (String x : ("$ dollar dollars cent|US$ US_dollar US_dollars cent|A$ Australian_dollar Australian_dollars cent|C$ Canadian_dollar Canadian_dollars cent|CA$ Canadian_dollar Canadian_dollars cent|NZ$ New_Zealand_dollar New_Zealand_dollars cent|HK$ Hong_Kong_dollar Hong_Kong_dollars cent|R$ real reais centavo"
            + "|€ euro euros cent|£ pound pounds penny|¥ yen yen|₹ rupee rupees paisa|₩ won won|₽ ruble rubles kopeck|₺ lira lira|₴ hryvnia hryvnias|₫ dong dong|฿ baht baht|₪ shekel shekels|₱ peso pesos centavo|₦ naira naira|₿ bitcoin bitcoins|zł zloty zlotys grosz|Kč koruna korunas").split("\\|")) { String[] p = x.replace('_', '~').split(" "); for (int i = 0; i < p.length; i++) p[i] = p[i].replace('~', ' '); SIGN.put(p[0], Arrays.copyOfRange(p, 1, p.length)); }
        StringBuilder j = new StringBuilder();
        for (Currency c : Currency.getAvailableCurrencies()) { if (j.length() > 0) j.append('|'); j.append(c.getCurrencyCode()); }
        CODES = "(" + (j + "|").replaceAll("\\b(?:ALL|TOP|CUP|SOS|AMD|PHP|PEN|CVE|STD|GIP|CRC|MOP|TRY|LAK|BAM|GEL|MAD|COP|ANG|BOB|RON|LSL|MGA|KIP|XXX|XTS|USS|USN|CHE|CHW|COU|UYI|BOV|MXV|SVC|ZWL|TJS|DOP)\\|", "") + "BTC|ETH|USDT|TRY|RON)"; // without codes that are words or names
    }

    private static String[] coin(String c) {
        if (SIGN.containsKey(c)) return SIGN.get(c);
        switch (c) { case "EUR": return SIGN.get("€"); case "GBP": return SIGN.get("£"); case "BTC": return SIGN.get("₿"); case "ETH": return new String[]{"ether", "ether"}; case "USDT": return new String[]{"tether", "tether"}; default: }
        String n = Currency.getInstance(c).getDisplayName(Locale.ENGLISH); int k = n.lastIndexOf(' ') + 1; n = n.substring(0, k) + n.substring(k).toLowerCase(Locale.ROOT); // Swiss Franc -> Swiss franc
        if (n.matches(".*(yuan|yen|won|baht|rand|dong|ringgit|kwacha|naira|birr|riyal|s)")) return new String[]{n, n};
        return new String[]{n, n.endsWith("krone") ? n + "r" : n.endsWith("krona") ? n.substring(0, n.length() - 1) + "or" : n + "s"};
    }

    private static final Map<String, Pattern> CACHE = new java.util.concurrent.ConcurrentHashMap<>(); // compiling the rules took longer than the first 80 ms of sound
    static Pattern compiled(String regex) { return CACHE.computeIfAbsent(regex, Pattern::compile); }

    private static String re(String text, String regex, Function<Matcher, String> f) {
        Matcher m = compiled(regex).matcher(text); StringBuffer o = new StringBuffer();
        while (m.find()) { String r = f.apply(m); m.appendReplacement(o, Matcher.quoteReplacement(r == null ? m.group() : r)); }
        return m.appendTail(o).toString();
    }

    static String words(String t) {
        t = t.replace("½", " 1/2").replace("¼", " 1/4").replace("¾", " 3/4").replace("⅓", " 1/3").replace("⅔", " 2/3").replaceAll("(?<!\\d) (?=\\d/\\d)", " ").replace('\u2212', '-');
        t = re(t, "\\b0x([0-9a-fA-F]{1,16})\\b", m -> "zero X " + spell(m.group(1)));
        t = re(t, "(?i)(\\bbetween \\S*\\d\\S*?) ?[-\u2013] ?(?=\\S?\\d)", m -> m.group(1) + " and ");
        t = re(t, "(?i)(?<=\\b(?:in|took|time of) )(\\d{1,2}):([0-5]\\d)(?! ?[ap]\\.?m)" + END, m -> num(m.group(1)) + " minutes " + num(m.group(2).replaceFirst("^0(?=\\d)", ""))); // ran it in 24:30
        // phone numbers
        t = re(t, "(?<![\\p{L}\\p{N}.-])(\\+\\d{1,3}[ .-]?)?\\(?(\\d{3})\\)?[ .-](\\d{3})[ .-](\\d{4})" + END, m -> (m.group(1) == null ? "" : "plus " + digits(m.group(1).replaceAll("\\D", "")) + ", ") + digits(m.group(2)) + ", " + digits(m.group(3)) + ", " + digits(m.group(4)));
        t = re(t, "(?<![\\p{L}\\p{N}.-])\\+(\\d{2,3}(?: \\d{2,4}){2,5})" + END, m -> { StringBuilder j = new StringBuilder(); for (String x : m.group(1).split(" ")) { if (j.length() > 0) j.append(", "); j.append(digits(x)); } return "plus " + j; });
        t = re(t, "(?i)(?<=\\b(?:call|dial|phone|text|number|tel|ring|fax)[:.]? (?:is |me at |us at |at )?)(\\d{3})-(\\d{4})" + END, m -> digits(m.group(1)) + ", " + digits(m.group(2)));
        t = re(t, PRE + "(" + N + ") - (" + N + ")(?=\\s*=|\\s*equals)", m -> num(m.group(1)) + " minus " + num(m.group(2)));
        t = re(t, PRE + "([1-9]0{1,3})s(?= of\\b)", m -> m.group(1).length() == 2 ? "tens" : m.group(1).length() == 3 ? "hundreds" : "thousands");
        t = re(t, PRE + "(\\d+) ?h(?:rs?)? ?(\\d{1,2}) ?m(?:ins?)?(?: ?(\\d{1,2}) ?s)?\\b", m -> num(m.group(1)) + (m.group(1).equals("1") ? " hour " : " hours ") + num(m.group(2)) + (m.group(2).equals("1") ? " minute" : " minutes") + (m.group(3) == null ? "" : " " + num(m.group(3)) + " seconds"));
        t = re(t, PRE + "(\\d+)m(?= (?:ago|left|later|\\d+ ?s)\\b)", m -> num(m.group(1)) + (m.group(1).equals("1") ? " minute" : " minutes"));
        t = re(t, PRE + "401\\(?k\\)?(?![\\p{L}\\p{N}])", m -> "four oh one K");
        t = re(t, PRE + "([23])[dD]\\b(?! (?:ago|left|later))", m -> num(m.group(1)) + " D"); t = re(t, PRE + "([2-6])[gG]\\b(?! of\\b)", m -> num(m.group(1)) + " G"); t = re(t, PRE + "([248])K\\b", m -> num(m.group(1)) + " K");
        t = re(t, PRE + "(\\d+) ([NSEW])\\.? (?=\\p{Lu}\\p{Ll}|\\d+(?:st|nd|rd|th))", m -> num(m.group(1)) + (m.group(2).equals("N") ? " North " : m.group(2).equals("S") ? " South " : m.group(2).equals("E") ? " East " : " West "));
        t = re(t, PRE + "(" + N + ") min\\b(?=.{0,12}\\bmax\\b)", m -> num(m.group(1)) + " minimum"); t = re(t, PRE + "(\\d{4,}) bps\\b", m -> num(m.group(1)) + " bits per second");
        t = re(t, PRE + "(?:(16):(9|10)|(21):(9)|(4):(3))\\b(?! ?[aApP]\\.?[mM])", m -> { int k = m.group(1) != null ? 1 : m.group(3) != null ? 3 : 5; return num(m.group(k)) + " to " + num(m.group(k + 1)); });
        t = re(t, PRE + "0:([0-5]\\d)" + END, m -> "zero " + num(m.group(1)));
        // dates
        t = re(t, PRE + "(\\d{4}-\\d{2}-\\d{2})[T ](\\d{2}:\\d{2}(?::\\d{2})?)(?:\\.\\d+)?(Z|[+-]\\d{2}:?\\d{2})?(?![\\p{L}\\p{N}])", m -> m.group(1) + " at " + m.group(2) + ("Z".equals(m.group(3)) ? " U T C" : ""));
        t = re(t, PRE + "(\\d{4})[-/](\\d{1,2})[-/](\\d{1,2})" + END, m -> date(m.group(3), m.group(2), m.group(1)));
        t = re(t, PRE + "((?:19|20)\\d\\d)-(0[1-9]|1[0-2])" + END, m -> MONTHS[Integer.parseInt(m.group(2)) - 1] + " " + year(Integer.parseInt(m.group(1))));
        t = re(t, PRE + "(\\d{1,2})\\.(\\d{1,2})\\.(\\d{4})" + END, m -> date(m.group(1), m.group(2), m.group(3)));
        t = re(t, PRE + "(\\d{1,2})/(\\d{1,2})/(\\d{4})" + END, m -> Integer.parseInt(m.group(1)) > 12 ? date(m.group(1), m.group(2), m.group(3)) : date(m.group(2), m.group(1), m.group(3))); // month first, unless it cannot be
        t = re(t, "\\b" + MON + " (\\d{1,2})(?:st|nd|rd|th)? ?[-\u2013] ?(\\d{1,2})(?:st|nd|rd|th)?(?:,? (\\d{4}))?" + END, m -> { String a = date(m.group(2), m.group(1), null); return a == null || Integer.parseInt(m.group(3)) > 31 ? null : a + " to " + ordinal(Integer.parseInt(m.group(3))) + (m.group(4) == null ? "" : ", " + year(Integer.parseInt(m.group(4)))); });
        t = re(t, "\\b" + MON + " (\\d{1,2})(?:st|nd|rd|th)?(?:,? (\\d{4}))?" + END, m -> date(m.group(2), m.group(1), m.group(3)));
        t = re(t, "\\b([Tt]he) (\\d{1,2})(?:st|nd|rd|th) (?:of )?" + MON + "(?![\\p{L}])(?:,? (\\d{4})" + END + ")?", m -> Integer.parseInt(m.group(2)) > 31 ? null : m.group(1) + " " + ordinal(Integer.parseInt(m.group(2))) + " of " + month(m.group(3)) + (m.group(4) == null ? "" : ", " + year(Integer.parseInt(m.group(4)))));
        t = re(t, PRE + "(\\d{1,2})(?:st|nd|rd|th)? (?:of )?" + MON + "(?![\\p{L}])(?:,? (\\d{4})" + END + ")?", m -> date(m.group(1), m.group(2), m.group(3)));
        t = re(t, "\\b" + MON + ",? ((?:19|20)\\d\\d)" + END, m -> month(m.group(1)) + " " + year(Integer.parseInt(m.group(2))));
        t = re(t, PRE + "(1[1-9]|20)(\\d)0'?s\\b", m -> { if (m.group(1).equals("20") && m.group(2).equals("0")) return "two thousands"; return say(Long.parseLong(m.group(1))) + " " + decade(m.group(2)); });
        t = re(t, "(?i)\\b(the|my|his|her|their|your|our|early|late|mid|and|to)([ -])'?([1-9])0'?s\\b", m -> m.group(1) + " " + decade(m.group(3)));
        t = re(t, "(?<!\\S)'([2-9])0s\\b", m -> decade(m.group(1)));
        // times
        t = re(t, PRE + "(\\d{1,2}:[0-5]\\d) ?[-\u2013] ?(?=\\d{1,2}:[0-5]\\d)", m -> m.group(1) + " to ");
        t = re(t, PRE + "(\\d{1,2}) ?[-\u2013] ?(?=\\d{1,2} ?[aApP]\\.?[mM]\\b)", m -> num(m.group(1)) + " to ");
        t = re(t, PRE + "(\\d{1,2}):([0-5]\\d)(?::([0-5]\\d))?(?: ?([aApP])\\.?[mM]\\b\\.?)?(?:Z\\b)?" + END, m -> time(m));
        t = re(t, PRE + "(1[0-2]|0?[1-9]) ?([aApP])\\.?[mM]\\b\\.?", m -> say(Long.parseLong(m.group(1))) + " " + m.group(2).toLowerCase(Locale.ROOT) + ".m.");
        t = re(t, PRE + "(\\d{1,3}):(\\d{1,3})" + END, m -> num(m.group(1)) + " to " + num(m.group(2))); // 16:9
        // money
        String big = "(?: ?(k|K|m|mn|mm|M|bn|B|tn|T|thousand|million|billion|trillion)\\b)?", sign = "((?:US|CA|NZ|HK|[ACR])?\\$|[€£¥₹₩₽₺₴₫฿₪₱₦₿])";
        t = re(t, "(?<!\\S)-(?=" + sign + "\\d)", m -> "minus ");
        t = re(t, sign + " ?(" + N + ")" + big + " ?[-\u2013] ?" + sign + "?(" + N + ")" + big + END, m -> num(m.group(2)) + (m.group(3) == null ? "" : " " + scale(m.group(3))) + " to " + num(m.group(5)) + (m.group(6) == null ? "" : " " + scale(m.group(6))) + " " + coin(m.group(1))[1]);
        t = re(t, sign + " ?(" + N + ")" + big + END, m -> money(m.group(1), m.group(2), m.group(3)));
        t = re(t, PRE + "(" + N + ")" + big + " ?([€£¥₹₩₽₺₴₫฿₪₱₦₿]|zł|Kč)" + "(?![\\p{L}\\p{N}])", m -> money(m.group(3), m.group(1), m.group(2)));
        t = re(t, PRE + "(" + N + ")¢", m -> num(m.group(1)) + (m.group(1).equals("1") ? " cent" : " cents"));
        t = re(t, "\\b(USD|EUR|GBP|CHF|PLN|JPY|CNY|INR|KRW|SEK|NOK|DKK|CZK|HUF|UAH|BRL|MXN|ZAR|THB|AED|SGD|HKD|AUD|CAD|NZD|ILS|RUB|BTC|ETH) ?(" + N + ")" + big + END, m -> money(m.group(1), m.group(2), m.group(3)));
        t = re(t, PRE + "(" + N + ")" + big + " ?" + CODES + "\\b", m -> money(m.group(3), m.group(1), m.group(2)));
        // versions and addresses: 1.2.3, v2.0
        t = re(t, "(?<![\\p{L}\\p{N}_./:-])(v?)(\\d+(?:\\.\\d+){2,})" + END + "|(?<![\\p{L}\\p{N}_./:-])(v)(\\d+(?:\\.\\d+)?)" + END, m -> { boolean a = m.group(2) != null; String s = a ? m.group(2) : m.group(4); StringBuilder j = new StringBuilder(); for (String x : s.split("\\.")) { if (j.length() > 0) j.append(" point "); j.append(num(x)); } return (a && m.group(1).isEmpty() ? "" : "version ") + j; });
        // status codes: 502 = five oh two
        t = re(t, "(?i)\\b(HTTP|error|status|code|exit|returns?|returned|got)( an?| code| error)? ([1-5])0([1-9])" + END, m -> m.group(1) + (m.group(2) == null ? "" : m.group(2)) + " " + digits(m.group(3)) + " oh " + digits(m.group(4)));
        // 3/4 tsp, 1 1/2 cups
        t = re(t, PRE + "(?:(\\d+) )?(\\d{1,2})/(\\d{1,2}) ?" + UNIT, m -> { String f = fraction(m.group(2), m.group(3)); return f == null ? null : m.group(1) == null ? f + " " + UNITS.get(m.group(4))[0] : num(m.group(1)) + " and " + f.replaceFirst("^one ", "a ") + " " + UNITS.get(m.group(4))[1]; });
        t = re(t, PRE + "(\\d{1,2}) x (\\d{1,2})" + END, m -> num(m.group(1)) + " times " + num(m.group(2)));
        // sizes, heights, ranges, measurements
        t = re(t, PRE + "(\\d{1,5}) ?[x\u00d7] ?(\\d{1,5})(?: ?[x\u00d7] ?(\\d{1,5}))?" + "(?![\\p{N}])", m -> pair(m.group(1)) + " by " + pair(m.group(2)) + (m.group(3) == null ? "" : " by " + pair(m.group(3))));
        t = re(t, PRE + "(\\d)'(\\d{1,2})(?:\"|'')?(?![\\p{L}\\p{N}])", m -> num(m.group(1)) + " foot " + num(m.group(2)));
        t = re(t, PRE + "(\\d{1,3})\"(?=\\s\\p{L})", m -> num(m.group(1)) + " inch");
        t = re(t, PRE + "(" + N + ")(?: ?" + UNIT + ")? ?[-\u2013] ?(" + N + ")(?: ?" + UNIT + "|" + END + ")", m -> m.group(4) != null && m.group(4).matches("in|A|N|J|us") ? any(m.group(1)) + " to " + any(m.group(3)) + " " + m.group(4)
            : any(m.group(1)) + (m.group(2) == null || m.group(2).equals(m.group(4)) ? "" : " " + UNITS.get(m.group(2))[1]) + " to " + any(m.group(3)) + (m.group(4) == null ? "" : " " + UNITS.get(m.group(4))[1]));
        t = re(t, PRE + "(" + N + ")-(" + "mm|cm|m|km|ft|kg|g|lb|oz|ml|mL|L|MB|GB|TB|ms|min|hr|MP|W|V)\\b(?=[ -]\\p{L})", m -> num(m.group(1)) + " " + UNITS.get(m.group(2))[0]); // a 50-mm lens
        t = re(t, "(?<![\\p{L}\\p{N}_./:-])(-?)(" + N + ")( ?)" + UNIT + "( (?:SSD|HDD|NVMe|drive|disk|battery|screen|display|monitor|TV|lens|video|file|page|engine|motor|charger|adapter|cable|limit|bag|box|bottle|can|pack|run|race|drive|walk|flight|context|buffer|window|delay|timeout|chunk|frame)\\b)?", m -> { String u = m.group(4); boolean gap = m.group(3).equals(" ");
            if (gap && (u.equals("us") || u.equals("B") || u.equals("in") || u.equals("A") || u.equals("d") || u.equals("mo") || u.equals("N") || u.equals("J"))) return null; // words or names more often than units
            return (m.group(1).isEmpty() ? "" : "minus ") + num(m.group(2)) + " " + UNITS.get(u)[m.group(2).equals("1") || m.group(5) != null ? 0 : 1] + (m.group(5) == null ? "" : m.group(5)); });
        t = re(t, PRE + "([248])K(?= (?:video|display|TV|screen|monitor|resolution|movie|footage|HDR))", m -> num(m.group(1)) + " K");
        t = re(t, PRE + "(" + N + ")([kKM]| ?bn| ?mn)(\\+?)(?![\\p{L}\\p{N}/])", m -> num(m.group(1)) + " " + scale(m.group(2).trim()) + (m.group(3).isEmpty() ? "" : " plus"));
        // the rest
        t = re(t, PRE + "(\\d+) (\\d)/(\\d{1,2})" + END, m -> { String f = fraction(m.group(2), m.group(3)); return f == null ? null : num(m.group(1)) + " and " + f.replaceFirst("^one ", "a "); });
        t = re(t, PRE + "(\\d{1,2})/(\\d{1,2})" + END, m -> { if (m.group().equals("24/7")) return "twenty-four seven"; if (m.group().equals("9/11")) return "nine eleven"; String f = fraction(m.group(1), m.group(2)); return f != null ? f : num(m.group(1)) + " out of " + num(m.group(2)); });
        t = re(t, PRE + "(\\d+)(?:st|nd|rd|th)\\b", m -> m.group(1).length() > 9 ? null : ordinal(Long.parseLong(m.group(1))));
        t = re(t, PRE + "(" + N + ")x\\b", m -> num(m.group(1)) + " times");
        t = re(t, "#(\\d{1,9})" + END, m -> "number " + num(m.group(1)));
        t = re(t, PRE + "(1[1-9]\\d\\d|20\\d\\d)" + END, m -> year(Integer.parseInt(m.group(1))));
        t = re(t, "(?<![\\p{L}\\p{N}_./:-])(-?)(" + N + ")(\\+?)" + END, m -> (m.group(1).isEmpty() ? "" : "minus ") + num(m.group(2)) + (m.group(3).isEmpty() ? "" : " plus"));
        t = re(t, "(?<=\\p{L})/(?=(?:month|mo|year|yr|week|wk|day|night|hour|hr|h|minute|min|second|sec|person|user|seat|unit|kg|km|token|request)\\b)", m -> " per ");
        return t.replaceAll("\\b([ap])\\.m\\.\\.", "$1.m.");
    }

    private static String any(String n) { return n.matches("1[1-9]\\d\\d|20\\d\\d") ? year(Integer.parseInt(n)) : num(n); }
    private static String pair(String n) { return n.length() == 4 && !n.endsWith("00") ? say(Long.parseLong(n.substring(0, 2))) + " " + (n.charAt(2) == '0' ? "oh " : "") + say(Long.parseLong(n.substring(2))) : num(n); } // 1920 = nineteen twenty
    private static String decade(String d) { return d.equals("0") ? "hundreds" : d.equals("1") ? "tens" : TENS[d.charAt(0) - '0'].replaceAll("y$", "ies"); }
    private static String scale(String s) { switch (s) { case "k": case "K": return "thousand"; case "m": case "mn": case "mm": case "M": return "million"; case "bn": case "B": return "billion"; case "tn": case "T": return "trillion"; default: return s; } }
    private static String fraction(String a, String b) {
        int n = Integer.parseInt(a), d = Integer.parseInt(b);
        if (d == 2 && n == 1) return "one half";
        if (!(d == 3 || d == 4 || (d == 5 || d == 6 || d == 8 || d == 10) && n == 1) || n < 1 || n >= d) return null;
        return say(n) + " " + (d == 4 ? "quarter" : ordinal(d)) + (n > 1 ? "s" : "");
    }
    static String spell(String s) { StringBuilder j = new StringBuilder(); for (char c : s.toUpperCase(Locale.ROOT).toCharArray()) { if (j.length() > 0) j.append(' '); j.append(Character.isDigit(c) ? ONES[c - '0'] : String.valueOf(c)); } return j.toString(); }
    private static String month(String mon) { for (String x : MONTHS) if (x.startsWith(mon.substring(0, 3))) return x; return mon; }

    private static String date(String d, String mon, String y) {
        int day = Integer.parseInt(d), k = -1;
        if (Character.isDigit(mon.charAt(0))) k = Integer.parseInt(mon) - 1; else for (int i = 0; i < 12; i++) if (MONTHS[i].startsWith(mon.substring(0, 3))) k = i;
        if (day < 1 || day > 31 || k < 0 || k > 11) return null;
        return MONTHS[k] + " " + ordinal(day) + (y == null ? "" : ", " + year(Integer.parseInt(y)));
    }

    private static String time(Matcher m) {
        int h = Integer.parseInt(m.group(1)), min = Integer.parseInt(m.group(2)); String ap = m.group(4);
        if (h > 24 || h == 24 && min > 0) return null;
        if (m.group(3) != null) return say(h) + " " + (min < 10 ? "oh " : "") + say(min) + " and " + say(Integer.parseInt(m.group(3))) + " seconds" + (ap == null ? "" : " " + ap.toLowerCase(Locale.ROOT) + ".m.");
        String end = ap != null ? " " + ap.toLowerCase(Locale.ROOT) + ".m." : h > 12 && h < 24 ? " p.m." : h == 0 || h == 24 ? " a.m." : "";
        return say(h % 12 == 0 ? 12 : h % 12) + (min == 0 ? end.isEmpty() ? " o'clock" : "" : (min < 10 ? " oh " : " ") + say(min)) + end;
    }

    private static String money(String c, String n, String scale) {
        String[] w = coin(c); String[] p = n.replace(",", "").split("\\.");
        if (scale != null) return num(n) + " " + scale(scale) + " " + w[1];
        if (p.length == 1) return num(n) + " " + w[n.equals("1") ? 0 : 1];
        if (p[1].length() != 2 || w.length < 3) return num(n.replaceAll("\\.?0+$", "")) + " " + w[1];
        int small = Integer.parseInt(p[1]); String many = w[2].equals("penny") ? "pence" : w[2].equals("grosz") ? "groszy" : w[2].equals("paisa") ? "paise" : w[2] + "s", s = say(small) + " " + (small == 1 ? w[2] : many), b = num(p[0]) + " " + w[p[0].equals("1") ? 0 : 1];
        return small == 0 ? b : p[0].equals("0") ? s : b + " and " + s;
    }

    /** "1,234.5" to words; a leading zero or more than 12 digits: digit by digit. */
    static String num(String s) {
        s = s.replace(",", ""); int dot = s.indexOf('.'); String i = dot < 0 ? s : s.substring(0, dot);
        String o = i.length() > 12 || i.length() > 1 && i.charAt(0) == '0' ? digits(i) : say(Long.parseLong(i));
        return dot < 0 ? o : o + " point " + digits(s.substring(dot + 1));
    }

    static String digits(String s) { StringBuilder j = new StringBuilder(); for (char c : s.toCharArray()) { if (j.length() > 0) j.append(' '); j.append(ONES[c - '0']); } return j.toString(); }

    private static String year(int y) {
        int a = y / 100, b = y % 100;
        if (y < 1100 || y > 2099 || y >= 2000 && y < 2010) return say(y);
        return say(a) + " " + (b == 0 ? "hundred" : (b < 10 ? "oh " : "") + say(b));
    }

    private static String ordinal(long n) {
        String s = say(n); int i = Math.max(s.lastIndexOf(' '), s.lastIndexOf('-')) + 1; String w = s.substring(i), r;
        switch (w) { case "one": r = "first"; break; case "two": r = "second"; break; case "three": r = "third"; break; case "five": r = "fifth"; break; case "eight": r = "eighth"; break; case "nine": r = "ninth"; break; case "twelve": r = "twelfth"; break;
            default: r = w.endsWith("y") ? w.substring(0, w.length() - 1) + "ieth" : w + "th"; }
        return s.substring(0, i) + r;
    }

    private static String say(long n) {
        if (n < 20) return ONES[(int) n];
        if (n < 100) return TENS[(int) n / 10] + (n % 10 == 0 ? "" : "-" + ONES[(int) n % 10]);
        long[] size = {1_000_000_000, 1_000_000, 1000, 100}; String[] name = {"billion", "million", "thousand", "hundred"};
        for (int i = 0; ; i++) if (n >= size[i]) return say(n / size[i]) + " " + name[i] + (n % size[i] == 0 ? "" : " " + say(n % size[i]));
    }
}
