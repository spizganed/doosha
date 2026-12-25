package com.spizganed.doosha;

import java.util.*;
import java.util.function.Function;
import java.util.regex.*;

/** Chat and code text to plain sentences: Markdown, links, paths, names from code, operators, hashes, emoji. Runs before Numbers. */
final class Chat {
    private static final Map<String, String> EXT = Map.ofEntries(Map.entry("py", "pie"), Map.entry("js", "J S"), Map.entry("ts", "T S"), Map.entry("tsx", "T S X"), Map.entry("jsx", "J S X"), Map.entry("rs", "R S"), Map.entry("sh", "S H"),
        Map.entry("md", "M D"), Map.entry("yml", "yaml"), Map.entry("txt", "text"), Map.entry("cpp", "C P P"), Map.entry("kt", "K T"), Map.entry("css", "C S S"), Map.entry("html", "H T M L"), Map.entry("xml", "X M L"),
        Map.entry("png", "P N G"), Map.entry("svg", "S V G"), Map.entry("wav", "wave"), Map.entry("apk", "A P K"), Map.entry("exe", "E X E"), Map.entry("pt", "P T"), Map.entry("c", "C"), Map.entry("h", "H"),
        Map.entry("json", "Jason"), Map.entry("toml", "toml"), Map.entry("java", "java"), Map.entry("go", "go"), Map.entry("yaml", "yaml"), Map.entry("lock", "lock"), Map.entry("log", "log"), Map.entry("env", "env"), Map.entry("zip", "zip"), Map.entry("tar", "tar"),
        Map.entry("kts", "K T S"), Map.entry("gradle", "gradle"), Map.entry("sql", "S Q L"), Map.entry("csv", "C S V"), Map.entry("pdf", "P D F"), Map.entry("conf", "conf"), Map.entry("bin", "bin"), Map.entry("so", "S O"));
    private static final String FILE = "[\\p{L}\\p{N}_.-]*\\.(?:" + String.join("|", longestFirst(EXT.keySet())) + ")";

    private static List<String> longestFirst(Set<String> s) { List<String> l = new ArrayList<>(s); l.sort((a, b) -> b.length() != a.length() ? b.length() - a.length() : a.compareTo(b)); return l; }

    private static String re(String text, String regex, Function<Matcher, String> f) {
        Matcher m = Numbers.compiled(regex).matcher(text); StringBuffer o = new StringBuffer();
        while (m.find()) m.appendReplacement(o, Matcher.quoteReplacement(f.apply(m)));
        return m.appendTail(o).toString();
    }

    static String plain(String t) {
        t = t.replace('\u2019', '\'').replace('\u2018', '\'').replace('\u201c', '"').replace('\u201d', '"').replace('\u00a0', ' ');
        // the model has no accented letters: plain ones (caf\u00e9 -> cafe), Polish l with stroke as it sounds
        t = Norm.nfd(t.replace("\u00df", "ss").replace('\u0142', 'w').replace('\u0141', 'W').replace('\u00f8', 'o').replace("\u00e6", "ae")).replaceAll("(?<=[A-Za-z])\\p{Mn}+", "");
        t = Norm.nfc(t);
        t = t.replaceAll("</?(?:a|b|i|u|s|p|em|strong|br|hr|div|span|img|h[1-6]|ul|ol|li|table|tr|td|th|thead|tbody|code|pre|kbd|sub|sup|small|details|summary|picture|source|form|input|button|label|html|body|head|title|meta|link|script|style|center|font|section|nav|footer|header|main|article|video|audio|iframe|svg|path)(?:\\s[^<>\\n]{0,300})?/?>|<!--.*?-->", " ").replaceAll("#include\\s*<([^>\\s]+)>", "hash include $1").replaceAll("(?<=[\\p{L}\\p{N}])<([\\p{L}][\\p{L}\\p{N}_, ]*)>", " of $1").replaceAll("(?<![\\p{L}\\p{N}/])r/(?=\\p{L})", "r slash ").replaceAll("\\b([CF])#", "$1 sharp").replaceAll("\\bC\\+\\+", "C plus plus").replaceAll("\\b[kK]8s\\b", "Kubernetes").replaceAll("(?m)^\\s*[$#%] (?=[a-z./])", "").replaceAll("(?m)^\\s*-(?=\\d+/\\d)", "").replaceAll("(?<!\\S)-(?=\\d+/\\d)", "minus ").replaceAll("(?<!\\S)\\.(?=\\p{L})", "dot ");
        t = re(t, "(?<![\\d.,])\\d+(?:,\\d+)+(?![\\d,])", m -> m.group().matches("\\d{1,3}(,\\d{3})+") ? m.group() : m.group().replace(",", ", ")); // 1,2,3
        t = t.replace("\u2103", "\u00b0C").replace("\u2109", "\u00b0F").replaceAll("(?<=\\d) ?\u00d7 ?(?=\\d)", "x");
        t = t.replaceAll("[\u00bf\u00a1]", "").replaceAll("(?i)\\bTL;? ?DR\\b:?", "Too long, didn't read:");
        t = re(t, "(?<![\\p{L}\\p{N}&])#([0-9a-fA-F]{6})\\b", m -> m.group(1).matches("\\d+") ? m.group() : "hex " + spell(m.group(1)));
        t = re(t, "\\b(\\d+) ?(bce?|ad|ce)\\b", m -> m.group(1) + " " + spell(m.group(2)));
        t = t.replaceAll("\\bIEEE\\b", "I triple E").replaceAll("\\bAAA\\b", "triple A").replaceAll("\\bAA(?= batter)", "double A").replaceAll("\\.gg\\b", " dot G G");
        t = re(t, "(?<=[\\p{L}\\p{N}.,!?\")])\\s*[\\u2014\\u2013]\\s*(?=[\\p{L}\"(])", m -> ", ");
        // half-hidden swear words, before * becomes Markdown
        t = re(t, "(?i)\\bf[*#@]{1,2}c?k", m -> "fuck"); t = re(t, "(?i)\\bsh[*#@!]t", m -> "shit"); t = re(t, "(?i)\\bb[*#@!]tch", m -> "bitch"); t = re(t, "(?i)\\ba[*#@]{2}(hole)?\\b", m -> "ass" + (m.group(1) == null ? "" : "hole"));
        // Markdown
        t = re(t, "(?s)```.*?(?:```|$)", m -> "\nCode block.\n");
        t = re(t, "(?m)^[ \\t]*\\|?[ :|-]*-{3,}[ :|-]*$", m -> "");                                      // table rule, horizontal line
        t = re(t, "(?m)^[ \\t]*\\|(.*)\\|[ \\t]*$", m -> m.group(1).trim().replaceAll("\\s*\\|\\s*", ", "));      // table row
        t = re(t, "!?\\[([^\\]\\n]*)\\]\\([^)\\s]*\\)", m -> m.group(1));
        t = re(t, "(?m)^[ \\t]*(?:#{1,6} |> ?|[-*+\u2022] (?:\\[[ xX]\\] )?)+", m -> "");
        t = re(t, "(?m)^[ \\t]*(\\d{1,2})[.)] ", m -> m.group(1) + ", ");
        t = re(t, "(\\*\\*|__|~~)(?=\\S)(.+?)(?<=\\S)\\1", m -> m.group(2));
        t = re(t, "(?<![\\p{L}\\p{N}*])\\*(?=\\S)([^*\\n]+?)(?<=\\S)\\*(?![\\p{L}\\p{N}*])", m -> m.group(1));
        t = re(t, "(?m)^[ \\t]*\\(?([a-zA-Z]|\\d{1,2})\\) ", m -> m.group(1).toUpperCase(Locale.ROOT) + ", ");
        t = t.replaceAll("(?<=[\\p{L}.,]) ?\\[\\d{1,3}\\]|\\\\[nt]", " ").replaceAll("(?<!\\S)<3(?!\\S)", "love").replaceAll("(?<!\\S)(?:[:;=8]'?-?[()DPpOo/|*3\\\\]|[xX]D|</3|\\^_?\\^|T_T|-_-|[oO]_[oO]|\\u00af\\S*_\\(\\S+\\)_\\S*)(?=[\\s.,!?]|$)", "");
        // laughter and stretched words: hahahaha, nooooo, yesss
        t = re(t, "(?i)\\ba?(?:ha){3,}h?\\b|\\b(?:ah){3,}a?\\b", m -> "ha ha ha"); t = re(t, "(?i)\\b(?:he){3,}h?\\b", m -> "he he he");
        t = re(t, "(?i)\\b\\p{L}*(\\p{L})\\1{2,}\\p{L}*\\b", m -> stretched(m.group()));
        t = re(t, "\\.{3,}\\s*(?=\\p{L})|\\u2026\\s*(?=\\p{L})", m -> ", ").replaceAll("\\.{3,}|\\u2026", ".");
        // initials: J. K. Rowling, U.S.A., Ph.D.
        t = re(t, "\\b((?:\\p{Lu}\\.){2,})(\\s+" + STARTER + ")?", m -> m.group(1).replace(".", " ").trim() + (m.group(2) == null ? "" : "." + m.group(2)));
        t = re(t, "\\b(\\p{Lu})\\.(?=\\s?\\p{Lu}(?:\\.|\\p{Ll}))(?!\\s+" + STARTER + ")", m -> m.group(1)); t = re(t, "\\bPh\\.? ?D\\b\\.?", m -> "P H D");
        // short forms with dots: their dot must not end the sentence
        String[][] ab = {{"e\\.g\\.", "for example"}, {"i\\.e\\.", "that is"}, {"etc\\.(?=\\s+[a-z]|,)", "et cetera"}, {"etc\\.?", "et cetera."}, {"vs\\.?", "versus"}, {"Dr\\.", "Doctor"}, {"Mr\\.", "Mister"}, {"Mrs\\.", "Missus"}, {"Ms\\.", "Miz"},
            {"approx\\.", "approximately"}, {"Prof\\.", "Professor"}, {"Jr\\.", "Junior"}, {"Sr\\.", "Senior"}, {"Inc\\.(?=\\s+" + STARTER + ")", "Incorporated."}, {"Inc\\.", "Incorporated"}, {"Corp\\.(?=\\s+" + STARTER + ")", "Corporation."}, {"Corp\\.", "Corporation"}, {"Co\\.(?=\\s+" + STARTER + ")", "Company."}, {"Co\\.", "Company"}, {"Ltd\\.(?=\\s+" + STARTER + ")", "Limited."}, {"Ltd\\.", "Limited"}, {"Dept\\.", "Department"}, {"dept\\.", "department"}, {"Gov\\.", "Governor"}, {"Sen\\.", "Senator"}, {"Rep\\.(?= [A-Z])", "Representative"}, {"Capt\\.", "Captain"}, {"Lt\\.", "Lieutenant"}, {"Sgt\\.", "Sergeant"}, {"Gen\\.(?= [A-Z])", "General"}, {"Rev\\.(?= [A-Z])", "Reverend"}, {"Ave\\.", "Avenue"}, {"Blvd\\.?", "Boulevard"}, {"Rd\\.", "Road"}, {"Mt\\.", "Mount"}, {"Ft\\.", "Fort"}, {"No\\.(?= \\d)", "number"}, {"nos?\\.(?= \\d)", "number"}, {"figs?\\.(?= ?\\d)", "figure"}, {"pp?\\.(?= ?\\d)", "page"}, {"vol\\.(?= ?\\d)", "volume"}, {"ch\\.(?= ?\\d)", "chapter"}, {"eq\\.(?= ?\\d)", "equation"}, {"est\\.", "estimated"}, {"max\\.", "maximum"}, {"min\\.(?= [a-z])", "minimum"}, {"incl\\.", "including"}, {"esp\\.", "especially"}, {"'cause", "because"}, {"'til", "till"}, {"ma'am", "mam"}, {"y'all", "yall"}, {"w/o", "without"}, {"w/", "with"}, {"b/c", "because"}, {"and/or", "and or"}};
        for (String[] a : ab) t = re(t, "(?<![\\p{L}\\p{N}./])" + (a[0].startsWith("(") || Character.isLowerCase(a[0].charAt(0)) || a[0].charAt(0) == '\'' ? (a[0].startsWith("vs") ? a[0] : "(?i:" + a[0] + ")") : a[0]) + "(?![\\p{L}\\p{N}])", m -> a[1]);
        t = re(t, "(?<=(?:\\p{Lu}\\p{Ll}{1,20}|\\d(?:st|nd|rd|th)) )St\\.(\\s+" + STARTER + ")?", m -> m.group(1) == null ? "Street" : "Street." + m.group(1)); t = re(t, "\\bSt\\. (?=\\p{Lu})", m -> "Saint ");
        t = re(t, "\\b(Mon|Tues?|Wed|Thu(?:rs)?|Fri|Sat|Sun)(?:\\.(?=,| \\p{Lu}\\p{Ll}{2}| \\d)|(?=, (?:\\d|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec))))", m -> DAYS.get(m.group(1).substring(0, 3)));
        t = re(t, "\\b(World War|Part|Chapter|Section|Phase|Type|Volume|Act|Act|Level|Stage|Tier|Class|Super Bowl|Final Fantasy|Rocky|Mark|Title|Article|Book) ([IVX]{1,6})\\b", m -> { int n = roman(m.group(2)); return n == 1 && !m.group(1).equals("World War") ? m.group() : m.group(1) + " " + n; });
        t = re(t, "\\b(Henry|Louis|Elizabeth|Charles|George|Edward|James|William|Richard|Philip|Napoleon|Catherine|Benedict|John Paul|Francis|Pius|Leo|Peter|Frederick|Nicholas|Alexander) ([IVX]{1,6})\\b(?!\\.)", m -> { int n = roman(m.group(2)); return n == 1 ? m.group() : m.group(1) + " the " + n + (n == 1 || n == 21 ? "st" : n == 2 || n == 22 ? "nd" : n == 3 || n == 23 ? "rd" : "th"); });
        // links, mail, paths, files
        t = re(t, "(?:https?://|www\\.)([^\\s/)>\\]\"'`]+)[^\\s)>\\]\"'`]*?(?=[.,;:!?]*(?:[\\s)>\\]\"'`]|$))", m -> { String h = m.group(1), e = h.replaceFirst("[.,;:!?]+$", ""); return e.replaceFirst("^www\\.", "").replaceFirst(":\\d+$", "").replace(".", " dot ") + h.substring(e.length()); });
        t = re(t, "([\\p{L}\\p{N}_.+-]+)@([\\p{L}\\p{N}-]+(?:\\.[\\p{L}\\p{N}-]+)+)", m -> name(m.group(1)) + " at " + m.group(2).replace(".", " dot "));
        t = re(t, "(?<![\\p{L}\\p{N}_./~-])(?:(?:~|\\.{1,2}|/?[\\p{L}\\p{N}_.@+-]+)(?:/[\\p{L}\\p{N}_.@+-]+)*)?/(" + FILE + "|[\\p{L}\\p{N}_.@+-]*[\\p{L}\\p{N}_])(?::(\\d+))?(?![\\p{L}\\p{N}_/])", m -> path(m));
        t = re(t, "(?<![\\p{L}\\p{N}_./-])(" + FILE + ")(?::(\\d+))?(?![\\p{L}\\p{N}_/]|\\.\\p{L})", m -> file(m.group(1)) + (m.group(2) == null ? "" : ", line " + m.group(2)));
        // names from code
        t = t.replace("`", "");
        t = re(t, "\\b(?=[0-9a-f]*\\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\\b", m -> spell(m.group().substring(0, 4)));
        t = re(t, "(?<!\\S)--([\\p{L}][\\p{L}\\p{N}-]*)", m -> "dash dash " + m.group(1).replace('-', ' '));
        t = re(t, "(?<!\\S)-([a-zA-Z]{1,3})(?![\\p{L}\\p{N}-])", m -> "dash " + spell(m.group(1)));
        t = re(t, "\\b([\\p{L}_][\\p{L}\\p{N}_]*)\\(\\)", m -> m.group(1));
        t = re(t, "(?<![\\p{L}\\p{N}])_*[\\p{L}\\p{N}]+(?:_+[\\p{L}\\p{N}]+)+_*", m -> name(m.group()));
        t = re(t, "\\b\\p{Ll}{2,}(?:\\p{Lu}\\p{Ll}+)+\\b", m -> name(m.group()));
        t = re(t, "(?<=\\p{L})(?:::|\\.)(?=\\p{L}[\\p{L}\\p{N}]+\\b)(?![A-Za-z]\\.)", m -> m.group().equals(".") ? " dot " : " ");
        t = re(t, "(?<=\\p{L})[-](?=\\d)", m -> " ");
        t = re(t, "\\b(Apt\\.?|Apartment|Unit|Room|Flat|Gate|Seat|Section|Exhibit|Bldg) (\\d{1,5})([A-Z])\\b", m -> m.group(1) + " " + Numbers.num(m.group(2)) + " " + m.group(3));
        t = re(t, "(?<![$\u20ac\u00a3\\p{L}\\p{N}.])(16|32|64|128|256|512|1024|2048|4096)B\\b", m -> m.group(1) + " bytes");
        t = re(t, "(?<![$\u20ac\u00a3\\p{L}\\p{N}.])(\\d+(?:\\.\\d+)?)B(?![\\p{L}\\p{N}/])", m -> Numbers.num(m.group(1)) + " B"); // a 7B model, H-1B, Pi 4B
        // operators
        String[][] op = {{"!==?", "is not equal to"}, {"===?", "equals"}, {">=|\u2265", "is at least"}, {"<=|\u2264", "is at most"}, {"&&|&", "and"}, {"\\|\\|", "or"}, {"[-=]>|\u2192|\u21d2", "to"}, {"\\+=", "plus equals"}, {"\u2248", "about"}, {"\u00d7", "times"}, {"\u00b1", "plus or minus"}};
        for (String[] o : op) t = re(t, (o[1].startsWith("is ") ? "(?:\\s+is\\b)?" : "") + "\\s*(?:" + o[0] + ")\\s*", m -> " " + o[1] + " ");
        t = re(t, "(?<=\\s)(?:is )?([+=<>|*/])(?=\\s)", m -> { switch (m.group(1)) { case "+": return "plus"; case "=": return "equals"; case "<": return "is less than"; case ">": return "is greater than"; case "/": return "slash"; case "*": return "times"; default: return ","; } });
        t = re(t, "~(?=[$\u20ac\u00a3]?\\d)", m -> "about "); t = re(t, "(?<![\\p{L}\\p{N}])@([\\p{L}][\\p{L}\\p{N}_]*)", m -> "at " + name(m.group(1))); t = re(t, "(?<![\\p{L}\\p{N}&])#([\\p{L}][\\p{L}\\p{N}_]*)", m -> "hashtag " + name(m.group(1)));
        t = re(t, "(?<=\\b[A-Z]{2,6})/(?=[A-Z]{2,6}\\b)", m -> " ");
        // PRs, CEO's: the plural s must not melt into the last letter
        t = re(t, "\\b(?!(?:NASA|RAM|ROM|CUDA|JSON|YAML|TOML|NATO|GIF|JPEG|PIN|SIM|BIOS|CRUD|LASER)\\b)([A-Z]{2,5})'?s\\b", m -> spell(m.group(1)) + "'s");
        t = re(t, "(?<=\\p{L}) slash (?=\\p{L})", m -> m.group().equals(" slash ") ? " or " : m.group()).replaceAll("\\br or (?=\\p{L})", "r slash ").replaceAll("(?<=\\d) slash (?=\\d)", " divided by ");
        // emoji and other signs with no sound
        return re(t, "[\\p{So}\\p{Cs}\\p{Co}\\x{1F000}-\\x{1FAFF}\\x{FE0F}\\x{200D}\\x{20E3}&&[^\u00b0]]+", m -> " ").replaceAll("[{}\\[\\]\\\\^*~|<>]+", " ").replaceAll("(?m)[ \\t]+", " ").replaceAll(" +([.,!?;:])(?=\\s|$|[.,!?;:])", "$1");
    }

    /** After Numbers: dashes that are left between words are pauses. */
    static String late(String t) {
        t = re(t, "(?<=\\p{L})/(?=\\p{L}{2,})", m -> " or "); // after Numbers: mg/kg, dollars/month
        t = re(t, "(?<=\\p{L})(?=\\d)|(?<=\\d)(?=\\p{L})", m -> " ");                          // X5, 3D, IPv6
        t = re(t, "\\d+", m -> Numbers.num(m.group())).replaceAll("\\s*=+\\s*", " equals ").replaceAll("[#$_@/{}]+", " ").replaceAll("  +", " ");
        return re(t, "(?<=\\p{L})\\s*--+\\s*(?=\\p{L})|(?<=[\\p{L}.,!?\")])\\s+[-\u2013\u2014]+\\s+", m -> ", ").replaceAll("\\s*,(?:\\s*,)+", ",").replaceAll("([.!?])\\s*,", "$1");
    }

    private static final Map<String, String> DAYS = Map.of("Mon", "Monday", "Tue", "Tuesday", "Wed", "Wednesday", "Thu", "Thursday", "Fri", "Friday", "Sat", "Saturday", "Sun", "Sunday");
    private static final Set<String> SHORT_FORM = Set.of("no", "so", "yes", "hey", "why", "please", "hello", "what", "oh", "ah", "um", "uh", "yea", "yeah", "bro", "lol", "wow", "way", "yo", "hi", "go", "me", "omg", "stop", "nope", "you", "love", "bruh", "dude", "man", "damn", "fuck", "shit", "really", "very", "long", "ok", "okay", "wait", "guys", "help", "yay", "right", "never", "same", "now", "nice", "bye", "whoa", "ow", "boring", "gross");

    private static String stretched(String w) {
        String l = w.toLowerCase(Locale.ROOT);
        if (w.length() < 5 && w.equals(w.toUpperCase(Locale.ROOT))) return w;
        if (l.matches("[ivxlcdm]+|w{3}")) return w;                         // VIII, www
        if (l.matches("h+m+")) return "hmm"; if (l.matches("s+h+")) return "shh"; if (l.matches("u+g+h+")) return "ugh"; if (l.matches("e+w+")) return "eww"; if (l.matches("a+w+")) return "aww"; if (l.matches("a+r*g+h+")) return "argh"; if (l.matches("z+")) return "";
        String one = l.replaceAll("(.)\\1+", "$1"), two = w.replaceAll("(?i)(.)\\1{2,}", "$1$1");
        for (String d : List.of("hello", "good", "cool", "all", "well", "hell", "too", "see", "free", "sleep", "food", "look", "ass", "boo", "sweet", "need", "agree", "goodbye", "oops", "smooth", "kiss", "miss", "off", "really")) if (d.replaceAll("(.)\\1+", "$1").equals(one)) one = d;
        if (SHORT_FORM.contains(one) || one.matches(".*(.)\\1.*")) return Character.isUpperCase(w.charAt(0)) ? one.substring(0, 1).toUpperCase(Locale.ROOT) + one.substring(1) : one;
        return l.matches(".*(eee|ooo|lll|sss$).*") ? two : w.replaceAll("(?i)(.)\\1{2,}", "$1");
    }

    private static int roman(String s) {
        int n = 0, last = 0;
        for (int i = s.length() - 1; i >= 0; i--) { int v = s.charAt(i) == 'I' ? 1 : s.charAt(i) == 'V' ? 5 : 10; if (v < last) n -= v; else { n += v; last = v; } }
        return n;
    }

    private static final String STARTER = "(?:She|He|They|It|We|I|The|This|That|These|Those|But|And|In|On|At|A|An|If|When|There|You|So|My|Then|What|Why|How|Now|No|Yes)\\b(?!\\.)";

    private static String path(Matcher m) {
        String all = m.group(), last = m.group(1); boolean f = last.matches(FILE);
        if (!f && !all.matches("(?:~|\\.{0,2})/.*|(?:src|app|lib|libs|usr|etc|home|var|bin|docs|tests?|local|model|data|build|config|res|assets|public|node_modules)/.*/.*|(?:src|lib|usr|etc|var|node_modules)/.*|.*[_.\\d].*/.*/.*")) return all; // and/or, he/she/they, km/h
        if (!f && all.matches("[\\d/]+")) return all;                                    // 12/25/2026
        return (f ? file(last) : name(last)) + (m.group(2) == null ? "" : ", line " + m.group(2));
    }

    private static String file(String s) { int d = s.lastIndexOf('.'); return (name(s.substring(0, d).replace('.', ' ')) + " dot " + EXT.get(s.substring(d + 1))).trim(); }

    /** parse_user_id, getUserName, decoder48 -> words. */
    private static String name(String s) {
        s = s.replaceAll("(?<=\\p{Ll})(?=\\p{Lu})|(?<=\\p{L})(?=\\p{N})|(?<=\\p{N})(?=\\p{L})", " ").replaceAll("[_.+-]+", " ").trim();
        return s.length() > 4 && s.equals(s.toUpperCase(Locale.ROOT)) && s.indexOf(' ') > 0 ? s.toLowerCase(Locale.ROOT) : s; // SCREAMING_SNAKE
    }

    private static String spell(String s) { return Numbers.spell(s); }
}
