package com.spizganed.doosha;

import java.util.*;
import java.util.function.ToIntFunction;

/** Text to sentences, as the voice model was trained: whole sentences, a capital first, an end mark last, at most 50 tokens. */
final class Text {
    static final int MAX = 50;

    /** Chat short forms: the model never saw them spelled this way and says nonsense. Whole words only; two letters only in lower case (TF, BC and FR mean other things). */
    private static final Map<String, String> SHORT = new HashMap<>();
    static {
        String[] w = ("ngl=not gonna lie|idk=I don't know|idc=I don't care|idgaf=I don't give a fuck|wtf=what the fuck|wth=what the hell|tf=the fuck|tbh=to be honest|imo=in my opinion"
            + "|imho=in my humble opinion|af=as fuck|asf=as fuck|omg=oh my god|omfg=oh my fucking god|btw=by the way|fyi=for your information|smh=shaking my head|stfu=shut the fuck up|gtfo=get the fuck out"
            + "|lmao=laughing my ass off|lmfao=laughing my fucking ass off|rofl=rolling on the floor laughing|brb=be right back|afaik=as far as I know|iirc=if I remember correctly|ikr=I know, right"
            + "|nvm=never mind|jk=just kidding|rn=right now|fr=for real|istg=I swear to god|ffs=for fuck's sake|fml=fuck my life|pls=please|plz=please|thx=thanks|ty=thank you|np=no problem"
            + "|ppl=people|bc=because|cuz=because|tmr=tomorrow|tldr=too long, didn't read|bs=bullshit|mf=motherfucker|lgtm=looks good to me|ur=your|yt=YouTube|irl=in real life|tbf=to be fair|lmk=let me know|wdym=what do you mean|hmu=hit me up|wyd=what are you doing|wya=where are you at|smth=something|sth=something|msg=message|msgs=messages|tho=though|thru=through|prolly=probably|obv=obviously|nsfw=not safe for work|wip=work in progress|eod=end of day|afk=away from keyboard|ftw=for the win|ymmv=your mileage may vary|iykyk=if you know, you know|gg=good game|dm=D M|dms=D M's|asap=A S A P|ik=I know|ily=I love you|gn=good night|gm=good morning|hbu=how about you|wbu=what about you|ofc=of course|abt=about|kk=okay|pov=point of view|ttyl=talk to you later|tysm=thank you so much|jfc=Jesus fucking Christ|atm=at the moment|bf=boyfriend|gf=girlfriend|bff=best friend|bday=birthday|cya=see you|rly=really|srsly=seriously|cus=because|coz=because|nginx=engine X|kubectl=cube control").split("\\|");
        for (String x : w) { int e = x.indexOf('='); SHORT.put(x.substring(0, e), x.substring(e + 1)); }
    }
    // not inside names, paths, addresses or options: main.rn, /bc, @ty, --np, bs=4
    private static final java.util.regex.Pattern WORD = java.util.regex.Pattern.compile("(?<![\\p{L}\\p{N}_./\\\\@#$=:'-])(?<!\\d |dot )\\p{L}{2,7}(?![\\p{L}\\p{N}_/\\\\@=:'(-]|\\.\\p{L})");

    /** Tech words that the model misreads (checked with speech recognition), spelled as they sound. CUDA, npm, GPU, URL, HTTP, CI and most names are fine. */
    private static final Map<String, String> SOUND = new HashMap<>();
    static {
        for (String x : ("json=Jason|api=A P I|apis=A P I's|cli=C L I|ssh=S S H|sql=sequel|sqlite=sequel light|postgresql=Postgres|mysql=my sequel|readme=read me|stderr=standard error|stdout=standard out|stdin=standard in"
            + "|chmod=change mod|env=environment|oauth=oh auth|enum=ee-num|enums=ee-nums|struct=strukt|structs=strukts|tuple=tupple|tuples=tupples|mutex=mew-tex|ascii=asky|gui=gooey|guis=gooeys|mkdir=make dir|chown=change own|wifi=why fye|deque=deck|ugh=uggh|hmm=hum|hm=hum|hmmm=hum|oops=whoops|shh=shush|facade=fuh-sahd|cliche=klee-shay|segue=segway|gnocchi=nyoki|indict=in-dite|indicted=in-dited|subtle=suttle|subtly=suttly|pwned=pohned"
            // the tokenizer cuts these in a bad place (as-s-ho-le was read "ash-hole")
            + "|asshole=ass hole|assholes=ass holes|asshat=ass hat|asshats=ass hats|dumbass=dumb ass|dumbasses=dumb asses|badass=bad ass|jackass=jack ass|bullshit=bull shit|horseshit=horse shit|dipshit=dip shit|shithole=shit hole"
            + "|motherfucker=mother fucker|clusterfuck=cluster fuck|goddamn=god damn|deadass=dead ass|smartass=smart ass|smartasses=smart asses|halfassed=half assed|shitshow=shit show").split("\\|")) { int e = x.indexOf('='); SOUND.put(x.substring(0, e), x.substring(e + 1)); }
    }
    private static final java.util.regex.Pattern ANY = java.util.regex.Pattern.compile("(?<![\\p{L}\\p{N}]|dot )\\p{L}{2,12}(?![\\p{L}\\p{N}])");

    private static String sub(java.util.regex.Pattern p, String t, java.util.function.Function<java.util.regex.Matcher, String> f) {
        java.util.regex.Matcher m = p.matcher(t); StringBuffer o = new StringBuffer();
        while (m.find()) m.appendReplacement(o, java.util.regex.Matcher.quoteReplacement(f.apply(m)));
        return m.appendTail(o).toString();
    }

    static String sound(String text) { return sub(ANY, text, m -> SOUND.getOrDefault(m.group().toLowerCase(Locale.ROOT), m.group())); }

    private static final Set<String> LOUD = Set.of("ngl", "idk", "idc", "idgaf", "wtf", "wth", "tbh", "imho", "omg", "omfg", "btw", "fyi", "smh", "stfu", "gtfo", "lmao", "lmfao", "rofl", "brb", "afaik", "iirc", "nvm", "lgtm", "ffs", "fml", "tldr", "istg", "irl", "nsfw", "jfc", "ymmv", "asap", "tysm", "ttyl", "pls", "thx");

    /** In capitals most short forms mean something else (ATM, MSG, IMO, TF, BC); so do Bs, Fr, Mf with one capital. */
    private static boolean keep(String w) {
        String l = w.toLowerCase(Locale.ROOT);
        if (w.equals(l)) return false;
        return w.length() > 1 && Character.isUpperCase(w.charAt(1)) ? !LOUD.contains(l) : w.length() == 2 && !Set.of("np", "ty", "ur", "ik", "gn", "gm", "yt").contains(l);
    }

    static String expand(String text) {
        return sub(WORD, text, m -> keep(m.group()) ? m.group() : SHORT.getOrDefault(m.group().toLowerCase(Locale.ROOT), m.group()));
    }

    static List<String> sentences(String text, ToIntFunction<String> tokens) {
        text = sound(Chat.late(Numbers.words(expand(Chat.plain(text))))).replace('\u2013', ',').replace('\u2014', ',').replace('\u2019', '\'').replace('\u2018', '\'')
            .replaceAll("\\R\\s*", "\n").trim();
        List<String> out = new ArrayList<>();
        for (String line : text.split("\n")) { // a new line ends a sentence; .!? do when a space follows (not in 3.5 or main.py)
            StringBuilder cur = new StringBuilder();
            for (String s : line.replaceAll("\\s+", " ").split("(?<=[.!?\u2026][\"')\\]]?)(?<! [ap]\\.m\\.) |(?<= [ap]\\.m\\.) (?=\\p{Lu})")) {
                if (cur.length() > 0 && out.isEmpty()) { add(out, cur); cur.setLength(0); } // the first sentence alone: sound starts sooner
                for (String part : tokens.applyAsInt(s) <= MAX ? List.of(s) : smaller(s, tokens)) {
                    if (cur.length() > 0 && tokens.applyAsInt(cur + " " + part) > MAX) { add(out, cur); cur.setLength(0); }
                    if (cur.length() > 0) cur.append(' ');
                    cur.append(part);
                }
            }
            add(out, cur);
        }
        return out;
    }

    /** A sentence over the limit: cut after , ; : and, if a part is still too long, between words. */
    private static List<String> smaller(String s, ToIntFunction<String> tokens) {
        List<String> out = new ArrayList<>();
        for (String c : s.split("(?<=[,;:]) ")) {
            StringBuilder cur = new StringBuilder();
            for (String w : c.split(" ")) {
                int len = tokens.applyAsInt(w) <= MAX ? w.length() : 12; // a very long word
                for (int i = 0, e; i < w.length(); i = e) {
                    e = Math.min(w.length(), i + len); if (e < w.length() && Character.isLowSurrogate(w.charAt(e))) e++;
                    String p = w.substring(i, e);
                    if (cur.length() > 0 && tokens.applyAsInt(cur + " " + p) > MAX) { out.add(cur.toString()); cur.setLength(0); }
                    if (cur.length() > 0) cur.append(' ');
                    cur.append(p);
                }
            }
            if (cur.length() > 0) out.add(cur.toString());
        }
        return out;
    }

    private static void add(List<String> out, CharSequence c) {
        String s = c.toString().trim();
        if (s.codePoints().noneMatch(Character::isLetterOrDigit)) return;
        String core = s.replaceAll("[\"'\u201d)\\]\u00bb ]+$", ""), close = s.substring(core.length()).trim();
        char e = core.charAt(core.length() - 1);
        if (",;:-".indexOf(e) >= 0) s = core.replaceAll("[,;:\\- ]+$", "") + "." + close;
        else if (".!?\u2026".indexOf(e) < 0) s += ".";
        out.add(s.substring(0, 1).toUpperCase(Locale.ROOT) + s.substring(1));
    }
}
