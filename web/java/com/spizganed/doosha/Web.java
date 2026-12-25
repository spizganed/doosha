package com.spizganed.doosha;

import java.io.*;
import java.nio.charset.StandardCharsets;
import org.teavm.jso.JSExport;

/** The app's text rules and tokenizer for the browser (TeaVM). */
public final class Web {
    private static Tokens tokens;

    @JSExport public static void init(String pieces, String units) throws IOException {
        tokens = new Tokens(new ByteArrayInputStream(pieces.getBytes(StandardCharsets.UTF_8)));
        Numbers.load(new ByteArrayInputStream(units.getBytes(StandardCharsets.UTF_8)));
    }

    @JSExport public static String[] sentences(String text) { return Text.sentences(text, s -> tokens.encode(s).length).toArray(new String[0]); }

    @JSExport public static int[] encode(String s) { return tokens.encode(s); }

    public static void main(String[] args) {}
}
