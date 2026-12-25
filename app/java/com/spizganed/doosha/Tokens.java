package com.spizganed.doosha;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** SentencePiece unigram tokenizer with byte fallback; the model uses no text normalisation. */
final class Tokens {
    private final Map<String, Integer> piece = new HashMap<>();
    private final float[] score;
    private final int[] bytePiece = new int[256];
    private int longest;
    private float unkScore = Float.MAX_VALUE;

    Tokens(InputStream in) throws IOException {
        List<Float> s = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            for (String l; (l = r.readLine()) != null; ) {
                int tab = l.indexOf('\t'), id = s.size();
                String p = l.substring(tab + 1);
                s.add(Float.parseFloat(l.substring(0, tab)));
                if (p.matches("<0x[0-9A-F]{2}>")) bytePiece[Integer.parseInt(p.substring(3, 5), 16)] = id;
                else if (id > 3) { // 0-3 are <unk> <s> </s> <pad>
                    piece.put(p, id); longest = Math.max(longest, p.length()); unkScore = Math.min(unkScore, s.get(id));
                }
            }
        }
        score = new float[s.size()];
        for (int i = 0; i < score.length; i++) score[i] = s.get(i);
        unkScore -= 10; // as in SentencePiece
    }

    /** Best split of the text into pieces (Viterbi). Characters without a piece become UTF-8 bytes. */
    int[] encode(String text) {
        String t = "\u2581" + text.replace(' ', '\u2581');
        int n = t.length();
        float[] best = new float[n + 1]; int[] from = new int[n + 1], id = new int[n + 1];
        Arrays.fill(best, Float.NEGATIVE_INFINITY); best[0] = 0;
        for (int i = 0; i < n; ) {
            int ch = Character.charCount(t.codePointAt(i));
            boolean single = false;
            for (int j = i + ch; j <= Math.min(n, i + longest); j++) {
                Integer p = piece.get(t.substring(i, j));
                if (p == null) continue;
                if (j == i + ch) single = true;
                if (best[i] + score[p] > best[j]) { best[j] = best[i] + score[p]; from[j] = i; id[j] = p; }
            }
            if (!single && best[i] + unkScore > best[i + ch]) { best[i + ch] = best[i] + unkScore; from[i + ch] = i; id[i + ch] = -1; }
            i += ch;
        }
        ArrayDeque<Integer> out = new ArrayDeque<>();
        for (int j = n; j > 0; j = from[j]) {
            if (id[j] >= 0) { out.addFirst(id[j]); continue; }
            byte[] b = t.substring(from[j], j).getBytes(StandardCharsets.UTF_8);
            for (int k = b.length - 1; k >= 0; k--) out.addFirst(bytePiece[b[k] & 255]);
        }
        int[] r = new int[out.size()]; int k = 0;
        for (int x : out) r[k++] = x;
        return r;
    }
}
