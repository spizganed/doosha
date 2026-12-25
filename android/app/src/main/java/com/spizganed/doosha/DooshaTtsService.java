package com.spizganed.doosha;

import android.media.AudioFormat;
import android.os.SystemClock;
import android.speech.tts.SynthesisCallback;
import android.speech.tts.SynthesisRequest;
import android.speech.tts.TextToSpeech;
import android.speech.tts.TextToSpeechService;
import java.io.IOException;
import java.util.List;

/** System Android TTS engine backed by the native Doosha voice. */
public final class DooshaTtsService extends TextToSpeechService {
    private static final int SR = 48000, FRAME = 3840;
    private Engine engine;
    private volatile boolean stopped;

    private synchronized Engine ensureEngine() throws IOException {
        if (engine == null) {
            engine = new Engine(getAssets(), getResources().openRawResource(
                getResources().getIdentifier("units", "raw", getPackageName())));
            Text.sentences("Hi 1.", x -> 1);
        }
        return engine;
    }

    @Override protected int onIsLanguageAvailable(String lang, String country, String variant) {
        if (lang == null || lang.isEmpty() || "eng".equalsIgnoreCase(lang) || "en".equalsIgnoreCase(lang))
            return TextToSpeech.LANG_AVAILABLE;
        return TextToSpeech.LANG_NOT_SUPPORTED;
    }

    @Override protected String[] onGetLanguage() { return new String[]{"eng", "USA", ""}; }

    @Override protected int onLoadLanguage(String lang, String country, String variant) {
        return onIsLanguageAvailable(lang, country, variant);
    }

    @Override protected void onStop() { stopped = true; }

    @Override protected synchronized void onSynthesizeText(SynthesisRequest req, SynthesisCallback cb) {
        stopped = false;
        CharSequence cs = req.getCharSequenceText();
        String raw = cs == null ? "" : cs.toString().trim();
        if (raw.isEmpty()) { cb.done(); return; }

        Engine e;
        try { e = ensureEngine(); } catch (IOException ex) { cb.error(); return; }

        List<String> parts = Text.sentences(raw, s -> e.tokens.encode(s).length);
        if (parts.isEmpty()) { cb.done(); return; }

        if (cb.start(SR, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) return;
        int maxBytes = Math.max(1024, cb.getMaxBufferSize());
        short[] pcm = new short[FRAME];
        byte[] bytes = new byte[FRAME * 2], gap = new byte[FRAME * 2];

        Engine.reset(e.handle);
        for (int si = 0; si < parts.size(); si++) {
            String s = parts.get(si);
            if (stopped) { cb.done(); return; }
            int[] ids = e.tokens.encode(s);
            if (ids.length == 0) continue;
            if (si > 0) {
                for (int g = 0; g < 3 && !stopped; g++) {
                    for (int off = 0; off < gap.length && !stopped; off += maxBytes) {
                        int len = Math.min(maxBytes, gap.length - off);
                        if (cb.audioAvailable(gap, off, len) != TextToSpeech.SUCCESS) return;
                    }
                }
            }
            if (!Engine.start(e.handle, ids, s.split(" ").length <= 4 ? 3 : 2, SystemClock.elapsedRealtimeNanos())) {
                cb.error(); return;
            }
            while (!stopped) {
                int n = Engine.next(e.handle, pcm);
                if (n < 0) { cb.error(); return; }
                if (n == 0) break;
                int total = n * 2;
                for (int i = 0; i < n; i++) {
                    bytes[2 * i] = (byte) (pcm[i] & 0xff);
                    bytes[2 * i + 1] = (byte) ((pcm[i] >> 8) & 0xff);
                }
                for (int off = 0; off < total && !stopped; off += maxBytes) {
                    int len = Math.min(maxBytes, total - off);
                    if (cb.audioAvailable(bytes, off, len) != TextToSpeech.SUCCESS) return;
                }
            }
        }
        cb.done();
    }

    @Override public synchronized void onDestroy() {
        stopped = true;
        if (engine != null) { Engine.free(engine.handle); engine = null; }
        super.onDestroy();
    }
}
