package com.spizganed.doosha;

import android.content.*;
import android.media.*;
import android.os.*;
import java.io.*;
import java.nio.*;
import java.util.*;

/** One background thread: text in, sound out. A new text or stop() ends the current one. */
final class Speaker {
    interface Listener { void status(String s, boolean speaking); }
    private static final int SR = 48000, FRAME = 3840, BUFFER = 8 * FRAME; // 640 ms: reading the text of the next sentence took up to 335 ms (240 ms gave gaps)
    private final Context ctx; private final Listener ui; private final Handler work; private final AudioManager am;
    private final AudioAttributes attr = new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build();
    private volatile int job, said; // job changes at every text and stop; said = the last text
    private Engine engine;

    Speaker(Context c, Listener l) {
        ctx = c.getApplicationContext(); ui = l; am = ctx.getSystemService(AudioManager.class);
        HandlerThread t = new HandlerThread("doosha", android.os.Process.THREAD_PRIORITY_URGENT_AUDIO); t.start(); work = new Handler(t.getLooper());
        work.post(() -> {
            try { long a = SystemClock.elapsedRealtime(); engine = new Engine(ctx.getAssets(), ctx.getResources().openRawResource(ctx.getResources().getIdentifier("units", "raw", ctx.getPackageName()))); Text.sentences("Hi 1.", x -> 1); // compile the text rules now
                ui.status("Ready. Voice loaded in " + (SystemClock.elapsedRealtime() - a) + " ms.", false); }
            catch (Exception | LinkageError e) { ui.status("The voice did not load: " + e.getMessage(), false); }
        });
    }

    synchronized void stop() { job++; }
    void close() { stop(); work.post(() -> { if (engine != null) Engine.free(engine.handle); engine = null; }); work.getLooper().quitSafely(); }

    /** wav: play silently and save the sound there (for tests), or null. */
    synchronized void say(String text, File wav) {
        int me = said = ++job; long t0 = SystemClock.elapsedRealtimeNanos();
        work.post(() -> {
            if (me != job) { if (me == said) ui.status("Stopped.", false); return; }
            if (engine == null) { ui.status("The voice is not loaded.", false); return; }
            try { run(text, wav, me, t0); } catch (RuntimeException e) { android.util.Log.e("doosha", "speech failed", e); ui.status("Could not speak: " + e.getMessage(), false); }
        });
    }

    private void run(String text, File wav, int me, long t0) {
        List<String> parts;
        long t1 = SystemClock.elapsedRealtimeNanos();
        try { parts = Text.sentences(text, s -> engine.tokens.encode(s).length); }
        catch (RuntimeException | StackOverflowError e) { android.util.Log.e("doosha", "text rules failed", e); ui.status("Could not read this text: " + e, false); return; }
        if (parts.isEmpty()) { ui.status("Nothing to read.", false); return; }
        float rules = (SystemClock.elapsedRealtimeNanos() - t1) / 1e6f;
        AudioFocusRequest focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK).setAudioAttributes(attr)
            .setOnAudioFocusChangeListener(c -> { if (c == AudioManager.AUDIOFOCUS_LOSS || c == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) stop(); }).build();
        if (am.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_FAILED) { ui.status("Another app needs the sound now (a call?).", false); return; }
        BroadcastReceiver noisy = new BroadcastReceiver() { @Override public void onReceive(Context c, Intent i) { stop(); } }; // headphones pulled out: do not go on over the speaker
        ctx.registerReceiver(noisy, new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY));
        AudioTrack out = new AudioTrack.Builder().setAudioAttributes(attr).setBufferSizeInBytes(2 * BUFFER).setTransferMode(AudioTrack.MODE_STREAM)
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(SR).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).build();
        if (Build.VERSION.SDK_INT >= 31) out.setStartThresholdInFrames(2 * FRAME - 256); // two frames (the first is 256 short): with one, a slow second frame left a gap
        if (wav != null) out.setVolume(0);
        PerformanceHintManager hm = Build.VERSION.SDK_INT >= 31 ? ctx.getSystemService(PerformanceHintManager.class) : null;
        PerformanceHintManager.Session hint = hm == null ? null : hm.createHintSession(new int[]{android.os.Process.myTid()}, 40_000_000); // aim at half of real time
        short[] pcm = new short[FRAME], gap = new short[3 * FRAME]; List<Float> ms = new ArrayList<>(); long samples = 0; float first = 0, read = 0; int seen = 0; String error = null;
        ByteArrayOutputStream save = wav == null ? null : new ByteArrayOutputStream();
        try {
            ui.status("Speaking…", true);
            Engine.reset(engine.handle);
            for (int i = 0; i < parts.size() && me == job && error == null; i++) {
                if (i > 0) {
                    if (out.write(gap, 0, gap.length) < 0) { error = "the audio output failed"; break; }
                    samples += gap.length;
                    if (save != null) save.write(new byte[2 * gap.length]);
                }
                String s = parts.get(i);
                ui.status(parts.size() > 1 ? "Speaking (" + (i + 1) + "/" + parts.size() + ")…" : "Speaking…", true);
                long r0 = System.nanoTime();
                if (!Engine.start(engine.handle, engine.tokens.encode(s), s.split(" ").length <= 4 ? 3 : 2, SystemClock.elapsedRealtimeNanos())) { error = "a sentence did not fit"; break; }
                read = Math.max(read, (System.nanoTime() - r0) / 1e6f);
                while (me == job) {
                    long a = System.nanoTime(); int n = Engine.next(engine.handle, pcm); long d = System.nanoTime() - a;
                    if (n < 0) error = "the model gave broken numbers";
                    if (n <= 0) break;
                    if (hint != null) hint.reportActualWorkDuration(d);
                    ms.add(d / 1e6f);
                    if (out.write(pcm, 0, n) < 0) { error = "the audio output failed"; break; }
                    if (samples == 0) first = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6f;
                    samples += n;
                    if (samples >= 2 * FRAME - 256 && out.getPlayState() != AudioTrack.PLAYSTATE_PLAYING) out.play(); // two frames first: an empty start counted as a gap
                    if (out.getUnderrunCount() != seen) { seen = out.getUnderrunCount(); android.util.Log.w("doosha", "gap in sentence " + (i + 1) + " at " + samples / (float) SR + " s, buffer " + out.getBufferSizeInFrames() * 1000 / SR + " ms"); }
                    if (save != null) { ByteBuffer b = ByteBuffer.allocate(2 * n).order(ByteOrder.LITTLE_ENDIAN); b.asShortBuffer().put(pcm, 0, n); save.write(b.array(), 0, 2 * n); }
                }
            }
            if (me == job) { // let the last sound play
                if (samples > 0 && out.getPlayState() != AudioTrack.PLAYSTATE_PLAYING) out.play(); // a very short text
                out.stop();
                for (long end = SystemClock.elapsedRealtime() + 1000; me == job && (out.getPlaybackHeadPosition() & 0xffffffffL) < samples && SystemClock.elapsedRealtime() < end; ) SystemClock.sleep(20);
            }
            if (save != null) write(wav, save.toByteArray());
        } catch (IOException e) { error = e.getMessage(); }
        finally {
            int gaps = out.getUnderrunCount(); if (me != job) { out.setVolume(0); SystemClock.sleep(15); } /* no click */ out.pause(); out.flush(); out.release(); am.abandonAudioFocusRequest(focus); ctx.unregisterReceiver(noisy); if (hint != null) hint.close();
            Collections.sort(ms); int n = ms.size();
            String stats = n == 0 ? "" : String.format(Locale.ROOT, "%.1f s of speech, first sound %.0f ms (text rules %.0f), per 80 ms: median %.1f, p99 %.1f, worst %.1f ms, longest text read %.0f ms, gaps %d",
                samples / (float) SR, first, rules, ms.get(n / 2), ms.get(Math.min(n - 1, n * 99 / 100)), ms.get(n - 1), read, gaps);
            android.util.Log.i("doosha", stats + (error == null ? "" : " ERROR " + error));
            if (me == said) ui.status((error != null ? "Stopped: " + error + ". " : me == job ? "" : "Stopped. ") + stats, false);
        }
    }

    private static void write(File f, byte[] d) throws IOException {
        ByteBuffer h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        h.put("RIFF".getBytes()).putInt(36 + d.length).put("WAVEfmt ".getBytes()).putInt(16).putShort((short) 1).putShort((short) 1).putInt(SR).putInt(2 * SR).putShort((short) 2).putShort((short) 16).put("data".getBytes()).putInt(d.length);
        try (FileOutputStream o = new FileOutputStream(f)) { o.write(h.array()); o.write(d); }
    }
}
