package com.spizganed.doosha;

import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import java.io.*;

/** The native voice model (native/jni.c) and its tokenizer. */
public final class Engine {
    static { System.loadLibrary("doosha"); }
    public static native long load(int fd, long offset, long length);
    public static native void free(long h);
    public static native void reset(long h);
    public static native boolean setVoice(long h, byte[] data);
    public static native void setTemp(long h, float temp);
    public static native boolean start(long h, int[] ids, int tail, long seed);
    public static native int next(long h, short[] pcm);

    public final long handle;
    public final Tokens tokens;

    public Engine(AssetManager a, InputStream units) throws IOException {
        tokens = new Tokens(a.open("tokens.txt"));
        Numbers.load(units);
        try (AssetFileDescriptor f = a.openFd("model.bin")) { handle = load(f.getParcelFileDescriptor().getFd(), f.getStartOffset(), f.getLength()); }
        if (handle == 0) throw new IOException("This phone's processor is too old, or the model file is damaged.");
    }

    public java.util.List<String> sentences(String text) {
        return Text.sentences(text, s -> tokens.encode(s).length);
    }

    public int[] encode(String s) {
        return tokens.encode(s);
    }
}
