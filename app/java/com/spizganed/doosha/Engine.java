package com.spizganed.doosha;

import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import java.io.*;

/** The native voice model (native/jni.c) and its tokenizer. */
final class Engine {
    static { System.loadLibrary("doosha"); }
    static native long load(int fd, long offset, long length);
    static native void free(long h);
    static native void reset(long h);
    static native boolean start(long h, int[] ids, int tail, long seed);
    static native int next(long h, short[] pcm);

    final long handle;
    final Tokens tokens;

    Engine(AssetManager a, InputStream units) throws IOException {
        tokens = new Tokens(a.open("tokens.txt"));
        Numbers.load(units);
        try (AssetFileDescriptor f = a.openFd("model.bin")) { handle = load(f.getParcelFileDescriptor().getFd(), f.getStartOffset(), f.getLength()); }
        if (handle == 0) throw new IOException("This phone's processor is too old, or the model file is damaged.");
    }

}
