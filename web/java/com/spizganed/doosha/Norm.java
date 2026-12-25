package com.spizganed.doosha;

import org.teavm.jso.JSBody;

final class Norm {
    @JSBody(params = "s", script = "return s.normalize('NFD');")
    static native String nfd(String s);

    @JSBody(params = "s", script = "return s.normalize('NFC');")
    static native String nfc(String s);
}
