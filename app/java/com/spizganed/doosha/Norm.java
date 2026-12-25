package com.spizganed.doosha;

import java.text.Normalizer;

final class Norm {
    static String nfd(String s) { return Normalizer.normalize(s, Normalizer.Form.NFD); }
    static String nfc(String s) { return Normalizer.normalize(s, Normalizer.Form.NFC); }
}
