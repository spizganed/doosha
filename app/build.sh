#!/bin/bash
# Build app/build/doosha.apk on an arm64 Linux host. No Gradle, no libraries. Run export.py first.
# NDK: an unpacked android-ndk (only its sysroot and compiler runtime are used; the compiler is the system clang).
set -euo pipefail; cd "$(dirname "$0")"
SDK=${ANDROID_HOME:-$HOME/android-sdk}; NDK=${NDK:-$HOME/toolchains/ndk-dl/android-ndk-r27c}; BT=$SDK/build-tools/36.0.0; JAR=$SDK/platforms/android-34/android.jar  # aapt2 of Ubuntu cannot read newer ones
T=$NDK/toolchains/llvm/prebuilt/linux-x86_64; RT=$(ls "$T"/lib/clang/*/lib/linux/libclang_rt.builtins-aarch64-android.a); B=build
mkdir -p $B/lib/arm64-v8a $B/cls; rm -rf $B/cls/* $B/*.apk $B/classes.dex
clang --target=aarch64-linux-android29 --sysroot="$T/sysroot" -fuse-ld=lld -nodefaultlibs -O3 -ffast-math -march=armv8.2-a+fp16+fp16fml -shared -fPIC -fvisibility=hidden \
  -Wl,-z,max-page-size=16384 -Wl,--no-undefined -s -o $B/lib/arm64-v8a/libdoosha.so native/jni.c -lc -lm "$RT"
export JAVA_TOOL_OPTIONS="-Xmx512m"
javac -nowarn --release 17 -cp "$JAR" -d $B/cls java/com/spizganed/doosha/*.java
java -cp $BT/lib/d8.jar com.android.tools.r8.D8 --release --min-api 29 --lib "$JAR" --output $B $(find $B/cls -name '*.class')
aapt2 compile --dir res -o $B/res.zip
aapt2 link -I "$JAR" --manifest AndroidManifest.xml -A $B/assets -0 bin -o $B/u.apk $B/res.zip
python3 -I - $B <<'P'
import sys, zipfile
b = sys.argv[1]; src = zipfile.ZipFile(b + "/u.apk"); out = zipfile.ZipFile(b + "/doosha-unsigned.apk", "w")
def put(name, data, stored):  # stored files start on a page (16 KB for the library), so Android maps them straight from the APK
    z = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)); z.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    if stored: a = 16384 if name.endswith(".so") else 4; z.extra = b"\0" * (-(out.fp.tell() + 30 + len(name)) % a)
    out.writestr(z, data)
for i in src.infolist(): put(i.filename, src.read(i), i.compress_type == 0)
put("classes.dex", open(b + "/classes.dex", "rb").read(), False); put("lib/arm64-v8a/libdoosha.so", open(b + "/lib/arm64-v8a/libdoosha.so", "rb").read(), True); out.close()
P
K=$HOME/.config/doosha/debug.keystore; [ -f "$K" ] || { mkdir -p "$(dirname "$K")"; keytool -genkeypair -keystore "$K" -storepass android -keypass android -alias debug -dname CN=debug -keyalg RSA -validity 10000 2>/dev/null; }
java -jar $BT/lib/apksigner.jar sign --ks "$K" --ks-pass pass:android --out $B/doosha.apk $B/doosha-unsigned.apk
rm -f $B/u.apk $B/doosha-unsigned.apk; ls -la $B/doosha.apk
