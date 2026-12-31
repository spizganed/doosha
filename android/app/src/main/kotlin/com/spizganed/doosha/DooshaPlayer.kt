package com.spizganed.doosha

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min
import kotlin.math.sqrt

class DooshaPlayer(private val ctx: Context) {
    companion object {
        const val SR = 48000
        private const val FRAME = 3840
        private const val BUFFER = 8 * FRAME
        private const val BARS = 18
    }

    val ready = MutableStateFlow(false)
    val speaking = MutableStateFlow(false)
    val status = MutableStateFlow("Loading 48 kHz voice…")
    val activeVoice = MutableStateFlow("Doosha")
    val temperature = MutableStateFlow(0.50f)
    val savedVoices = MutableStateFlow<List<String>>(emptyList())
    val level = MutableStateFlow(0f)
    val bars = MutableStateFlow(List(BARS) { 0.08f })
    val progress = MutableStateFlow(0 to 0)
    val history = MutableStateFlow<List<String>>(emptyList())

    private val exec = Executors.newSingleThreadExecutor { r ->
        Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            r.run()
        }, "doosha-audio").apply { isDaemon = true }
    }
    private val am = ctx.getSystemService(AudioManager::class.java)
    private val attr = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()
    private val job = AtomicInteger(0)
    private val voicesDir = File(ctx.filesDir, "voices").apply { mkdirs() }
    @Volatile private var engine: Engine? = null
    @Volatile private var activeVoiceBase: String? = null

    init {
        seedBundledVoices()
        refreshSavedVoices()
        exec.execute { loadEngine("Doosha") }
    }

    private fun unpackPack(bytes: ByteArray): List<Pair<String, ByteArray>>? {
        if (bytes.size < 8) return null
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (bb.int != 0x32305644) return null // "DV02"
        val count = bb.int
        if (count <= 0 || count > 64) return null
        val out = ArrayList<Pair<String, ByteArray>>(count)
        repeat(count) {
            if (bb.remaining() < 2) return null
            val nlen = bb.short.toInt() and 0xFFFF
            if (nlen == 0 || bb.remaining() < nlen + 4) return null
            val nb = ByteArray(nlen); bb.get(nb)
            val dlen = bb.int
            if (dlen < 12 || bb.remaining() < dlen) return null
            val db = ByteArray(dlen); bb.get(db)
            val base = String(nb, Charsets.UTF_8).replace(Regex("[^A-Za-z0-9._-]"), "_")
            out.add(base to db)
        }
        return out
    }

    private fun seedBundledVoices() {
        val list = runCatching { ctx.assets.list("voices") }.getOrNull() ?: return
        for (name in list) {
            if (!name.endsWith(".voice")) continue
            val bytes = runCatching { ctx.assets.open("voices/$name").use { it.readBytes() } }.getOrNull() ?: continue
            val packed = unpackPack(bytes)
            if (packed != null) {
                for ((base, payload) in packed) {
                    runCatching { File(voicesDir, "$base.voice").writeBytes(payload) }
                }
            } else {
                val dst = File(voicesDir, name)
                runCatching { dst.writeBytes(bytes) }
            }
        }
    }

    private fun refreshSavedVoices() {
        savedVoices.value = voicesDir.listFiles { f -> f.extension == "voice" }
            ?.map { it.nameWithoutExtension }
            ?.sorted()
            ?: emptyList()
    }

    private fun loadEngine(voiceLabel: String) {
        val t0 = SystemClock.elapsedRealtime()
        try {
            engine?.let { Engine.free(it.handle); engine = null }
            val unitsId = ctx.resources.getIdentifier("units", "raw", ctx.packageName)
            val eng = Engine(ctx.assets, ctx.resources.openRawResource(unitsId))
            Engine.setTemp(eng.handle, temperature.value)
            engine = eng
            activeVoiceBase = null
            activeVoice.value = voiceLabel
            ready.value = true
            status.value = "Ready · 48 kHz · loaded in ${SystemClock.elapsedRealtime() - t0} ms"
        } catch (t: Throwable) {
            ready.value = false
            status.value = "Failed to load: ${t.message}"
        }
    }

    fun setTemperature(t: Float) {
        val clamped = t.coerceIn(0.20f, 0.90f)
        temperature.value = clamped
        exec.execute { engine?.let { Engine.setTemp(it.handle, clamped) } }
    }

    fun importVoice(bytes: ByteArray, name: String) {
        stop()
        exec.execute {
            val eng = engine ?: return@execute
            val packed = unpackPack(bytes)
            if (packed != null) {
                var firstBase: String? = null
                var firstBytes: ByteArray? = null
                for ((base, payload) in packed) {
                    runCatching { File(voicesDir, "$base.voice").writeBytes(payload) }
                    if (firstBase == null) { firstBase = base; firstBytes = payload }
                }
                refreshSavedVoices()
                if (firstBase != null && firstBytes != null && Engine.setVoice(eng.handle, firstBytes)) {
                    activeVoiceBase = firstBase
                    activeVoice.value = formatVoiceLabel(firstBase)
                    status.value = "Imported ${packed.size} moods (${packed.joinToString(", ") { it.first }})"
                } else {
                    status.value = "Invalid voice pack ($name)"
                }
                return@execute
            }
            if (Engine.setVoice(eng.handle, bytes)) {
                val base = name.removeSuffix(".voice").replace(Regex("[^A-Za-z0-9._-]"), "_")
                runCatching { File(voicesDir, "$base.voice").writeBytes(bytes) }
                refreshSavedVoices()
                activeVoiceBase = base
                val label = formatVoiceLabel(base)
                activeVoice.value = label
                status.value = "Switched voice → $label"
            } else {
                status.value = "Invalid .voice file ($name)"
            }
        }
    }

    fun selectSavedVoice(base: String) {
        stop()
        exec.execute {
            val eng = engine ?: return@execute
            val f = File(voicesDir, "$base.voice")
            val bytes = runCatching { f.readBytes() }.getOrNull() ?: return@execute
            if (Engine.setVoice(eng.handle, bytes)) {
                activeVoiceBase = base
                val label = formatVoiceLabel(base)
                activeVoice.value = label
                status.value = "Switched voice → $label"
            }
        }
    }

    fun deleteSavedVoice(base: String) {
        runCatching { File(voicesDir, "$base.voice").delete() }
        refreshSavedVoices()
        if (activeVoice.value == formatVoiceLabel(base)) resetVoice()
    }

    private fun formatVoiceLabel(base: String): String =
        base.replace('_', ' ').replaceFirstChar { it.uppercase(Locale.ROOT) }

    fun resetVoice() {
        stop()
        ready.value = false
        status.value = "Restoring default Doosha voice…"
        exec.execute { loadEngine("Doosha") }
    }

    fun stop() {
        job.incrementAndGet()
        speaking.value = false
        level.value = 0f
        bars.value = List(BARS) { 0.08f }
        progress.value = 0 to 0
    }

    fun say(text: String, wavOut: File? = null, onWavDone: ((File) -> Unit)? = null) {
        val clean = text.trim()
        if (clean.isEmpty()) { status.value = "Nothing to speak."; return }
        if (wavOut == null) {
            history.value = (listOf(clean) + history.value.filterNot { it == clean }).take(25)
        }
        val me = job.incrementAndGet()
        val t0 = SystemClock.elapsedRealtimeNanos()
        exec.execute {
            if (me == job.get()) run(clean, me, t0, wavOut, onWavDone)
        }
    }

    private data class Cue(val voiceBase: String?, val temp: Float?, val text: String)

    private fun resolveVoiceBase(tag: String): String? {
        val q = tag.trim().lowercase(Locale.ROOT)
        if (q.isEmpty()) return null
        val list = savedVoices.value
        list.firstOrNull { it.lowercase(Locale.ROOT) == q }?.let { return it }
        return list.filter { it.lowercase(Locale.ROOT).contains(q) }.minByOrNull { it.length }
    }

    private fun parseCues(text: String): List<Cue> {
        val rx = Regex("""\[([A-Za-z0-9_.-]+)(?::([0-9]*\.?[0-9]+))?]""")
        val out = ArrayList<Cue>()
        var curVoice: String? = null
        var curTemp: Float? = null
        var last = 0
        for (m in rx.findAll(text)) {
            val tag = m.groupValues[1]
            val tVal = m.groupValues[2].toFloatOrNull()?.coerceIn(0.20f, 0.90f)
            val base = resolveVoiceBase(tag)
            val isTempOnly = tag.equals("temp", ignoreCase = true) && tVal != null
            if (base == null && !isTempOnly) continue
            val chunk = text.substring(last, m.range.first).trim()
            if (chunk.isNotEmpty()) out.add(Cue(curVoice, curTemp, chunk))
            if (base != null) curVoice = base
            if (tVal != null) curTemp = tVal
            last = m.range.last + 1
        }
        val tail = text.substring(last).trim()
        if (tail.isNotEmpty()) out.add(Cue(curVoice, curTemp, tail))
        return out
    }

    private fun run(text: String, me: Int, t0: Long, wav: File?, onWavDone: ((File) -> Unit)?) {
        val eng = engine ?: run { status.value = "Voice model not loaded."; return }
        val parts = try {
            parseCues(text).flatMap { cue ->
                eng.sentences(cue.text).map { s -> Cue(cue.voiceBase, cue.temp, s) }
            }
        } catch (e: Throwable) {
            status.value = "Text rules error: ${e.message}"; return
        }
        if (parts.isEmpty()) { status.value = "Nothing to speak."; return }

        val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(attr)
            .setOnAudioFocusChangeListener { c ->
                if (c == AudioManager.AUDIOFOCUS_LOSS || c == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) stop()
            }.build()
        if (wav == null && am.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_FAILED) {
            status.value = "Another app holds audio focus."; return
        }
        val noisy = object : BroadcastReceiver() {
            override fun onReceive(c: Context, i: Intent) { stop() }
        }
        if (wav == null) ctx.registerReceiver(noisy, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))

        val out = AudioTrack.Builder()
            .setAudioAttributes(attr)
            .setBufferSizeInBytes(2 * BUFFER)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(SR)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            ).build()
        if (Build.VERSION.SDK_INT >= 31) out.setStartThresholdInFrames(2 * FRAME - 256)
        if (wav != null) out.setVolume(0f)

        val hm = if (Build.VERSION.SDK_INT >= 31) ctx.getSystemService(PerformanceHintManager::class.java) else null
        val hint = hm?.createHintSession(intArrayOf(Process.myTid()), 40_000_000L)

        val pcm = ShortArray(FRAME)
        val gap = ShortArray(3 * FRAME)
        val moodGap = ShortArray(4 * FRAME)
        val ms = ArrayList<Float>()
        var samples = 0L
        var firstMs = 0f
        var error: String? = null
        var switchedVoice = false
        var appliedBase: String? = activeVoiceBase
        var appliedTemp: Float = temperature.value
        val save = if (wav != null) ByteArrayOutputStream() else null

        try {
            speaking.value = true
            Engine.reset(eng.handle)
            for (i in parts.indices) {
                if (me != job.get() || error != null) break
                val cue = parts[i]
                var moodChanged = false
                if (cue.voiceBase != null && cue.voiceBase != appliedBase) {
                    val bytes = runCatching { File(voicesDir, "${cue.voiceBase}.voice").readBytes() }.getOrNull()
                    if (bytes != null && Engine.setVoice(eng.handle, bytes)) {
                        appliedBase = cue.voiceBase
                        switchedVoice = true
                        moodChanged = true
                    }
                }
                val wantTemp = cue.temp ?: temperature.value
                if (wantTemp != appliedTemp) {
                    Engine.setTemp(eng.handle, wantTemp)
                    appliedTemp = wantTemp
                }
                progress.value = (i + 1) to parts.size
                status.value = if (wav != null) "Rendering WAV (${i + 1}/${parts.size})…"
                else if (parts.size > 1) "Speaking sentence ${i + 1} of ${parts.size}…"
                else "Speaking…"

                if (i > 0) {
                    val g = if (moodChanged) moodGap else gap
                    if (wav == null && out.write(g, 0, g.size) < 0) { error = "audio output failed"; break }
                    samples += g.size
                    save?.write(ByteArray(2 * g.size))
                }
                val s = cue.text
                val ids = eng.encode(s)
                if (ids.isEmpty()) continue
                val tail = if (s.split(' ').size <= 4) 3 else 2
                if (!Engine.start(eng.handle, ids, tail, SystemClock.elapsedRealtimeNanos())) {
                    error = "sentence too long"; break
                }
                while (me == job.get()) {
                    val a = System.nanoTime()
                    val n = Engine.next(eng.handle, pcm)
                    val d = System.nanoTime() - a
                    if (n < 0) { error = "engine math error"; break }
                    if (n == 0) break
                    hint?.reportActualWorkDuration(d)
                    ms.add(d / 1e6f)
                    if (wav == null && out.write(pcm, 0, n) < 0) { error = "audio output failed"; break }
                    if (samples == 0L) firstMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6f
                    samples += n
                    if (wav == null && samples >= 2 * FRAME - 256 && out.playState != AudioTrack.PLAYSTATE_PLAYING) out.play()
                    if (save != null) {
                        val b = ByteBuffer.allocate(2 * n).order(ByteOrder.LITTLE_ENDIAN)
                        b.asShortBuffer().put(pcm, 0, n)
                        save.write(b.array(), 0, 2 * n)
                    }
                    // Compute live RMS + 18-bar envelope for Compose visualizer
                    updateVisuals(pcm, n)
                }
            }
            if (me == job.get() && wav == null) {
                if (samples > 0 && out.playState != AudioTrack.PLAYSTATE_PLAYING) out.play()
                out.stop()
                val end = SystemClock.elapsedRealtime() + 1000
                while (me == job.get() && (out.playbackHeadPosition.toLong() and 0xffffffffL) < samples && SystemClock.elapsedRealtime() < end) {
                    SystemClock.sleep(15)
                }
            }
            if (save != null && wav != null && me == job.get() && error == null) {
                writeWav(wav, save.toByteArray())
                onWavDone?.invoke(wav)
            }
        } catch (e: Throwable) {
            error = e.message
        } finally {
            runCatching {
                if (me != job.get()) { out.setVolume(0f); SystemClock.sleep(15) }
                out.pause(); out.flush(); out.release()
            }
            if (wav == null) {
                runCatching { am.abandonAudioFocusRequest(focus) }
                runCatching { ctx.unregisterReceiver(noisy) }
            }
            if (appliedTemp != temperature.value) Engine.setTemp(eng.handle, temperature.value)
            if (switchedVoice) {
                val orig = activeVoiceBase
                if (orig != null) {
                    runCatching { File(voicesDir, "$orig.voice").readBytes() }.getOrNull()?.let {
                        Engine.setVoice(eng.handle, it)
                    }
                }
            }
            hint?.close()
            if (me == job.get()) {
                speaking.value = false
                level.value = 0f
                bars.value = List(BARS) { 0.08f }
                progress.value = 0 to 0
                ms.sort()
                val med = if (ms.isEmpty()) 0f else ms[ms.size / 2]
                val sec = samples / SR.toFloat()
                val xrt = if (med > 0f) 80f / med else 0f
                status.value = when {
                    error != null -> "Error: $error"
                    wav != null -> String.format(Locale.ROOT, "Exported %.1f s WAV (48 kHz · %.1f× RT)", sec, xrt)
                    ms.isNotEmpty() -> String.format(Locale.ROOT, "%.1f s · first sound %.0f ms · %.1f× RT (%.0f ms/frame)", sec, firstMs, xrt, med)
                    else -> "Ready."
                }
            }
        }
    }

    private fun updateVisuals(pcm: ShortArray, n: Int) {
        var sq = 0.0
        var k = 0
        while (k < n) { val v = pcm[k] / 32768.0; sq += v * v; k += 8 }
        val rms = min(1f, (sqrt(sq / (n / 8).coerceAtLeast(1)) * 3.8).toFloat())
        level.value = rms

        // Slice the 80 ms frame into 18 overlapping energy windows for an organic wave
        val step = (n / BARS).coerceAtLeast(1)
        val prev = bars.value
        val next = List(BARS) { idx ->
            val s0 = idx * step
            val s1 = min(n, s0 + step)
            var bsq = 0.0
            var j = s0
            while (j < s1) { val v = pcm[j] / 32768.0; bsq += v * v; j += 4 }
            val e = min(1f, (sqrt(bsq / ((s1 - s0) / 4).coerceAtLeast(1)) * 4.2).toFloat())
            // Taper edges slightly like a real vocal spectrum
            val shape = 0.45f + 0.55f * kotlin.math.sin(Math.PI * (idx + 0.5) / BARS).toFloat()
            val target = (0.10f + e * shape * 0.90f).coerceIn(0.08f, 1f)
            prev[idx] * 0.35f + target * 0.65f
        }
        bars.value = next
    }

    private fun writeWav(f: File, d: ByteArray) {
        f.parentFile?.mkdirs()
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + d.size).put("WAVEfmt ".toByteArray())
            .putInt(16).putShort(1).putShort(1).putInt(SR).putInt(2 * SR)
            .putShort(2).putShort(16).put("data".toByteArray()).putInt(d.size)
        FileOutputStream(f).use { it.write(h.array()); it.write(d) }
    }

    fun close() {
        stop()
        exec.execute { engine?.let { Engine.free(it.handle); engine = null } }
        exec.shutdown()
    }
}
