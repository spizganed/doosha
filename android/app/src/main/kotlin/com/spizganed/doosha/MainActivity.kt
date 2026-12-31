package com.spizganed.doosha

import android.content.Intent
import android.graphics.Color as AndroidColor
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.*
import androidx.compose.animation.core.*
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.nio.charset.StandardCharsets
import java.util.Random

private val BgTop = Color(0xFF0A0812)
private val BgBottom = Color(0xFF110D1D)
private val CardBg = Color(0xFF171324)
private val PillBg = Color(0xFF211B33)
private val BorderCol = Color(0xFF2E2646)
private val Pink = Color(0xFFFF6B9D)
private val Coral = Color(0xFFFF8E72)
private val Violet = Color(0xFFA78BFA)
private val Crimson = Color(0xFFE5484D)
private val Fg = Color(0xFFF6F3FC)
private val Muted = Color(0xFF9B91B8)

private val QuickSamples = listOf(
    "Warm" to "Hey! I'm Doosha — a tiny ghost in the machine, running 48 kilohertz right on your phone with zero cloud servers.",
    "Dev" to "Build failed. Check the linker error first, then try again.",
    "Expressive" to "Wait, that actually worked? No way! That's honestly kind of insane.",
    "Numbers" to "The 2026 release is 78.7 MB, runs at 48 kHz, and streams in 47 ms — roughly 3.5x faster than real time.",
    "Hard" to "The wind was too strong to wind the sail, so she decided to read the book she had read before.",
    "Long" to "Most tiny on-device voices sound cold, metallic, or robotic. Doosha keeps human warmth and natural presence inside a single portable C engine that runs anywhere: on your phone, your laptop, or straight in a browser.",
)

class MainActivity : ComponentActivity() {
    private lateinit var player: DooshaPlayer
    private var incomingText = mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
        )
        player = DooshaPlayer(this)
        if (savedInstanceState == null) handleIntent(intent)

        val presets = loadPresets()
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Pink,
                    secondary = Violet,
                    background = BgTop,
                    surface = CardBg,
                    onBackground = Fg,
                    onSurface = Fg,
                )
            ) {
                DooshaScreen(
                    player = player,
                    presets = presets,
                    incoming = incomingText.value,
                    onConsumedIncoming = { incomingText.value = null },
                    onShareWav = { file -> shareWav(file) },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(i: Intent?) {
        val t = i?.getCharSequenceExtra(Intent.EXTRA_TEXT)
            ?: i?.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)
            ?: return
        val s = t.toString()
        incomingText.value = s
        player.say(s)
    }

    private fun loadPresets(): Map<String, List<String>> {
        val out = LinkedHashMap<String, MutableList<String>>()
        var cur: MutableList<String>? = null
        val id = resources.getIdentifier("presets", "raw", packageName)
        BufferedReader(InputStreamReader(resources.openRawResource(id), StandardCharsets.UTF_8)).use { r ->
            var line: String?
            while (r.readLine().also { line = it } != null) {
                val l = line!!
                if (l.startsWith("# ")) {
                    cur = ArrayList()
                    out[l.substring(2)] = cur!!
                } else if (l.isNotEmpty()) {
                    cur?.add(l)
                }
            }
        }
        return out
    }

    private fun shareWav(file: File) {
        runOnUiThread {
            try {
                val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
                val share = Intent(Intent.ACTION_SEND).apply {
                    type = "audio/wav"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(share, "Share Doosha audio"))
            } catch (e: Exception) {
                Toast.makeText(this, "Saved to ${file.name}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onDestroy() {
        player.close()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun DooshaScreen(
    player: DooshaPlayer,
    presets: Map<String, List<String>>,
    incoming: String?,
    onConsumedIncoming: () -> Unit,
    onShareWav: (File) -> Unit,
) {
    val ctx = LocalContext.current
    val ready by player.ready.collectAsState()
    val speaking by player.speaking.collectAsState()
    val status by player.status.collectAsState()
    val activeVoice by player.activeVoice.collectAsState()
    val temperature by player.temperature.collectAsState()
    val savedVoices by player.savedVoices.collectAsState()
    val level by player.level.collectAsState()
    val bars by player.bars.collectAsState()
    val progress by player.progress.collectAsState()
    val history by player.history.collectAsState()

    var text by remember { mutableStateOf("Build failed. Check the linker error first, then try again.") }
    var activeChip by remember { mutableStateOf<String?>("Dev") }
    var showPresets by remember { mutableStateOf(false) }
    var showHistory by remember { mutableStateOf(false) }
    var showVoices by remember { mutableStateOf(false) }

    LaunchedEffect(incoming) {
        if (incoming != null) {
            text = incoming
            activeChip = null
            onConsumedIncoming()
        }
    }

    val voicePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            val bytes = ctx.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            if (bytes != null) {
                val displayName = ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) c.getString(0) else null
                }
                val name = displayName ?: uri.lastPathSegment?.substringAfterLast('/') ?: "custom.voice"
                player.importVoice(bytes, name)
            }
        }
    }

    // Floating ghost animation + audio-reactive scale & glow
    val inf = rememberInfiniteTransition(label = "ghost")
    val bob by inf.animateFloat(
        initialValue = -3f,
        targetValue = 3f,
        animationSpec = infiniteRepeatable(
            animation = tween(if (speaking) 550 else 2400, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "bob",
    )
    val voiceScale by animateFloatAsState(
        targetValue = if (speaking) 1f + level * 0.14f else 1f,
        animationSpec = spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = Spring.StiffnessMedium),
        label = "scale",
    )
    val glowAlpha by animateFloatAsState(
        targetValue = if (speaking) 0.24f + level * 0.42f else 0.14f,
        animationSpec = tween(140),
        label = "glow",
    )

    Box(
        Modifier
            .fillMaxSize()
            .background(Brush.verticalGradient(listOf(BgTop, BgBottom)))
    ) {
        // Subtle ambient pink aura behind top-left ghost
        Box(
            Modifier
                .size(260.dp)
                .offset(x = (-40).dp, y = (-30).dp)
                .background(
                    Brush.radialGradient(
                        listOf(Pink.copy(alpha = glowAlpha), Violet.copy(alpha = glowAlpha * 0.35f), Color.Transparent)
                    )
                )
        )

        Column(
            Modifier
                .fillMaxSize()
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .imePadding()
                .padding(horizontal = 18.dp, vertical = 12.dp)
        ) {
            // 1. Header: Floating Ghost + Brand + Voice Pill + System TTS
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    Modifier
                        .size(56.dp)
                        .offset(y = bob.dp)
                        .scale(voiceScale)
                        .clip(RoundedCornerShape(18.dp))
                        .background(CardBg)
                        .border(1.5.dp, if (speaking) Pink else BorderCol, RoundedCornerShape(18.dp))
                        .clickable { showVoices = true },
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        painter = painterResource(R.drawable.icon),
                        contentDescription = "Doosha",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                }

                Column(Modifier.weight(1f)) {
                    Text("Doosha", color = Fg, fontSize = 23.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.5).sp)
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        Box(
                            Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(if (speaking) Pink else if (ready) Color(0xFF4ADE80) else Muted)
                        )
                        Text(
                            if (kotlin.math.abs(temperature - 0.50f) > 0.01f)
                                String.format(java.util.Locale.ROOT, "48 kHz · %s · T %.2f", activeVoice, temperature)
                            else "48 kHz · $activeVoice",
                            color = Pink,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }

                // Voice switcher pill
                Row(
                    Modifier
                        .clip(CircleShape)
                        .background(PillBg)
                        .border(1.dp, BorderCol, CircleShape)
                        .clickable { showVoices = true }
                        .padding(horizontal = 11.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Icon(Icons.Rounded.GraphicEq, null, Modifier.size(15.dp), tint = Pink)
                    Text("Voice", color = Fg, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                }

                // System TTS settings button
                Box(
                    Modifier
                        .size(34.dp)
                        .clip(CircleShape)
                        .background(PillBg)
                        .border(1.dp, BorderCol, CircleShape)
                        .clickable {
                            runCatching { ctx.startActivity(Intent("com.android.settings.TTS_SETTINGS")) }
                                .onFailure { Toast.makeText(ctx, "Open Settings → Text-to-speech", Toast.LENGTH_SHORT).show() }
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(Icons.Rounded.SettingsVoice, "System TTS", Modifier.size(17.dp), tint = Muted)
                }
            }

            // 2. Smooth Live Audio Equalizer (expands while speaking)
            AnimatedVisibility(
                visible = speaking,
                enter = expandVertically(tween(220)) + fadeIn(tween(180)),
                exit = shrinkVertically(tween(260)) + fadeOut(tween(180)),
            ) {
                Row(
                    Modifier
                        .fillMaxWidth()
                        .padding(top = 12.dp)
                        .height(34.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(CardBg.copy(alpha = 0.85f))
                        .border(1.dp, Pink.copy(alpha = 0.35f), RoundedCornerShape(14.dp))
                        .padding(horizontal = 14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    bars.forEachIndexed { idx, v ->
                        val h by animateFloatAsState(v, tween(75), label = "bar$idx")
                        Box(
                            Modifier
                                .width(5.dp)
                                .height((5f + h * 22f).dp)
                                .clip(CircleShape)
                                .background(
                                    Brush.verticalGradient(listOf(Pink, Violet))
                                )
                        )
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // 3. 1-Tap Quick-Try Chips
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                items(QuickSamples) { (label, sample) ->
                    val selected = activeChip == label
                    val border by animateColorAsState(if (selected) Pink else BorderCol, label = "chipB")
                    val bg by animateColorAsState(if (selected) Pink.copy(alpha = 0.14f) else CardBg, label = "chipBg")
                    Box(
                        Modifier
                            .clip(CircleShape)
                            .background(bg)
                            .border(1.dp, border, CircleShape)
                            .clickable(enabled = ready) {
                                activeChip = label
                                text = sample
                                player.say(sample)
                            }
                            .padding(horizontal = 14.dp, vertical = 7.dp)
                    ) {
                        Text(
                            label,
                            color = if (selected) Pink else Fg.copy(alpha = 0.85f),
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // 4. Main Glassy Text Card
            Column(
                Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .clip(RoundedCornerShape(22.dp))
                    .background(CardBg)
                    .border(
                        1.dp,
                        if (speaking) Pink.copy(alpha = 0.45f) else BorderCol,
                        RoundedCornerShape(22.dp),
                    )
                    .padding(16.dp)
            ) {
                Box(Modifier.weight(1f).fillMaxWidth()) {
                    if (text.isEmpty()) {
                        Text(
                            "Type or paste anything to speak…",
                            color = Muted.copy(alpha = 0.7f),
                            fontSize = 17.sp,
                        )
                    }
                    BasicTextField(
                        value = text,
                        onValueChange = { text = it; activeChip = null },
                        textStyle = TextStyle(color = Fg, fontSize = 17.sp, lineHeight = 25.sp),
                        cursorBrush = SolidColor(Pink),
                        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                    )
                }

                // Card footer: sentence progress / word count + Clear
                Row(
                    Modifier.fillMaxWidth().padding(top = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    val words = remember(text) { text.trim().split(Regex("\\s+")).count { it.isNotEmpty() } }
                    val footerLabel = if (speaking && progress.second > 1) {
                        "Sentence ${progress.first} / ${progress.second}"
                    } else {
                        "$words words · on-device"
                    }
                    Text(footerLabel, color = if (speaking) Pink else Muted, fontSize = 12.sp, fontWeight = FontWeight.Medium)

                    if (text.isNotEmpty()) {
                        Row(
                            Modifier
                                .clip(CircleShape)
                                .clickable { player.stop(); text = ""; activeChip = null }
                                .padding(horizontal = 8.dp, vertical = 3.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(3.dp),
                        ) {
                            Icon(Icons.Rounded.Close, null, Modifier.size(14.dp), tint = Muted)
                            Text("Clear", color = Muted, fontSize = 12.sp)
                        }
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // 5. Action Dock (Presets, Random, History, Share WAV)
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                DockButton(Icons.Rounded.AutoAwesome, "Presets", Modifier.weight(1f), enabled = ready) { showPresets = true }
                DockButton(Icons.Rounded.Casino, "Random", Modifier.weight(1f), enabled = ready) {
                    val all = presets.values.flatten().filterNot { it == text }
                    if (all.isNotEmpty()) {
                        val pick = all[Random().nextInt(all.size)]
                        text = pick; activeChip = null; player.say(pick)
                    }
                }
                DockButton(Icons.Rounded.History, "History", Modifier.weight(1f), enabled = history.isNotEmpty()) { showHistory = true }
                DockButton(Icons.Rounded.IosShare, "WAV", Modifier.weight(1f), enabled = ready && text.isNotBlank()) {
                    val out = File(ctx.cacheDir, "wavs/doosha_${System.currentTimeMillis() % 10000}.wav")
                    player.say(text, wavOut = out, onWavDone = onShareWav)
                }
            }

            Spacer(Modifier.height(10.dp))

            // 6. Primary Speak / Stop Hero Pill
            val btnBrush = if (speaking) {
                Brush.horizontalGradient(listOf(Crimson, Color(0xFFFF5C5C)))
            } else {
                Brush.horizontalGradient(listOf(Pink, Coral))
            }
            Box(
                Modifier
                    .fillMaxWidth()
                    .height(56.dp)
                    .clip(RoundedCornerShape(18.dp))
                    .background(if (ready) btnBrush else SolidColor(PillBg))
                    .clickable(enabled = ready) {
                        if (speaking) player.stop() else player.say(text)
                    },
                contentAlignment = Alignment.Center,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        imageVector = if (speaking) Icons.Rounded.Stop else Icons.Rounded.PlayArrow,
                        contentDescription = null,
                        tint = if (!ready) Muted else if (speaking) Color.White else Color(0xFF140B1C),
                        modifier = Modifier.size(24.dp),
                    )
                    Text(
                        text = if (!ready) "Loading voice…" else if (speaking) "Stop" else "Speak",
                        color = if (!ready) Muted else if (speaking) Color.White else Color(0xFF140B1C),
                        fontSize = 17.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            // 7. Live Telemetry Pill
            Text(
                status,
                color = Muted,
                fontSize = 12.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(CardBg)
                    .border(1.dp, BorderCol, RoundedCornerShape(12.dp))
                    .padding(horizontal = 12.dp, vertical = 9.dp),
            )
        }
    }

    // Presets Searchable Bottom Sheet
    if (showPresets) {
        var query by remember { mutableStateOf("") }
        ModalBottomSheet(
            onDismissRequest = { showPresets = false },
            containerColor = CardBg,
            contentColor = Fg,
        ) {
            Column(Modifier.fillMaxWidth().padding(horizontal = 18.dp).padding(bottom = 24.dp)) {
                Text("Presets (${presets.values.sumOf { it.size }})", fontSize = 19.sp, fontWeight = FontWeight.Bold, color = Fg)
                Spacer(Modifier.height(10.dp))
                Row(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(PillBg)
                        .border(1.dp, BorderCol, RoundedCornerShape(14.dp))
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(Icons.Rounded.Search, null, Modifier.size(18.dp), tint = Muted)
                    Box(Modifier.weight(1f)) {
                        if (query.isEmpty()) Text("Search presets…", color = Muted, fontSize = 14.sp)
                        BasicTextField(
                            value = query,
                            onValueChange = { query = it },
                            singleLine = true,
                            textStyle = TextStyle(color = Fg, fontSize = 14.sp),
                            cursorBrush = SolidColor(Pink),
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
                val q = query.trim().lowercase()
                LazyColumn(Modifier.heightIn(max = 420.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    presets.forEach { (cat, lines) ->
                        val filtered = if (q.isEmpty()) lines else lines.filter { it.lowercase().contains(q) || cat.lowercase().contains(q) }
                        if (filtered.isNotEmpty()) {
                            item {
                                Text(cat, color = Pink, fontSize = 12.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 8.dp, bottom = 2.dp))
                            }
                            items(filtered) { line ->
                                Text(
                                    line,
                                    color = Fg,
                                    fontSize = 14.sp,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(12.dp))
                                        .background(PillBg.copy(alpha = 0.7f))
                                        .clickable {
                                            text = line; activeChip = null; showPresets = false; player.say(line)
                                        }
                                        .padding(horizontal = 12.dp, vertical = 10.dp),
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    // History Bottom Sheet
    if (showHistory) {
        ModalBottomSheet(
            onDismissRequest = { showHistory = false },
            containerColor = CardBg,
            contentColor = Fg,
        ) {
            Column(Modifier.fillMaxWidth().padding(horizontal = 18.dp).padding(bottom = 24.dp)) {
                Text("Recent Lines", fontSize = 19.sp, fontWeight = FontWeight.Bold, color = Fg)
                Spacer(Modifier.height(10.dp))
                LazyColumn(Modifier.heightIn(max = 360.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(history) { item ->
                        Text(
                            item,
                            color = Fg,
                            fontSize = 14.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .background(PillBg)
                                .clickable {
                                    text = item; activeChip = null; showHistory = false; player.say(item)
                                }
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                        )
                    }
                }
            }
        }
    }

    // Voice Switcher & Temperature Bottom Sheet
    if (showVoices) {
        ModalBottomSheet(
            onDismissRequest = { showVoices = false },
            containerColor = CardBg,
            contentColor = Fg,
        ) {
            Column(
                Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 18.dp)
                    .padding(bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Voice & Expressiveness", fontSize = 19.sp, fontWeight = FontWeight.Bold, color = Fg)

                // Temperature slider
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(PillBg)
                        .border(1.dp, BorderCol, RoundedCornerShape(14.dp))
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                ) {
                    val tempDesc = when {
                        temperature < 0.42f -> "Calm / steady"
                        temperature > 0.58f -> "Expressive / lively"
                        else -> "Balanced"
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                        Text("Temperature · $tempDesc", color = Fg, fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                        Text(String.format(java.util.Locale.ROOT, "%.2f", temperature), color = Pink, fontWeight = FontWeight.Bold, fontSize = 14.sp)
                    }
                    Slider(
                        value = temperature,
                        onValueChange = { player.setTemperature(it) },
                        valueRange = 0.20f..0.90f,
                        steps = 13,
                        colors = SliderDefaults.colors(thumbColor = Pink, activeTrackColor = Pink, inactiveTrackColor = BorderCol),
                    )
                }

                Text(
                    "Active: $activeVoice · Tap a saved mood or switch mid-prompt with [soft], [chill], [playful] or [playful:0.7].",
                    color = Muted,
                    fontSize = 12.sp,
                )

                Row(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(PillBg)
                        .border(1.dp, if (activeVoice == "Doosha") Pink else BorderCol, RoundedCornerShape(14.dp))
                        .clickable { showVoices = false; player.resetVoice() }
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(Icons.Rounded.AutoAwesome, null, tint = Pink)
                    Column(Modifier.weight(1f)) {
                        Text("Doosha (Default Warm)", color = Fg, fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
                        Text("48 kHz VCTK p307 · Studio warm prompt", color = Muted, fontSize = 12.sp)
                    }
                    if (activeVoice == "Doosha") Icon(Icons.Rounded.Check, null, tint = Pink)
                }

                savedVoices.forEach { base ->
                    val label = base.replace('_', ' ').replaceFirstChar { it.uppercase(java.util.Locale.ROOT) }
                    val selected = activeVoice == label
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .background(PillBg)
                            .border(1.dp, if (selected) Pink else BorderCol, RoundedCornerShape(14.dp))
                            .clickable { showVoices = false; player.selectSavedVoice(base) }
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Icon(Icons.Rounded.GraphicEq, null, tint = if (selected) Pink else Violet)
                        Text(label, color = Fg, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                        if (selected) Icon(Icons.Rounded.Check, null, tint = Pink, modifier = Modifier.size(18.dp))
                        Icon(
                            Icons.Rounded.Close,
                            "Remove",
                            tint = Muted,
                            modifier = Modifier
                                .size(20.dp)
                                .clickable { player.deleteSavedVoice(base) },
                        )
                    }
                }

                Row(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(14.dp))
                        .background(Pink.copy(alpha = 0.14f))
                        .border(1.dp, Pink.copy(alpha = 0.5f), RoundedCornerShape(14.dp))
                        .clickable { showVoices = false; voicePicker.launch(arrayOf("*/*")) }
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(Icons.Rounded.FileOpen, null, tint = Pink)
                    Column {
                        Text("Import custom .voice file…", color = Pink, fontWeight = FontWeight.Bold, fontSize = 15.sp)
                        Text("Saved locally for 1-tap mood switching", color = Muted, fontSize = 12.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun DockButton(
    icon: ImageVector,
    label: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    Column(
        modifier
            .clip(RoundedCornerShape(15.dp))
            .background(PillBg.copy(alpha = if (enabled) 1f else 0.45f))
            .border(1.dp, BorderCol, RoundedCornerShape(15.dp))
            .clickable(enabled = enabled, onClick = onClick)
            .padding(vertical = 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        Icon(icon, null, Modifier.size(18.dp), tint = if (enabled) Fg else Muted.copy(alpha = 0.5f))
        Text(label, color = if (enabled) Muted else Muted.copy(alpha = 0.45f), fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
    }
}
