package com.spizganed.doosha;

import android.animation.ObjectAnimator;
import android.animation.ValueAnimator;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public final class MainActivity extends Activity {
    private static final int BG = 0xFF0D0B14, CARD = 0xFF171422, BORDER = 0xFF2D2640, BTN = 0xFF231E33;
    private static final int PINK = 0xFFFF6B9D, RED = 0xFFE5484D, FG = 0xFFF4F2FA, MUTED = 0xFF9E95B8;

    private Speaker speaker;
    private EditText text;
    private Button speak;
    private TextView status;
    private ImageView ghost;
    private ObjectAnimator floatAnim;
    private boolean speaking;

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private GradientDrawable pill(int fill, int stroke, int radDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radDp));
        if (stroke != 0) d.setStroke(dp(1), stroke);
        return d;
    }

    private Button styledBtn(String label, int fill, int fg, int stroke, int radDp, int minH) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(fg);
        b.setTextSize(15);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(pill(fill, stroke, radDp));
        b.setMinimumHeight(dp(minH));
        b.setMinHeight(dp(minH));
        b.setPadding(dp(14), dp(8), dp(14), dp(8));
        b.setStateListAnimator(null);
        return b;
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        Window w = getWindow();
        w.setStatusBarColor(BG);
        w.setNavigationBarColor(BG);

        int p = dp(18);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);

        // Header: Ghost mascot + title + System TTS shortcut
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(0, 0, 0, dp(14));

        ghost = new ImageView(this);
        ghost.setImageResource(getResources().getIdentifier("icon", "drawable", getPackageName()));
        ghost.setScaleType(ImageView.ScaleType.CENTER_CROP);
        ghost.setClipToOutline(true);
        ghost.setBackground(pill(CARD, BORDER, 16));
        ghost.setOutlineProvider(ViewOutlineProvider.BACKGROUND);
        header.addView(ghost, new LinearLayout.LayoutParams(dp(54), dp(54)));

        LinearLayout titleBox = new LinearLayout(this);
        titleBox.setOrientation(LinearLayout.VERTICAL);
        titleBox.setPadding(dp(14), 0, dp(8), 0);
        TextView title = new TextView(this);
        title.setText("Doosha");
        title.setTextColor(FG);
        title.setTextSize(22);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        TextView sub = new TextView(this);
        sub.setText("48 kHz · On-Device Voice");
        sub.setTextColor(PINK);
        sub.setTextSize(13);
        titleBox.addView(title);
        titleBox.addView(sub);
        header.addView(titleBox, new LinearLayout.LayoutParams(0, -2, 1));

        Button sysTts = styledBtn("System TTS", BTN, MUTED, BORDER, 20, 36);
        sysTts.setTextSize(12);
        sysTts.setOnClickListener(v -> {
            try { startActivity(new Intent("com.android.settings.TTS_SETTINGS")); }
            catch (Exception ignored) { Toast.makeText(this, "Open Settings → Text-to-speech", Toast.LENGTH_SHORT).show(); }
        });
        header.addView(sysTts, new LinearLayout.LayoutParams(-2, -2));
        root.addView(header, -1, -2);

        // Gentle floating ghost animation
        floatAnim = ObjectAnimator.ofFloat(ghost, "translationY", 0f, -dp(4), 0f);
        floatAnim.setDuration(2600);
        floatAnim.setRepeatCount(ValueAnimator.INFINITE);
        floatAnim.start();

        // 1-tap quick-try chips for friends
        HorizontalScrollView chipScroll = new HorizontalScrollView(this);
        chipScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout chipRow = new LinearLayout(this);
        chipRow.setOrientation(LinearLayout.HORIZONTAL);
        String[][] quick = {
            {"Warm", "Hey! I'm Doosha — a tiny ghost in the machine, running 48 kilohertz right on your phone with zero cloud servers."},
            {"Dev", "Build failed. Check the linker error first, then try again."},
            {"Expressive", "Wait, that actually worked? No way! That's honestly kind of insane."},
            {"Numbers", "The 2026 release is 78.7 MB, runs at 48 kHz, and streams in 47 ms — roughly 3.5x faster than real time."},
            {"Hard", "The wind was too strong to wind the sail, so she decided to read the book she had read before."},
            {"Long", "Most tiny on-device voices sound cold, metallic, or robotic. Doosha keeps human warmth and natural presence inside a single portable C engine that runs anywhere: on your phone, your laptop, or straight in a browser."}
        };
        for (int i = 0; i < quick.length; i++) {
            final String sample = quick[i][1];
            Button chip = styledBtn(quick[i][0], CARD, MUTED, BORDER, 20, 34);
            chip.setTextSize(13);
            chip.setPadding(dp(14), dp(4), dp(14), dp(4));
            chip.setOnClickListener(v -> speakPreset(sample));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(-2, -2);
            if (i > 0) clp.leftMargin = dp(8);
            chipRow.addView(chip, clp);
        }
        chipScroll.addView(chipRow);
        LinearLayout.LayoutParams chipLp = new LinearLayout.LayoutParams(-1, -2);
        chipLp.bottomMargin = dp(12);
        root.addView(chipScroll, chipLp);

        // Main text card
        text = new EditText(this);
        text.setId(1);
        text.setHint("Type or paste anything to speak…");
        text.setHintTextColor(MUTED);
        text.setTextColor(FG);
        text.setGravity(Gravity.TOP | Gravity.START);
        text.setTextSize(17);
        text.setLineSpacing(dp(4), 1f);
        text.setBackground(pill(CARD, BORDER, 20));
        text.setPadding(dp(18), dp(16), dp(18), dp(16));
        text.setText("Build failed. Check the linker error first, then try again.");
        LinearLayout.LayoutParams textLp = new LinearLayout.LayoutParams(-1, 0, 1);
        textLp.bottomMargin = dp(14);
        root.addView(text, textLp);

        // Secondary action pills
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        Button presets = styledBtn("Presets", BTN, FG, BORDER, 14, 46);
        Button random = styledBtn("Random", BTN, FG, BORDER, 14, 46);
        Button clear = styledBtn("Clear", BTN, MUTED, BORDER, 14, 46);
        Button wav = styledBtn("WAV", BTN, MUTED, BORDER, 14, 46);
        presets.setOnClickListener(v -> presets());
        random.setOnClickListener(v -> {
            List<String> all = new ArrayList<>();
            readPresets().values().forEach(all::addAll);
            all.remove(text.getText().toString());
            if (!all.isEmpty()) speakPreset(all.get(new Random().nextInt(all.size())));
        });
        clear.setOnClickListener(v -> { speaker.stop(); text.setText(""); });
        wav.setOnClickListener(v -> {
            File out = new File(getExternalFilesDir(null), "doosha.wav");
            speaker.say(text.getText().toString(), out);
            Toast.makeText(this, "Saving to " + out.getName(), Toast.LENGTH_SHORT).show();
        });
        Button[] rowBtns = {presets, random, clear, wav};
        for (int i = 0; i < rowBtns.length; i++) {
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, -2, i < 2 ? 1.15f : 0.85f);
            if (i > 0) lp.leftMargin = dp(8);
            row.addView(rowBtns[i], lp);
        }
        LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(-1, -2);
        rowLp.bottomMargin = dp(10);
        root.addView(row, rowLp);

        // Primary Speak / Stop button
        speak = styledBtn("Loading…", PINK, 0xFF120B18, 0, 18, 56);
        speak.setTextSize(17);
        speak.setEnabled(false);
        speak.setAlpha(0.6f);
        LinearLayout.LayoutParams speakLp = new LinearLayout.LayoutParams(-1, -2);
        speakLp.bottomMargin = dp(12);
        root.addView(speak, speakLp);

        // Status pill
        status = new TextView(this);
        status.setText("Loading voice model…");
        status.setTextColor(MUTED);
        status.setTextSize(12);
        status.setBackground(pill(CARD, BORDER, 12));
        status.setPadding(dp(12), dp(10), dp(12), dp(10));
        root.addView(status, -1, -2);

        root.setOnApplyWindowInsetsListener((v, i) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                Insets s = i.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime() | WindowInsets.Type.displayCutout());
                v.setPadding(p + s.left, p + s.top, p + s.right, p + s.bottom);
            } else {
                v.setPadding(p + i.getSystemWindowInsetLeft(), p + i.getSystemWindowInsetTop(), p + i.getSystemWindowInsetRight(), p + i.getSystemWindowInsetBottom());
            }
            return i;
        });
        setContentView(root);

        speaker = new Speaker(this, (s, on) -> runOnUiThread(() -> {
            status.setText(s);
            speaking = on;
            speak.setText(on ? "Stop" : "Speak");
            speak.setBackground(pill(on ? RED : PINK, 0, 18));
            speak.setTextColor(on ? Color.WHITE : 0xFF120B18);
            speak.setEnabled(true);
            speak.setAlpha(1f);
            floatAnim.setDuration(on ? 650 : 2600);
        }));
        speak.setOnClickListener(v -> {
            if (speaking) speaker.stop();
            else speaker.say(text.getText().toString(), null);
        });
        if (b == null) onNewIntent(getIntent());
    }

    /** Test texts by category (res/raw/presets.txt). */
    private Map<String, List<String>> readPresets() {
        Map<String, List<String>> out = new LinkedHashMap<>(); List<String> cur = null;
        try (BufferedReader r = new BufferedReader(new InputStreamReader(getResources().openRawResource(getResources().getIdentifier("presets", "raw", getPackageName())), StandardCharsets.UTF_8))) {
            for (String l; (l = r.readLine()) != null; ) if (l.startsWith("# ")) out.put(l.substring(2), cur = new ArrayList<>()); else if (!l.isEmpty()) cur.add(l);
        } catch (IOException e) { throw new UncheckedIOException(e); }
        return out;
    }

    private void speakPreset(String t) { text.setText(t); speaker.say(t, null); }

    private void presets() {
        List<Map<String, String>> groups = new ArrayList<>(); List<List<Map<String, String>>> items = new ArrayList<>();
        readPresets().forEach((k, v) -> { groups.add(Map.of("t", k + " (" + v.size() + ")")); List<Map<String, String>> g = new ArrayList<>(); for (String x : v) g.add(Map.of("t", x)); items.add(g); });
        ExpandableListView list = new ExpandableListView(this);
        String[] key = {"t"}; int[] view = {android.R.id.text1};
        list.setAdapter(new SimpleExpandableListAdapter(this, groups, android.R.layout.simple_expandable_list_item_1, key, view, items, android.R.layout.simple_list_item_1, key, view));
        AlertDialog d = new AlertDialog.Builder(this, AlertDialog.THEME_DEVICE_DEFAULT_DARK)
            .setTitle("Presets").setView(list).setNegativeButton("Close", null).show();
        list.setOnChildClickListener((l, v, g, c, id) -> { speakPreset(items.get(g).get(c).get("t")); d.dismiss(); return true; });
    }

    /** Share or select text in any app and send it here. For tests: am start --es android.intent.extra.TEXT "..." --ez wav true */
    @Override protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        CharSequence t = i.getCharSequenceExtra(Intent.EXTRA_TEXT);
        if (t == null) t = i.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT);
        if (t == null) return;
        text.setText(t); speaker.say(t.toString(), i.getBooleanExtra("wav", false) ? new File(getExternalFilesDir(null), "last.wav") : null);
    }

    @Override protected void onDestroy() { if (floatAnim != null) floatAnim.cancel(); speaker.close(); super.onDestroy(); }
}
