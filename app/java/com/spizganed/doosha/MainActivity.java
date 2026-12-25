package com.spizganed.doosha;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Insets;
import android.os.Bundle;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public final class MainActivity extends Activity {
    private Speaker speaker; private EditText text; private Button speak; private TextView status; private boolean speaking;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        int p = (int) (16 * getResources().getDisplayMetrics().density);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL);
        text = new EditText(this); text.setId(1); text.setHint("Type or paste text"); text.setGravity(Gravity.TOP); text.setTextSize(18); // the id keeps the text over a rotation
        text.setText("Build failed. Check the linker error first, then try again.");
        speak = new Button(this); speak.setText("Speak"); speak.setMinHeight(4 * p); speak.setEnabled(false);
        status = new TextView(this); status.setText("Loading the voice…"); status.setPadding(0, p, 0, 0);
        root.addView(text, new LinearLayout.LayoutParams(-1, 0, 1)); 
        Button presets = new Button(this), random = new Button(this), clear = new Button(this); presets.setText("Presets"); random.setText("Random"); random.setMinHeight(3 * p); clear.setText("Clear"); presets.setMinHeight(3 * p); clear.setMinHeight(3 * p);
        presets.setOnClickListener(v -> presets());
        random.setOnClickListener(v -> { // never the same one twice in a row
            List<String> all = new ArrayList<>(); readPresets().values().forEach(all::addAll); all.remove(text.getText().toString());
            speakPreset(all.get(new Random().nextInt(all.size())));
        });
        clear.setOnClickListener(v -> { speaker.stop(); text.setText(""); });
        LinearLayout row = new LinearLayout(this); row.addView(presets, new LinearLayout.LayoutParams(0, -2, 1)); row.addView(random, new LinearLayout.LayoutParams(0, -2, 1)); row.addView(clear, new LinearLayout.LayoutParams(0, -2, 1));
        root.addView(row, -1, -2); root.addView(speak, -1, -2); root.addView(status, -1, -2);
        root.setOnApplyWindowInsetsListener((v, i) -> {
            if (android.os.Build.VERSION.SDK_INT >= 30) { Insets s = i.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime() | WindowInsets.Type.displayCutout()); v.setPadding(p + s.left, p + s.top, p + s.right, p + s.bottom); }
            else v.setPadding(p + i.getSystemWindowInsetLeft(), p + i.getSystemWindowInsetTop(), p + i.getSystemWindowInsetRight(), p + i.getSystemWindowInsetBottom());
            return i;
        });
        setContentView(root);
        speaker = new Speaker(this, (s, on) -> runOnUiThread(() -> { status.setText(s); speaking = on; speak.setText(on ? "Stop" : "Speak"); speak.setEnabled(true); }));
        speak.setOnClickListener(v -> { if (speaking) speaker.stop(); else speaker.say(text.getText().toString(), null); });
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
        AlertDialog d = new AlertDialog.Builder(this).setTitle("Presets").setView(list).setNegativeButton("Close", null).show();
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

    @Override protected void onDestroy() { speaker.close(); super.onDestroy(); }
}
