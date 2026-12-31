/* Portable Doosha C library: engine + SentencePiece unigram tokenizer + sentence splitter.
 * Compile: cc -O3 -ffast-math -I. c/doosha.c -lm -lpthread */
#define _GNU_SOURCE
#include "doosha.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && !defined(DOOSHA_PORTABLE_SIMD)
#include <arm_neon.h>
#include <unistd.h>
#define DOOSHA_NO_JNI 1
#define CAP 1536
static float half(const void *p, int k) { return ((const __fp16 *)p)[k]; }
#else
/* Portable path: reuse the __wasm__ fp32 engine paths with our portable SIMD shim. */
#define __wasm__ 1
#define DOOSHA_NO_JNI 1
#define CAP 1536
#include "doosha_simd.h"
static float half(const void *p, int k) {
    uint16_t h; memcpy(&h, (const char *)p + 2 * k, 2);
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (!e) { float f = m * 5.9604644775390625e-8f; return s ? -f : f; }
    uint32_t u = s | (e == 31 ? 255u << 23 : (e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
#endif

#include "../app/native/jni.c"

/* ---- SentencePiece unigram tokenizer (matches app/java/com/spizganed/doosha/Tokens.java) ---- */
typedef struct {
    char *key;
    int len;
    int id;
} TokEntry;

typedef struct {
    TokEntry *tab;
    int cap;
    float *score;
    int n_vocab;
    int byte_piece[256];
    int longest;
    float unk_score;
} Tok;

static uint32_t fnv1a(const char *s, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static void tok_put(Tok *t, const char *s, int len, int id) {
    uint32_t mask = (uint32_t)(t->cap - 1), h = fnv1a(s, len) & mask;
    while (t->tab[h].key) h = (h + 1) & mask;
    t->tab[h].key = (char *)malloc(len + 1);
    memcpy(t->tab[h].key, s, len);
    t->tab[h].key[len] = 0;
    t->tab[h].len = len;
    t->tab[h].id = id;
}

static int tok_get(const Tok *t, const char *s, int len) {
    uint32_t mask = (uint32_t)(t->cap - 1), h = fnv1a(s, len) & mask;
    while (t->tab[h].key) {
        if (t->tab[h].len == len && memcmp(t->tab[h].key, s, len) == 0) return t->tab[h].id;
        h = (h + 1) & mask;
    }
    return -1;
}

static int tok_init(Tok *t, const char *txt, size_t n) {
    memset(t, 0, sizeof *t);
    int lines = 0;
    for (size_t i = 0; i < n; i++) if (txt[i] == '\n') lines++;
    if (lines < 16) return 0;
    t->cap = 1;
    while (t->cap < lines * 4) t->cap <<= 1;
    t->tab = (TokEntry *)calloc(t->cap, sizeof(TokEntry));
    t->score = (float *)malloc((size_t)(lines + 16) * sizeof(float));
    if (!t->tab || !t->score) return 0;
    t->unk_score = 1e30f;

    size_t pos = 0;
    while (pos < n) {
        size_t eol = pos;
        while (eol < n && txt[eol] != '\n' && txt[eol] != '\r') eol++;
        size_t tab = pos;
        while (tab < eol && txt[tab] != '\t') tab++;
        if (tab < eol) {
            int id = t->n_vocab++;
            float sc = strtof(txt + pos, NULL);
            t->score[id] = sc;
            const char *p = txt + tab + 1;
            int plen = (int)(eol - tab - 1);
            if (plen == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
                char hex[3] = { p[3], p[4], 0 };
                int b = (int)strtol(hex, NULL, 16);
                if (b >= 0 && b < 256) t->byte_piece[b] = id;
            } else if (id > 3 && plen > 0) {
                tok_put(t, p, plen, id);
                if (plen > t->longest) t->longest = plen;
                if (sc < t->unk_score) t->unk_score = sc;
            }
        }
        pos = eol;
        while (pos < n && (txt[pos] == '\n' || txt[pos] == '\r')) pos++;
    }
    t->unk_score -= 10.0f;
    return t->n_vocab > 0;
}

static void tok_free(Tok *t) {
    if (t->tab) {
        for (int i = 0; i < t->cap; i++) free(t->tab[i].key);
        free(t->tab);
    }
    free(t->score);
    memset(t, 0, sizeof *t);
}

static int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static int tok_encode(const Tok *t, const char *text, int *out, int max_out) {
    size_t slen = strlen(text);
    /* Prefix U+2581 (\xE2\x96\x81) and replace spaces with U+2581. */
    char *buf = (char *)malloc(slen * 3 + 4);
    if (!buf) return -1;
    int n = 0;
    buf[n++] = '\xE2'; buf[n++] = '\x96'; buf[n++] = '\x81';
    for (size_t i = 0; i < slen; i++) {
        if (text[i] == ' ') { buf[n++] = '\xE2'; buf[n++] = '\x96'; buf[n++] = '\x81'; }
        else buf[n++] = text[i];
    }

    float *best = (float *)malloc((size_t)(n + 1) * sizeof(float));
    int *from = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *pid = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!best || !from || !pid) { free(buf); free(best); free(from); free(pid); return -1; }
    for (int i = 0; i <= n; i++) { best[i] = -1e30f; from[i] = 0; pid[i] = -1; }
    best[0] = 0.0f;

    for (int i = 0; i < n; ) {
        int ch = utf8_len((unsigned char)buf[i]);
        if (i + ch > n) ch = n - i;
        int single = 0;
        int lim = i + t->longest < n ? i + t->longest : n;
        for (int j = i + ch; j <= lim; j++) {
            int p = tok_get(t, buf + i, j - i);
            if (p < 0) continue;
            if (j == i + ch) single = 1;
            if (best[i] + t->score[p] > best[j]) { best[j] = best[i] + t->score[p]; from[j] = i; pid[j] = p; }
        }
        if (!single && best[i] + t->unk_score > best[i + ch]) {
            best[i + ch] = best[i] + t->unk_score; from[i + ch] = i; pid[i + ch] = -1;
        }
        i += ch;
    }

    int *rev = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int k = 0;
    for (int j = n; j > 0; j = from[j]) {
        if (pid[j] >= 0) rev[k++] = pid[j];
        else for (int b = j - 1; b >= from[j]; b--) rev[k++] = t->byte_piece[(unsigned char)buf[b]];
    }
    int count = k < max_out ? k : max_out;
    for (int i = 0; i < count; i++) out[i] = rev[k - 1 - i];

    free(rev); free(pid); free(from); free(best); free(buf);
    return count;
}

/* ---- Public Doosha handle ---- */
struct Doosha {
    Eng *eng;
    Tok tok;
    uint64_t seq;
};

static char *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    char *b = (char *)malloc((size_t)sz + 1);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return NULL; }
    b[sz] = 0;
    fclose(f);
    *out_len = (size_t)sz;
    return b;
}

Doosha *doosha_open_mem(const void *model_buf, size_t model_len, const char *tokens_txt, size_t tokens_len) {
    Doosha *d = (Doosha *)calloc(1, sizeof *d);
    if (!d) return NULL;
    if (!tok_init(&d->tok, tokens_txt, tokens_len)) { free(d); return NULL; }
    d->eng = build((const char *)model_buf, (const char *)model_buf + model_len);
    if (!d->eng) { tok_free(&d->tok); free(d); return NULL; }
    d->seq = 1;
    return d;
}

Doosha *doosha_open(const char *model_path, const char *tokens_path) {
    size_t ml = 0, tl = 0;
    char *mb = read_all(model_path, &ml);
    char *tb = read_all(tokens_path, &tl);
    Doosha *d = (mb && tb) ? doosha_open_mem(mb, ml, tb, tl) : NULL;
    free(mb); free(tb);
    return d;
}

void doosha_reset(Doosha *d) {
    if (d && d->eng) reset(d->eng);
}

void doosha_set_temp(Doosha *d, float temp) {
    if (d && d->eng) set_temp(d->eng, temp);
}

int doosha_set_voice_mem(Doosha *d, const void *buf, size_t len) {
    return (d && d->eng && buf) ? set_voice(d->eng, (const char *)buf, len) : 0;
}

int doosha_set_voice(Doosha *d, const char *voice_path) {
    if (!d || !d->eng || !voice_path) return 0;
    size_t len = 0;
    char *buf = read_all(voice_path, &len);
    if (!buf) return 0;
    int ok = set_voice(d->eng, buf, len);
    free(buf);
    return ok;
}

int64_t doosha_say(Doosha *d, const char *text, uint64_t seed, doosha_audio_cb cb, void *userdata) {
    if (!d || !d->eng || !text || !cb) return -1;
    size_t len = strlen(text);
    char *clean = (char *)malloc(len + 4);
    if (!clean) return -1;

    /* Minimal cleanup: collapse whitespace, replace "..." with ", ". */
    size_t w = 0;
    for (size_t i = 0; i < len; ) {
        if (text[i] == '.' && i + 2 < len && text[i + 1] == '.' && text[i + 2] == '.') {
            clean[w++] = ','; clean[w++] = ' ';
            while (i < len && text[i] == '.') i++;
            while (i < len && isspace((unsigned char)text[i])) i++;
        } else if (isspace((unsigned char)text[i])) {
            if (w > 0 && clean[w - 1] != ' ') clean[w++] = ' ';
            i++;
        } else {
            clean[w++] = text[i++];
        }
    }
    while (w > 0 && clean[w - 1] == ' ') w--;
    clean[w] = 0;
    if (!w) { free(clean); return 0; }

    reset(d->eng);
    int ids[1024];
    int16_t pcm[8 * HP];
    int64_t total = 0;
    uint64_t s0 = seed ? seed : (d->seq++ * 2654435761ull + 1);

    /* Split on sentence boundaries (. ! ?) and stream each sentence with KV carry. */
    size_t pos = 0, si = 0;
    while (pos < w) {
        while (pos < w && clean[pos] == ' ') pos++;
        if (pos >= w) break;
        size_t end = pos;
        while (end < w) {
            char c = clean[end++];
            if ((c == '.' || c == '!' || c == '?') && (end >= w || clean[end] == ' ')) break;
        }
        size_t sl = end - pos;
        char *sent = (char *)malloc(sl + 2);
        memcpy(sent, clean + pos, sl);
        char last = sent[sl - 1];
        if (last != '.' && last != '!' && last != '?') sent[sl++] = '.';
        sent[sl] = 0;

        int words = 1;
        for (size_t i = 0; i < sl; i++) if (sent[i] == ' ') words++;
        int ntok = tok_encode(&d->tok, sent, ids, 1024);
        free(sent);
        if (si > 0) {
            memset(pcm, 0, sizeof pcm);
            for (int g = 0; g < 3; g++) {
                total += 8 * HP;
                if (cb(pcm, 8 * HP, userdata) != 0) { free(clean); return total; }
            }
        }
        if (ntok <= 0 || !start(d->eng, ids, ntok, words <= 4 ? 3 : 2, s0 + si++)) {
            free(clean); return -1;
        }
        for (;;) {
            int n = next(d->eng, pcm);
            if (n < 0) { free(clean); return -1; }
            if (n == 0) break;
            total += n;
            if (cb(pcm, n, userdata) != 0) { free(clean); return total; }
        }
        pos = end;
    }

    free(clean);
    return total;
}

void doosha_close(Doosha *d) {
    if (!d) return;
    if (d->eng) drop(d->eng);
    tok_free(&d->tok);
    free(d);
}
