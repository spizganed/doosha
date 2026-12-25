/* Zero-dependency OpenAI-compatible TTS HTTP server in pure C.
 * Endpoints:
 *   GET  /health          -> 200 {"status":"ok"}
 *   POST /v1/audio/speech -> JSON {"input":"...", "response_format":"wav"|"pcm"} -> 48 kHz audio
 *
 * Build:
 *   cc -O3 -ffast-math -Ic c/doosha.c c/doosha_serve.c -lm -lpthread -o doosha-serve
 * Run:
 *   ./doosha-serve model.bin tokens.txt 8000
 */
#include "doosha.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef struct {
    int16_t *buf;
    size_t len, cap;
} PcmBuf;

static int collect_cb(const int16_t *pcm, int n, void *ud) {
    PcmBuf *b = (PcmBuf *)ud;
    if (b->len + (size_t)n > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 65536;
        while (nc < b->len + (size_t)n) nc *= 2;
        int16_t *nb = (int16_t *)realloc(b->buf, nc * sizeof(int16_t));
        if (!nb) return 1;
        b->buf = nb; b->cap = nc;
    }
    memcpy(b->buf + b->len, pcm, (size_t)n * sizeof(int16_t));
    b->len += (size_t)n;
    return 0;
}

static void send_all(int fd, const void *buf, size_t n) {
    const char *p = (const char *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) break;
        p += w; n -= (size_t)w;
    }
}

/* Minimal JSON string field extractor (handles \" \\ \n \r \t). */
static char *json_str(const char *body, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return NULL;
    p++;
    size_t cap = strlen(p) + 1, w = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[w++] = ' ';
            else if (*p == 'r' || *p == 't') out[w++] = ' ';
            else out[w++] = *p;
            p++;
        } else {
            out[w++] = *p++;
        }
    }
    out[w] = 0;
    return out;
}

static void make_wav_hdr(unsigned char hdr[44], uint32_t samples) {
    uint32_t data_bytes = samples * 2, riff_size = 36 + data_bytes, sr = DOOSHA_SAMPLE_RATE, br = sr * 2, fmt_sz = 16;
    uint16_t pcm_fmt = 1, ch = 1, align = 2, bits = 16;
    memcpy(hdr + 0, "RIFF", 4); memcpy(hdr + 4, &riff_size, 4); memcpy(hdr + 8, "WAVEfmt ", 8);
    memcpy(hdr + 16, &fmt_sz, 4); memcpy(hdr + 20, &pcm_fmt, 2); memcpy(hdr + 22, &ch, 2);
    memcpy(hdr + 24, &sr, 4); memcpy(hdr + 28, &br, 4); memcpy(hdr + 32, &align, 2);
    memcpy(hdr + 34, &bits, 2); memcpy(hdr + 36, "data", 4); memcpy(hdr + 40, &data_bytes, 4);
}

static void handle(int fd, Doosha *d) {
    size_t cap = 65536, len = 0;
    char *req = (char *)malloc(cap);
    if (!req) return;
    const char *hdr_end = NULL;
    size_t content_len = 0;
    while (len + 1 < cap) {
        ssize_t r = read(fd, req + len, cap - 1 - len);
        if (r <= 0) break;
        len += (size_t)r; req[len] = 0;
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strstr(req, "Content-Length:");
                if (!cl) cl = strstr(req, "content-length:");
                if (cl && cl < hdr_end) content_len = (size_t)strtoull(cl + 15, NULL, 10);
            }
        }
        if (hdr_end && len >= (size_t)(hdr_end - req + 4) + content_len) break;
    }

    if (strncmp(req, "OPTIONS ", 8) == 0) {
        const char *res = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: POST, GET, OPTIONS\r\nContent-Length: 0\r\n\r\n";
        send_all(fd, res, strlen(res));
    } else if (strncmp(req, "GET /health", 11) == 0) {
        const char *res = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}";
        send_all(fd, res, strlen(res));
    } else if (strncmp(req, "POST /v1/audio/speech", 21) == 0 && hdr_end) {
        const char *body = hdr_end + 4;
        char *text = json_str(body, "input");
        char *fmt = json_str(body, "response_format");
        int raw_pcm = fmt && strcmp(fmt, "pcm") == 0;
        if (!text || !text[0]) {
            const char *res = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 27\r\n\r\n{\"error\":\"missing input\"}";
            send_all(fd, res, strlen(res));
        } else {
            PcmBuf pb = {0};
            int64_t n = doosha_say(d, text, 0, collect_cb, &pb);
            if (n < 0 || pb.len == 0) {
                const char *res = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n";
                send_all(fd, res, strlen(res));
            } else {
                size_t bytes = pb.len * 2 + (raw_pcm ? 0 : 44);
                char h[256];
                int hl = snprintf(h, sizeof h,
                    "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: %zu\r\n\r\n",
                    raw_pcm ? "audio/pcm" : "audio/wav", bytes);
                send_all(fd, h, (size_t)hl);
                if (!raw_pcm) { unsigned char wh[44]; make_wav_hdr(wh, (uint32_t)pb.len); send_all(fd, wh, 44); }
                send_all(fd, pb.buf, pb.len * 2);
            }
            free(pb.buf);
        }
        free(text); free(fmt);
    } else {
        const char *res = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
        send_all(fd, res, strlen(res));
    }
    free(req);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.bin tokens.txt [port=8000]\n", argv[0]);
        return 1;
    }
    int port = argc >= 4 ? atoi(argv[3]) : 8000;
    signal(SIGPIPE, SIG_IGN);
    Doosha *d = doosha_open(argv[1], argv[2]);
    if (!d) { fprintf(stderr, "failed to load model\n"); return 1; }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_ANY); a.sin_port = htons((uint16_t)port);
    if (bind(srv, (struct sockaddr *)&a, sizeof a) < 0 || listen(srv, 16) < 0) {
        perror("bind/listen"); doosha_close(d); return 1;
    }
    fprintf(stderr, "Doosha OpenAI TTS listening on http://0.0.0.0:%d/v1/audio/speech (48 kHz)\n", port);
    for (;;) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;
        handle(c, d);
        close(c);
    }
}
