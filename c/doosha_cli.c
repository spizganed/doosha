/* Standalone portable CLI: ./doosha model.bin tokens.txt out.wav "Hello world!" */
#include "doosha.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { FILE *f; uint32_t samples; } WavOut;

static int write_cb(const int16_t *pcm, int n, void *ud) {
    WavOut *w = (WavOut *)ud;
    fwrite(pcm, 2, (size_t)n, w->f);
    w->samples += (uint32_t)n;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.bin tokens.txt out.wav \"text to speak\"\n", argv[0]);
        return 1;
    }
    Doosha *d = doosha_open(argv[1], argv[2]);
    if (!d) { fprintf(stderr, "failed to load %s / %s\n", argv[1], argv[2]); return 1; }
    FILE *f = fopen(argv[3], "wb");
    if (!f) { fprintf(stderr, "failed to open %s\n", argv[3]); doosha_close(d); return 1; }
    unsigned char hdr[44] = {0};
    fwrite(hdr, 1, 44, f);
    WavOut w = { f, 0 };
    int64_t n = doosha_say(d, argv[4], 7, write_cb, &w);
    if (n < 0) { fprintf(stderr, "synthesis failed\n"); fclose(f); doosha_close(d); return 1; }

    uint32_t data_bytes = w.samples * 2, riff_size = 36 + data_bytes, sr = DOOSHA_SAMPLE_RATE, br = sr * 2;
    uint16_t pcm_fmt = 1, ch = 1, align = 2, bits = 16;
    memcpy(hdr + 0, "RIFF", 4); memcpy(hdr + 4, &riff_size, 4); memcpy(hdr + 8, "WAVEfmt ", 8);
    uint32_t fmt_sz = 16; memcpy(hdr + 16, &fmt_sz, 4); memcpy(hdr + 20, &pcm_fmt, 2);
    memcpy(hdr + 22, &ch, 2); memcpy(hdr + 24, &sr, 4); memcpy(hdr + 28, &br, 4);
    memcpy(hdr + 32, &align, 2); memcpy(hdr + 34, &bits, 2);
    memcpy(hdr + 36, "data", 4); memcpy(hdr + 40, &data_bytes, 4);
    fseek(f, 0, SEEK_SET);
    fwrite(hdr, 1, 44, f);
    fclose(f);
    doosha_close(d);
    fprintf(stderr, "wrote %s (%.2f s @ %d Hz)\n", argv[3], (double)w.samples / DOOSHA_SAMPLE_RATE, DOOSHA_SAMPLE_RATE);
    return 0;
}
