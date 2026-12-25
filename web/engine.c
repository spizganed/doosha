// Doosha in the browser: the app engine (app/native) on WebAssembly SIMD, one thread, called from worker.js.
#include <stdlib.h>
#include <string.h>
#define CAP 1024
#include "arm_neon.h"
static float half(const void*p,int k){uint16_t h;memcpy(&h,(const char*)p+2*k,2);uint32_t s=(uint32_t)(h&0x8000)<<16,e=h>>10&31,m=h&1023;
  if(!e){float f=m*5.9604644775390625e-8f;return s?-f:f;}uint32_t u=s|(e==31?255u<<23:(e+112)<<23)|m<<13;float f;memcpy(&f,&u,4);return f;}
#include "../app/native/jni.c"
#define X(n) __attribute__((export_name(#n)))
static Eng*E;static int ids[1024];static int16_t pcm[8*HP];
X(alloc) void*w_alloc(int n){return malloc(n);}
X(load) int w_load(char*p,int n){E=build(p,p+n);free(p);return E!=0;}
X(set_voice) int w_set_voice(char*p,int n){int ok=E&&set_voice(E,p,(size_t)n);free(p);return ok;}
X(ids) int*w_ids(void){return ids;}
X(pcm) int16_t*w_pcm(void){return pcm;}
X(reset) void w_reset(void){if(E)reset(E);}
X(start) int w_start(int n,int tail,int seed){return E&&n<=1024&&start(E,ids,n,tail,(uint32_t)seed*2654435761u+1);}
X(next) int w_next(void){return next(E,pcm);}
