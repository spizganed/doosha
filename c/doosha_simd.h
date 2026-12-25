/* Portable SIMD abstraction for Doosha C engine.
 * - ARM64: native <arm_neon.h> (unless DOOSHA_PORTABLE_SIMD is defined)
 * - WebAssembly: <wasm_simd128.h>
 * - x86_64 / RISC-V / any other CPU: GCC/Clang 128-bit vector extensions (auto-vectorizes to SSE/AVX/RVV/scalar). */
#pragma once

#if defined(__aarch64__) && !defined(DOOSHA_PORTABLE_SIMD)
#include <arm_neon.h>
#else
#define DOOSHA_SIMD_SHIM 1
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef float float32x4_t __attribute__((vector_size(16)));
typedef float float32x2_t __attribute__((vector_size(8)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef struct { float32x4_t val[2]; } float32x4x2_t;

#define S static inline __attribute__((always_inline))
#define MADD(a,b,c) ((a)+(b)*(c))
#define NMADD(a,b,c) ((a)-(b)*(c))

S float32x4_t vld1q_f32(const float *p) { float32x4_t v; __builtin_memcpy(&v, p, 16); return v; }
S void vst1q_f32(float *p, float32x4_t v) { __builtin_memcpy(p, &v, 16); }
S void vst2q_f32(float *p, float32x4x2_t v) {
    float o[8] = { v.val[0][0], v.val[1][0], v.val[0][1], v.val[1][1],
                   v.val[0][2], v.val[1][2], v.val[0][3], v.val[1][3] };
    __builtin_memcpy(p, o, 32);
}
S float32x4_t vdupq_n_f32(float x) { return (float32x4_t){x, x, x, x}; }
S int32x4_t vdupq_n_s32(int32_t x) { return (int32x4_t){x, x, x, x}; }
S uint32x4_t vdupq_n_u32(uint32_t x) { return (uint32x4_t){x, x, x, x}; }
S float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return a + b; }
S float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return a - b; }
S float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return a * b; }
S float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { return a / b; }
S float32x4_t vmulq_n_f32(float32x4_t a, float b) { return a * b; }
S float32x4_t vnegq_f32(float32x4_t a) { return -a; }
S float32x4_t vabsq_f32(float32x4_t a) {
    uint32x4_t u; __builtin_memcpy(&u, &a, 16); u &= 0x7fffffffu;
    float32x4_t r; __builtin_memcpy(&r, &u, 16); return r;
}
S float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { return (float32x4_t){a[0]>b[0]?a[0]:b[0], a[1]>b[1]?a[1]:b[1], a[2]>b[2]?a[2]:b[2], a[3]>b[3]?a[3]:b[3]}; }
S float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { return (float32x4_t){a[0]<b[0]?a[0]:b[0], a[1]<b[1]?a[1]:b[1], a[2]<b[2]?a[2]:b[2], a[3]<b[3]?a[3]:b[3]}; }
S float32x4_t vrndnq_f32(float32x4_t a) { return (float32x4_t){rintf(a[0]), rintf(a[1]), rintf(a[2]), rintf(a[3])}; }
S float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return MADD(a, b, c); }
S float32x4_t vfmsq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return NMADD(a, b, c); }
S float32x4_t vfmaq_n_f32(float32x4_t a, float32x4_t b, float c) { return MADD(a, b, vdupq_n_f32(c)); }
S float32x4_t vfmsq_n_f32(float32x4_t a, float32x4_t b, float c) { return NMADD(a, b, vdupq_n_f32(c)); }
#define vfmaq_laneq_f32(a,b,v,l) MADD(a, b, vdupq_n_f32((v)[l]))
S float vaddvq_f32(float32x4_t a) { return a[0] + a[1] + a[2] + a[3]; }
S float vmaxvq_f32(float32x4_t a) { float m = a[0]; for (int i = 1; i < 4; i++) if (a[i] > m) m = a[i]; return m; }
S int32x4_t vcvtq_s32_f32(float32x4_t a) { return (int32x4_t){(int32_t)a[0], (int32_t)a[1], (int32_t)a[2], (int32_t)a[3]}; }
S int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { return a + b; }
#define vshlq_n_s32(a,n) ((a) << (n))
#define vshlq_n_u32(a,n) ((a) << (n))
S uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { return a & b; }
S uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) { return a ^ b; }
S uint32x4_t vtstq_s32(int32x4_t a, int32x4_t b) { return (uint32x4_t)((a & b) != 0); }
S uint32x4_t vcltzq_f32(float32x4_t a) { return (uint32x4_t)(a < 0); }
S float32x4_t vbslq_f32(uint32x4_t m, float32x4_t a, float32x4_t b) {
    uint32x4_t ua, ub; __builtin_memcpy(&ua, &a, 16); __builtin_memcpy(&ub, &b, 16);
    uint32x4_t ur = (m & ua) | (~m & ub);
    float32x4_t r; __builtin_memcpy(&r, &ur, 16); return r;
}
S float32x4_t vreinterpretq_f32_s32(int32x4_t a) { float32x4_t r; __builtin_memcpy(&r, &a, 16); return r; }
S int32x4_t vreinterpretq_s32_f32(float32x4_t a) { int32x4_t r; __builtin_memcpy(&r, &a, 16); return r; }
S uint32x4_t vreinterpretq_u32_f32(float32x4_t a) { uint32x4_t r; __builtin_memcpy(&r, &a, 16); return r; }
S float32x4_t vreinterpretq_f32_u32(uint32x4_t a) { float32x4_t r; __builtin_memcpy(&r, &a, 16); return r; }
S uint32x4_t vreinterpretq_u32_s32(int32x4_t a) { uint32x4_t r; __builtin_memcpy(&r, &a, 16); return r; }

/* Portable fp16 path runs in fp32 (identical math to web/arm_neon.h). */
typedef float float16_t;
typedef struct { float32x4_t l, h; } float16x8_t;
S float16x8_t vld1q_f16(const float *p) { return (float16x8_t){vld1q_f32(p), vld1q_f32(p + 4)}; }
S void vst1q_f16(float *p, float16x8_t v) { vst1q_f32(p, v.l); vst1q_f32(p + 4, v.h); }
S float16x8_t vdupq_n_f16(float x) { return (float16x8_t){vdupq_n_f32(x), vdupq_n_f32(x)}; }
#define vcvt_f16_f32(a) (a)
#define vcvt_f32_f16(a) (a)
#define vget_low_f16(a) ((a).l)
#define vget_high_f16(a) ((a).h)
#define vcvt_high_f32_f16(a) ((a).h)
S float16x8_t vcombine_f16(float32x4_t a, float32x4_t b) { return (float16x8_t){a, b}; }
S float32x4_t vfmlalq_low_f16(float32x4_t a, float16x8_t b, float16x8_t c) { return MADD(a, b.l, c.l); }
S float32x4_t vfmlalq_high_f16(float32x4_t a, float16x8_t b, float16x8_t c) { return MADD(a, b.h, c.h); }
#define LANE(v,i) ((i)<4 ? vdupq_n_f32((v).l[(i)&3]) : vdupq_n_f32((v).h[(i)&3]))
#define vfmlalq_laneq_low_f16(a,b,v,i) MADD(a, (b).l, LANE(v, i))
#define vfmlalq_laneq_high_f16(a,b,v,i) MADD(a, (b).h, LANE(v, i))
#define vfmaq_laneq_f16(a,b,v,i) ((float16x8_t){MADD((a).l, (b).l, LANE(v, i)), MADD((a).h, (b).h, LANE(v, i))})

#ifndef DOOSHA_THREADS
#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#else
typedef int pthread_t;
#endif
#define pthread_create(...) (-1)
#define pthread_join(...) ((void)0)
#define sched_yield() ((void)0)
#define syscall(...) ((void)0)
#define CPU_YIELD ((void)0)
#endif

#define vcvtnq_s32_f32(a) (abort(), vdupq_n_s32(0))
#define vqmovn_s32(a) (a)
#define vcombine_s16(a,b) (a)
#define vqmovn_s16(a) (a)
#define vcombine_s8(a,b) (a)
#define vst1q_s8(p,a) ((void)(a))
#define vst1_s8(p,a) ((void)(a))
#define vst1_u8(p,a) ((void)(a))
#define vshrn_n_s16(a,n) (a)
#define vmovn_u16(a) (a)
#define vreinterpretq_u16_s16(a) (a)
typedef int32x4_t int16x8_t;
#undef S
#endif
