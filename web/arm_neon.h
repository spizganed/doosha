// The fp32 NEON intrinsics that native/{voice,decoder}.c use, on WebAssembly SIMD. fp16 and int8 parts of the engine are left out (__wasm__).
#pragma once
#include <wasm_simd128.h>
#include <stdint.h>
typedef float float32x4_t __attribute__((vector_size(16)));
typedef float float32x2_t __attribute__((vector_size(8)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef struct{float32x4_t val[2];}float32x4x2_t;
#define S static inline __attribute__((always_inline))
#define MADD(a,b,c) ((a)+(b)*(c)) // relaxed-SIMD fused multiply-add was tried: 10% faster, but broken output in Node 22 on arm64
#define NMADD(a,b,c) ((a)-(b)*(c))
S float32x4_t vld1q_f32(const float*p){return(float32x4_t)wasm_v128_load(p);}
S void vst1q_f32(float*p,float32x4_t v){wasm_v128_store(p,(v128_t)v);}
S void vst2q_f32(float*p,float32x4x2_t v){wasm_v128_store(p,(v128_t)__builtin_shufflevector(v.val[0],v.val[1],0,4,1,5));wasm_v128_store(p+4,(v128_t)__builtin_shufflevector(v.val[0],v.val[1],2,6,3,7));}
S float32x4_t vdupq_n_f32(float x){return(float32x4_t){x,x,x,x};}
S int32x4_t vdupq_n_s32(int32_t x){return(int32x4_t){x,x,x,x};}
S uint32x4_t vdupq_n_u32(uint32_t x){return(uint32x4_t){x,x,x,x};}
S float32x4_t vaddq_f32(float32x4_t a,float32x4_t b){return a+b;}
S float32x4_t vsubq_f32(float32x4_t a,float32x4_t b){return a-b;}
S float32x4_t vmulq_f32(float32x4_t a,float32x4_t b){return a*b;}
S float32x4_t vdivq_f32(float32x4_t a,float32x4_t b){return a/b;}
S float32x4_t vmulq_n_f32(float32x4_t a,float b){return a*b;}
S float32x4_t vnegq_f32(float32x4_t a){return -a;}
S float32x4_t vabsq_f32(float32x4_t a){return(float32x4_t)wasm_f32x4_abs((v128_t)a);}
S float32x4_t vmaxq_f32(float32x4_t a,float32x4_t b){return(float32x4_t)wasm_f32x4_max((v128_t)a,(v128_t)b);}
S float32x4_t vminq_f32(float32x4_t a,float32x4_t b){return(float32x4_t)wasm_f32x4_min((v128_t)a,(v128_t)b);}
S float32x4_t vrndnq_f32(float32x4_t a){return(float32x4_t)wasm_f32x4_nearest((v128_t)a);}
S float32x4_t vfmaq_f32(float32x4_t a,float32x4_t b,float32x4_t c){return MADD(a,b,c);}
S float32x4_t vfmsq_f32(float32x4_t a,float32x4_t b,float32x4_t c){return NMADD(a,b,c);}
S float32x4_t vfmaq_n_f32(float32x4_t a,float32x4_t b,float c){return MADD(a,b,vdupq_n_f32(c));}
S float32x4_t vfmsq_n_f32(float32x4_t a,float32x4_t b,float c){return NMADD(a,b,vdupq_n_f32(c));}
#define vfmaq_laneq_f32(a,b,v,l) MADD(a,b,__builtin_shufflevector(v,v,l,l,l,l))
S float vaddvq_f32(float32x4_t a){return a[0]+a[1]+a[2]+a[3];}
S float vmaxvq_f32(float32x4_t a){float m=a[0];for(int i=1;i<4;i++)if(a[i]>m)m=a[i];return m;}
S int32x4_t vcvtq_s32_f32(float32x4_t a){return(int32x4_t)wasm_i32x4_trunc_sat_f32x4((v128_t)a);}
S int32x4_t vaddq_s32(int32x4_t a,int32x4_t b){return a+b;}
#define vshlq_n_s32(a,n) ((a)<<(n))
#define vshlq_n_u32(a,n) ((a)<<(n))
S uint32x4_t vandq_u32(uint32x4_t a,uint32x4_t b){return a&b;}
S uint32x4_t veorq_u32(uint32x4_t a,uint32x4_t b){return a^b;}
S uint32x4_t vtstq_s32(int32x4_t a,int32x4_t b){return(uint32x4_t)((a&b)!=0);}
S uint32x4_t vcltzq_f32(float32x4_t a){return(uint32x4_t)(a<0);}
S float32x4_t vbslq_f32(uint32x4_t m,float32x4_t a,float32x4_t b){return(float32x4_t)((m&(uint32x4_t)a)|(~m&(uint32x4_t)b));}
#define vreinterpretq_f32_s32(a) ((float32x4_t)(a))
#define vreinterpretq_s32_f32(a) ((int32x4_t)(a))
#define vreinterpretq_u32_f32(a) ((uint32x4_t)(a))
#define vreinterpretq_f32_u32(a) ((float32x4_t)(a))
#define vreinterpretq_u32_s32(a) ((uint32x4_t)(a))
// "fp16": two fp32 vectors, float16_t = float, so the fp16 code paths (batched text prefill, 8-row decoder kernels) run in fp32
typedef float float16_t;typedef struct{float32x4_t l,h;}float16x8_t;
S float16x8_t vld1q_f16(const float*p){return(float16x8_t){vld1q_f32(p),vld1q_f32(p+4)};}
S void vst1q_f16(float*p,float16x8_t v){vst1q_f32(p,v.l);vst1q_f32(p+4,v.h);}
S float16x8_t vdupq_n_f16(float x){return(float16x8_t){vdupq_n_f32(x),vdupq_n_f32(x)};}
#define vcvt_f16_f32(a) (a)
#define vcvt_f32_f16(a) (a)
#define vget_low_f16(a) ((a).l)
#define vget_high_f16(a) ((a).h)
#define vcvt_high_f32_f16(a) ((a).h)
S float16x8_t vcombine_f16(float32x4_t a,float32x4_t b){return(float16x8_t){a,b};}
S float32x4_t vfmlalq_low_f16(float32x4_t a,float16x8_t b,float16x8_t c){return MADD(a,b.l,c.l);}
S float32x4_t vfmlalq_high_f16(float32x4_t a,float16x8_t b,float16x8_t c){return MADD(a,b.h,c.h);}
#define LANE(v,i) ((i)<4?__builtin_shufflevector((v).l,(v).l,(i)&3,(i)&3,(i)&3,(i)&3):__builtin_shufflevector((v).h,(v).h,(i)&3,(i)&3,(i)&3,(i)&3))
#define vfmlalq_laneq_low_f16(a,b,v,i) MADD(a,(b).l,LANE(v,i))
#define vfmlalq_laneq_high_f16(a,b,v,i) MADD(a,(b).h,LANE(v,i))
#define vfmaq_laneq_f16(a,b,v,i) ((float16x8_t){MADD((a).l,(b).l,LANE(v,i)),MADD((a).h,(b).h,LANE(v,i))})
// one thread
typedef int pthread_t;
#define pthread_create(...) (-1)
#define pthread_join(...) ((void)0)
#define sched_yield() ((void)0)
#define syscall(...) ((void)0)
#define CPU_YIELD ((void)0)
// int8 modes are never chosen here: enc() only has to compile
#define vcvtnq_s32_f32(a) (abort(),vdupq_n_s32(0))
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
