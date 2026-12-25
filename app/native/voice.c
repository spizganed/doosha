// Pocket 18m voice model, one step at a time (prototype). Weight modes: 0 fp32 | 1 fp16 weights, fp32 sums (fmlal) | 2 int8 weights + int8 activations | 3 int8 weights + int16 activations.
// int8 weights: one scale per 32-input block and output (Q8_0 style), sums in fp32 after each block. Flow head, input layer, norms: always fp32.
// KV cache: fp32 in mode 0, else fp16 storage with fp32 sums. 1 or 2 threads: both run the whole step (SPMD) and meet at a spin barrier after each matvec.
#define _GNU_SOURCE
#ifndef DOOSHA_SIMD_SHIM
#include <arm_neon.h>
#endif
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifndef __wasm__ // the browser build (web/) has one thread; web/arm_neon.h stands in for NEON, with float16_t = float
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#endif
#define D 512
#define H 8
#define HD 64
#define NL 8
typedef float16_t h16;
#ifndef CPU_YIELD
#define CPU_YIELD __asm__ volatile("yield")
#endif
typedef float32x4_t v4;
static void*al(size_t n){n=(n+127)&~(size_t)63;void*p=aligned_alloc(64,n);if(!p)abort();memset(p,0,n);return p;}
static inline v4 vexp(v4 x){x=vmaxq_f32(vminq_f32(x,vdupq_n_f32(88)),vdupq_n_f32(-87));v4 n=vrndnq_f32(vmulq_n_f32(x,1.44269504f));v4 r=vfmsq_n_f32(vfmsq_n_f32(x,n,.693359375f),n,-2.12194440e-4f);
  v4 p=vdupq_n_f32(1.9875691500e-4f);p=vfmaq_f32(vdupq_n_f32(1.3981999507e-3f),p,r);p=vfmaq_f32(vdupq_n_f32(8.3334519073e-3f),p,r);p=vfmaq_f32(vdupq_n_f32(4.1665795894e-2f),p,r);p=vfmaq_f32(vdupq_n_f32(1.6666665459e-1f),p,r);p=vfmaq_f32(vdupq_n_f32(.5f),p,r);
  p=vfmaq_f32(vaddq_f32(r,vdupq_n_f32(1)),p,vmulq_f32(r,r));return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p),vshlq_n_s32(vcvtq_s32_f32(n),23)));}
static void gelu(float*x,int n){for(int i=0;i<n;i+=4){v4 v=vld1q_f32(x+i),u=vmulq_n_f32(vfmaq_f32(v,vmulq_n_f32(v,.044715f),vmulq_f32(v,v)),1.5957691216f); // 0.5*(1+tanh(u/2)) = 1/(1+exp(-u))
  vst1q_f32(x+i,vdivq_f32(v,vaddq_f32(vdupq_n_f32(1),vexp(vnegq_f32(u)))));}}
static void silu(float*o,const float*x,int n){for(int i=0;i<n;i+=4){v4 v=vld1q_f32(x+i);vst1q_f32(o+i,vdivq_f32(v,vaddq_f32(vdupq_n_f32(1),vexp(vnegq_f32(v)))));}}
static void lnorm(float*o,const float*x,int n,const float*w,const float*b,float eps){v4 s=vdupq_n_f32(0),q=s;for(int i=0;i<n;i+=4)s=vaddq_f32(s,vld1q_f32(x+i));v4 m=vdupq_n_f32(vaddvq_f32(s)/n);
  for(int i=0;i<n;i+=4){v4 d=vsubq_f32(vld1q_f32(x+i),m);q=vfmaq_f32(q,d,d);}float r=1/sqrtf(vaddvq_f32(q)/n+eps);
  for(int i=0;i<n;i+=4){v4 d=vmulq_n_f32(vsubq_f32(vld1q_f32(x+i),m),r);vst1q_f32(o+i,w?vfmaq_f32(vld1q_f32(b+i),d,vld1q_f32(w+i)):d);}}
// ---- matvec: panels of 32 outputs, K multiple of 32 ----
typedef struct{int N,K,ty;char*w;size_t ps;float*b;}Mat;
typedef struct{h16 h[D];int8_t q[D];uint8_t lo[D];int8_t hi[D];float bs[D/32];float s16;}In; // the input vector in the form each mode needs
static Mat mat(const float*W,const float*b,int N,int K,int ty){Mat m={N,K,ty};int P=N/32;m.ps=ty==0?(size_t)32*K*4:ty==1?(size_t)32*K*sizeof(h16):(size_t)(K/32)*(1024+64);m.w=al(P*m.ps);if(b){m.b=al(4*N);memcpy(m.b,b,4*N);}
  for(int p=0;p<P;p++){char*q=m.w+p*m.ps;if(ty<2){for(int k=0;k<K;k++)for(int n=0;n<32;n++){float v=W[(p*32+n)*K+k];if(ty)((h16*)q)[k*32+n]=v;else((float*)q)[k*32+n]=v;}}
    else for(int B=0;B<K/32;B++){int8_t*c=(int8_t*)q+B*1088;h16*sc=(h16*)(c+1024);for(int n=0;n<32;n++){const float*r=W+(size_t)(p*32+n)*K+B*32;float mx=1e-7f;for(int k=0;k<32;k++)mx=fmaxf(mx,fabsf(r[k]));
      h16 s=(h16)(mx/127*4096);if((float)s*127/4096<mx)s=(h16)(mx/127*4096*1.001f);sc[n]=s;float S=(float)s/4096;for(int k=0;k<32;k++){float v=roundf(r[k]/S);c[(k/4)*128+n*4+k%4]=(int8_t)fmaxf(-127,fminf(127,v));}}}}
  return m;}
static void enc(In*e,const float*x,int K,int ty){
  if(ty==1)for(int k=0;k<K;k+=8)vst1q_f16(e->h+k,vcombine_f16(vcvt_f16_f32(vld1q_f32(x+k)),vcvt_f16_f32(vld1q_f32(x+k+4))));
  else if(ty==2)for(int B=0;B<K/32;B++){const float*r=x+32*B;v4 a=vdupq_n_f32(1e-12f);for(int k=0;k<32;k+=4)a=vmaxq_f32(a,vabsq_f32(vld1q_f32(r+k)));float s=vmaxvq_f32(a)/127;e->bs[B]=s/4096;s=1/s;
    for(int k=0;k<32;k+=16){int32x4_t c[4];for(int j=0;j<4;j++)c[j]=vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(r+k+4*j),s));vst1q_s8(e->q+32*B+k,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(c[0]),vqmovn_s32(c[1]))),vqmovn_s16(vcombine_s16(vqmovn_s32(c[2]),vqmovn_s32(c[3])))));}}
  else if(ty==3){v4 a=vdupq_n_f32(1e-12f);for(int k=0;k<K;k+=4)a=vmaxq_f32(a,vabsq_f32(vld1q_f32(x+k)));float s=vmaxvq_f32(a)/32767;e->s16=s/4096;s=1/s; // x16 = 256*hi + lo, so sdot + usdot give the exact int8 x int16 product
    for(int k=0;k<K;k+=8){int16x8_t c=vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+k),s))),vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+k+4),s))));vst1_s8(e->hi+k,vshrn_n_s16(c,8));vst1_u8(e->lo+k,vmovn_u16(vreinterpretq_u16_s16(c)));}}}
#define A8(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
#define Z(i) a##i=vdupq_n_f32(0),
#define ST(i) vst1q_f32(o+4*i,a##i);
static void k0(const float*restrict w,const float*restrict x,int K,float*restrict o){v4 A8(Z) z;(void)z;for(int k=0;k<K;k+=4,x+=4){v4 X=vld1q_f32(x);__builtin_prefetch(w+512);__builtin_prefetch(w+528);__builtin_prefetch(w+544);__builtin_prefetch(w+560);__builtin_prefetch(w+576);__builtin_prefetch(w+592);__builtin_prefetch(w+608);__builtin_prefetch(w+624);
#define F0(i) a##i=vfmaq_laneq_f32(a##i,vld1q_f32(w+4*i),X,L);
#define L 0
  A8(F0) w+=32;
#undef L
#define L 1
  A8(F0) w+=32;
#undef L
#define L 2
  A8(F0) w+=32;
#undef L
#define L 3
  A8(F0) w+=32;
#undef L
  }A8(ST)}
static void k1(const h16*restrict w,const h16*restrict x,int K,float*restrict o){v4 A8(Z) z;(void)z;for(int k=0;k<K;k+=8,x+=8){float16x8_t X=vld1q_f16(x);for(int j=0;j<8;j++)__builtin_prefetch(w+1024+32*j);
#define F1(L) {float16x8_t p=vld1q_f16(w),q=vld1q_f16(w+8),r=vld1q_f16(w+16),s=vld1q_f16(w+24);w+=32;a0=vfmlalq_laneq_low_f16(a0,p,X,L);a1=vfmlalq_laneq_high_f16(a1,p,X,L);a2=vfmlalq_laneq_low_f16(a2,q,X,L);a3=vfmlalq_laneq_high_f16(a3,q,X,L);a4=vfmlalq_laneq_low_f16(a4,r,X,L);a5=vfmlalq_laneq_high_f16(a5,r,X,L);a6=vfmlalq_laneq_low_f16(a6,s,X,L);a7=vfmlalq_laneq_high_f16(a7,s,X,L);}
  A8(F1)}A8(ST)}
#if defined(__ARM_FEATURE_DOTPROD)&&defined(__ARM_FEATURE_MATMUL_INT8)
#define INT8_OK 1
static inline void fold(v4*f,const int32x4_t*a,const h16*sc,float s){for(int v=0;v<4;v++){float16x8_t c=vld1q_f16(sc+8*v);f[2*v]=vfmaq_f32(f[2*v],vcvtq_f32_s32(a[2*v]),vmulq_n_f32(vcvt_f32_f16(vget_low_f16(c)),s));f[2*v+1]=vfmaq_f32(f[2*v+1],vcvtq_f32_s32(a[2*v+1]),vmulq_n_f32(vcvt_f32_f16(vget_high_f16(c)),s));}}
static void k2(const int8_t*restrict w,const In*e,int K,float*restrict o){v4 f[8];for(int v=0;v<8;v++)f[v]=vdupq_n_f32(0);const int8_t*x=e->q;
  for(int B=0;B<K/32;B++,x+=32,w+=1088){int32x4_t a[8];for(int v=0;v<8;v++)a[v]=vdupq_n_s32(0);for(int j=0;j<17;j++)__builtin_prefetch(w+2176+64*j);int8x16_t X=vld1q_s8(x),Y=vld1q_s8(x+16);
#define F2(R,l,g) for(int v=0;v<8;v++)a[v]=vdotq_laneq_s32(a[v],vld1q_s8(w+(g)*128+16*v),R,l);
    F2(X,0,0)F2(X,1,1)F2(X,2,2)F2(X,3,3)F2(Y,0,4)F2(Y,1,5)F2(Y,2,6)F2(Y,3,7) fold(f,a,(const h16*)(w+1024),e->bs[B]);}
  for(int v=0;v<8;v++)vst1q_f32(o+4*v,f[v]);}
static void k3(const int8_t*restrict w,const In*e,int K,float*restrict o){v4 f[8];for(int v=0;v<8;v++)f[v]=vdupq_n_f32(0);const int8_t*x=e->hi;const uint8_t*y=e->lo;
  for(int B=0;B<K/32;B++,x+=32,y+=32,w+=1088){int32x4_t a[8],b[8];for(int v=0;v<8;v++)a[v]=b[v]=vdupq_n_s32(0);for(int j=0;j<17;j++)__builtin_prefetch(w+2176+64*j);int8x16_t X=vld1q_s8(x),Y=vld1q_s8(x+16);uint8x16_t U=vld1q_u8(y),V=vld1q_u8(y+16);
#define F3(R,S,l,g) for(int v=0;v<8;v++){int8x16_t q=vld1q_s8(w+(g)*128+16*v);a[v]=vdotq_laneq_s32(a[v],q,R,l);b[v]=vsudotq_laneq_s32(b[v],q,S,l);}
    F3(X,U,0,0)F3(X,U,1,1)F3(X,U,2,2)F3(X,U,3,3)F3(Y,V,0,4)F3(Y,V,1,5)F3(Y,V,2,6)F3(Y,V,3,7) for(int v=0;v<8;v++)a[v]=vaddq_s32(vshlq_n_s32(a[v],8),b[v]);fold(f,a,(const h16*)(w+1024),e->s16);}
  for(int v=0;v<8;v++)vst1q_f32(o+4*v,f[v]);}
#else
#define INT8_OK 0
#define k2(...) abort()
#define k3(...) abort()
#endif
static void mv(const Mat*m,const float*x,const In*e,float*o,int a,int b){for(int p=a;p<b;p++){const char*w=m->w+p*m->ps;float*q=o+32*p;if(m->ty==0)k0((const float*)w,x,m->K,q);else if(m->ty==1)k1((const h16*)w,e->h,m->K,q);else if(m->ty==2)k2((const int8_t*)w,e,m->K,q);else k3((const int8_t*)w,e,m->K,q);
  if(m->b)for(int i=0;i<32;i+=4)vst1q_f32(q+i,vaddq_f32(vld1q_f32(q+i),vld1q_f32(m->b+32*p+i)));}}
static void mv1(const Mat*m,const float*x,float*o){In e;enc(&e,x,m->K,m->ty);mv(m,x,&e,o,0,m->N/32);}
// ---- model ----
typedef struct{Mat in,out,l1,l2;float n1w[D],n1b[D],n2w[D],n2b[D];}Layer;
typedef struct{Layer l[NL];Mat inp,z,fin,fc,ada[4],m0[4],m2[4],fada,flin;float onw[D],onb[D],bos[32],ew[64],eb,rw[4][192],rb[4][192];
  int mode,nt,cap,T,cpu[2];char*kv;size_t es;float x[D],p[3*D],o[D],f[D],zz[64];int quit;
  _Alignas(64) atomic_int c0;_Alignas(64) atomic_int c1;_Alignas(64) atomic_int go;pthread_t th;double cpu1;}VM;
static const float*P(const float***w){return *(*w)++;}
static void meet(VM*v,int t){if(v->nt<2)return;atomic_int*me=t?&v->c1:&v->c0,*ot=t?&v->c0:&v->c1;int n=atomic_load_explicit(me,memory_order_relaxed)+1;atomic_store_explicit(me,n,memory_order_release);
  for(int i=0;atomic_load_explicit(ot,memory_order_acquire)-n<0;i++){if(i>4000){sched_yield();}else CPU_YIELD;}}
static void*kvp(VM*v,int l,int vv,int h){return v->kv+((((size_t)l*2+vv)*H+h)*v->cap*HD)*v->es;}
static float dot16(const h16*a,const h16*b){v4 s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;for(int j=0;j<HD;j+=16){float16x8_t p=vld1q_f16(a+j),q=vld1q_f16(b+j),r=vld1q_f16(a+j+8),s=vld1q_f16(b+j+8);s0=vfmlalq_low_f16(s0,p,q);s1=vfmlalq_high_f16(s1,p,q);s2=vfmlalq_low_f16(s2,r,s);s3=vfmlalq_high_f16(s3,r,s);}return vaddvq_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)));}
static float dot32(const float*a,const float*b){v4 s[4]={0};for(int j=0;j<HD;j+=16)for(int i=0;i<4;i++)s[i]=vfmaq_f32(s[i],vld1q_f32(a+j+4*i),vld1q_f32(b+j+4*i));return vaddvq_f32(vaddq_f32(vaddq_f32(s[0],s[1]),vaddq_f32(s[2],s[3])));}
static void rot(float*q,const float*c,const float*s){for(int i=0;i<HD/2;i++){float a=q[2*i],b=q[2*i+1];q[2*i]=a*c[i]-b*s[i];q[2*i+1]=a*s[i]+b*c[i];}}
static void attn(VM*v,int l,int h,const float*c,const float*s){int T=v->T,n=T+1;float*q=v->p+h*HD,*k=v->p+D+h*HD,*u=v->p+2*D+h*HD;rot(q,c,s);rot(k,c,s);static _Thread_local float w[8192+4];float sc=1/sqrtf(HD);
  if(v->mode==0){float*K=kvp(v,l,0,h),*V=kvp(v,l,1,h);memcpy(K+T*HD,k,HD*4);memcpy(V+T*HD,u,HD*4);for(int t=0;t<n;t++)w[t]=dot32(K+t*HD,q)*sc;}
  else{h16*K=kvp(v,l,0,h),*V=kvp(v,l,1,h),q6[HD];for(int j=0;j<HD;j++){K[T*HD+j]=k[j];V[T*HD+j]=u[j];q6[j]=q[j];}for(int t=0;t<n;t++)w[t]=dot16(K+t*HD,q6)*sc;}
  for(int t=n;t%4;t++)w[t]=-1e9f;v4 m=vdupq_n_f32(-1e30f);for(int t=0;t<n;t+=4)m=vmaxq_f32(m,vld1q_f32(w+t));m=vdupq_n_f32(vmaxvq_f32(m));v4 S=vdupq_n_f32(0);for(int t=0;t<n;t+=4){v4 e=vexp(vsubq_f32(vld1q_f32(w+t),m));S=vaddq_f32(S,e);vst1q_f32(w+t,e);}float r=1/vaddvq_f32(S);
  v4 a[16];for(int i=0;i<16;i++)a[i]=vdupq_n_f32(0);
  if(v->mode==0){const float*V=kvp(v,l,1,h);for(int t=0;t<n;t++,V+=HD){v4 y=vdupq_n_f32(w[t]*r);for(int i=0;i<16;i++)a[i]=vfmaq_f32(a[i],vld1q_f32(V+4*i),y);}}
  else{const h16*V=kvp(v,l,1,h);for(int t=0;t<n;t++,V+=HD){float y=w[t]*r;for(int i=0;i<8;i++){float16x8_t g=vld1q_f16(V+8*i);a[2*i]=vfmaq_n_f32(a[2*i],vcvt_f32_f16(vget_low_f16(g)),y);a[2*i+1]=vfmaq_n_f32(a[2*i+1],vcvt_high_f32_f16(g),y);}}}
  for(int i=0;i<16;i++)vst1q_f32(v->o+h*HD+4*i,a[i]);}
static void body(VM*v,int t){int n=v->nt;float h[D],c[HD/2],s[HD/2];for(int i=0;i<HD/2;i++){float a=v->T*expf(i*(-logf(10000.f)*2/HD));c[i]=cosf(a);s[i]=sinf(a);}In e;
#define R(N) (N)/32*t/n,(N)/32*(t+1)/n
  for(int l=0;l<NL;l++){Layer*L=&v->l[l];lnorm(h,v->x,D,L->n1w,L->n1b,1e-5f);enc(&e,h,D,v->mode);mv(&L->in,h,&e,v->p,R(3*D));meet(v,t);for(int k=H*t/n;k<H*(t+1)/n;k++)attn(v,l,k,c,s);meet(v,t);
    enc(&e,v->o,D,v->mode);mv(&L->out,v->o,&e,v->f,R(D));for(int i=D*t/n;i<D*(t+1)/n;i+=4)vst1q_f32(v->x+i,vaddq_f32(vld1q_f32(v->x+i),vld1q_f32(v->f+i)));meet(v,t);
    lnorm(h,v->x,D,L->n2w,L->n2b,1e-5f);enc(&e,h,D,v->mode);mv(&L->l1,h,&e,v->f,R(D));gelu(v->f+D*t/n,D/n);meet(v,t);enc(&e,v->f,D,v->mode);mv(&L->l2,v->f,&e,v->o,R(D));for(int i=D*t/n;i<D*(t+1)/n;i+=4)vst1q_f32(v->x+i,vaddq_f32(vld1q_f32(v->x+i),vld1q_f32(v->o+i)));meet(v,t);}}
#ifdef __wasm__
static void pin(int c){(void)c;}
#else
static void pin(int c){if(c<0)return;cpu_set_t s;CPU_ZERO(&s);if(c==99){for(int i=4;i<8;i++)CPU_SET(i,&s);}else CPU_SET(c,&s);sched_setaffinity(0,sizeof s,&s);} // 99 = float on 4-7
#endif
#ifndef __wasm__
static void*helper(void*a){VM*v=a;pin(v->cpu[1]);int g=0;for(;;){while(atomic_load_explicit(&v->go,memory_order_acquire)==g)syscall(SYS_futex,&v->go,FUTEX_WAIT_PRIVATE,g,0,0,0);g++;if(v->quit)return 0;body(v,1);struct timespec q;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&q);v->cpu1=q.tv_sec+q.tv_nsec*1e-9;}}
#endif
VM*vm_new(const float**w,int mode,int nt,int cpu0,int cpu1,int cap){if(mode<0||mode>3||(mode>1&&!INT8_OK)||nt<1||nt>2||cap<1||cap>8192)return 0;VM*v=al(sizeof*v);v->mode=mode;v->nt=nt;v->cap=cap;v->cpu[0]=cpu0;v->cpu[1]=cpu1;v->es=mode?sizeof(h16):4;v->kv=al((size_t)NL*2*H*cap*HD*v->es);const float***q=&w;
#define CP(d) memcpy(d,P(q),sizeof(d))
  for(int i=0;i<NL;i++){Layer*l=&v->l[i];CP(l->n1w);CP(l->n1b);l->in=mat(P(q),0,3*D,D,mode);l->out=mat(P(q),0,D,D,mode);CP(l->n2w);CP(l->n2b);l->l1=mat(P(q),0,D,D,mode);l->l2=mat(P(q),0,D,D,mode);}
  v->inp=mat(P(q),0,D,32,0);CP(v->bos);CP(v->onw);CP(v->onb);v->z=mat(P(q),0,64,D,0);CP(v->ew);v->eb=*P(q);
#define MB(N,K) ({const float*W=P(q),*b=P(q);mat(W,b,N,K,0);})
  v->fin=MB(192,32);v->fc=MB(192,64);for(int i=0;i<4;i++){CP(v->rw[i]);CP(v->rb[i]);v->ada[i]=MB(576,192);v->m0[i]=MB(192,192);v->m2[i]=MB(192,192);}v->fada=MB(384,192);v->flin=MB(32,192);
  if(nt>1&&pthread_create(&v->th,0,helper,v))v->nt=1;return v;}
void vm_pin(VM*v){pin(v->cpu[0]);}
void vm_free(VM*v){if(v->nt>1){v->quit=1;atomic_fetch_add(&v->go,1);syscall(SYS_futex,&v->go,FUTEX_WAKE_PRIVATE,1,0,0,0);pthread_join(v->th,0);}
  for(int i=0;i<NL;i++){free(v->l[i].in.w);free(v->l[i].out.w);free(v->l[i].l1.w);free(v->l[i].l2.w);}Mat*m[]={&v->inp,&v->z,&v->fin,&v->fc,&v->fada,&v->flin};for(int i=0;i<6;i++){free(m[i]->w);free(m[i]->b);}for(int i=0;i<4;i++){Mat*k[]={&v->ada[i],&v->m0[i],&v->m2[i]};for(int j=0;j<3;j++){free(k[j]->w);free(k[j]->b);}}free(v->kv);free(v);}
int vm_state(VM*v,const float*kv,int T){if(T<0||T>v->cap)return -1;for(int l=0;l<NL;l++)for(int u=0;u<2;u++)for(int h=0;h<H;h++){void*d=kvp(v,l,u,h);for(int t=0;t<T;t++)for(int j=0;j<HD;j++){float s=kv[((((size_t)l*2+u)*T+t)*H+h)*HD+j];if(v->mode)((h16*)d)[t*HD+j]=s;else((float*)d)[t*HD+j]=s;}}v->T=T;return 0;} // kv: [NL][2][T][H][HD]
double vm_cpu1(VM*v){return v->cpu1;}
// Text prefill of n embeddings at once, mode 1, same numbers as n vm_step calls: each weight panel is read once per 8 tokens, not once per token.
static void l8s(const h16*restrict w,const h16*restrict x,int K,float*restrict o,int ld){ // 8 tokens x 32 outputs of one panel ([K][32]); x is [K][8]
  for(int j=0;j<32;j+=8){v4 a[8][2];for(int m=0;m<8;m++)a[m][0]=a[m][1]=vdupq_n_f32(0);const h16*p=w+j,*q=x;
    for(int k=0;k<K;k++,p+=32,q+=8){float16x8_t W=vld1q_f16(p),X=vld1q_f16(q);
#define LS(m) a[m][0]=vfmlalq_laneq_low_f16(a[m][0],W,X,m);a[m][1]=vfmlalq_laneq_high_f16(a[m][1],W,X,m);
      A8(LS)}
    for(int m=0;m<8;m++){vst1q_f32(o+m*ld+j,a[m][0]);vst1q_f32(o+m*ld+j+4,a[m][1]);}}}
static void mm(const Mat*g,const float*x,float*o,int n){static _Thread_local h16 X[D*8];int K=g->K,P=g->N/32; // n rows of K -> n rows of N, no bias
  for(int t=0;t<n;t+=8){int c=n-t<8?n-t:8;for(int k=0;k<K;k++)for(int m=0;m<8;m++)X[k*8+m]=m<c?x[(size_t)(t+m)*K+k]:0;float y[8][32];
    for(int p=0;p<P;p++){l8s((const h16*)(g->w+p*g->ps),X,K,y[0],32);for(int m=0;m<c;m++)memcpy(o+(size_t)(t+m)*g->N+32*p,y[m],128);}}}
int vm_prefill(VM*v,const float*e,int n){if(v->mode!=1||v->nt>1||n<0||v->T+n>v->cap)return -1;if(!n)return 0;size_t B=(size_t)n*D;float*x=malloc(4*(6*B+4*(size_t)n*HD)+64);if(!x)return -1; // e: n x 512, in order
  float*h=x+B,*p=h+B,*f=p+3*B,*cs=f+B;int T0=v->T;memcpy(x,e,B*4);
  for(int t=0;t<n;t++)for(int i=0;i<HD/2;i++){float a=(T0+t)*expf(i*(-logf(10000.f)*2/HD));cs[t*HD+i]=cosf(a);cs[t*HD+HD/2+i]=sinf(a);}
  for(int l=0;l<NL;l++){Layer*L=&v->l[l];for(int t=0;t<n;t++)lnorm(h+t*D,x+t*D,D,L->n1w,L->n1b,1e-5f);mm(&L->in,h,p,n);
    for(int t=0;t<n;t++){memcpy(v->p,p+(size_t)t*3*D,sizeof v->p);v->T=T0+t;for(int k=0;k<H;k++)attn(v,l,k,cs+t*HD,cs+t*HD+HD/2);memcpy(h+t*D,v->o,D*4);}
    mm(&L->out,h,f,n);for(size_t i=0;i<B;i++)x[i]+=f[i];
    for(int t=0;t<n;t++)lnorm(h+t*D,x+t*D,D,L->n2w,L->n2b,1e-5f);mm(&L->l1,h,f,n);for(int t=0;t<n;t++)gelu(f+t*D,D);mm(&L->l2,f,h,n);for(size_t i=0;i<B;i++)x[i]+=h[i];}
  v->T=T0+n;free(x);return 0;}
// emb: 512 floats (text), or lat: 32 floats (latent), or both 0 = BOS. noise 0 = text prefill (no output). Returns the end-of-speech score; 1e9 = cache full, out is not written: stop.
float vm_step(VM*v,const float*emb,const float*lat,const float*noise,float*out){if(v->T>=v->cap)return 1e9f;if(emb)memcpy(v->x,emb,D*4);else mv1(&v->inp,lat?lat:v->bos,v->x);
  if(v->nt>1){atomic_fetch_add_explicit(&v->go,1,memory_order_release);syscall(SYS_futex,&v->go,FUTEX_WAKE_PRIVATE,1,0,0,0);}body(v,0);v->T++;if(!noise)return 0;
  float h[D],x[192],y[192],sy[192],a[576],g[192];lnorm(h,v->x,D,v->onw,v->onb,1e-5f);mv1(&v->z,h,v->zz);float e=v->eb;for(int i=0;i<64;i++)e+=v->ew[i]*v->zz[i];
  mv1(&v->fin,noise,x);mv1(&v->fc,v->zz,y);silu(sy,y,192);
  for(int b=0;b<4;b++){mv1(&v->ada[b],sy,a);lnorm(g,x,192,v->rw[b],v->rb[b],1e-6f);for(int i=0;i<192;i++)g[i]=g[i]*(1+a[192+i])+a[i];float k[192];mv1(&v->m0[b],g,k);silu(k,k,192);mv1(&v->m2[b],k,g);for(int i=0;i<192;i++)x[i]+=a[384+i]*g[i];}
  mv1(&v->fada,sy,a);lnorm(g,x,192,0,0,1e-6f);for(int i=0;i<192;i++)g[i]=g[i]*(1+a[192+i])+a[i];mv1(&v->flin,g,out);return e;}
