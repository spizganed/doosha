// clang -O3 -ffast-math -march=armv8.6-a+fp16+fp16fml+dotprod+i8mm -shared -fPIC -o libvoice.so decoder.c -lpthread -lm
// Decoder48 (hier) streaming, one 80 ms latent in, 3840 samples at 48 kHz out (1024 samples behind the batch model). One thread.
// Weight modes per part: 0 fp32 | 1 fp16 weights, fp32 sums (fmlal) | 2 fp16 weights, fp16 sums over 32 inputs folded into fp32 (M = 8; else mode 1).
// Always fp32: ctx conv, depthwise conv, norms, GELU, exp / sincos, iSTFT.
#include "voice.c"
#define NF 2048
#define HP 480
#define BN 1025
#define MX 1536
typedef struct{int N,K,M,ty,nr;char*w;float*b;}G;
static void ilv(void*o,const float*x,int M,int K,int f16){ // rows -> [K][M]
  if(f16){h16*q=o;static _Thread_local h16 t[8][MX];for(int m=0;m<M;m++)for(int k=0;k<K;k+=8)vst1q_f16(t[m]+k,vcombine_f16(vcvt_f16_f32(vld1q_f32(x+m*K+k)),vcvt_f16_f32(vld1q_f32(x+m*K+k+4))));
#ifndef __wasm__
    if(M==8)for(int k=0;k<K;k+=8,q+=64){float16x8_t r[8],a[8],b[8];for(int i=0;i<8;i++)r[i]=vld1q_f16(t[i]+k);for(int i=0;i<4;i++){a[2*i]=vtrn1q_f16(r[2*i],r[2*i+1]);a[2*i+1]=vtrn2q_f16(r[2*i],r[2*i+1]);}
#define T32(x,y,n) vreinterpretq_f16_f32(vtrn##n##q_f32(vreinterpretq_f32_f16(x),vreinterpretq_f32_f16(y)))
#define T64(x,y,n) vreinterpretq_f16_f64(vtrn##n##q_f64(vreinterpretq_f64_f16(x),vreinterpretq_f64_f16(y)))
      for(int i=0;i<2;i++)for(int j=0;j<2;j++){b[4*i+j]=T32(a[4*i+j],a[4*i+j+2],1);b[4*i+j+2]=T32(a[4*i+j],a[4*i+j+2],2);}for(int i=0;i<4;i++){vst1q_f16(q+8*i,T64(b[i],b[i+4],1));vst1q_f16(q+8*i+32,T64(b[i],b[i+4],2));}}
    else
#endif
      for(int k=0;k<K;k++)for(int m=0;m<M;m++)q[k*M+m]=t[m][k];}
  else{float*q=o;for(int m=0;m<M;m++){const float*r=x+m*K;for(int k=0;k<K;k++)q[k*M+m]=r[k];}}}
#define FK(NAME,M,NV) static void NAME(const float*restrict w,const float*restrict x,int K,float*restrict o,int ld){v4 a[M][NV];for(int m=0;m<M;m++)for(int v=0;v<NV;v++)a[m][v]=vdupq_n_f32(0); \
  for(int k=0;k<K;k++,w+=4*NV,x+=M){__builtin_prefetch(w+256);v4 q[NV];for(int v=0;v<NV;v++)q[v]=vld1q_f32(w+4*v);for(int m=0;m<M;m++)for(int v=0;v<NV;v++)a[m][v]=vfmaq_n_f32(a[m][v],q[v],x[m]);}for(int m=0;m<M;m++)for(int v=0;v<NV;v++)vst1q_f32(o+m*ld+4*v,a[m][v]);}
FK(f2,2,4) FK(f4,4,4)
static void f8(const float*restrict w,const float*restrict x,int K,float*restrict o,int ld){
#define DF(m) v4 a##m##0=vdupq_n_f32(0),a##m##1=a##m##0;
  A8(DF) for(int k=0;k<K;k++,w+=8,x+=8){__builtin_prefetch(w+256);v4 A=vld1q_f32(x),B=vld1q_f32(x+4),p=vld1q_f32(w),q=vld1q_f32(w+4);
#define LF(m,V,l) a##m##0=vfmaq_laneq_f32(a##m##0,p,V,l);a##m##1=vfmaq_laneq_f32(a##m##1,q,V,l);
    LF(0,A,0)LF(1,A,1)LF(2,A,2)LF(3,A,3)LF(4,B,0)LF(5,B,1)LF(6,B,2)LF(7,B,3)}
#define SF(m) vst1q_f32(o+m*ld,a##m##0);vst1q_f32(o+m*ld+4,a##m##1);
  A8(SF)}
static void l8(const h16*restrict w,const h16*restrict x,int K,float*restrict o,int ld){ // 8 rows x 8 outputs
  A8(DF) for(int k=0;k<K;k++,w+=8,x+=8){__builtin_prefetch(w+512);float16x8_t X=vld1q_f16(x),p=vld1q_f16(w);
#define LL(m) a##m##0=vfmlalq_laneq_low_f16(a##m##0,p,X,m);a##m##1=vfmlalq_laneq_high_f16(a##m##1,p,X,m);
    A8(LL)} A8(SF)}
#define LK(NAME,M,NV,LANES) static void NAME(const h16*restrict w,const h16*restrict x,int K,float*restrict o,int ld){v4 a[M][2*NV];for(int m=0;m<M;m++)for(int v=0;v<2*NV;v++)a[m][v]=vdupq_n_f32(0); \
  for(int k=0;k<K;k++,w+=8*NV,x+=M){__builtin_prefetch(w+512);float16x8_t q[NV];for(int v=0;v<NV;v++)q[v]=vld1q_f16(w+8*v);for(int m=0;m<M;m++){float16x8_t X=vdupq_n_f16(x[m]);for(int v=0;v<NV;v++){a[m][2*v]=vfmlalq_low_f16(a[m][2*v],q[v],X);a[m][2*v+1]=vfmlalq_high_f16(a[m][2*v+1],q[v],X);}}} \
  for(int m=0;m<M;m++)for(int v=0;v<2*NV;v++)vst1q_f32(o+m*ld+4*v,a[m][v]);}
LK(l2,2,4,) LK(l4,4,2,)
static void b8(const h16*restrict w,const h16*restrict x,int K,float*restrict o,int ld){v4 s[8][4];for(int m=0;m<8;m++)for(int v=0;v<4;v++)s[m][v]=vdupq_n_f32(0); // 8 rows x 16 outputs
  for(int B=0;B<K;B+=32){
#define DH(m) float16x8_t c##m##0=vdupq_n_f16(0),c##m##1=c##m##0;
    A8(DH) for(int k=0;k<32;k++,w+=16,x+=8){__builtin_prefetch(w+512);float16x8_t X=vld1q_f16(x),p=vld1q_f16(w),q=vld1q_f16(w+8);
#define LH(m) c##m##0=vfmaq_laneq_f16(c##m##0,p,X,m);c##m##1=vfmaq_laneq_f16(c##m##1,q,X,m);
      A8(LH)}
#define FH(m) s[m][0]=vaddq_f32(s[m][0],vcvt_f32_f16(vget_low_f16(c##m##0)));s[m][1]=vaddq_f32(s[m][1],vcvt_high_f32_f16(c##m##0));s[m][2]=vaddq_f32(s[m][2],vcvt_f32_f16(vget_low_f16(c##m##1)));s[m][3]=vaddq_f32(s[m][3],vcvt_high_f32_f16(c##m##1));
    A8(FH)}
  for(int m=0;m<8;m++)for(int v=0;v<4;v++)vst1q_f32(o+m*ld+4*v,s[m][v]);}
static G gm(const float*W,const float*b,int N,int K,int M,int ty){if(ty==2&&M<8)ty=1;G g={N,K,M,ty,M==1?32:ty==2?16:M==2?(ty?32:16):M==4?16:8};int P=(N+g.nr-1)/g.nr;size_t e=ty?sizeof(h16):4;g.w=al(e*P*g.nr*K);g.b=al(4ul*P*g.nr);if(b)memcpy(g.b,b,4ul*N);
  for(int n=0;n<N;n++)for(int k=0;k<K;k++){size_t i=((size_t)(n/g.nr)*K+k)*g.nr+n%g.nr;if(ty)((h16*)g.w)[i]=W[(size_t)n*K+k];else((float*)g.w)[i]=W[(size_t)n*K+k];}return g;}
static void gemm(const G*g,const float*x,float*o){static _Thread_local float X[8*MX+64];int M=g->M,K=g->K,P=(g->N+g->nr-1)/g->nr,ld=P*g->nr;size_t e=g->ty?sizeof(h16):4;In in;
  if(M==1){if(g->ty)enc(&in,x,K,1);}else ilv(X,x,M,K,g->ty);
  for(int p=0;p<P;p++){const char*w=g->w+e*p*g->nr*K;float*q=o+p*g->nr;const h16*W=(const h16*)w,*Y=(const h16*)X;const float*V=(const float*)w;
    if(M==1){if(g->ty)k1(W,in.h,K,q);else k0(V,x,K,q);}else if(g->ty==0)(M==2?f2:M==4?f4:f8)(V,X,K,q,ld);else if(g->ty==2)b8(W,Y,K,q,ld);else(M==2?l2:M==4?l4:l8)(W,Y,K,q,ld);}
  for(int m=0;m<M;m++)for(int n=0;n<ld;n+=4)vst1q_f32(o+m*ld+n,vaddq_f32(vld1q_f32(o+m*ld+n),vld1q_f32(g->b+n)));}
static void gelue(float*x,int n){for(int i=0;i<n;i+=4){v4 v=vld1q_f32(x+i),u=vmulq_n_f32(vabsq_f32(v),.70710678f),t=vdivq_f32(vdupq_n_f32(1),vfmaq_n_f32(vdupq_n_f32(1),u,.3275911f)); // exact (erf) GELU, erf error 1.5e-7
  v4 p=vfmaq_n_f32(vdupq_n_f32(-1.453152027f),t,1.061405429f);p=vfmaq_f32(vdupq_n_f32(1.421413741f),p,t);p=vfmaq_f32(vdupq_n_f32(-.284496736f),p,t);p=vfmaq_f32(vdupq_n_f32(.254829592f),p,t);p=vmulq_f32(vmulq_f32(p,t),vexp(vnegq_f32(vmulq_f32(u,u)))); // p = erfc(|v|/sqrt2)
  v4 h=vmulq_n_f32(p,.5f);vst1q_f32(x+i,vmulq_f32(v,vbslq_f32(vcltzq_f32(v),h,vsubq_f32(vdupq_n_f32(1),h))));}}
static void vsc(v4 x,v4*s,v4*c){v4 n=vrndnq_f32(vmulq_n_f32(x,.636619772f));int32x4_t q=vcvtq_s32_f32(n);v4 r=vfmsq_n_f32(vfmsq_n_f32(vfmsq_n_f32(x,n,1.5703125f),n,4.837512969970703e-4f),n,7.549789948768648e-8f),z=vmulq_f32(r,r);
  v4 S=vfmaq_f32(vdupq_n_f32(8.3321608736e-3f),z,vdupq_n_f32(-1.9515295891e-4f));S=vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f),S,z);S=vfmaq_f32(r,vmulq_f32(S,z),r);
  v4 C=vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f),z,vdupq_n_f32(2.443315711809948e-5f));C=vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f),C,z);C=vfmaq_f32(vfmsq_n_f32(vdupq_n_f32(1),z,.5f),vmulq_f32(C,z),z);
  uint32x4_t sw=vtstq_s32(q,vdupq_n_s32(1));uint32x4_t ns=vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q),vdupq_n_u32(2)),30),nc=vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(vaddq_s32(q,vdupq_n_s32(1))),vdupq_n_u32(2)),30);
  *s=vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vbslq_f32(sw,C,S)),ns));*c=vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vbslq_f32(sw,S,C)),nc));}
// ---- inverse real FFT, 2048: half-size complex Stockham ----
#define HN 1024
static float twr[HN],twi[HN],pr_[HN],pi_[HN];
static void fftinit(void){for(int k=0;k<HN;k++){double a=2*M_PI*k/HN;twr[k]=cos(a);twi[k]=sin(a);a=2*M_PI*k/NF;pr_[k]=cos(a);pi_[k]=sin(a);}}
static void irfft(const float*re,const float*im,float*o){static _Thread_local float A[4][HN];float*xr=A[0],*xi=A[1],*yr=A[2],*yi=A[3];
  for(int k=0;k<HN;k++){int j=HN-k;float ar=re[k],ai=k?im[k]:0,br=re[j],bi=j<HN?-im[j]:0,dr=ar-br,di=ai-bi;xr[k]=ar+br-(dr*pi_[k]+di*pr_[k]);xi[k]=ai+bi+(dr*pr_[k]-di*pi_[k]);}
  for(int n=HN,s=1;n>1;n/=2,s*=2){int m=n/2;for(int p=0;p<m;p++){float wr=twr[p*s],wi=twi[p*s];const float*restrict a=xr+s*p,*restrict b=xi+s*p,*restrict c=xr+s*(p+m),*restrict d=xi+s*(p+m);float*restrict e=yr+2*s*p,*restrict f=yi+2*s*p,*restrict g=e+s,*restrict h=f+s;
      for(int q=0;q<s;q++){float ur=a[q]-c[q],ui=b[q]-d[q];e[q]=a[q]+c[q];f[q]=b[q]+d[q];g[q]=ur*wr-ui*wi;h[q]=ur*wi+ui*wr;}}
    float*t=xr;xr=yr;yr=t;t=xi;xi=yi;yi=t;}
  for(int k=0;k<HN;k+=4){float32x4x2_t v={{vmulq_n_f32(vld1q_f32(xr+k),1.f/NF),vmulq_n_f32(vld1q_f32(xi+k),1.f/NF)}};vst2q_f32(o+2*k,v);}}
// ---- model ----
typedef struct{int T;float w[7][D],b[D],nw[D],nb[D],g[D],past[3*D];G p1,p2;}Blk;
typedef struct{float mean[32],isd[32],z[96],inw[D],inb[D],nw[D],nb[D],win[NF],env[HP],tail[NF];G ctx,up[3],head;Blk b[10];}DM;
static void blk(Blk*b,float*x){int T=b->T;static _Thread_local float f[(8+3)*D],y[8*D],h[8*MX];memcpy(f,b->past,sizeof b->past);memcpy(f+3*D,x,T*D*4ul);memcpy(b->past,f+T*D,sizeof b->past);
  for(int t=0;t<T;t++){float*o=y+t*D;int n=T-t+3;if(n>7)n=7;const float*q=f+t*D;for(int c=0;c<D;c+=4){v4 a=vld1q_f32(b->b+c);for(int i=0;i<n;i++)a=vfmaq_f32(a,vld1q_f32(q+i*D+c),vld1q_f32(b->w[i]+c));vst1q_f32(o+c,a);}lnorm(o,o,D,b->nw,b->nb,1e-5f);}
  gemm(&b->p1,y,h);gelue(h,T*MX);gemm(&b->p2,h,y);for(int t=0;t<T;t++)for(int c=0;c<D;c+=4)vst1q_f32(x+t*D+c,vfmaq_f32(vld1q_f32(x+t*D+c),vld1q_f32(y+t*D+c),vld1q_f32(b->g+c)));}
static const float SIL[32]={.65309f,.11007f,-.00604f,-.14704f,4.89100f,-.04702f,-.54539f,-.05013f,-.06676f,.09134f,-1.62285f,.00993f,.80741f,-.54226f,.22956f,.23204f,-.12161f,-.38522f,1.07717f,.27899f,.14464f,-1.73055f,-.53732f,-.04482f,.12407f,-.70445f,-.03335f,-.24451f,-.07634f,-1.53967f,-.04379f,.00721f};
void dm_step(DM*d,const float*z,float*out);
void dm_reset(DM*d){memset(d->tail,0,sizeof d->tail);for(int i=0;i<10;i++)memset(d->b[i].past,0,sizeof d->b[i].past);for(int i=0;i<32;i++){float s=(SIL[i]-d->mean[i])*d->isd[i];d->z[3*i]=d->z[3*i+1]=d->z[3*i+2]=s;}float tmp[8*HP];dm_step(d,SIL,tmp);}
DM*dm_new(const float**w,int pw,int up,int head){DM*d=al(sizeof*d);const float***q=&w;fftinit();float s[32];CP(d->mean);CP(s);for(int i=0;i<32;i++)d->isd[i]=1/s[i];
#define GB(N,K,M,t) ({const float*W_=P(q),*b_=P(q);gm(W_,b_,N,K,M,t);})
  d->ctx=GB(D,96,1,0);for(int i=0;i<3;i++)d->up[i]=GB(2*D,D,1<<i,up);for(int i=0;i<10;i++){Blk*b=&d->b[i];b->T=i==0?2:i==1?4:8;const float*k=P(q);for(int c=0;c<D;c++)for(int j=0;j<7;j++)b->w[j][c]=k[c*7+j];CP(b->b);CP(b->nw);CP(b->nb);b->p1=GB(MX,D,b->T,pw);b->p2=GB(D,MX,b->T,pw);CP(b->g);}
  CP(d->inw);CP(d->inb);CP(d->nw);CP(d->nb);d->head=GB(2*BN,D,8,head);
  for(int i=0;i<1920;i++)d->win[64+i]=.5-.5*cos(2*M_PI*i/1920);for(int i=0;i<HP;i++){double e=0;for(int j=i;j<NF;j+=HP)e+=d->win[j]*d->win[j];d->env[i]=1/e;}return d;}
void dm_step(DM*d,const float*z,float*out){static _Thread_local float x[8*D],y[8*2*D],hd[8*(2*BN+16)],re[BN+7],im[BN+7],fr[NF],buf[8*HP+NF];
  for(int i=0;i<32;i++){d->z[3*i]=d->z[3*i+1];d->z[3*i+1]=d->z[3*i+2];d->z[3*i+2]=(z[i]-d->mean[i])*d->isd[i];}
  gemm(&d->ctx,d->z,x);gelue(x,D);for(int i=0;i<3;i++){gemm(&d->up[i],x,y);memcpy(x,y,(2ul<<i)*D*4);if(i<2)blk(&d->b[i],x);}
  for(int t=0;t<8;t++)lnorm(x+t*D,x+t*D,D,d->inw,d->inb,1e-5f);for(int i=2;i<10;i++)blk(&d->b[i],x);for(int t=0;t<8;t++)lnorm(x+t*D,x+t*D,D,d->nw,d->nb,1e-5f);
  gemm(&d->head,x,hd);int ld=(2*BN+d->head.nr-1)/d->head.nr*d->head.nr;memcpy(buf,d->tail,sizeof d->tail);memset(buf+NF,0,8*HP*4);
  for(int t=0;t<8;t++){float*h=hd+t*ld;for(int k=0;k<BN;k+=4){v4 m,s,c;if(k+4<=BN){m=vld1q_f32(h+k);s=vld1q_f32(h+BN+k);}else{m=vdupq_n_f32(h[k]);s=vdupq_n_f32(h[BN+k]);}m=vexp(vminq_f32(m,vdupq_n_f32(6)));vsc(s,&s,&c);vst1q_f32(re+k,vmulq_f32(m,c));vst1q_f32(im+k,vmulq_f32(m,s));}
    irfft(re,im,fr);float*o=buf+t*HP;for(int i=64;i<64+1920;i+=4)vst1q_f32(o+i,vfmaq_f32(vld1q_f32(o+i),vld1q_f32(fr+i),vld1q_f32(d->win+i)));}
  for(int t=0;t<8;t++)for(int i=0;i<HP;i+=4)vst1q_f32(out+t*HP+i,vmulq_f32(vld1q_f32(buf+t*HP+i),vld1q_f32(d->env+i)));memcpy(d->tail,buf+8*HP,sizeof d->tail);}
static void gf(G*g){free(g->w);free(g->b);}
void dm_free(DM*d){gf(&d->ctx);for(int i=0;i<3;i++)gf(&d->up[i]);for(int i=0;i<10;i++){gf(&d->b[i].p1);gf(&d->b[i].p2);}gf(&d->head);free(d);}
