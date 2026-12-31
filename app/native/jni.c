// JNI bridge: the whole model behind one handle. Only the speaking thread may call it.
// model.bin (export.py): int32 magic, then per tensor: int32 type (0 fp32, 1 fp16), int32 count, data padded to 4 bytes.
// Order: voice weights, decoder weights, token embeddings, voice prompt cache, latent mean, latent std.
#include "decoder.c"
#if !defined(__wasm__) && !defined(DOOSHA_NO_JNI)
#include <jni.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#define CAP 1536
static float half(const void*p,int k){return((const h16*)p)[k];}
#endif
#define MAGIC 0x34485344 // "DSH4"
#define VMAGIC 0x31305644 // "DV01" standalone voice prompt (.voice)
#define NVOICE 111
#define NDEC 106
#define NT (NVOICE+NDEC+4)
#define LAG 256 // actual iSTFT zero-pad; keeps the full first consonant attack
typedef struct{VM*v;DM*d;float*emb,mean[32],std[32],z[32],temp;int vocab,T0,n,left,max,tail;uint64_t rng;}Eng;
static float unif(Eng*e){e->rng^=e->rng>>12;e->rng^=e->rng<<25;e->rng^=e->rng>>27;return((e->rng*2685821657736338717ull>>40)+1)/16777217.f;}
static int bad(const float*x,int n){for(int i=0;i<n;i++){uint32_t u;memcpy(&u,x+i,4);if((u>>23&255)==255)return 1;}return 0;} // NaN or Inf; isfinite() is gone under -ffast-math
static void drop(Eng*e){if(e->v)vm_free(e->v);if(e->d)dm_free(e->d);free(e->emb);free(e);}
static Eng*build(const char*p,const char*end){
  float*t[NT]={0};int cnt[NT],ok=end-p>4&&*(const int*)p==MAGIC;Eng*e=0;p+=4;
  for(int i=0;i<NT&&ok;i++){ok=end-p>=8;if(!ok)break;int ty=((const int*)p)[0],n=((const int*)p)[1];p+=8;size_t b=((size_t)n*(ty?2:4)+3)&~3ul;
    ok=n>0&&(ty==0||ty==1)&&(size_t)(end-p)>=b&&(t[i]=malloc(4ul*n+64));if(!ok)break;if(ty)for(int k=0;k<n;k++)t[i][k]=half(p,k);else memcpy(t[i],p,4ul*n);cnt[i]=n;p+=b;}
  // every tensor must have the size that vm_new / dm_new copy
  static const int VL[8]={D,D,3*D*D,D*D,D,D,D*D,D*D},VT[15]={D*32,32,D,D,64*D,64,1,192*32,192,192*64,192},FB[8]={192,192,576*192,576,192*192,192,192*192,192},FL[4]={384*192,384,32*192,32};
  static const int DH[10]={32,32,D*96,D,2*D*D,2*D,2*D*D,2*D,2*D*D,2*D},DB[9]={D*7,D,D,D,MX*D,MX,D*MX,D,D},DL[6]={D,D,D,D,2*BN*D,2*BN};
  for(int i=0;i<NVOICE+NDEC&&ok;i++){int q=i-NVOICE,w=i<64?VL[i%8]:i<75?VT[i-64]:i<107?FB[(i-75)%8]:i<111?FL[i-107]:q<10?DH[q]:q<100?DB[(q-10)%9]:DL[q-100];ok=cnt[i]==w;}
  int*c=cnt+NVOICE+NDEC;float**x=t+NVOICE+NDEC;
  if(ok&&p==end&&c[2]==32&&c[3]==32&&c[0]%D==0&&c[1]%(NL*2*H*HD)==0&&(e=calloc(1,sizeof*e))){
    e->vocab=c[0]/D;e->T0=c[1]/(NL*2*H*HD);e->v=vm_new((const float**)t,1,1,99,-1,CAP);e->d=dm_new((const float**)t+NVOICE,2,0,0);e->temp=0.5f;e->rng=1;
    if(e->v&&e->d&&!vm_state(e->v,x[1],e->T0)){e->emb=x[0];x[0]=0;memcpy(e->mean,x[2],128);memcpy(e->std,x[3],128);}else{drop(e);e=0;}}
  for(int i=0;i<NT;i++)free(t[i]);return e;}
static void reset(Eng*e){e->v->T=e->T0;}
static void set_temp(Eng*e,float t){if(e)e->temp=t<0.05f?0.05f:t>1.5f?1.5f:t;}
static int set_voice(Eng*e,const char*p,size_t len){
  if(!e||len<12||*(const int*)p!=VMAGIC)return 0;
  int ty=((const int*)p)[1],n=((const int*)p)[2],stride=NL*2*H*HD;
  if((ty!=0&&ty!=1)||n<=0||n%stride!=0)return 0;
  size_t nb=(size_t)n*(ty?2:4);int T0=n/stride;
  if(len<12+nb||T0+64>=e->v->cap)return 0;
  float*b=malloc(4ul*n);if(!b)return 0;
  if(ty)for(int k=0;k<n;k++)b[k]=half(p+12,k);else memcpy(b,p+12,4ul*n);
  int ok=!vm_state(e->v,b,T0);free(b);if(ok)e->T0=T0;return ok;}
static int start(Eng*e,const int*ids,int n,int tail,uint64_t seed){ // reset to voice prompt on every sentence (FlowLM expects [voice, text, audio])
  if(n<1||e->T0+n+64>e->v->cap)return 0;for(int i=0;i<n;i++)if(ids[i]<0||ids[i]>=e->vocab)return 0;
  if(sysconf(_SC_NPROCESSORS_CONF)==8)vm_pin(e->v); // cores 4-7 are the big ones only on 8-core chips
  float*x=malloc((size_t)n*D*4);if(!x)return 0;for(int i=0;i<n;i++)memcpy(x+(size_t)i*D,e->emb+(size_t)ids[i]*D,D*4);e->v->T=e->T0;int r=vm_prefill(e->v,x,n);free(x);if(r)return 0;
  dm_reset(e->d);e->n=0;e->left=-1;e->tail=tail;e->max=(int)((n/3.f+2)*12.5f);e->rng=seed?seed:1;return 1;}
// One 80 ms frame. Returns samples written to pcm (0 = sentence done, -1 = broken numbers, stop).
static int next(Eng*e,int16_t*pcm){float nz[32],in[32],o[8*HP];
  for(int i=0;i<32;i+=2){float r=sqrtf(-2*logf(unif(e))*e->temp),a=6.2831853f*unif(e);nz[i]=r*cosf(a);nz[i+1]=r*sinf(a);}
  float s=vm_step(e->v,0,e->n?e->z:0,nz,e->z);if(s>=1e9f)return 0;if(bad(e->z,32))return -1;
  if(e->left<0&&e->n>=6&&s>-1)e->left=e->tail;if(e->left>=0&&e->left--==0)return 0;if(e->n>=e->max)return 0;
  int last=(e->left==0||e->n+1>=e->max);
  for(int i=0;i<32;i++)in[i]=e->z[i]*e->std[i]+e->mean[i];dm_step(e->d,in,o);if(bad(o,8*HP))return -1;
  if(e->left>0){float sq=0;for(int i=0;i<8*HP;i+=4)sq+=o[i]*o[i];if(sq<0.012f*0.012f*(2*HP)){e->left=0;last=1;}}
  int a=e->n++?0:LAG;
  if(last){int fn=8*HP-a<1200?8*HP-a:1200;for(int i=0;i<fn;i++)o[8*HP-fn+i]*=(float)(fn-1-i)/fn;}
  for(int i=a;i<8*HP;i++){float y=o[i]*32767;pcm[i-a]=y>32767?32767:y<-32768?-32768:(int16_t)lrintf(y);}return 8*HP-a;}
#if !defined(__wasm__) && !defined(DOOSHA_NO_JNI)
#define F(r,n) JNIEXPORT r JNICALL Java_com_spizganed_doosha_Engine_##n
F(jlong,load)(JNIEnv*J,jclass c,jint fd,jlong off,jlong len){unsigned long h=getauxval(AT_HWCAP);if(!(h&HWCAP_ASIMDHP)||!(h&HWCAP_ASIMDFHM))return 0;
  long sh=off%sysconf(_SC_PAGESIZE);char*m=mmap(0,len+sh,PROT_READ,MAP_PRIVATE,fd,off-sh);if(m==MAP_FAILED)return 0;Eng*e=build(m+sh,m+sh+len);munmap(m,len+sh);return(jlong)e;}
F(void,free)(JNIEnv*J,jclass c,jlong h){if(h)drop((Eng*)h);}
F(void,reset)(JNIEnv*J,jclass c,jlong h){if(h)reset((Eng*)h);}
F(jboolean,setVoice)(JNIEnv*J,jclass c,jlong h,jbyteArray data){if(!h||!data)return 0;jsize n=(*J)->GetArrayLength(J,data);jbyte*p=(*J)->GetByteArrayElements(J,data,0);int ok=p&&set_voice((Eng*)h,(const char*)p,(size_t)n);if(p)(*J)->ReleaseByteArrayElements(J,data,p,JNI_ABORT);return ok!=0;}
F(void,setTemp)(JNIEnv*J,jclass c,jlong h,jfloat t){if(h)set_temp((Eng*)h,t);}
F(jboolean,start)(JNIEnv*J,jclass c,jlong h,jintArray ids,jint tail,jlong seed){int n=(*J)->GetArrayLength(J,ids),b[1536];if(n>1536)return 0;(*J)->GetIntArrayRegion(J,ids,0,n,b);return start((Eng*)h,b,n,tail,seed);}
F(jint,next)(JNIEnv*J,jclass c,jlong h,jshortArray out){int16_t p[8*HP];if((*J)->GetArrayLength(J,out)<8*HP)return -1;int n=next((Eng*)h,p);if(n>0)(*J)->SetShortArrayRegion(J,out,0,n,p);return n;}
#endif
