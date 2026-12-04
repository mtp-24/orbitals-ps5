/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* A57 CPU state + helpers shared by the runtime and the generated C. keep it small, every generated TU includes it */
#ifndef SWR_CPU_H
#define SWR_CPU_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(__SSE2__) && !defined(__TINYC__)
#if defined(__FMA__)
#include <immintrin.h>
#else
#include <emmintrin.h>
#endif
#endif

typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
typedef int8_t i8; typedef int16_t i16; typedef int32_t i32; typedef int64_t i64;
typedef float f32; typedef double f64;

/* prologue of every generated function (codegen.emit_function). on gcc/clang guest memory comes in as a restrict param
   so stores through it can't alias c->x and the guest registers stay in host registers across them (restrict on a local
   doesn't do anything; restrict on c alone doesn't either, M is loaded from c). The body is always inlined into the
   GuestFn, so there is one symbol per function (prof_ps5.c, the entry table). The empty asm takes M: it escapes, so a
   call (another lifted function, a helper, the runtime) may still read and write guest memory. Without it the compiler
   may assume a call leaves guest memory alone, and forward a stored value across it (tests/test_lift_alias.py).
   A loop that only reads guest memory still needs CBAR() on its backward branch (codegen.py), and that barrier works only
   because of this escape: without it clang treats the barrier as unable to touch memory reached through M, and hoists the
   load out of the loop. Keep the escape even with CBAR in place. tcc gets the plain version */
#if defined(__TINYC__)
#define SWR_FN(n) void n(CPU* c, u64 e){ u8* const M=c->mem;
#else
#define SWR_FN(n) static inline __attribute__((always_inline)) void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e); \
  void n(CPU* __restrict__ c, u64 e){ n##_b(c,c->mem,e); } \
  static inline __attribute__((always_inline)) void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e){ __asm__("" : : "r"(M));
#endif
#if defined(__TINYC__)
#define RESTRICT
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#define SWR_INLINE static inline
#else
#define RESTRICT __restrict__
#define LIKELY(x) __builtin_expect(!!(x),1)
#define UNLIKELY(x) __builtin_expect(!!(x),0)
#define SWR_INLINE static inline __attribute__((always_inline))
#endif

#if defined(_WIN32)
#define SWR_EXPORT __declspec(dllexport)
#else
#define SWR_EXPORT __attribute__((visibility("default")))
#endif

typedef union V128 {
  u8 b[16]; i8 sb[16]; u16 h[8]; i16 sh[8]; u32 s[4]; i32 ss[4];
  u64 d[2]; i64 sd[2]; f32 f[4]; f64 df[2];
} V128;

struct CPU;
typedef void (*GuestFn)(struct CPU* RESTRICT c, u64 entry);

/* runtime callbacks used by generated code */
typedef struct RtAPI {
  void (*svc)(struct CPU* c, u32 imm);
  void (*undef)(struct CPU* c, u64 pc, u32 w);
  void (*note_hint)(u64 pc);
  u64  (*ticks)(void);               /* CNTVCT at tick_hz */
  void (*brk)(struct CPU* c, u64 pc, u32 imm);
  void (*fpcr_changed)(struct CPU* c);
  void (*sev)(void);
  void (*wfe)(struct CPU* c);
  u64  tick_hz;                      /* CNTFRQ: 19.2 MHz on Switch 1, 31.25 MHz on Switch 2 (nn::os::GetSystemTickFrequency) */
} RtAPI;

typedef struct CPU {
  u64 x[32];                 /* x[31] is SP, XZR is handled at translation time */
  u64 pc;
  u32 n, z, cf, vf;          /* NZCV kept as separate fields */
  V128 v[32];
  u32 fpcr, fpsr;
  u64 tpidr, tpidrro;
  u64 excl_addr, excl_val, excl_val2; u32 excl_size; u32 excl_on;
  u8* mem;                   /* guest memory base */
  GuestFn* disp;             /* lookup: (pc-code_lo)>>2 -> fn */
  u64 code_lo, code_hi;
  const RtAPI* rt;
  void* thread;              /* owning HLE thread */
  int  depth;
  u32  pad_;
  u64  user[8];
} CPU;

/* ARM SQDMULH/SQRDMULH on halfwords. The only overflowing product is INT16_MIN squared. */
SWR_INLINE void v_qdmulh16(CPU* c, unsigned d, unsigned n, unsigned m, int q, int round){
#if defined(__SSE2__) && !defined(__TINYC__)
  __m128i a, b;
  memcpy(&a, &c->v[n], sizeof a);
  memcpy(&b, &c->v[m], sizeof b);
  __m128i low = _mm_mullo_epi16(a, b);
  __m128i high = _mm_mulhi_epi16(a, b);
  __m128i result = _mm_or_si128(_mm_slli_epi16(high, 1), _mm_srli_epi16(low, 15));
  if(round) result = _mm_add_epi16(result, _mm_and_si128(_mm_srli_epi16(low, 14), _mm_set1_epi16(1)));
  if(!q) result = _mm_unpacklo_epi64(result, _mm_setzero_si128());
  __m128i saturated = _mm_cmpeq_epi16(result, _mm_set1_epi16(-32768));
  result = _mm_xor_si128(result, saturated);
  c->fpsr |= (u32)(_mm_movemask_epi8(saturated) != 0) << 27;
  memcpy(&c->v[d], &result, sizeof result);
#else
  V128 result = {{0}};
  for(int lane=0; lane<(q ? 8 : 4); ++lane){
    i32 product = (i32)c->v[n].sh[lane] * c->v[m].sh[lane];
    i32 high = (product + (round ? 16384 : 0)) >> 15;
    if(high > 32767){
      high = 32767;
      c->fpsr |= 1u << 27;
    }
    result.sh[lane] = (i16)high;
  }
  c->v[d] = result;
#endif
}

/* ---- memory: base + addr, no page tables ---- */
#define MP(a)    (M + (u64)(a))
#define RD8(a)   (*(u8*)MP(a))
#define RD16(a)  (*(u16*)MP(a))
#define RD32(a)  (*(u32*)MP(a))
#define RD64(a)  (*(u64*)MP(a))
#define RDS8(a)  (*(i8*)MP(a))
#define RDS16(a) (*(i16*)MP(a))
#define RDS32(a) (*(i32*)MP(a))
#define WR8(a,v)  (*(u8*)MP(a)=(u8)(v))
#define WR16(a,v) (*(u16*)MP(a)=(u16)(v))
#define WR32(a,v) (*(u32*)MP(a)=(u32)(v))
#define WR64(a,v) (*(u64*)MP(a)=(u64)(v))
#define RDF32(a) (*(f32*)MP(a))
#define RDF64(a) (*(f64*)MP(a))
#define RDQ(dst,a) memcpy(&(dst),MP(a),16)
#define WRQ(a,src) memcpy(MP(a),&(src),16)

/* ---- calls ---- */
SWR_INLINE GuestFn swr_lookup(CPU* c, u64 pc);
extern GuestFn swr_interp_entry;
SWR_INLINE GuestFn swr_lookup(CPU* c, u64 pc){
  u64 o = pc - c->code_lo;
  if (LIKELY(o < c->code_hi - c->code_lo && !(pc&3))) { GuestFn f = c->disp[o>>2]; if (LIKELY(f!=0)) return f; }
  return swr_interp_entry;
}

#define CALLDYN(t) do{ u64 t__=(t); swr_lookup(c,t__)(c,t__); }while(0)

/* ---- conditions ---- */
SWR_INLINE int cond_ok(const CPU* c, u32 cond){
  int r;
  switch(cond>>1){
    case 0: r=c->z; break; case 1: r=c->cf; break; case 2: r=c->n; break; case 3: r=c->vf; break;
    case 4: r=c->cf && !c->z; break; case 5: r=c->n==c->vf; break; case 6: r=!c->z && c->n==c->vf; break;
    default: return 1;
  }
  return (cond&1)? !r : r;
}

SWR_INLINE void set_nzcv(CPU* c, u32 f){ c->n=(f>>3)&1; c->z=(f>>2)&1; c->cf=(f>>1)&1; c->vf=f&1; }

SWR_INLINE u32 get_nzcv(const CPU* c){ return (c->n<<31)|(c->z<<30)|(c->cf<<29)|(c->vf<<28); }

/* ---- flag setting arith ---- */
SWR_INLINE u64 adds64(CPU* c, u64 a, u64 b, u32 cin){
  u64 r=a+b+cin; c->n=(u32)(r>>63); c->z=r==0; c->cf= cin? r<=a : r<a; c->vf=(u32)(((~(a^b))&(a^r))>>63); return r; }

SWR_INLINE u32 adds32(CPU* c, u32 a, u32 b, u32 cin){
  u32 r=a+b+cin; c->n=r>>31; c->z=r==0; c->cf= cin? r<=a : r<a; c->vf=((~(a^b))&(a^r))>>31; return r; }

SWR_INLINE u64 subs64(CPU* c, u64 a, u64 b){
  u64 r=a-b; c->n=(u32)(r>>63); c->z=r==0; c->cf=a>=b; c->vf=(u32)(((a^b)&(a^r))>>63); return r; }

SWR_INLINE u32 subs32(CPU* c, u32 a, u32 b){
  u32 r=a-b; c->n=r>>31; c->z=r==0; c->cf=a>=b; c->vf=((a^b)&(a^r))>>31; return r; }

SWR_INLINE u64 sbcs64(CPU* c, u64 a, u64 b, u32 cin){ return adds64(c,a,~b,cin); }

SWR_INLINE u32 sbcs32(CPU* c, u32 a, u32 b, u32 cin){ return adds32(c,a,~b,cin); }

SWR_INLINE void logic64(CPU* c, u64 r){ c->n=(u32)(r>>63); c->z=r==0; c->cf=0; c->vf=0; }

SWR_INLINE void logic32(CPU* c, u32 r){ c->n=r>>31; c->z=r==0; c->cf=0; c->vf=0; }

/* ---- the flags of a lifted function (codegen.emit_function) ----
   A lifted function that sets or reads NZCV keeps it in a local NZCV F_, not in c->n/z/cf/vf: the helpers below are the
   ones above on F_, the same expressions, so the results are the same bits. F_ is loaded from the CPU at entry (any entry:
   the first address or one of the dispatch's, D_), stored back (FL_ST) before anything outside the function body can see
   the flags (a call, a tail call, a return, svc, brk, undef, swr_mrs/swr_msr, wfe, the dispatch's default) and loaded
   again (FL_LD) after anything that comes back and may have changed them. F_'s address never leaves the function, so the
   compiler keeps the flags in registers and drops the loads and stores it can prove dead */
typedef struct NZCV { u32 n, z, cf, vf; } NZCV;
#define FL_INIT() NZCV F_={c->n,c->z,c->cf,c->vf}
#define FL_ST() (c->n=F_.n, c->z=F_.z, c->cf=F_.cf, c->vf=F_.vf)
#define FL_LD() (F_.n=c->n, F_.z=c->z, F_.cf=c->cf, F_.vf=c->vf)

SWR_INLINE int cond_ok_f(const NZCV* f, u32 cond){
  int r;
  switch(cond>>1){
    case 0: r=f->z; break; case 1: r=f->cf; break; case 2: r=f->n; break; case 3: r=f->vf; break;
    case 4: r=f->cf && !f->z; break; case 5: r=f->n==f->vf; break; case 6: r=!f->z && f->n==f->vf; break;
    default: return 1;
  }
  return (cond&1)? !r : r;
}

SWR_INLINE void set_nzcv_f(NZCV* f, u32 v){ f->n=(v>>3)&1; f->z=(v>>2)&1; f->cf=(v>>1)&1; f->vf=v&1; }

SWR_INLINE u32 get_nzcv_f(const NZCV* f){ return (f->n<<31)|(f->z<<30)|(f->cf<<29)|(f->vf<<28); }

SWR_INLINE u64 adds64_f(NZCV* f, u64 a, u64 b, u32 cin){
  u64 r=a+b+cin; f->n=(u32)(r>>63); f->z=r==0; f->cf= cin? r<=a : r<a; f->vf=(u32)(((~(a^b))&(a^r))>>63); return r; }

SWR_INLINE u32 adds32_f(NZCV* f, u32 a, u32 b, u32 cin){
  u32 r=a+b+cin; f->n=r>>31; f->z=r==0; f->cf= cin? r<=a : r<a; f->vf=((~(a^b))&(a^r))>>31; return r; }

SWR_INLINE u64 subs64_f(NZCV* f, u64 a, u64 b){
  u64 r=a-b; f->n=(u32)(r>>63); f->z=r==0; f->cf=a>=b; f->vf=(u32)(((a^b)&(a^r))>>63); return r; }

SWR_INLINE u32 subs32_f(NZCV* f, u32 a, u32 b){
  u32 r=a-b; f->n=r>>31; f->z=r==0; f->cf=a>=b; f->vf=((a^b)&(a^r))>>31; return r; }

SWR_INLINE u64 sbcs64_f(NZCV* f, u64 a, u64 b, u32 cin){ return adds64_f(f,a,~b,cin); }

SWR_INLINE u32 sbcs32_f(NZCV* f, u32 a, u32 b, u32 cin){ return adds32_f(f,a,~b,cin); }

SWR_INLINE void logic64_f(NZCV* f, u64 r){ f->n=(u32)(r>>63); f->z=r==0; f->cf=0; f->vf=0; }

SWR_INLINE void logic32_f(NZCV* f, u32 r){ f->n=r>>31; f->z=r==0; f->cf=0; f->vf=0; }

/* ---- shifts ---- */
SWR_INLINE u64 ror64(u64 x, u32 s){ s&=63; return s? (x>>s)|(x<<(64-s)) : x; }

SWR_INLINE u32 ror32(u32 x, u32 s){ s&=31; return s? (x>>s)|(x<<(32-s)) : x; }

SWR_INLINE u64 shf64(u64 x, u32 t, u32 s){ switch(t){ case 0: return x<<s; case 1: return x>>s; case 2: return (u64)((i64)x>>s); default: return ror64(x,s);} }

SWR_INLINE u32 shf32(u32 x, u32 t, u32 s){ switch(t){ case 0: return x<<s; case 1: return x>>s; case 2: return (u32)((i32)x>>s); default: return ror32(x,s);} }

SWR_INLINE u64 ext64(u64 x, u32 opt, u32 sh){
  switch(opt){ case 0: x=(u8)x; break; case 1: x=(u16)x; break; case 2: x=(u32)x; break;
    case 4: x=(u64)(i64)(i8)x; break; case 5: x=(u64)(i64)(i16)x; break; case 6: x=(u64)(i64)(i32)x; break; default: break; }
  return x<<sh; }

/* ---- bits ---- */
#if defined(__TINYC__)
SWR_INLINE u32 clz64(u64 x){ u32 n=0; if(!x) return 64; while(!(x>>63)){ x<<=1; n++; } return n; }

SWR_INLINE u32 clz32(u32 x){ u32 n=0; if(!x) return 32; while(!(x>>31)){ x<<=1; n++; } return n; }

SWR_INLINE u32 popc8(u8 x){ u32 n=0; while(x){ n+=x&1; x>>=1;} return n; }

SWR_INLINE u32 bswap32(u32 x){ return (x>>24)|((x>>8)&0xFF00)|((x<<8)&0xFF0000)|(x<<24); }

SWR_INLINE u64 bswap64(u64 x){ return ((u64)bswap32((u32)x)<<32)|bswap32((u32)(x>>32)); }
#else
SWR_INLINE u32 clz64(u64 x){ return x? (u32)__builtin_clzll(x) : 64; }

SWR_INLINE u32 clz32(u32 x){ return x? (u32)__builtin_clz(x) : 32; }

SWR_INLINE u32 popc8(u8 x){ return (u32)__builtin_popcount(x); }

SWR_INLINE u32 bswap32(u32 x){ return __builtin_bswap32(x); }

SWR_INLINE u64 bswap64(u64 x){ return __builtin_bswap64(x); }
#endif
SWR_INLINE u32 cls64(u64 x){ return clz64(x^((u64)((i64)x>>1)))-1; }

SWR_INLINE u32 cls32(u32 x){ return clz32(x^((u32)((i32)x>>1)))-1; }

SWR_INLINE u64 rbit64(u64 x){
  x=((x>>1)&0x5555555555555555ull)|((x&0x5555555555555555ull)<<1); x=((x>>2)&0x3333333333333333ull)|((x&0x3333333333333333ull)<<2);
  x=((x>>4)&0x0F0F0F0F0F0F0F0Full)|((x&0x0F0F0F0F0F0F0F0Full)<<4); return bswap64(x); }

SWR_INLINE u32 rbit32(u32 x){ return (u32)(rbit64(x)>>32); }

SWR_INLINE u64 rev16_64(u64 x){ return ((x>>8)&0x00FF00FF00FF00FFull)|((x&0x00FF00FF00FF00FFull)<<8); }

SWR_INLINE u64 rev32_64(u64 x){ u64 y=bswap64(x); return (y>>32)|(y<<32); }

/* ---- div: x/0 = 0, INT_MIN/-1 = INT_MIN on arm ---- */
SWR_INLINE u64 udiv64(u64 a,u64 b){ return b? a/b : 0; }

SWR_INLINE u32 udiv32(u32 a,u32 b){ return b? a/b : 0; }

SWR_INLINE i64 sdiv64(i64 a,i64 b){ if(!b) return 0; if(b==-1) return (i64)(0-(u64)a); return a/b; }

SWR_INLINE i32 sdiv32(i32 a,i32 b){ if(!b) return 0; if(b==-1) return (i32)(0u-(u32)a); return a/b; }

/* ---- 64x64 high multiply ---- */
SWR_INLINE u64 umulh64(u64 a, u64 b){
#if defined(__SIZEOF_INT128__) && !defined(__TINYC__)
  return (u64)(((unsigned __int128)a*b)>>64);
#else
  u64 al=(u32)a, ah=a>>32, bl=(u32)b, bh=b>>32; u64 ll=al*bl, lh=al*bh, hl=ah*bl, hh=ah*bh;
  u64 mid=(ll>>32)+(u32)lh+(u32)hl; return hh+(lh>>32)+(hl>>32)+(mid>>32);
#endif
}

SWR_INLINE i64 smulh64(i64 a, i64 b){
  u64 r=umulh64((u64)a,(u64)b); if(a<0) r-=(u64)b; if(b<0) r-=(u64)a; return (i64)r; }

/* ---- SBFM/UBFM/BFM, interpreter only ---- */
SWR_INLINE u64 bmask(u32 n){ return n>=64? ~0ull : ((1ull<<n)-1); }

SWR_INLINE u64 ubfm_(u64 src, u32 immr, u32 imms, u32 ds){
  if(imms>=immr) return (src>>immr)&bmask(imms-immr+1);
  return (src&bmask(imms+1))<<(ds-immr); }

SWR_INLINE u64 sbfm_(u64 src, u32 immr, u32 imms, u32 ds){
  u64 r; u32 top;
  if(imms>=immr){ r=(src>>immr)&bmask(imms-immr+1); top=imms-immr; }
  else { r=(src&bmask(imms+1))<<(ds-immr); top=ds-immr+imms; }
  if((r>>top)&1) r|=~bmask(top+1);
  return ds==32? (u32)r : r; }

SWR_INLINE u64 bfm_(u64 dst, u64 src, u32 immr, u32 imms, u32 ds){
  u64 r;
  if(imms>=immr){ u32 w=imms-immr+1; u64 m=bmask(w); r=(dst&~m)|((src>>immr)&m); }
  else { u32 w=imms+1, p=ds-immr; u64 m=bmask(w)<<p; r=(dst&~m)|((src<<p)&m); }
  return ds==32? (u32)r : r; }

u64 swr_decode_bitmask(u32 N, u32 imms, u32 immr, u32 ds);   /* cpu_helpers.c */

/* ---- CRC32 ---- */
u32 swr_crc32(u32 acc, u64 val, int bytes, int castagnoli);

/* ---- fp (cpu_helpers.c) ---- */
f32 fp_max32(f32,f32); f32 fp_min32(f32,f32); f64 fp_max64(f64,f64); f64 fp_min64(f64,f64);
f32 fp_maxnm32(f32,f32); f32 fp_minnm32(f32,f32); f64 fp_maxnm64(f64,f64); f64 fp_minnm64(f64,f64);
i64 fcvt_s64(f64 x, int rm); u64 fcvt_u64(f64 x, int rm); i32 fcvt_s32(f64 x, int rm); u32 fcvt_u32(f64 x, int rm);
f64 fp_round(f64 x, int rm); f32 fp_round32(f32 x, int rm);
u16 f32_to_f16(f32 x); f32 f16_to_f32(u16 h); u16 f64_to_f16(f64 x);
f32 fp_recpe32(f32 x); f32 fp_rsqrte32(f32 x); f64 fp_recpe64(f64 x); f64 fp_rsqrte64(f64 x);
/* swr_simd's floating point lanes for the inline AdvSIMD forms (cpu_helpers.c) */
f32 swr_fop2_32(int sel, f32 a, f32 b); f64 swr_fop2_64(int sel, f64 a, f64 b); u32 swr_fcmz_32(int k, f32 a); u64 swr_fcmz_64(int k, f64 a);
u32 swr_fcvt_32(f32 a, int rm, int uns); u64 swr_fcvt_64(f64 x, int rm, int uns); f32 swr_frecpe_32(f32 a); f32 swr_frsqrte_32(f32 a);
f32 fp_recps32(f32 a, f32 b); f32 fp_rsqrts32(f32 a, f32 b); f64 fp_recps64(f64 a, f64 b); f64 fp_rsqrts64(f64 a, f64 b);
u32 urecpe32(u32 x); u32 ursqrte32(u32 x);
f32 fp_mulx32(f32 a, f32 b); f64 fp_mulx64(f64 a, f64 b);
void fp_cmp32(CPU* c, f32 a, f32 b); void fp_cmp64(CPU* c, f64 a, f64 b);
f32 fp_sqrt32(f32 x); f64 fp_sqrt64(f64 x);
f32 fp_fma32(f32 a, f32 b, f32 c); f64 fp_fma64(f64 a, f64 b, f64 c);
f32 fp_nan32(f32 r, f32 a, f32 b); f64 fp_nan64(f64 r, f64 a, f64 b);
f32 fp_abd32(f32 a,f32 b);
/* min / max and the reciprocal steps inline when both operands are plain (normal or zero: no NaN, infinity or denormal), so no
   ARM NaN rule, FZ flush or 0 * inf case applies; anything else goes to the out-of-line function, which gives the same result for
   plain operands (tests/a64/simd_inline_diff.py, tests/test_fp_inline.c). fop2_ was the runtime's hottest function in gameplay */
/* the bits through an empty asm: otherwise clang turns "the magnitude is 0" into a float compare with 0, which under DAZ is true
   for a denormal too (tests/test_fp_inline.c fz caught it). Plain: magnitude 0, or at least the smallest normal and finite */
static inline int fp_plain32_(f32 x){ u32 b; memcpy(&b,&x,4); __asm__("" : "+r"(b)); u32 m=b&0x7FFFFFFFu; return m-1u>=0x007FFFFFu && m<0x7F800000u; }
static inline int fp_plain64_(f64 x){ u64 b; memcpy(&b,&x,8); __asm__("" : "+r"(b)); u64 m=b&0x7FFFFFFFFFFFFFFFull; return m-1u>=0x000FFFFFFFFFFFFFull && m<0x7FF0000000000000ull; }
/* equal operands: the bits ANDed (max: +0 over -0) or ORed (min: -0 over +0); equal non-zero values have equal bits */
#define FPI_MINMAX_(N,U,a,b,gt,join) ({ f##N a_=(a), b_=(b); f##N r_; if(a_ gt b_) r_=a_; else if(b_ gt a_) r_=b_; \
  else { U x_,y_; memcpy(&x_,&a_,sizeof x_); memcpy(&y_,&b_,sizeof y_); x_=x_ join y_; memcpy(&r_,&x_,sizeof r_); } r_; })
static inline f32 fpi_max32(f32 a,f32 b){ return fp_plain32_(a)&&fp_plain32_(b)? FPI_MINMAX_(32,u32,a,b,>,&) : fp_max32(a,b); }
static inline f32 fpi_min32(f32 a,f32 b){ return fp_plain32_(a)&&fp_plain32_(b)? FPI_MINMAX_(32,u32,a,b,<,|) : fp_min32(a,b); }
static inline f32 fpi_maxnm32(f32 a,f32 b){ return fp_plain32_(a)&&fp_plain32_(b)? FPI_MINMAX_(32,u32,a,b,>,&) : fp_maxnm32(a,b); }
static inline f32 fpi_minnm32(f32 a,f32 b){ return fp_plain32_(a)&&fp_plain32_(b)? FPI_MINMAX_(32,u32,a,b,<,|) : fp_minnm32(a,b); }
static inline f64 fpi_max64(f64 a,f64 b){ return fp_plain64_(a)&&fp_plain64_(b)? FPI_MINMAX_(64,u64,a,b,>,&) : fp_max64(a,b); }
static inline f64 fpi_min64(f64 a,f64 b){ return fp_plain64_(a)&&fp_plain64_(b)? FPI_MINMAX_(64,u64,a,b,<,|) : fp_min64(a,b); }
static inline f64 fpi_maxnm64(f64 a,f64 b){ return fp_plain64_(a)&&fp_plain64_(b)? FPI_MINMAX_(64,u64,a,b,>,&) : fp_maxnm64(a,b); }
static inline f64 fpi_minnm64(f64 a,f64 b){ return fp_plain64_(a)&&fp_plain64_(b)? FPI_MINMAX_(64,u64,a,b,<,|) : fp_minnm64(a,b); }
/* swr_fop2_*: sel 4-7 max / min / maxnm / minnm, 8 FABD, 10 FRECPS, 11 FRSQRTS inline as cpu_helpers.c computes them */
static inline f32 swr_fop2i_32(int sel, f32 a, f32 b){
  if(fp_plain32_(a) && fp_plain32_(b)) switch(sel){
    case 4: case 6: return FPI_MINMAX_(32,u32,a,b,>,&);
    case 5: case 7: return FPI_MINMAX_(32,u32,a,b,<,|);
    case 8: return (f32)__builtin_fabs((f64)a-(f64)b);
    case 10: return (f32)(2.0-(f64)a*(f64)b);
    case 11: return (f32)((3.0-(f64)a*(f64)b)*0.5);
  }
  return swr_fop2_32(sel,a,b); }
static inline f64 swr_fop2i_64(int sel, f64 a, f64 b){
  if(fp_plain64_(a) && fp_plain64_(b)) switch(sel){
    case 4: case 6: return FPI_MINMAX_(64,u64,a,b,>,&);
    case 5: case 7: return FPI_MINMAX_(64,u64,a,b,<,|);
    case 8: return __builtin_fabs(a-b);
    case 10: return fp_fma64(-a,b,2.0);
    case 11: return fp_fma64(-a,b,3.0)/2.0;
  }
  return swr_fop2_64(sel,a,b); }
f32 fp_frintx32(f32 x); f64 fp_frintx64(f64 x);
/* rm: 0 RNE, 1 +inf, 2 -inf, 3 zero, 4 RNA, 5 use FPCR */

/* ---- saturation ---- */
SWR_INLINE i64 sat_s(i64 v, int bits){ i64 mx=(bits==64)? 0x7FFFFFFFFFFFFFFFll : ((1ll<<(bits-1))-1), mn=-mx-1; return v>mx?mx: v<mn?mn: v; }

SWR_INLINE u64 sat_u(i64 v, int bits){ u64 mx=bits==64? ~0ull : ((1ull<<bits)-1); return v<0? 0 : (u64)v>mx? mx : (u64)v; }

/* ---- vector ops, the big/rare ones live in cpu_helpers.c ---- */
void v_tbl(CPU* c, u32 d, u32 n, u32 len, u32 m, int q, int tbx);
void v_aes(V128* d, const V128* k, int dec);
void v_aesmc(V128* d, const V128* s, int inv);
void v_sha1(CPU* c, u32 op, u32 d, u32 n, u32 m);
void v_sha256(CPU* c, u32 op, u32 d, u32 n, u32 m);
void v_pmull(V128* d, const V128* a, const V128* b, int size, int hi);
u64 v_expand_imm(u32 op, u32 cmode, u32 imm8);

SWR_INLINE void dc_zva(u8* M, u64 a){ memset(MP(a&~63ull),0,64); }

/* ---- LDXR/STXR: value-based monitor using CAS ---- */
#if defined(__TINYC__)
u32 swr_cas64(u64* p, u64 o, u64 n); u32 swr_cas32(u32* p, u32 o, u32 n);
u32 swr_cas16(u16* p, u16 o, u16 n); u32 swr_cas8(u8* p, u8 o, u8 n);
u32 swr_cas128(u64* p, u64 o0, u64 o1, u64 n0, u64 n1);
#define SWR_FENCE() swr_fence()
void swr_fence(void);
#else
SWR_INLINE u32 swr_cas64(u64* p, u64 o, u64 n){ return __atomic_compare_exchange_n(p,&o,n,0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST); }

SWR_INLINE u32 swr_cas32(u32* p, u32 o, u32 n){ return __atomic_compare_exchange_n(p,&o,n,0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST); }

SWR_INLINE u32 swr_cas16(u16* p, u16 o, u16 n){ return __atomic_compare_exchange_n(p,&o,n,0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST); }

SWR_INLINE u32 swr_cas8(u8* p, u8 o, u8 n){ return __atomic_compare_exchange_n(p,&o,n,0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST); }

u32 swr_cas128(u64* p, u64 o0, u64 o1, u64 n0, u64 n1);
#define SWR_FENCE() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif
/* LDAR/STLR and DMB LD. a volatile access only orders against other volatile accesses, the compiler could still
   move plain loads above an LDAR or stores below an STLR, and arm64 hosts need real acquire/release instructions.
   tcc doesn't reorder anything */
#if defined(__TINYC__)
#define LDAR_(T,a)   (*(volatile T*)MP(a))
#define STLR_(T,a,v) do{ *(volatile T*)MP(a)=(T)(v); SWR_FENCE(); }while(0)
#define DMB_LD()     do{}while(0)
#else
#define LDAR_(T,a)   __atomic_load_n((T*)MP(a),__ATOMIC_SEQ_CST)
#define STLR_(T,a,v) __atomic_store_n((T*)MP(a),(T)(v),__ATOMIC_SEQ_CST)
#define DMB_LD()     __atomic_thread_fence(__ATOMIC_ACQUIRE)
#endif
SWR_INLINE u64 ldx(CPU* c, u8* M, u64 a, u32 sz){
  u64 v; switch(sz){ case 0: v=RD8(a); break; case 1: v=RD16(a); break; case 2: v=RD32(a); break; default: v=RD64(a); }
  c->excl_addr=a; c->excl_val=v; c->excl_size=sz; c->excl_on=1; return v; }

SWR_INLINE u32 stx(CPU* c, u8* M, u64 a, u32 sz, u64 v){
  u32 ok=0;
  if(c->excl_on && c->excl_addr==a && c->excl_size==sz){
    switch(sz){ case 0: ok=swr_cas8((u8*)MP(a),(u8)c->excl_val,(u8)v); break; case 1: ok=swr_cas16((u16*)MP(a),(u16)c->excl_val,(u16)v); break;
      case 2: ok=swr_cas32((u32*)MP(a),(u32)c->excl_val,(u32)v); break; default: ok=swr_cas64((u64*)MP(a),c->excl_val,v); }
  }
  c->excl_on=0; return ok?0:1; }

/* LSE atomics (a64.py LSE, CAS, CASP), on the swr_cas* compare-and-swaps so tcc builds them too. op: 0 add, 1 clear
   (and not), 2 eor, 3 set (or), 4 signed max, 5 signed min, 6 unsigned max, 7 unsigned min, 8 swap. The old value
   comes back, zero-extended */
SWR_INLINE u64 swr_lse_new(u32 sz, u32 op, u64 o, u64 v){
  u32 sh=64-(8u<<sz); i64 so=(i64)(o<<sh)>>sh, sv=(i64)(v<<sh)>>sh;   /* sign-extended for the signed ones */
  switch(op){ case 0: return o+v; case 1: return o&~v; case 2: return o^v; case 3: return o|v;
    case 4: return so>sv? o : v; case 5: return so<sv? o : v; case 6: return o>v? o : v; case 7: return o<v? o : v; }
  return v; }
SWR_INLINE u64 swr_ld_sz(u8* M, u64 a, u32 sz){
  switch(sz){ case 0: return *(volatile u8*)MP(a); case 1: return *(volatile u16*)MP(a); case 2: return *(volatile u32*)MP(a); }
  return *(volatile u64*)MP(a); }
SWR_INLINE u32 swr_cas_sz(u8* M, u64 a, u32 sz, u64 o, u64 n){
  switch(sz){ case 0: return swr_cas8((u8*)MP(a),(u8)o,(u8)n); case 1: return swr_cas16((u16*)MP(a),(u16)o,(u16)n);
    case 2: return swr_cas32((u32*)MP(a),(u32)o,(u32)n); }
  return swr_cas64((u64*)MP(a),o,n); }
SWR_INLINE u64 swr_lse(u8* M, u64 a, u32 sz, u32 op, u64 v){
  u64 m= sz==3? ~0ull : (1ull<<(8u<<sz))-1; v&=m;
  for(;;){ u64 o=swr_ld_sz(M,a,sz); if(swr_cas_sz(M,a,sz,o,swr_lse_new(sz,op,o,v)&m)) return o; } }
/* CAS: memory gets n when it holds e; the old value comes back either way */
SWR_INLINE u64 swr_casv(u8* M, u64 a, u32 sz, u64 e, u64 n){
  u64 m= sz==3? ~0ull : (1ull<<(8u<<sz))-1; e&=m;
  for(;;){ u64 o=swr_ld_sz(M,a,sz); if(o!=e) return o; if(swr_cas_sz(M,a,sz,o,n&m)) return o; } }
/* CASP: a pair of 32-bit (sz 2) or 64-bit (sz 3) words; e0/e1 get the old pair */
SWR_INLINE void swr_casp(u8* M, u64 a, u32 sz, u64* e0, u64* e1, u64 n0, u64 n1){
  if(sz==2){ u64 e=(u32)*e0|((u64)(u32)*e1<<32), o=swr_casv(M,a,3,e,(u32)n0|((u64)(u32)n1<<32)); *e0=(u32)o; *e1=o>>32; return; }
  for(;;){ u64 o0=*(volatile u64*)MP(a), o1=*(volatile u64*)MP(a+8);
    if(o0!=*e0 || o1!=*e1){ *e0=o0; *e1=o1; return; }
    if(swr_cas128((u64*)MP(a),o0,o1,n0,n1)) return; } }

SWR_INLINE void ldxp(CPU* c, u8* M, u64 a, u32 sz, u64* v1, u64* v2){
  if(sz==2){ u64 t=RD64(a); *v1=(u32)t; *v2=t>>32; c->excl_val=t; c->excl_val2=0; }
  else { *v1=RD64(a); *v2=RD64(a+8); c->excl_val=*v1; c->excl_val2=*v2; }
  c->excl_addr=a; c->excl_size=sz|0x10; c->excl_on=1; }

SWR_INLINE u32 stxp(CPU* c, u8* M, u64 a, u32 sz, u64 v1, u64 v2){
  u32 ok=0;
  if(c->excl_on && c->excl_addr==a && c->excl_size==(sz|0x10)){
    if(sz==2) ok=swr_cas64((u64*)MP(a),c->excl_val,(u32)v1|((u64)v2<<32));
    else ok=swr_cas128((u64*)MP(a),c->excl_val,c->excl_val2,v1,v2);
  }
  c->excl_on=0; return ok?0:1; }

u64 swr_mrs(CPU* c, u32 sysreg);
void swr_msr(CPU* c, u32 sysreg, u64 v);

/* ---- codegen macros ---- */
#define RX(n) ((n)==31? (u64)0 : c->x[n])
#define SETX(n,e) do{ u64 t__=(e); if((n)!=31) c->x[n]=t__; }while(0)
#define SETS(D_,E_)  do{ f32 t__=(E_); V128* p__=&c->v[D_]; p__->d[0]=0; p__->d[1]=0; p__->f[0]=t__; }while(0)
#define SETD(D_,E_)  do{ f64 t__=(E_); V128* p__=&c->v[D_]; p__->d[1]=0; p__->df[0]=t__; }while(0)
#define SETSB(D_,E_) do{ u32 t__=(u32)(E_); V128* p__=&c->v[D_]; p__->d[1]=0; p__->d[0]=t__; }while(0)
#define SETDB(D_,E_) do{ u64 t__=(u64)(E_); V128* p__=&c->v[D_]; p__->d[1]=0; p__->d[0]=t__; }while(0)
#define SETH(D_,E_)  do{ u16 t__=(u16)(E_); V128* p__=&c->v[D_]; p__->d[1]=0; p__->d[0]=t__; }while(0)
#define SETHB(d,e) SETH(d,e)
#define FPRM ((int)((c->fpcr>>22)&3))
#if defined(__TINYC__)
#define CBAR() do{}while(0)
#else
#define CBAR() __asm__ __volatile__("":::"memory")
#endif
#define YIELD() do{}while(0)
/* FNMUL / FNMADD / FNMSUB / FMSUB negate as FPNeg does: a NaN's sign flips too. TCC compiles -x so that it doesn't */
#if defined(__TINYC__)
static inline f32 fneg32_(f32 x){ u32 u; memcpy(&u,&x,4); u^=0x80000000u; memcpy(&x,&u,4); return x; }
static inline f64 fneg64_(f64 x){ u64 u; memcpy(&u,&x,8); u^=1ull<<63; memcpy(&x,&u,8); return x; }
#define FNEG32(x) fneg32_(x)
#define FNEG64(x) fneg64_(x)
#else
#define FNEG32(x) (-(x))
#define FNEG64(x) (-(x))
#endif
/* ARM's NaN for an inline AdvSIMD lane result that came out NaN (cpu_helpers.c swr_fnan*); res is evaluated once */
f32 swr_fnan2_32(f32 a, f32 b); f64 swr_fnan2_64(f64 a, f64 b); f32 swr_fnan3_32(f32 d, f32 a, f32 b); f64 swr_fnan3_64(f64 d, f64 a, f64 b);
#define FNAN2_32(res,x,y) ({ f32 r_=(res); r_!=r_? swr_fnan2_32((x),(y)) : r_; })
#define FNAN2_64(res,x,y) ({ f64 r_=(res); r_!=r_? swr_fnan2_64((x),(y)) : r_; })
#define FNAN3_32(res,d,x,y) ({ f32 r_=(res); r_!=r_? swr_fnan3_32((d),(x),(y)) : r_; })
#define FNAN3_64(res,d,x,y) ({ f64 r_=(res); r_!=r_? swr_fnan3_64((d),(x),(y)) : r_; })
#if defined(__FMA__) && !defined(__TINYC__)
#define FMLA32(d,a,b) __builtin_fmaf((a),(b),(d))
#define FMLA64(d,a,b) __builtin_fma((a),(b),(d))
#else
#define FMLA32(d,a,b) ((f32)((f64)(a)*(f64)(b)+(f64)(d)))
#if defined(__x86_64__) || (!defined(__TINYC__) && defined(__i386__))
#define FMLA64(d,a,b) fp_fma64((a),(b),(d))   /* fused when the cpu has FMA (picked at run time, cpu_helpers.c) */
#else
#define FMLA64(d,a,b) ((d)+(a)*(b))
#endif
#endif
/* Whole 128 bit AdvSIMD values for the inline templates (a64.py): GCC / clang vector types, so that a lane shuffle, a shift
   or a widening is one SSE / AVX instruction instead of a load and a store per lane. VGET reads a register as a vector,
   VPUT writes one (both 16 byte moves), VZHI clears the top 64 bits (the 64 bit forms). The V128 layout is unchanged:
   lane i of a vector is lane i of the union */
#if !defined(__TINYC__)
typedef u8  vu8  __attribute__((vector_size(16))); typedef i8  vi8  __attribute__((vector_size(16)));
typedef u16 vu16 __attribute__((vector_size(16))); typedef i16 vi16 __attribute__((vector_size(16)));
typedef u32 vu32 __attribute__((vector_size(16))); typedef i32 vi32 __attribute__((vector_size(16)));
typedef u64 vu64 __attribute__((vector_size(16))); typedef i64 vi64 __attribute__((vector_size(16)));
typedef u8  vu8h  __attribute__((vector_size(8))); typedef i8  vi8h  __attribute__((vector_size(8)));    /* 64 bit halves */
typedef u16 vu16h __attribute__((vector_size(8))); typedef i16 vi16h __attribute__((vector_size(8)));
typedef u32 vu32h __attribute__((vector_size(8))); typedef i32 vi32h __attribute__((vector_size(8)));
#define VGET(T,n) ({ T v__; memcpy(&v__,&c->v[n],16); v__; })
#define VPUT(n,x) do{ __typeof__(x) v__=(x); memcpy(&c->v[n],&v__,16); }while(0)
#define VZHI(x) ((__typeof__(x))__builtin_shufflevector((vu64)(x),(vu64){0,0},0,2))
#endif

/* Packed FMLA/FMLS and FMUL on single / double lanes, vector and by element (a64.py). One host vector op; when an active lane comes
   out NaN, ARM's NaN rules (FNAN2_* / FNAN3_*) lane by lane out of line, on the same operands, so the common path keeps everything
   in registers. FMLA32 / FMLA64 decide fused or not, as swr_simd's fmla_ does (fused when the build has FMA, the console's case).
   Two-lane forms (q=0) clear the upper half and do not operate on its lanes (0 * 0 + 0 there in the FMA path, 0 * 1 for FMUL by element: never NaN, never a denormal) */
#if defined(__SSE2__) && !defined(__TINYC__)
/* z + a*b (a already negated for FMLS, FPNeg flips a NaN's sign too) */
__attribute__((noinline, cold)) static void v_fmla32_nan_(CPU* c, unsigned d, __m128 value, __m128 z, __m128 a, __m128 b, int q){
  V128 r, zz, aa, bb; memcpy(&r, &value, 16); memcpy(&zz, &z, 16); memcpy(&aa, &a, 16); memcpy(&bb, &b, 16);
  for(int lane=0; lane<(q ? 4 : 2); ++lane) r.f[lane] = FNAN3_32(r.f[lane], zz.f[lane], aa.f[lane], bb.f[lane]);
  if(!q) r.d[1] = 0;
  c->v[d] = r;
}
SWR_INLINE void v_fmla32x(CPU* c, unsigned d, __m128 z, __m128 a, __m128 b, int q){
  __m128 value;
#if defined(__FMA__)
  if(!q){
    __m128 zero = _mm_setzero_ps();
    a = _mm_movelh_ps(a, zero); b = _mm_movelh_ps(b, zero); z = _mm_movelh_ps(z, zero);
  }
  value = _mm_fmadd_ps(a, b, z);
#else
  __m128d low = _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b)), _mm_cvtps_pd(z));
  value = _mm_cvtpd_ps(low);
  if(q){
    __m128d high = _mm_add_pd(_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a, a)),
                                        _mm_cvtps_pd(_mm_movehl_ps(b, b))),
                            _mm_cvtps_pd(_mm_movehl_ps(z, z)));
    value = _mm_movelh_ps(value, _mm_cvtpd_ps(high));
  }
#endif
  if(UNLIKELY(_mm_movemask_ps(_mm_cmpunord_ps(value, value)) & (q ? 15 : 3))){ v_fmla32_nan_(c, d, value, z, a, b, q); return; }
  memcpy(&c->v[d], &value, 16);
}
SWR_INLINE __m128 v_ld32_(CPU* c, unsigned n){ __m128 x; memcpy(&x, &c->v[n], 16); return x; }
SWR_INLINE __m128d v_ld64_(CPU* c, unsigned n){ __m128d x; memcpy(&x, &c->v[n], 16); return x; }
SWR_INLINE __m128 v_neg32_(__m128 x){ return _mm_xor_ps(x, _mm_castsi128_ps(_mm_set1_epi32((i32)0x80000000u))); }
SWR_INLINE __m128d v_neg64_(__m128d x){ return _mm_xor_pd(x, _mm_castsi128_pd(_mm_set1_epi64x((i64)0x8000000000000000ull))); }
/* FMLA / FMLS (vector) */
SWR_INLINE void v_fmla32(CPU* c, unsigned d, unsigned n, unsigned m, int q, int subtract){
  __m128 a = v_ld32_(c, n), b = v_ld32_(c, m), z = v_ld32_(c, d);
  v_fmla32x(c, d, z, subtract ? v_neg32_(a) : a, b, q);
}
/* FMLA / FMLS (by element): lane idx of m in every lane */
SWR_INLINE void v_fmla32e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int q, int subtract){
  __m128 a = v_ld32_(c, n), z = v_ld32_(c, d), b = _mm_set1_ps(c->v[m].f[idx]);
  v_fmla32x(c, d, z, subtract ? v_neg32_(a) : a, b, q);
}
__attribute__((noinline, cold)) static void v_fmul32_nan_(CPU* c, unsigned d, __m128 value, __m128 a, __m128 b, int q){
  V128 r, aa, bb; memcpy(&r, &value, 16); memcpy(&aa, &a, 16); memcpy(&bb, &b, 16);
  for(int lane=0; lane<(q ? 4 : 2); ++lane) r.f[lane] = FNAN2_32(r.f[lane], aa.f[lane], bb.f[lane]);
  if(!q) r.d[1] = 0;
  c->v[d] = r;
}
/* FMUL (by element) */
SWR_INLINE void v_fmul32e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int q){
  __m128 a = v_ld32_(c, n), b = _mm_set1_ps(c->v[m].f[idx]);
  if(!q){ a = _mm_movelh_ps(a, _mm_setzero_ps()); b = _mm_movelh_ps(b, _mm_set1_ps(1.0f)); }
  __m128 value = _mm_mul_ps(a, b);
  if(!q) value = _mm_movelh_ps(value, _mm_setzero_ps());
  if(UNLIKELY(_mm_movemask_ps(_mm_cmpunord_ps(value, value)))){ v_fmul32_nan_(c, d, value, a, b, q); return; }
  memcpy(&c->v[d], &value, 16);
}
#if defined(__FMA__)
__attribute__((noinline, cold)) static void v_fmla64_nan_(CPU* c, unsigned d, __m128d value, __m128d z, __m128d a, __m128d b){
  V128 r, zz, aa, bb; memcpy(&r, &value, 16); memcpy(&zz, &z, 16); memcpy(&aa, &a, 16); memcpy(&bb, &b, 16);
  for(int lane=0; lane<2; ++lane) r.df[lane] = FNAN3_64(r.df[lane], zz.df[lane], aa.df[lane], bb.df[lane]);
  c->v[d] = r;
}
SWR_INLINE void v_fmla64x(CPU* c, unsigned d, __m128d z, __m128d a, __m128d b){   /* two lanes, Q=1 only (a64.py) */
  __m128d value = _mm_fmadd_pd(a, b, z);
  if(UNLIKELY(_mm_movemask_pd(_mm_cmpunord_pd(value, value)))){ v_fmla64_nan_(c, d, value, z, a, b); return; }
  memcpy(&c->v[d], &value, 16);
}
SWR_INLINE void v_fmla64(CPU* c, unsigned d, unsigned n, unsigned m, int subtract){
  __m128d a = v_ld64_(c, n);
  v_fmla64x(c, d, v_ld64_(c, d), subtract ? v_neg64_(a) : a, v_ld64_(c, m));
}
SWR_INLINE void v_fmla64e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int subtract){
  __m128d a = v_ld64_(c, n);
  v_fmla64x(c, d, v_ld64_(c, d), subtract ? v_neg64_(a) : a, _mm_set1_pd(c->v[m].df[idx]));
}
#endif
#endif
/* without SSE (or without FMA for the double lanes): lane by lane, FMLA32 / FMLA64 as swr_simd rounds them */
#if !(defined(__SSE2__) && !defined(__TINYC__))
SWR_INLINE void v_fmla32e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int q, int subtract){
  V128 addend = c->v[d], left = c->v[n], result = {{0}}; f32 e = c->v[m].f[idx];
  for(int lane=0; lane<(q ? 4 : 2); ++lane){
    f32 x = subtract ? FNEG32(left.f[lane]) : left.f[lane];
    result.f[lane] = FNAN3_32(FMLA32(addend.f[lane], x, e), addend.f[lane], x, e);
  }
  c->v[d] = result;
}
SWR_INLINE void v_fmla32(CPU* c, unsigned d, unsigned n, unsigned m, int q, int subtract){
  V128 addend = c->v[d], left = c->v[n], right = c->v[m], result = {{0}};
  for(int lane=0; lane<(q ? 4 : 2); ++lane){
    f32 x = subtract ? FNEG32(left.f[lane]) : left.f[lane];
    result.f[lane] = FNAN3_32(FMLA32(addend.f[lane], x, right.f[lane]), addend.f[lane], x, right.f[lane]);
  }
  c->v[d] = result;
}
SWR_INLINE void v_fmul32e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int q){
  V128 left = c->v[n], result = {{0}}; f32 e = c->v[m].f[idx];
  for(int lane=0; lane<(q ? 4 : 2); ++lane){ f32 x = left.f[lane]; result.f[lane] = FNAN2_32(x*e, x, e); }
  c->v[d] = result;
}
#endif
#if !(defined(__SSE2__) && defined(__FMA__) && !defined(__TINYC__))
SWR_INLINE void v_fmla64e(CPU* c, unsigned d, unsigned n, unsigned m, unsigned idx, int subtract){
  V128 addend = c->v[d], left = c->v[n], result; f64 e = c->v[m].df[idx];
  for(int lane=0; lane<2; ++lane){
    f64 x = subtract ? FNEG64(left.df[lane]) : left.df[lane];
    result.df[lane] = FNAN3_64(FMLA64(addend.df[lane], x, e), addend.df[lane], x, e);
  }
  c->v[d] = result;
}
SWR_INLINE void v_fmla64(CPU* c, unsigned d, unsigned n, unsigned m, int subtract){
  V128 addend = c->v[d], left = c->v[n], right = c->v[m], result;
  for(int lane=0; lane<2; ++lane){
    f64 x = subtract ? FNEG64(left.df[lane]) : left.df[lane];
    result.df[lane] = FNAN3_64(FMLA64(addend.df[lane], x, right.df[lane]), addend.df[lane], x, right.df[lane]);
  }
  c->v[d] = result;
}
#endif

/* FADD / FSUB / FMUL / FDIV (vector) as one host vector op: the lane-by-lane form with a NaN branch on each lane was ~119k lanes of the
   game's code. IEEE gives every host the same result unless it is NaN, and the result is NaN whenever an operand is, so only a NaN in an
   active lane needs ARM's rules (FNAN2_*), lane by lane. Two-lane forms (q=0) clear the upper half and do not operate on it (its bits
   can be anything, and a denormal there would only cost a microcode assist). op: 0 add, 1 sub, 2 mul, 3 div (a64.py) */
#define V_F3_LANE32(i) { f32 x=left.f[i], y=right.f[i]; result.f[i] = FNAN2_32(op==0? x+y : op==1? x-y : op==2? x*y : x/y, x, y); }
#define V_F3_LANE64(i) { f64 x=left.df[i], y=right.df[i]; result.df[i] = FNAN2_64(op==0? x+y : op==1? x-y : op==2? x*y : x/y, x, y); }
SWR_INLINE void v_f3_32(CPU* c, unsigned d, unsigned n, unsigned m, int q, int op){
  V128 left = c->v[n], right = c->v[m], result = {{0}};
#if defined(__SSE2__) && !defined(__TINYC__)
  __m128 a, b, value;
  memcpy(&a, &left, sizeof a); memcpy(&b, &right, sizeof b);
  /* inactive lanes: 0 op 1 (never NaN, never a denormal), cleared after */
  if(!q){ a = _mm_movelh_ps(a, _mm_setzero_ps()); b = _mm_movelh_ps(b, _mm_set1_ps(1.0f)); }
  value = op==0? _mm_add_ps(a, b) : op==1? _mm_sub_ps(a, b) : op==2? _mm_mul_ps(a, b) : _mm_div_ps(a, b);
  if(!q) value = _mm_movelh_ps(value, _mm_setzero_ps());
  if(LIKELY(!_mm_movemask_ps(_mm_cmpunord_ps(value, value)))){ memcpy(&result, &value, sizeof result); c->v[d] = result; return; }
#endif
  V_F3_LANE32(0) V_F3_LANE32(1) if(q){ V_F3_LANE32(2) V_F3_LANE32(3) }
  c->v[d] = result;
}
SWR_INLINE void v_f3_64(CPU* c, unsigned d, unsigned n, unsigned m, int op){   /* two lanes, Q=1 only (a64.py) */
  V128 left = c->v[n], right = c->v[m], result;
#if defined(__SSE2__) && !defined(__TINYC__)
  __m128d a, b, value;
  memcpy(&a, &left, sizeof a); memcpy(&b, &right, sizeof b);
  value = op==0? _mm_add_pd(a, b) : op==1? _mm_sub_pd(a, b) : op==2? _mm_mul_pd(a, b) : _mm_div_pd(a, b);
  if(LIKELY(!_mm_movemask_pd(_mm_cmpunord_pd(value, value)))){ memcpy(&result, &value, sizeof result); c->v[d] = result; return; }
#endif
  V_F3_LANE64(0) V_F3_LANE64(1)
  c->v[d] = result;
}

SWR_INLINE void fcmp_(CPU* c, f64 a, f64 b){
  if(a<b){ c->n=1; c->z=0; c->cf=0; c->vf=0; } else if(a==b){ c->n=0; c->z=1; c->cf=1; c->vf=0; }
  else if(a>b){ c->n=0; c->z=0; c->cf=1; c->vf=0; } else { c->n=0; c->z=0; c->cf=1; c->vf=1; } }

SWR_INLINE void fcmp__f(NZCV* f, f64 a, f64 b){
  if(a<b){ f->n=1; f->z=0; f->cf=0; f->vf=0; } else if(a==b){ f->n=0; f->z=1; f->cf=1; f->vf=0; }
  else if(a>b){ f->n=0; f->z=0; f->cf=1; f->vf=0; } else { f->n=0; f->z=0; f->cf=1; f->vf=1; } }

SWR_INLINE i32 fcvtzs32(f64 x){ if(x!=x) return 0; if(x>=2147483648.0) return 0x7FFFFFFF; if(x<=-2147483649.0) return (i32)0x80000000u; return (i32)x; }

SWR_INLINE u32 fcvtzu32(f64 x){ if(x!=x || x<=-1.0) return 0; if(x>=4294967296.0) return 0xFFFFFFFFu; return (u32)(i64)x; }

SWR_INLINE i64 fcvtzs64(f64 x){ if(x!=x) return 0; if(x>=9223372036854775808.0) return 0x7FFFFFFFFFFFFFFFll; if(x<-9223372036854775808.0) return (i64)0x8000000000000000ull; return (i64)x; }

SWR_INLINE u64 fcvtzu64(f64 x){ return fcvt_u64(x,3); }

SWR_INLINE f64 fp_pow2(int n){ f64 r=1.0; while(n-->0) r*=2.0; return r; }

SWR_INLINE u32 vfp_imm32(u32 i){ u32 b6=(i>>6)&1; u32 e=((b6^1)<<7)|((b6?0x1Fu:0)<<2)|((i>>4)&3); return ((i>>7)<<31)|(e<<23)|((i&15)<<19); }

SWR_INLINE u64 vfp_imm64(u32 i){ u64 b6=(i>>6)&1; u64 e=((b6^1)<<10)|((b6?0xFFull:0)<<2)|((i>>4)&3); return ((u64)(i>>7)<<63)|(e<<52)|((u64)(i&15)<<48); }

int swr_simd(CPU* c, u8* M, u32 w);
#endif
