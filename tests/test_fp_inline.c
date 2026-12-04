/* cpu.h's inline min / max (fpi_*) against cpu_helpers.c's fp_* for every pair of special values and random bits, bit for bit.
   Run as x86-64 with and without flush to zero (the game sets FPCR.FZ in gameplay, MXCSR FTZ+DAZ on the console):
     cc -arch x86_64 -march=znver2 -O2 -w -I runtime tests/test_fp_inline.c runtime/cpu_helpers.c -lm -o t && ./t && ./t fz
   (the AdvSIMD forms, swr_fop2i_*, are in tests/a64/simd_inline_diff.py) */
#include "cpu.h"
#include <stdio.h>
#include <string.h>

static u64 s_=0x9E3779B97F4A7C15ull; static u64 rnd(void){ s_^=s_<<13; s_^=s_>>7; s_^=s_<<17; return s_; }
static const u32 SP32[]={0,0x80000000u,0x3F800000u,0xBF800000u,0x7F800000u,0xFF800000u,0x7FC00000u,0x7F800001u,0xFFC00001u,
  0x00000001u,0x80000001u,0x007FFFFFu,0x00800000u,0x80800000u,0x7F7FFFFFu,0x40400000u};
static const u64 SP64[]={0,0x8000000000000000ull,0x3FF0000000000000ull,0xBFF0000000000000ull,0x7FF0000000000000ull,
  0xFFF0000000000000ull,0x7FF8000000000000ull,0x7FF0000000000001ull,0xFFF8000000000001ull,1,0x8000000000000001ull,
  0x000FFFFFFFFFFFFFull,0x0010000000000000ull,0x7FEFFFFFFFFFFFFFull,0x4008000000000000ull};

static int bad;
static void c32(u32 x, u32 y){ f32 a,b; memcpy(&a,&x,4); memcpy(&b,&y,4);
  f32 r[4]={fpi_max32(a,b),fpi_min32(a,b),fpi_maxnm32(a,b),fpi_minnm32(a,b)}, e[4]={fp_max32(a,b),fp_min32(a,b),fp_maxnm32(a,b),fp_minnm32(a,b)};
  for(int i=0;i<4;i++) if(memcmp(&r[i],&e[i],4)){ if(bad++<20){ u32 p,q; memcpy(&p,&r[i],4); memcpy(&q,&e[i],4); printf("op %d 32 %08x %08x: inline %08x ref %08x\n",i,x,y,p,q); } } }
static void c64(u64 x, u64 y){ f64 a,b; memcpy(&a,&x,8); memcpy(&b,&y,8);
  f64 r[4]={fpi_max64(a,b),fpi_min64(a,b),fpi_maxnm64(a,b),fpi_minnm64(a,b)}, e[4]={fp_max64(a,b),fp_min64(a,b),fp_maxnm64(a,b),fp_minnm64(a,b)};
  for(int i=0;i<4;i++) if(memcmp(&r[i],&e[i],8)){ if(bad++<20){ u64 p,q; memcpy(&p,&r[i],8); memcpy(&q,&e[i],8); printf("op %d 64 %016llx %016llx: inline %016llx ref %016llx\n",i,(unsigned long long)x,(unsigned long long)y,(unsigned long long)p,(unsigned long long)q); } } }

int main(int argc, char** argv){
#if defined(__x86_64__)
  if(argc>1 && !strcmp(argv[1],"fz")){ unsigned mx; __asm__ __volatile__("stmxcsr %0":"=m"(mx)); mx|=0x8040; __asm__ __volatile__("ldmxcsr %0"::"m"(mx)); }
#else
  (void)argc; (void)argv;
#endif
  int n32=sizeof SP32/sizeof *SP32, n64=sizeof SP64/sizeof *SP64;
  for(int i=0;i<n32;i++) for(int j=0;j<n32;j++) c32(SP32[i],SP32[j]);
  for(int i=0;i<n64;i++) for(int j=0;j<n64;j++) c64(SP64[i],SP64[j]);
  for(int k=0;k<2000000;k++){ u64 x=rnd(), y= k&3? rnd() : x^(rnd()&0x8000000000000001ull);   /* a quarter equal or near-equal */
    c32((u32)x,(u32)y); c64(x,y); }
  printf("fpi_* against fp_*: %s (%d mismatches)\n",bad?"FAIL":"PASS",bad); return bad!=0; }
