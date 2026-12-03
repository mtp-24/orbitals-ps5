/* The estimate tables (runtime/fp_est_tables.h) against the ARM ARM formulas they replace: every entry the same.
   Build and run: cc -std=gnu11 -Iruntime tests/test_fp_estimates.c -o /tmp/t && /tmp/t */
#include <stdint.h>
#include <stdio.h>
typedef uint16_t u16; typedef uint32_t u32;
#include "fp_est_tables.h"
static u32 recip_est(u32 a){ a=a*2+1; u32 b=(1u<<19)/a; return (b+1)>>1; }
static u32 rsqrt_est(u32 a){ if(a<256) a=a*2+1; else { a=(a>>1)<<1; a=(a+1)*2; } u32 b=512; while(a*(b+1)*(b+1) < (1u<<28)) b++; return (b+1)>>1; }
int main(void){
  int bad = 0;
  for (u32 a = 128; a < 512; a++) if (k_rsqrt_est[a - 128] != rsqrt_est(a)) { printf("rsqrt_est(%u): table %u, formula %u\n", a, k_rsqrt_est[a - 128], rsqrt_est(a)); bad++; }
  for (u32 a = 256; a < 512; a++) if (k_recip_est[a - 256] != recip_est(a)) { printf("recip_est(%u): table %u, formula %u\n", a, k_recip_est[a - 256], recip_est(a)); bad++; }
  printf("%s: %d of 640 entries differ\n", bad ? "FAIL" : "ok", bad);
  return bad != 0;
}
