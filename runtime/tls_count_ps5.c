/* Measurement only (SWR_TLS_COUNT=1 builds, ps5/build_title.py links with --wrap=__emutls_get_address): every emulated
   thread-local access of the title's own code, counted, with the return addresses of the busiest callers */
#include "rt.h"
#include <stdio.h>
#include <stdatomic.h>
void* __real___emutls_get_address(void* control);
static _Atomic unsigned long long g_tls_calls;
static struct { _Atomic unsigned long long ra; _Atomic unsigned n; } g_tls_ra[1024];
void* __wrap___emutls_get_address(void* control){
  atomic_fetch_add_explicit(&g_tls_calls,1,memory_order_relaxed);
  unsigned long long ra=(unsigned long long)(uintptr_t)__builtin_return_address(0);
  unsigned k=(unsigned)((ra>>2)*2654435761u)>>22;
  for(int j=0;j<8;j++){ unsigned s=(k+j)&1023; unsigned long long cur=atomic_load_explicit(&g_tls_ra[s].ra,memory_order_relaxed);
    if(cur==ra || (!cur && atomic_compare_exchange_strong(&g_tls_ra[s].ra,&cur,ra)) || cur==ra){ atomic_fetch_add_explicit(&g_tls_ra[s].n,1,memory_order_relaxed); break; } }
  return __real___emutls_get_address(control);
}
extern char __ehdr_start[];
static void tls_count_report(FILE* f, unsigned long long frames);
__attribute__((constructor)) static void tls_count_register(void){ extern void (*prof_tls_report)(FILE*, unsigned long long); prof_tls_report=tls_count_report; }
static void tls_count_report(FILE* f, unsigned long long frames){
  unsigned long long n=atomic_exchange(&g_tls_calls,0);
  fprintf(f,"\nemulated thread-local accesses of the runtime: %llu in 10 s (%.0f a frame over %llu frames); busiest callers (+offset in the title):\n",
          n,frames? (double)n/frames : 0.0,frames);
  unsigned snap[1024]; unsigned long long ra[1024];
  for(int i=0;i<1024;i++){ snap[i]=atomic_exchange(&g_tls_ra[i].n,0); ra[i]=atomic_load(&g_tls_ra[i].ra); }
  for(int r=0;r<20;r++){ int b=-1; unsigned bn=0; for(int i=0;i<1024;i++) if(snap[i]>bn){ bn=snap[i]; b=i; }
    if(b<0) break; fprintf(f,"  %10u  +%llx\n",bn,(unsigned long long)(ra[b]-(uintptr_t)__ehdr_start)+1); snap[b]=0; }
}
