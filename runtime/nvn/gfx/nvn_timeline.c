// The wait-chain timeline (nvn_timeline.h)
#include "nvn_timeline.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
uint64_t now_ns(void);
extern char g_exedir[1024];
void logf_(int lvl, const char *fmt, ...);
#define LOG(...) logf_(1, __VA_ARGS__)
typedef struct { uint64_t t, th, a, b, c; uint32_t type; } tl_ev;
enum { TL_CAP = 1 << 19 };   // 48 bytes each: 24 MB; the default ten 4 s windows take about 350,000
volatile int g_tl_state;
static tl_ev *g_ev; static _Atomic uint32_t g_n;
static uint64_t g_t0, g_from, g_every, g_len, g_last;   // ns from the first poll
void nvn_tl_(int type, uint64_t a, uint64_t b, uint64_t c) {
    uint32_t i = atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
    if (i >= TL_CAP) return;
    tl_ev *e = &g_ev[i];
    e->t = now_ns(); e->th = (uint64_t)(uintptr_t)pthread_self(); e->a = a; e->b = b; e->c = c;
    atomic_store_explicit((_Atomic uint32_t *)&e->type, (uint32_t)type, memory_order_release);   // written last: the dump skips an event still being filled
}
void nvn_tl_poll(void) {   // the translation thread, once per op: opens and closes the windows, writes the file after the last
    static int init;
    if (g_tl_state == 3) return;
    uint64_t now = now_ns();
    if (!init) {
        init = 1; const char *e = getenv("NXRT_NVN_TIMELINE");
        if (!e || atoi(e) <= 0) { g_tl_state = 3; return; }
        g_ev = calloc(TL_CAP, sizeof *g_ev); if (!g_ev) { g_tl_state = 3; return; }
        const char *f = getenv("NXRT_NVN_TIMELINE_FROM_S"), *v = getenv("NXRT_NVN_TIMELINE_EVERY_S"), *l = getenv("NXRT_NVN_TIMELINE_LEN_S"), *n = getenv("NXRT_NVN_TIMELINE_UNTIL_S");
        g_t0 = now; g_from = (f ? strtoull(f, NULL, 10) : 100) * 1000000000ull; g_every = (v ? strtoull(v, NULL, 10) : 20) * 1000000000ull;
        g_len = (l ? strtoull(l, NULL, 10) : 4) * 1000000000ull; g_last = (n ? strtoull(n, NULL, 10) : 300) * 1000000000ull;
        if (!g_every) g_every = 1;
        LOG("[nvn] timeline: %llu s windows every %llu s from %llu s to %llu s (NXRT_NVN_TIMELINE)\n", (unsigned long long)(g_len / 1000000000ull),
            (unsigned long long)(g_every / 1000000000ull), (unsigned long long)(g_from / 1000000000ull), (unsigned long long)(g_last / 1000000000ull));
        g_tl_state = 2;
    }
    uint64_t t = now - g_t0;
    if (t < g_last && atomic_load(&g_n) < TL_CAP) { g_tl_state = t >= g_from && (t - g_from) % g_every < g_len ? 1 : 2; return; }
    g_tl_state = 2;
    uint64_t wait0 = now_ns(); while (now_ns() - wait0 < 50000000ull) {}   // events begun just before the close finish filling (50 ms)
    char p[1100]; snprintf(p, sizeof p, "%stimeline.txt", g_exedir);
    FILE *o = fopen(p, "w"); uint32_t n = atomic_load(&g_n); if (n > TL_CAP) n = TL_CAP; uint32_t kept = 0;
    if (o) {
        fprintf(o, "# t_ns type thread a b c (nvn_timeline.h); t from the first translation op\n");
        for (uint32_t i = 0; i < n; i++) { const tl_ev *e = &g_ev[i]; uint32_t ty = atomic_load_explicit((_Atomic uint32_t *)&e->type, memory_order_acquire); if (!ty) continue;
            fprintf(o, "%llu %u %llx %llx %llx %llx\n", (unsigned long long)(e->t - g_t0), ty, (unsigned long long)e->th, (unsigned long long)e->a, (unsigned long long)e->b, (unsigned long long)e->c); kept++; }
        fclose(o);
    }
    LOG("[nvn] timeline: %u events written to %s%s\n", kept, p, o ? "" : " (could not open it)");
    g_tl_state = 3;
}
