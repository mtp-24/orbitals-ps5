/* Measurement counters (NXRT_COUNT=1, off by default; read once at start): what the borrowed fixes would act on
   (the guest kernel lock, guest wake-ups, host sleeps, GPU waits). Written in the profile windows (prof_ps5.c). */
#pragma once
#include <stdint.h>
extern int g_cnt_on;
enum { CNT_SLEEP_BINS = 6 };   /* requested: <50 us, <200 us, <1 ms, <5 ms, <20 ms, more */
enum { CNT_LAT_BINS = 7 };     /* wake to running: <10 us, <25, <50, <100, <250, <1000, more */
enum { CNT_T = 256 };          /* per-thread slots: guest id mod CNT_T (two threads 256 ids apart share one: only the attribution) */
typedef struct {
  uint64_t klock, klock_busy, klock_busy_ns;            /* the guest kernel lock: taken, found held, time waited for it */
  uint64_t waits, woken, wake_ns, wake_bin[CNT_LAT_BINS]; /* guest waits that blocked; woken ones, their wake-to-run time */
  /* (with NXRT_WAKE_LATE the wake time is stamped when the wake is made, so wake-to-run also holds the rest of the waker's
     hold; with NXRT_WAIT_SPIN_US a spin's re-lock counts as another lock taken, and found held when it is: compare runs
     with the same switches) */
  uint64_t sleep_n[CNT_SLEEP_BINS], sleep_req[CNT_SLEEP_BINS], sleep_got[CNT_SLEEP_BINS];
  uint64_t gpuw_n, gpuw_ns, gpuw_long, gpuw_long_ns;      /* vkWaitSemaphores/vkWaitForFences; those of 1.5 ms or more */
  /* per guest thread (its id mod CNT_T): the lock waits and wake-ups of the busiest game threads (prof_ps5.c picks them; the
     thread named main sits idle in Orbitals, the game thread is another) */
  uint64_t t_busy[CNT_T], t_busy_ns[CNT_T], t_woken[CNT_T], t_wake_ns[CNT_T];
  /* who wakes whom: a blocked wait ended by a wake, by the waiter (id, the SVC and its return address in the game) and the
     waker (its guest id, 0 for a runtime thread; the SVC it was in and its return address, or the runtime's return address).
     Counted with g_klock held (kernel.c woke_nl); a full table drops new pairs (wk_lost) */
  struct { uint64_t id, lr, wid, wlr; uint32_t svc, wsvc; uint64_t n, blocked_ns, wake_ns; } wk[512];
  uint64_t wk_lost;
} Cnt;
extern Cnt g_cnt;
#define CNT_ADD(f, v) __atomic_fetch_add(&g_cnt.f, (uint64_t)(v), __ATOMIC_RELAXED)
static inline int cnt_sleep_bin(int64_t ns){ return ns<50000? 0 : ns<200000? 1 : ns<1000000? 2 : ns<5000000? 3 : ns<20000000? 4 : 5; }
static inline int cnt_lat_bin(uint64_t ns){ return ns<10000? 0 : ns<25000? 1 : ns<50000? 2 : ns<100000? 3 : ns<250000? 4 : ns<1000000? 5 : 6; }
extern int plat_last_sample_cpu;   /* the CPU the last profiler sample ran on (plat_ps5.c) */
