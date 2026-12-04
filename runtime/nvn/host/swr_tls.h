/* A thread's own small block without a thread-local. On the console a __thread variable is emulated TLS: each access is a
   call through __emutls_get_address into libkernel's pthread_getspecific, about 70 ns there, and the NVN layer made 137,000 of
   them a frame (the guarded reads' guard, GetCurrentThreadId's cache): a third of the translation thread's time. The block is
   found by the thread's own pthread (%fs:16, the TCB's thread word: it equals pthread_self() there, while %fs:0, the self word on
   FreeBSD, reads 0) in a table read without a lock; it is made on the
   thread's first use and retired by a key destructor when the thread exits. Making a block and every 4096th lookup check the
   key is pthread_self(), and give the table up (every thread back to its thread-local) if it ever is not; a block under the
   thread's own key with another thread id (a thread that ended without its destructor) becomes this thread's.
   Elsewhere the block is a thread-local of its own. */
#pragma once
#include <stdint.h>

typedef struct swr_tls {
    void *key;            /* the thread's pthread (the console), or unused */
    unsigned tid;         /* the kernel's id of the thread (GetCurrentThreadId) */
    void **guard;         /* nvn_guard.h: the guarded read's resume buffer, or 0 */
    unsigned checks;      /* lookups since the last check of key against tid */
    void *vkm_rc;         /* vk_mem.c: this thread's imported-pool range cache (vkm_use), or 0 */
    unsigned char vkr;    /* the replay copy this thread translates with (vk_replay_select.c, NXRT_VK_PARALLEL): 0 to VKR_COPIES - 1 */
} swr_tls;

#ifdef __PS5__
enum { SWR_TLS_SLOTS = 4096 };
extern swr_tls *volatile swr_tls_table[SWR_TLS_SLOTS];
extern volatile int swr_tls_off;   /* 1: %fs:16 was not the thread's pthread: the thread-locals (nvn_host.c) are used */
swr_tls *swr_tls_slow(void *key, int create);
static inline void *swr_tls_key(void) { void *k; __asm__ volatile("mov %%fs:16, %0" : "=r"(k)); return k; }
/* create 0 (the SEGV handler): nothing made, locked or logged; the block holding the thread's guard */
static inline swr_tls *swr_tls_find(int create) {
    void *k = swr_tls_key();
    if (!__atomic_load_n(&swr_tls_off, __ATOMIC_RELAXED) && k) {
        uint32_t h = (uint32_t)((((uintptr_t)k >> 4) * 0x9E3779B97F4A7C15ull) >> 52);
        for (uint32_t i = 0; i < SWR_TLS_SLOTS; i++) {
            swr_tls *e = __atomic_load_n(&swr_tls_table[(h + i) & (SWR_TLS_SLOTS - 1)], __ATOMIC_ACQUIRE);
            if (!e) break;
            if (e == (swr_tls *)(uintptr_t)1) continue;   /* a retired thread's slot (nvn_host.c SWR_TLS_TOMB) */
            if (e->key == k) { if (++e->checks < 4096) return e; break; }   /* the 4096th goes the slow way: it checks */
        }
    }
    return swr_tls_slow(k, create);
}
static inline swr_tls *swr_tls_get(void) { return swr_tls_find(1); }
#else
swr_tls *swr_tls_get(void);
static inline swr_tls *swr_tls_find(int create) { (void)create; return swr_tls_get(); }
#endif
