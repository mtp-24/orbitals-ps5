// The replay's public calls (vk_replay.h), sent to a copy of the replay (vk_replay_inst.h). Copy 0 is the replay as it always was; copies 1 to 3 exist for
// the other translation workers (NXRT_VK_PARALLEL, on by default; NXRT_VK_SPLIT_WAYS of them in all, 4 by default: session ways2, 2026-12-04): each worker thread says which copy it uses
// (swr_tls.vkr), every other thread uses copy 0. Calls that
// carry a submission's work go to the calling thread's copy; settings and per-frame or per-object housekeeping go to every copy in use; the debug
// dumps stay with copy 0, except NXRT_VK_PASSDUMP / NXRT_VK_TEXDUMP: each copy reads them, so with parallel translation (on by
// default) a worker dumps only its own pieces of a split submission, and the DM_CTL passdump / texdump commands (copy 0 only)
// catch only copy 0's share; set NXRT_VK_PARALLEL=0 for whole submissions
#include "vk_replay.h"

#define VKR_DECL(P) \
    int P##init(void); void P##shutdown(void); void P##sub_begin(void); void P##exec(const uint8_t *handle); void P##exec_stop(const void *stop); void P##sub_end(void); \
    void P##queue_activate(uint64_t serial); void P##queue_forget(uint64_t serial); void P##set_origin_lower_left(int on); \
    void P##set_queue_origin_lower_left(int on); void P##set_depth_zero(int on); void P##copy(uint64_t src, uint64_t dst, uint64_t n); \
    void P##fill(uint64_t dst, uint64_t n, uint32_t value); void P##update(uint64_t dst, uint64_t n, const uint8_t *data); \
    int P##fmt_as_ct(int nvn_format, int ct); void P##stats(vkr_stats_t *s); void P##frame(uint64_t frame); void P##gputime_next(void); \
    void P##passdump_next(long n); void P##rawdump(const uint64_t *ser, int n, long frames); void P##texdump_next(void); void P##bview_forget(VkBuffer b);
#define VKR_DECL2(P) \
    void P##state_walk(uint64_t serial, const uint64_t *h, int n, const void *stop); size_t P##state_size(void); void P##state_get(uint64_t serial, void *out); \
    void P##state_put(uint64_t serial, const void *in);
VKR_DECL(vkr0_)
VKR_DECL(vkr1_)
VKR_DECL(vkr2_)
VKR_DECL(vkr3_)
VKR_DECL2(vkr0_)
VKR_DECL2(vkr1_)
VKR_DECL2(vkr2_)
VKR_DECL2(vkr3_)
void vkr1_counts(vkr_counts_t *c); void vkr2_counts(vkr_counts_t *c); void vkr3_counts(vkr_counts_t *c);

// One row per copy: the calls that go to a copy by number
typedef struct {
    int (*init)(void); void (*shutdown)(void); void (*sub_begin)(void); void (*exec)(const uint8_t *); void (*exec_stop)(const void *); void (*sub_end)(void);
    void (*queue_activate)(uint64_t); void (*queue_forget)(uint64_t); void (*set_origin_lower_left)(int); void (*set_queue_origin_lower_left)(int);
    void (*set_depth_zero)(int); void (*copy)(uint64_t, uint64_t, uint64_t); void (*fill)(uint64_t, uint64_t, uint32_t); void (*update)(uint64_t, uint64_t, const uint8_t *);
    void (*stats)(vkr_stats_t *); void (*counts)(vkr_counts_t *); void (*frame)(uint64_t); void (*bview_forget)(VkBuffer);
    void (*state_walk)(uint64_t, const uint64_t *, int, const void *); size_t (*state_size)(void); void (*state_get)(uint64_t, void *); void (*state_put)(uint64_t, const void *);
} vkr_copy_t;
#define VKR_ROW(P, CNT) {P##init, P##shutdown, P##sub_begin, P##exec, P##exec_stop, P##sub_end, P##queue_activate, P##queue_forget, P##set_origin_lower_left, \
    P##set_queue_origin_lower_left, P##set_depth_zero, P##copy, P##fill, P##update, P##stats, CNT, P##frame, P##bview_forget, P##state_walk, P##state_size, P##state_get, P##state_put}
static const vkr_copy_t g_copy[VKR_COPIES] = {VKR_ROW(vkr0_, NULL), VKR_ROW(vkr1_, vkr1_counts), VKR_ROW(vkr2_, vkr2_counts), VKR_ROW(vkr3_, vkr3_counts)};

int vkc_int(const char *name, int def);
static int g_n;    // copies set up (NXRT_VK_PARALLEL: NXRT_VK_SPLIT_WAYS, 2 to 4); 0: one worker
static int g_up;   // copies started: until then no thread can name copy 1 or above, so mine() skips the thread lookup (gfx_exec calls it per command)
static inline const vkr_copy_t *mine(void) { return &g_copy[g_up ? swr_tls_get()->vkr : 0]; }   // (gfx_worker keeps vkr below g_up)

int vkr_init(void) {
    if (vkr0_init()) return -1;
    // NXRT_VK_PARALLEL: on unless =0 or below, and not with NXRT_VK_DEFER (the same test as hle_nvn.c par_on, which uses the copies)
    int par = vkc_int("parallel", 1) > 0 && vkc_int("defer", 0) <= 0;
    int n = par ? vkc_int("split_ways", 4) : 0;
    if (par && n < 2) { VKRED("NXRT_VK_SPLIT_WAYS=%d: two workers", n); n = 2; }
    if (n > VKR_COPIES) n = VKR_COPIES;
    { int vkm_parallel_ok(void); if (n && !vkm_parallel_ok()) { VKRED("parallel translation is off: NXRT_VK_WB_BASE_DEVICE's ring has one recording thread"); n = 0; } }
    int k = 1; for (; k < n; k++) if (g_copy[k].init()) break;
    if (n && k < n) { VKRED("parallel translation: the replay's copy %d did not start: %s", k, k >= 2 ? "fewer workers" : "one worker"); n = k >= 2 ? k : 0; }
    g_n = n; g_up = n;
    return 0;
}
int vkr_parallel_ready(void) { return g_n; }
int vkr_parallel_started(void) { return g_up; }   // copies started at some point (their counts stay in the sums after g_n drops)
void vkr_copy_counts(int k, vkr_counts_t *c, vkr_stats_t *s) { g_copy[k].counts(c); g_copy[k].stats(s); }
void vkr_shutdown(void) { for (int k = g_up - 1; k >= 1; k--) g_copy[k].shutdown(); vkr0_shutdown(); }
void vkr_sub_begin(void) { mine()->sub_begin(); }
void vkr_exec(const uint8_t *handle) { mine()->exec(handle); }
void vkr_exec_stop(const void *stop) { mine()->exec_stop(stop); }
void vkr_sub_end(void) { mine()->sub_end(); }
void vkr_queue_activate(uint64_t serial) { mine()->queue_activate(serial); }
void vkr_queue_forget(uint64_t serial) { vkr0_queue_forget(serial); for (int k = 1; k < g_n; k++) g_copy[k].queue_forget(serial); }
void vkr_set_origin_lower_left(int on) { for (int k = 0; k < VKR_COPIES; k++) g_copy[k].set_origin_lower_left(on); }
void vkr_set_queue_origin_lower_left(int on) { mine()->set_queue_origin_lower_left(on); }
void vkr_set_depth_zero(int on) { for (int k = 0; k < VKR_COPIES; k++) g_copy[k].set_depth_zero(on); }
void vkr_copy(uint64_t src, uint64_t dst, uint64_t n) { mine()->copy(src, dst, n); }
void vkr_fill(uint64_t dst, uint64_t n, uint32_t value) { mine()->fill(dst, n, value); }
void vkr_update(uint64_t dst, uint64_t n, const uint8_t *data) { mine()->update(dst, n, data); }
int vkr_fmt_as_ct(int nvn_format, int ct) { return vkr0_fmt_as_ct(nvn_format, ct); }
void vkr_stats(vkr_stats_t *s) {   // every copy's counts added (every field is a count)
    vkr0_stats(s);
    for (int k = 1; k < g_up; k++) {   // started, not ready: a copy's counts stay in the totals after g_n drops
        vkr_stats_t t; g_copy[k].stats(&t);
        uint64_t *a = (uint64_t *)s; const uint64_t *b = (const uint64_t *)&t;
        for (size_t i = 0; i < sizeof *s / sizeof(uint64_t); i++) a[i] += b[i];
    }
}
void vkr_frame(uint64_t frame) { vkr0_frame(frame); for (int k = 1; k < g_n; k++) g_copy[k].frame(frame); }
void vkr_gputime_next(void) { vkr0_gputime_next(); }
void vkr_passdump_next(long n) { vkr0_passdump_next(n); }
void vkr_rawdump(const uint64_t *ser, int n, long frames) { vkr0_rawdump(ser, n, frames); }
void vkr_texdump_next(void) { vkr0_texdump_next(); }
void vkr_bview_forget(VkBuffer b) { vkr0_bview_forget(b); for (int k = 1; k < g_n; k++) g_copy[k].bview_forget(b); }

// The state hand-off between the copies (hle_nvn.c's parallel dispatch): a queue's state copied from one copy to another, and a copy's state
// advanced over a submission without translating it
uint64_t *vkr_rc_occ; uint32_t vkr_rc_ocap, vkr_rc_on; SRWLOCK vkr_rc_lk = SRWLOCK_INIT;   // vk_replay.c rc_occ_add: one table for every copy
uint64_t vkr_vis_acc;   // vk_replay.c q_post_run: one occlusion sum for every copy (the completion thread's only)
void vkr_state_copy(int from, int to, uint64_t serial) {   // (one caller at a time: hle_nvn.c's aq_main, under its queue lock)
    if (from == to || !g_n || from >= g_n || to >= g_n) return;
    static _Alignas(16) uint8_t buf[1 << 16]; static int checked;
    if (!checked) { checked = 1; if (vkr0_state_size() > sizeof buf) { VKRED("parallel translation: the queue state does not fit its hand-off buffer: one worker"); g_n = 0; return; } }
    g_copy[from].state_get(serial, buf);
    g_copy[to].state_put(serial, buf);
}
void vkr_state_walk_on(int copy, uint64_t serial, const uint64_t *h, int n, const void *stop) { if (copy >= 0 && copy < VKR_COPIES) g_copy[copy].state_walk(serial, h, n, stop); }
