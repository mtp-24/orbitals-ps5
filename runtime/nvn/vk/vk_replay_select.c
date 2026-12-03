// The replay's public calls (vk_replay.h), sent to a copy of the replay (vk_replay_inst.h). Copy 0 is the replay as it always was; copy 1 exists for the
// second translation worker (NXRT_VK_PARALLEL=1): each worker thread says which copy it uses (swr_tls.vkr), every other thread uses copy 0. Calls that
// carry a submission's work go to the calling thread's copy; settings and per-frame or per-object housekeeping go to every copy in use; the debug
// dumps stay with copy 0 (the parallel mode is off while they are on)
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
VKR_DECL2(vkr0_)
VKR_DECL2(vkr1_)

int vkc_int(const char *name, int def);
static int g_two;   // copy 1 is set up (NXRT_VK_PARALLEL)
static int g_up;    // copy 1 was started: until then no thread can name it, so mine() skips the thread lookup (gfx_exec calls it per command)
static inline int mine(void) { return g_up && swr_tls_get()->vkr; }

int vkr_init(void) {
    if (vkr0_init()) return -1;
    g_two = vkc_int("parallel", 0) != 0;
    { int vkm_parallel_ok(void); if (g_two && !vkm_parallel_ok()) { VKRED("parallel translation is off: NXRT_VK_WB_BASE_DEVICE's ring has one recording thread"); g_two = 0; } }
    if (g_two && vkr1_init()) { VKRED("parallel translation: the replay's second copy did not start: one worker"); g_two = 0; }
    g_up = g_two;
    return 0;
}
int vkr_parallel_ready(void) { return g_two; }
int vkr_parallel_started(void) { return g_up; }   // copy 1 started at some point (its counts stay in the sums after g_two drops)
void vkr_shutdown(void) { if (g_two) vkr1_shutdown(); vkr0_shutdown(); }
void vkr_sub_begin(void) { if (mine()) vkr1_sub_begin(); else vkr0_sub_begin(); }
void vkr_exec(const uint8_t *handle) { if (mine()) vkr1_exec(handle); else vkr0_exec(handle); }
void vkr_exec_stop(const void *stop) { if (mine()) vkr1_exec_stop(stop); else vkr0_exec_stop(stop); }
void vkr_sub_end(void) { if (mine()) vkr1_sub_end(); else vkr0_sub_end(); }
void vkr_queue_activate(uint64_t serial) { if (mine()) vkr1_queue_activate(serial); else vkr0_queue_activate(serial); }
void vkr_queue_forget(uint64_t serial) { vkr0_queue_forget(serial); if (g_two) vkr1_queue_forget(serial); }
void vkr_set_origin_lower_left(int on) { vkr0_set_origin_lower_left(on); vkr1_set_origin_lower_left(on); }
void vkr_set_queue_origin_lower_left(int on) { if (mine()) vkr1_set_queue_origin_lower_left(on); else vkr0_set_queue_origin_lower_left(on); }
void vkr_set_depth_zero(int on) { vkr0_set_depth_zero(on); vkr1_set_depth_zero(on); }
void vkr_copy(uint64_t src, uint64_t dst, uint64_t n) { if (mine()) vkr1_copy(src, dst, n); else vkr0_copy(src, dst, n); }
void vkr_fill(uint64_t dst, uint64_t n, uint32_t value) { if (mine()) vkr1_fill(dst, n, value); else vkr0_fill(dst, n, value); }
void vkr_update(uint64_t dst, uint64_t n, const uint8_t *data) { if (mine()) vkr1_update(dst, n, data); else vkr0_update(dst, n, data); }
int vkr_fmt_as_ct(int nvn_format, int ct) { return vkr0_fmt_as_ct(nvn_format, ct); }
void vkr_stats(vkr_stats_t *s) {   // both copies' counts added (every field is a count)
    vkr0_stats(s);
    if (!g_up) return;   // started, not ready: copy 1's counts stay in the totals after g_two drops
    vkr_stats_t t; vkr1_stats(&t);
    uint64_t *a = (uint64_t *)s; const uint64_t *b = (const uint64_t *)&t;
    for (size_t i = 0; i < sizeof *s / sizeof(uint64_t); i++) a[i] += b[i];
}
void vkr_frame(uint64_t frame) { vkr0_frame(frame); if (g_two) vkr1_frame(frame); }
void vkr_gputime_next(void) { vkr0_gputime_next(); }
void vkr_passdump_next(long n) { vkr0_passdump_next(n); }
void vkr_rawdump(const uint64_t *ser, int n, long frames) { vkr0_rawdump(ser, n, frames); }
void vkr_texdump_next(void) { vkr0_texdump_next(); }
void vkr_bview_forget(VkBuffer b) { vkr0_bview_forget(b); if (g_two) vkr1_bview_forget(b); }

// The state hand-off between the two copies (hle_nvn.c's parallel dispatch): a queue's state copied from one copy to the other, and a copy's state
// advanced over a submission without translating it
uint64_t *vkr_rc_occ; uint32_t vkr_rc_ocap, vkr_rc_on; SRWLOCK vkr_rc_lk = SRWLOCK_INIT;   // vk_replay.c rc_occ_add: one table for both copies
uint64_t vkr_vis_acc;   // vk_replay.c q_post_run: one occlusion sum for both copies (the completion thread's only)
void vkr_state_copy(int from, int to, uint64_t serial) {
    if (from == to || !g_two) return;
    static _Alignas(16) uint8_t buf[1 << 16]; static int checked;
    if (!checked) { checked = 1; if (vkr0_state_size() > sizeof buf) { VKRED("parallel translation: the queue state does not fit its hand-off buffer: one worker"); g_two = 0; return; } }
    if (from) vkr1_state_get(serial, buf); else vkr0_state_get(serial, buf);
    if (to) vkr1_state_put(serial, buf); else vkr0_state_put(serial, buf);
}
void vkr_state_walk_on(int copy, uint64_t serial, const uint64_t *h, int n, const void *stop) { if (copy) vkr1_state_walk(serial, h, n, stop); else vkr0_state_walk(serial, h, n, stop); }
