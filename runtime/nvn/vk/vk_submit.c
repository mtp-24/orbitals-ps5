// Submissions, batching, the submit thread and the completion thread (vk_submit.h; docs/m5-vulkan.md §3.4). Every queue submission that signals the GPU timeline goes
// through here, so timeline values reach the queue in increasing order: a value is assigned at commit, and committed submissions are handed to the
// queue in commit order. The ordering rule of the NVN layer (nvn_mtl.h, gfx_backend.h): every visible effect of GPU completion happens only after
// the GPU has actually completed the submission.
#include "vk_submit.h"
#include "vk_wb_core.h"
#include <process.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NSLOT = 32, AGE_FLUSH_NS = 2000000 };
enum { S_FREE, S_RECORDING, S_PENDING, S_SUBMITTED, S_PARKED };   // S_PARKED: recorded, waiting for an earlier ticket to commit (NXRT_VK_PARALLEL)
typedef struct { int kind; volatile uint32_t *val; uint32_t mode, v; uint64_t addr; uint32_t type; void (*fn)(void *); void *arg; } post_t;
typedef struct {
    int state;
    VkCommandPool pool, up_pool; VkCommandBuffer up, main;   // up from its own pool: a later worker may record into it (vks_upload_cb) while this slot's records main
    int up_used;
    int deferred; _Atomic int recorded;   // vk_defer.c records its commands; recorded: the recorder has ended its buffers (only then may it go to the queue)
    uint64_t value, t_commit, t_submit;   // t_submit: handed to the queue (SWR_TRACE)
    unsigned long long trace_commit;     // trace clock at the end of recording
    uint64_t take_seq;   // when it was taken for recording (vks_take_seq): vk_retire waits for every slot taken before it to be committed
    int host_writes;     // GPU writes into guest memory itself (imported pools, vk_mem.c): one barrier to the host at the end (vks_host_writes)
    postq_t posts;   // of post_t; room reserved before a dispatch for its landings (vks_post_reserve)
    uint64_t ticket; void (*on_commit)(void *, uint64_t); void *on_arg;   // a parked slot's ticket, and what its commit tells (vks_on_commit)
} slot_t;

static slot_t g_slot[NSLOT];
static int g_order[NSLOT], g_norder;        // committed slots (pending, then submitted), in value order
// The NVN submission each replay copy is recording (vk_replay_select.c: copy k is translation worker k's, NXRT_VK_PARALLEL), and the thread
// recording it (M6 phase B: another thread's uploads go to a one-shot of its own, not into this slot). A thread works with its own copy's (swr_tls.vkr)
static int g_cur[VKR_COPIES] = {-1, -1, -1, -1};
static DWORD g_cur_tid[VKR_COPIES];
static inline int ci(void) { return swr_tls_get()->vkr; }
// Ordered commits (NXRT_VK_PARALLEL): a worker's submission carries a ticket (vks_order) and commits only when every earlier ticket has, so timeline
// values keep the submissions' order; it splits (vks_split) only while it is the oldest. Ticket 0: no order asked (one worker)
static uint64_t g_ticket[VKR_COPIES], g_commit_next = 1;
static void (*g_on_commit[VKR_COPIES])(void *, uint64_t); static void *g_on_arg[VKR_COPIES];   // vks_on_commit: called with the value once the submission is committed
static SRWLOCK g_lk = SRWLOCK_INIT;         // slots, order, value assignment
static CONDITION_VARIABLE g_cv = CONDITION_VARIABLE_INIT;   // a slot freed / a value completed
static CONDITION_VARIABLE g_submit_cv = CONDITION_VARIABLE_INIT;
static HANDLE g_thread; static _Atomic int g_stop;
// The submit thread makes every queue submission of committed slots, without g_lk held during the call: a vkQueueSubmit2 is a system call into the
// GPU driver on the console (0.3 ms each, 5 ms a frame), and the thread that made it while holding g_lk kept the translation thread from beginning
// its next submission. Others ask for a pass (flush_locked); vks_flush asks and waits for it. One submitter keeps the values in order on the queue
static HANDLE g_submit_thread;
static CONDITION_VARIABLE g_flush_cv = CONDITION_VARIABLE_INIT;   // a pass asked for, a pass done
static uint64_t g_flush_req, g_flush_done;                        // passes asked for / done (under g_lk)
static uint64_t flush_locked(void);
static int g_batch = 4;                     // NXRT_VK_BATCH: committed submissions held back before one queue submit
static int g_completion_wake;              // NXRT_VK_COMPLETION_WAKE=1: A/B the idle completion-thread wakeup
static _Atomic uint64_t g_subs, g_qsubs, g_empty, g_posted;
static _Atomic uint64_t g_comp_beat;        // the completion thread's last loop (vks_wait_report)
#include "game_profile.h"
#include "nvn_timestamp.h"   // gfx/: NVN counter records count 614.4 MHz ticks of the guest clock
uint64_t guest_ns(void);

void vkd_open(VkCommandBuffer up, VkCommandBuffer mn); void vkd_end(int slot, VkCommandBuffer up, VkCommandBuffer mn); int vkd_on(void);
static void slot_init(slot_t *s) {
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, g_vk.qfam};
    vkCreateCommandPool(g_vk.dev, &pci, NULL, &s->pool); vkCreateCommandPool(g_vk.dev, &pci, NULL, &s->up_pool);
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->up_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(g_vk.dev, &ai, &s->up);
    ai.commandPool = s->pool; vkAllocateCommandBuffers(g_vk.dev, &ai, &s->main);
}

// A free slot, reset and begun; waits (flushing first) while every slot is in flight. Caller holds g_lk
static _Atomic uint64_t g_take_seq;   // slots taken for recording so far
static int slot_take(void) {
    for (;;) {
        for (int i = 0; i < NSLOT; i++) if (g_slot[i].state == S_FREE) {
            slot_t *s = &g_slot[i];
            s->state = S_RECORDING; s->up_used = 0; s->value = 0; s->t_submit = 0; s->take_seq = atomic_fetch_add(&g_take_seq, 1) + 1; postq_reset(&s->posts); s->posts.esz = sizeof(post_t); s->deferred = 0; atomic_store(&s->recorded, 0);
            s->host_writes = 0;
            { VTR0();
              static int rel = -1; if (rel < 0) { const char *e = getenv("NXRT_VK_CB_RELEASE"); rel = !e || *e != '0'; }
              vkResetCommandPool(g_vk.dev, s->pool, rel ? VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT : 0); vkResetCommandPool(g_vk.dev, s->up_pool, rel ? VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT : 0);
              VTR1("vkResetCommandPool"); }   // kept, 32 pools held a frame's worth each in device memory: over 1 GB past our own count. NXRT_VK_CB_RELEASE=0 keeps them
            VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
            vkBeginCommandBuffer(s->up, &bi); vkBeginCommandBuffer(s->main, &bi);
            // Submission order alone does not order the work: without this, uploads ran beside the previous slot's last commands, over memory those may still write
            { extern int vkc_int(const char *, int); if (vkc_int("up_barrier", 1)) vk_mem_barrier(s->up, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT); }
            return i;
        }
        flush_locked();   // the slots free once the GPU completes them: it must have them
        SleepConditionVariableSRW(&g_cv, &g_lk, 50, 0);
    }
}

// Asks the submit thread for a pass; returns its number. Caller holds g_lk
static uint64_t flush_locked(void) { uint64_t pass = ++g_flush_req; WakeAllConditionVariable(&g_flush_cv); return pass; }

// The submit thread's pass: every pending slot that may go (in value order, up to one the deferred recorder has not ended) in one vkQueueSubmit2.
// Called with g_lk held, which it drops around the call: the slots stay pending meanwhile, so none is freed or taken again, and only this thread
// moves a slot from pending to submitted
static void submit_pass_locked(void) {
    if (atomic_load(&g_vk.lost)) return;
    VkSubmitInfo2 si[NSLOT]; VkCommandBufferSubmitInfo cbi[NSLOT][2]; VkSemaphoreSubmitInfo sig[NSLOT]; int n = 0; uint64_t last = 0;
    slot_t *batch[NSLOT];
    for (int k = 0; k < g_norder; k++) {
        slot_t *s = &g_slot[g_order[k]];
        if (s->state != S_PENDING) continue;
        if (s->deferred && !atomic_load(&s->recorded)) break;   // still being recorded (vk_defer.c): it and everything after it wait, the queue takes values in order
        int nc = 0;
        if (s->up_used) cbi[n][nc++] = (VkCommandBufferSubmitInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, NULL, s->up, 0};
        cbi[n][nc++] = (VkCommandBufferSubmitInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, NULL, s->main, 0};
        sig[n] = (VkSemaphoreSubmitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, NULL, g_vk.tl, s->value, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        si[n] = (VkSubmitInfo2){VK_STRUCTURE_TYPE_SUBMIT_INFO_2, NULL, 0, 0, NULL, (uint32_t)nc, cbi[n], 1, &sig[n]};
        batch[n++] = s;
        last = s->value;
    }
    if (!n) return;
    ReleaseSRWLockExclusive(&g_lk);
    VTR0();
    AcquireSRWLockExclusive(&g_vk.qlock);
    if (vtr0_) for (int k = 0; k < n; k++)
        swr_trace_span("Vulkan commit to queue submit", batch[k]->trace_commit);
    VkResult r = vkQueueSubmit2(g_vk.q, (uint32_t)n, si, VK_NULL_HANDLE);
    ReleaseSRWLockExclusive(&g_vk.qlock);
    VTR1("vkQueueSubmit2");
    AcquireSRWLockExclusive(&g_lk);
    if (r != VK_SUCCESS) {
        VKRED("vkQueueSubmit2 failed (%d) for %d submissions up to %llu", r, n, (unsigned long long)last);
        vk_lost("a submit", r);
        return;
    }
    for (int k = 0; k < n; k++) {
        batch[k]->state = S_SUBMITTED;
        batch[k]->t_submit = vtr0_;
    }
    atomic_store(&g_vk.tl_submitted, last);
    atomic_fetch_add(&g_qsubs, 1);
    if (g_completion_wake) WakeConditionVariable(&g_submit_cv);
}
static unsigned __stdcall submit_main(void *arg) {
    (void)arg;
    SetThreadDescription(GetCurrentThread(), L"vk submit");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#ifdef __PS5__
    { extern void plat_pin(int role, unsigned long long guest_id); plat_pin(3, 0); }   /* PIN_GPU */
#endif
    AcquireSRWLockExclusive(&g_lk);
    while (!atomic_load(&g_stop) && !atomic_load(&g_vk.lost)) {
        if (g_flush_done == g_flush_req) { SleepConditionVariableSRW(&g_flush_cv, &g_lk, 100, 0); continue; }
        uint64_t pass = g_flush_req;
        submit_pass_locked();
        g_flush_done = pass;
        WakeAllConditionVariable(&g_flush_cv);
    }
    g_flush_done = g_flush_req; WakeAllConditionVariable(&g_flush_cv);   // nobody waits on a pass that will not come
    ReleaseSRWLockExclusive(&g_lk);
    return 0;
}
// Every committed submission that may go is on the queue when this returns (the submit thread's pass)
void vks_flush(void) {
    AcquireSRWLockExclusive(&g_lk);
    uint64_t pass = flush_locked();
    while (g_flush_done < pass && g_submit_thread && !atomic_load(&g_stop) && !atomic_load(&g_vk.lost)) SleepConditionVariableSRW(&g_flush_cv, &g_lk, 100, 0);
    ReleaseSRWLockExclusive(&g_lk);
}

static void post_run(post_t *p) {
    if (p->kind == 1) { if (p->mode == 1) *p->val += p->v; else *p->val = p->v; }
    else if (p->kind == 2) {   // NVN's counter record: the counter (a timestamp's own value for the timestamp counters, 0 for the rest until the replay has queries), then the time
        extern int g_opt_drs; uint64_t t = nvn_timestamp_from_ns(g_opt_drs ? guest_ns() : guest_ns() / 256), rec[2] = {(p->type == 0 || p->type == 0x10) && !DM_GAME_RENDER_COND ? t : 0, t};   // a timestamp's counter field is 0: conditional clears compare it (vk_replay.c rc_note)
        void dm_guest_write_prepare(void *addr, size_t len);
        dm_guest_write_prepare((void *)(uintptr_t)p->addr, sizeof rec);
        memcpy((void *)(uintptr_t)p->addr, rec, sizeof rec);
    }
    else if (p->kind == 3) p->fn(p->arg);
}

// The completion thread: waits for the oldest submitted value, applies its effects in order, frees its slot; flushes submissions held back too long
static unsigned __stdcall completion_main(void *arg) {
    (void)arg;
    SetThreadDescription(GetCurrentThread(), L"vk completion");
#ifdef _WIN32   /* the sampling profilers: plat.c, prof_ps5.c */
    { const char *e = getenv("SWR_PROF_FOCUS"); if (e && !strcmp(e, "completion")) { extern volatile DWORD g_host_focus_tid; g_host_focus_tid = GetCurrentThreadId(); extern void plat_prof_add_focus_thread(HANDLE h); plat_prof_add_focus_thread(GetCurrentThread()); } }
#elif defined(__PS5__)
    { const char *e = getenv("SWR_PROF_FOCUS"); if (e && !strcmp(e, "completion")) { extern void plat_prof_add_focus_thread(HANDLE h); plat_prof_add_focus_thread(GetCurrentThread()); } }
#endif
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#ifdef __PS5__
    { extern void plat_pin(int role, unsigned long long guest_id); plat_pin(3, 0); }   /* PIN_GPU */
#endif
    while (!atomic_load(&g_stop) && !atomic_load(&g_vk.lost)) {
        atomic_store(&g_comp_beat, now_ns());
        AcquireSRWLockExclusive(&g_lk);
        uint64_t want = 0, age_from = 0;
        for (int k = 0; k < g_norder; k++) {
            slot_t *s = &g_slot[g_order[k]];
            if (s->state == S_SUBMITTED && !want) want = s->value;
            if (s->state == S_PENDING && !age_from) age_from = s->t_commit;
        }
        if (age_from && now_ns() - age_from > AGE_FLUSH_NS) {
            flush_locked();
            if (g_completion_wake && !want && g_norder && g_slot[g_order[0]].state == S_SUBMITTED)
                want = g_slot[g_order[0]].value;
        }
        if (g_completion_wake && !want && !atomic_load(&g_stop))
            SleepConditionVariableSRW(&g_submit_cv, &g_lk, 1, 0);
        ReleaseSRWLockExclusive(&g_lk);
        if (!want) {
            vk_retire_poll();
            if (!g_completion_wake) Sleep(1);
            continue;
        }
        if (!vk_tl_wait(want, 1000000)) continue;
        uint64_t done = vk_tl_value();
        while (!atomic_load(&g_vk.lost)) {   // effects run outside the lock (an event write can wake a guest thread that submits)
            AcquireSRWLockExclusive(&g_lk);
            int idx = g_norder && g_slot[g_order[0]].state == S_SUBMITTED && g_slot[g_order[0]].value <= done ? g_order[0] : -1;
            ReleaseSRWLockExclusive(&g_lk);
            if (idx < 0) break;
            slot_t *s = &g_slot[idx];
            if (s->t_submit) swr_trace_span("submission from queue submit to completion seen", s->t_submit);
            { VTR0();
              for (size_t i = 0; i < s->posts.n && !atomic_load(&g_vk.lost); i++) post_run(&((post_t *)s->posts.v)[i]);
              VTR1("completion effects (write-backs, events)"); }
            if (atomic_load(&g_vk.lost)) break;
            AcquireSRWLockExclusive(&g_lk);
            atomic_store(&g_vk.tl_done, s->value);
            s->state = S_FREE; memmove(g_order, g_order + 1, (size_t)(--g_norder) * sizeof *g_order);
            WakeAllConditionVariable(&g_cv);
            ReleaseSRWLockExclusive(&g_lk);
        }
        vk_retire_poll();
    }
    return 0;
}

int vks_init(void) {
    const char *e = getenv("NXRT_VK_BATCH"); if (e && atoi(e) > 0) g_batch = atoi(e) < NSLOT / 2 ? atoi(e) : NSLOT / 2;
    const char *wake = getenv("NXRT_VK_COMPLETION_WAKE");
    g_completion_wake = wake && !strcmp(wake, "1");
    for (int i = 0; i < NSLOT; i++) slot_init(&g_slot[i]);
    atomic_store(&g_stop, 0);
    g_submit_thread = (HANDLE)_beginthreadex(NULL, 0, submit_main, NULL, 0, NULL);
    g_thread = (HANDLE)_beginthreadex(NULL, 0, completion_main, NULL, 0, NULL);
    return g_thread && g_submit_thread ? 0 : -1;
}

void vks_shutdown(void) {
    if (!g_thread) return;
    vks_finish();
    atomic_store(&g_stop, 1);
    AcquireSRWLockExclusive(&g_lk); WakeAllConditionVariable(&g_flush_cv); ReleaseSRWLockExclusive(&g_lk);
    if (g_submit_thread) { WaitForSingleObject(g_submit_thread, 5000); CloseHandle(g_submit_thread); g_submit_thread = NULL; }
    WaitForSingleObject(g_thread, 5000); CloseHandle(g_thread); g_thread = NULL;
    for (int i = 0; i < NSLOT; i++) { if (g_slot[i].pool) vkDestroyCommandPool(g_vk.dev, g_slot[i].pool, NULL); if (g_slot[i].up_pool) vkDestroyCommandPool(g_vk.dev, g_slot[i].up_pool, NULL); free(g_slot[i].posts.v); memset(&g_slot[i], 0, sizeof g_slot[i]); }
    g_norder = 0; for (int k = 0; k < VKR_COPIES; k++) g_cur[k] = -1;
}

void vks_begin(void) {
    int c = ci();
    AcquireSRWLockExclusive(&g_lk);
    if (g_cur[c] >= 0) VKRED("submission begun while another is being recorded");
    else { g_cur[c] = slot_take(); g_cur_tid[c] = GetCurrentThreadId(); if (vkd_on()) { g_slot[g_cur[c]].deferred = 1; vkd_open(g_slot[g_cur[c]].up, g_slot[g_cur[c]].main); } }
    ReleaseSRWLockExclusive(&g_lk);
}
void vks_order(uint64_t ticket) { g_ticket[ci()] = ticket; }
void vks_on_commit(void (*fn)(void *, uint64_t), void *arg) { int c = ci(); g_on_commit[c] = fn; g_on_arg[c] = arg; }
int vks_may_split(void) { uint64_t t = g_ticket[ci()]; return !t || t == __atomic_load_n(&g_commit_next, __ATOMIC_ACQUIRE); }
// vk_defer.c's recorder has ended slot's buffers: it may go to the queue. Never waits for g_lk (the recording thread may hold it while waiting for room in
// the recorder's ring): when the lock is busy, the completion thread's flush of held-back submissions hands it over within a few milliseconds
void vks_slot_recorded(int slot) {
    atomic_store(&g_slot[slot].recorded, 1);
    if (TryAcquireSRWLockExclusive(&g_lk)) { flush_locked(); WakeAllConditionVariable(&g_cv); ReleaseSRWLockExclusive(&g_lk); }
}
static int cur_here_c(int c) { return g_cur[c] >= 0 && GetCurrentThreadId() == g_cur_tid[c]; }
static int cur_here(void) { return cur_here_c(ci()); }
// The submission being recorded writes guest memory on the GPU (an imported pool): it ends with a barrier to the host (commit_locked).
// 0 when the caller is not the recording thread: it records a barrier of its own
int vks_host_writes(void) { int c = ci(); if (!cur_here_c(c)) return 0; g_slot[g_cur[c]].host_writes = 1; return 1; }
uint64_t vks_recording_seq_here(void) { int c = ci(); return cur_here_c(c) ? g_slot[g_cur[c]].take_seq : 0; }
uint64_t vks_recording_seq_of(int c) { return cur_here_c(c) ? g_slot[g_cur[c]].take_seq : 0; }   // vks_recording_seq_here with the caller's copy known (vk_mem.c)
int vks_recording(void) { return g_cur[ci()] >= 0; }
VkCommandBuffer vks_cb(void) { int k = g_cur[ci()]; return k >= 0 ? g_slot[k].main : VK_NULL_HANDLE; }
// Uploads with several workers (NXRT_VK_PARALLEL). The "already uploaded" stamps of pool pages and textures are shared, the upload command buffers
// are not: worker 1 stamping a page in its own buffer, which runs after all of worker 0's submission, left worker 0's draws (which then saw the page
// clean) reading it before its upload. While a submission with an earlier ticket (an earlier piece of a split, or the one worker 1 walked over) is
// still being recorded, a later worker's uploads go into the upload buffer of the earliest of them, which runs before all of them: every draw that
// may see the stamp then comes after the upload. A worker begins only once every earlier ticket's submission has (hle_nvn.c wait_begun), so none
// of them can open after the upload went elsewhere. g_up_lk is held from vks_upload_cb to vks_upload_done (recursively per worker: an upload may
// call another), so no two record into one buffer at once, and a commit (vks_commit, vks_split) takes it so no buffer is submitted while another
// worker records into it. Lock order: a caller's own table lock, then g_up_lk, then g_lk
static SRWLOCK g_up_lk = SRWLOCK_INIT; static __thread int g_up_depth;   // depth per thread (a thread other than the workers shares copy 0's index)
static void up_lock(int c) { (void)c; if (!g_up_depth++) AcquireSRWLockExclusive(&g_up_lk); }
static void up_unlock(int c) { (void)c; if (g_up_depth > 0 && !--g_up_depth) ReleaseSRWLockExclusive(&g_up_lk); }
VkCommandBuffer vks_upload_cb(void) {
    int c = ci(); up_lock(c);
    int u = c;
    if (c && g_ticket[c])   // the earliest submission with an earlier ticket still open: ours run after it (an earlier ticket is always a lower worker's: hle_nvn.c post_pieces; the
                            // later workers' g_cur and g_ticket are not read, they change without g_up_lk)
        for (int j = 0; j < c; j++) if (g_cur[j] >= 0 && g_ticket[j] && g_ticket[j] < g_ticket[c] && (u == c || g_ticket[j] < g_ticket[u])) u = j;
    if (u == c && !cur_here_c(c)) { up_unlock(c); return VK_NULL_HANDLE; }
    g_slot[g_cur[u]].up_used = 1; return g_slot[g_cur[u]].up;
}
void vks_upload_done(void) { up_unlock(ci()); }
uint64_t vks_recording_value(void) { return g_cur[ci()] >= 0 ? atomic_load(&g_vk.tl_assigned) + 1 : 0; }
// Deferred destruction (vk_retire): the slots taken so far, and whether every slot taken up to a number has been committed. Values are assigned at commit,
// so a slot still recording (the NVN submission, or another thread's one-shot) gets a value above anything assigned now: "assigned + 1" was not enough when
// another slot committed first (the GPU freeze, docs/PLAN_NEXT.md step 5b). Returns the timeline value they all have once they are all committed, else 0
uint64_t vks_take_seq(void) { return atomic_load(&g_take_seq); }
uint64_t vks_oldest_recording(uint64_t *assigned) {
    AcquireSRWLockShared(&g_lk);
    uint64_t m = UINT64_MAX; for (int i = 0; i < NSLOT; i++) if ((g_slot[i].state == S_RECORDING || g_slot[i].state == S_PARKED) && g_slot[i].take_seq < m) m = g_slot[i].take_seq;
    *assigned = atomic_load(&g_vk.tl_assigned);   // under the lock: every slot taken before m is committed, with a value up to this
    ReleaseSRWLockShared(&g_lk);
    return m;
}

// No memory for a completion effect: the submission being recorded must not complete without it (a guest event, counter or write-back silently
// lost while its fence value reads done). Nothing of it was committed yet, so ending the run here publishes no completion. VKLOG: VKRED may be spent
static void post_fatal(const postq_t *q) {
    VKLOG("[RED] no memory for a completion effect (%llu queued, room for %llu): ending the run rather than completing the submission without it", (unsigned long long)q->n, (unsigned long long)q->cap);
    fflush(NULL); abort();
}
// reserved: the token of room set aside by vks_post_reserve (0: none; a token of another slot is not this slot's room: it posts as an ordinary
// effect). Always 1: with no memory the run ends (post_fatal)
static int post_add_(post_t p, uint64_t reserved) {
    int k = g_cur[ci()];
    if (k < 0) { VKRED("completion effect posted outside a submission (kind %d): applied now", p.kind); post_run(&p); return 1; }
    slot_t *s = &g_slot[k];
    post_t *d = postq_push_must(&s->posts, reserved && reserved == s->take_seq, post_fatal);
    *d = p; atomic_fetch_add(&g_posted, 1); return 1;
}
static void post_add(post_t p) { post_add_(p, 0); }
void vks_post_event(volatile uint32_t *val, uint32_t mode, uint32_t v) { post_add((post_t){1, val, mode, v, 0, 0, NULL, NULL}); }
void vks_post_counter(uint64_t addr, uint32_t type) { post_add((post_t){2, NULL, 0, 0, addr, type, NULL, NULL}); }
void vks_post_fn(void (*fn)(void *), void *arg) { post_add((post_t){3, NULL, 0, 0, 0, 0, fn, arg}); }
uint64_t vks_post_reserve(void) { int k = g_cur[ci()]; return k >= 0 && postq_reserve(&g_slot[k].posts) ? g_slot[k].take_seq : 0; }
void vks_post_unreserve(uint64_t token) { int k = g_cur[ci()]; if (token && k >= 0 && g_slot[k].take_seq == token) postq_unreserve(&g_slot[k].posts); }
int vks_post_fn_reserved(uint64_t token, void (*fn)(void *), void *arg) { return post_add_((post_t){3, NULL, 0, 0, 0, 0, fn, arg}, token); }

// Commits slot i: ends its command buffers (a barrier ends the uploads), assigns the next timeline value, queues it in order. Caller holds g_lk
static uint64_t commit_locked(int i) {
    slot_t *s = &g_slot[i];
    if (s->up_used) vk_mem_barrier(s->up, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    // the game's CPU reads what the GPU wrote into guest memory once the submission completes: one dependency for all of it (no pass is open at a commit)
    if (s->host_writes) vk_mem_barrier(s->main, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    if (s->deferred) vkd_end(i, s->up, s->main);   // the recorder ends them after the commands it still has
    else { vkEndCommandBuffer(s->up); vkEndCommandBuffer(s->main); }
    s->value = atomic_fetch_add(&g_vk.tl_assigned, 1) + 1;
    s->t_commit = now_ns(); s->state = S_PENDING;
    s->trace_commit = g_swr_trace_on ? swr_trace_ts() : 0;
    void vkm_committed(int owner, uint64_t value); vkm_committed(i, s->value);   // staging the slot used lives until this value
    g_order[g_norder++] = i;
    atomic_fetch_add(&g_subs, 1);
    return s->value;
}
// Hands what is recorded so far to the GPU and goes on in a new slot: the GPU starts on a submission while the rest of it is being recorded, instead of after. No pass may be open
void vks_split(void) {
    extern int g_vkm_same_epoch;
    int c = ci();
    up_lock(c);   // (no upload of a later worker going into this slot meanwhile)
    AcquireSRWLockExclusive(&g_lk);
    if (g_cur[c] >= 0 && (!g_ticket[c] || g_ticket[c] == g_commit_next)) {   // a worker not yet the oldest keeps recording into its slot (vks_may_split)
        g_vkm_same_epoch = 1; commit_locked(g_cur[c]); g_vkm_same_epoch = 0; flush_locked(); g_cur[c] = slot_take(); g_cur_tid[c] = GetCurrentThreadId();
        if (vkd_on()) { g_slot[g_cur[c]].deferred = 1; vkd_open(g_slot[g_cur[c]].up, g_slot[g_cur[c]].main); } }
    ReleaseSRWLockExclusive(&g_lk);
    up_unlock(c);
}
// Commits the calling worker's submission and returns its value. With a ticket (vks_order) that is not the next to commit, the submission is parked
// instead (0 returned): its worker may begin its next one, and whoever commits the ticket before it commits the parked ones that follow, in order.
// The function vks_on_commit gave is called with the value once the submission is committed, by whichever thread commits it, without g_lk held
uint64_t vks_commit(void) {
    int c = ci();
    struct { void (*fn)(void *, uint64_t); void *arg; uint64_t v; } run[NSLOT + 1]; int nrun = 0;
    up_lock(c);   // (vks_upload_cb: a later worker may be recording into this slot's upload buffer)
    AcquireSRWLockExclusive(&g_lk);
    void (*fn)(void *, uint64_t) = g_on_commit[c]; void *arg = g_on_arg[c]; g_on_commit[c] = NULL; g_on_arg[c] = NULL;
    if (g_cur[c] < 0) { ReleaseSRWLockExclusive(&g_lk); up_unlock(c); VKRED("commit without a submission"); uint64_t v = atomic_load(&g_vk.tl_assigned); if (fn) fn(arg, v); return v; }
    uint64_t t = g_ticket[c]; g_ticket[c] = 0;
    if (t && t != g_commit_next) {   // an earlier ticket has not committed yet
        slot_t *s = &g_slot[g_cur[c]]; s->state = S_PARKED; s->ticket = t; s->on_commit = fn; s->on_arg = arg; g_cur[c] = -1;
        ReleaseSRWLockExclusive(&g_lk); up_unlock(c); return 0;
    }
    if (!g_slot[g_cur[c]].up_used) atomic_fetch_add(&g_empty, 1);
    uint64_t v = commit_locked(g_cur[c]); g_cur[c] = -1;
    if (fn) { run[nrun].fn = fn; run[nrun].arg = arg; run[nrun].v = v; nrun++; }
    if (t) {
        __atomic_store_n(&g_commit_next, t + 1, __ATOMIC_RELEASE);
        for (int more = 1; more; ) {   // the parked submissions whose turn it now is
            more = 0;
            for (int i = 0; i < NSLOT; i++) if (g_slot[i].state == S_PARKED && g_slot[i].ticket == g_commit_next) {
                slot_t *s = &g_slot[i]; uint64_t pv = commit_locked(i);
                if (s->on_commit && nrun < NSLOT + 1) { run[nrun].fn = s->on_commit; run[nrun].arg = s->on_arg; run[nrun].v = pv; nrun++; }
                s->on_commit = NULL; s->on_arg = NULL; s->ticket = 0;
                __atomic_store_n(&g_commit_next, g_commit_next + 1, __ATOMIC_RELEASE); more = 1; break; }
        }
        WakeAllConditionVariable(&g_cv);
    }
    int pend = 0; for (int k = 0; k < g_norder; k++) pend += g_slot[g_order[k]].state == S_PENDING;
    if (pend >= g_batch) flush_locked();
    ReleaseSRWLockExclusive(&g_lk);
    up_unlock(c);
    for (int i = 0; i < nrun; i++) run[i].fn(run[i].arg, run[i].v);
    return v;
}

// Who waits for the GPU: time per call site, a line every 5 s (vk_tex.c vkt_log_stats)
_Atomic uint64_t g_t_gpuwait;
typedef struct { void *pc[3]; uint64_t ns, n; } wait_site;
static wait_site g_ws[16]; static SRWLOCK g_ws_lk = SRWLOCK_INIT;
static void wait_note(uint64_t ns) {
    void *bt[6] = {0}; USHORT nb = RtlCaptureStackBackTrace(1, 6, bt, NULL); if (nb < 2) return;
    AcquireSRWLockExclusive(&g_ws_lk);
    for (int i = 0; i < 16; i++) { wait_site *w = &g_ws[i]; if (!w->n || !memcmp(w->pc, bt + 1, sizeof w->pc)) { memcpy(w->pc, bt + 1, sizeof w->pc); w->ns += ns; w->n++; break; } }
    ReleaseSRWLockExclusive(&g_ws_lk);
}
void vks_wait_report(void) {
    uintptr_t base = (uintptr_t)GetModuleHandleA(NULL); AcquireSRWLockExclusive(&g_ws_lk);
    for (int i = 0; i < 16; i++) { wait_site *w = &g_ws[i]; if (w->n && w->ns > 20000000) VKLOG("GPU waits, last 5 s: %.0f ms in %llu waits from exe+%llx exe+%llx exe+%llx", w->ns / 1e6, (unsigned long long)w->n, (unsigned long long)((uintptr_t)w->pc[0] - base), (unsigned long long)((uintptr_t)w->pc[1] - base), (unsigned long long)((uintptr_t)w->pc[2] - base)); }
    memset(g_ws, 0, sizeof g_ws); ReleaseSRWLockExclusive(&g_ws_lk);
    // committed work older than 2 s: which side holds it (still pending: the recorder or a flush; submitted: the GPU or the completion thread)
    AcquireSRWLockExclusive(&g_lk);
    uint64_t oldest = 0, value = 0; int pend = 0, sub = 0, deferred_open = 0;
    for (int k = 0; k < g_norder; k++) { slot_t *s = &g_slot[g_order[k]];
        if (s->state == S_PENDING) { pend++; if (s->deferred && !atomic_load(&s->recorded)) deferred_open++; } else sub++;
        if (!oldest) { oldest = s->t_commit; value = s->value; } }
    int cur = g_cur[0]; DWORD cur_tid = g_cur_tid[0]; uint64_t beat = atomic_load(&g_comp_beat);
    ReleaseSRWLockExclusive(&g_lk);
    if (oldest && now_ns() - oldest > 2000000000ull)
        VKLOG("submissions: the oldest (value %llu) committed %.1f s ago; %d pending (%d still being recorded), %d submitted; done %llu, submitted %llu, assigned %llu, GPU timeline %llu; recording slot %d (thread %lu); completion thread last looped %.0f ms ago",
              (unsigned long long)value, (now_ns() - oldest) / 1e9, pend, deferred_open, sub, (unsigned long long)atomic_load(&g_vk.tl_done), (unsigned long long)atomic_load(&g_vk.tl_submitted),
              (unsigned long long)atomic_load(&g_vk.tl_assigned), (unsigned long long)vk_tl_value(), cur, (unsigned long)cur_tid, beat ? (now_ns() - beat) / 1e6 : -1.0);
}
int vks_wait(uint64_t fence, uint64_t timeout_ns) {
    if (!fence) return 1;
    if (atomic_load(&g_vk.lost)) return 0;
    if (atomic_load(&g_vk.tl_done) >= fence) return 1;
    // A poll (timeout 0) of work not yet handed to the queue cannot succeed: it asks for a submit pass and returns at once,
    // instead of waiting for the pass (a vkQueueSubmit2 is 0.3 ms or more; the game's RHI polled for 1-6 ms a frame so, SWR_TRACE_SYNC on Orbitals)
    extern int vkc_int(const char *, int); static int nowait = -1; if (nowait < 0) nowait = vkc_int("poll_nowait", 1);   // on by default: +0.6 fps in Orbitals' gameplay (2026-12-03); NXRT_VK_POLL_NOWAIT=0 for the old wait
    if (!timeout_ns && nowait && atomic_load(&g_vk.tl_submitted) < fence) { AcquireSRWLockExclusive(&g_lk); flush_locked(); ReleaseSRWLockExclusive(&g_lk); return 0; }
    if (atomic_load(&g_vk.tl_submitted) < fence) vks_flush();
    if (!timeout_ns) return !atomic_load(&g_vk.lost) && atomic_load(&g_vk.tl_done) >= fence;
    uint64_t t0 = now_ns();
    AcquireSRWLockExclusive(&g_lk);
    while (atomic_load(&g_vk.tl_done) < fence && !atomic_load(&g_vk.lost)) {
        if (atomic_load(&g_vk.tl_submitted) < fence) flush_locked();   // committed by another thread after the look above: batched, nobody else would hand it over
        uint64_t el = now_ns() - t0;
        if (timeout_ns != UINT64_MAX && el >= timeout_ns) break;
        { static uint64_t said; if (el > 8000000000ull && now_ns() - said > 8000000000ull) { said = now_ns(); uint64_t gv = vk_tl_value();
            if (atomic_load(&g_vk.lost)) break;
            int pend = 0, st[8] = {0}; for (int k = 0; k < g_norder; k++) { pend += g_slot[g_order[k]].state == S_PENDING; if (k < 8) st[k] = g_slot[g_order[k]].state; }
            VKRED("a wait for fence %llu has lasted %.0f s: done %llu, submitted %llu, assigned %llu, the GPU's timeline %llu, recording slot %d, %d orders, %d pending, states %d %d %d %d", (unsigned long long)fence, el / 1e9, (unsigned long long)atomic_load(&g_vk.tl_done), (unsigned long long)atomic_load(&g_vk.tl_submitted), (unsigned long long)atomic_load(&g_vk.tl_assigned), (unsigned long long)gv, g_cur[0], g_norder, pend, st[0], st[1], st[2], st[3]);
            if (el > 15000000000ull) { static int snapshot; if (!snapshot) { snapshot = 1; vk_report_checkpoints(); } } } }
        DWORD ms = timeout_ns == UINT64_MAX ? 100 : (DWORD)((timeout_ns - el) / 1000000 + 1);
        SleepConditionVariableSRW(&g_cv, &g_lk, ms < 100 ? ms : 100, 0);
    }
    ReleaseSRWLockExclusive(&g_lk);
    { uint64_t w = now_ns() - t0; atomic_fetch_add(&g_t_gpuwait, w); if (w > 200000) wait_note(w); }
    return !atomic_load(&g_vk.lost) && atomic_load(&g_vk.tl_done) >= fence;
}
void vks_finish(void) { vks_flush(); vks_wait(atomic_load(&g_vk.tl_assigned), UINT64_MAX); }

void vks_stats(uint64_t *subs, uint64_t *qsubs, uint64_t *empty, uint64_t *posted) {
    *subs = atomic_load(&g_subs); *qsubs = atomic_load(&g_qsubs); *empty = atomic_load(&g_empty); *posted = atomic_load(&g_posted);
}

// ---------- One-shot command buffers (bring-up, readbacks, tests) on a slot of their own, ordered with everything else ----------
static __thread int t_once = -1;
int vks_owner(void) { int c = ci(); return t_once >= 0 ? t_once : cur_here_c(c) ? g_cur[c] : -1; }   // the slot this thread records into (-1 = none): staging allocations belong to it
VkCommandBuffer vk_once_begin(void) {
    AcquireSRWLockExclusive(&g_lk); t_once = slot_take(); ReleaseSRWLockExclusive(&g_lk);
    return g_slot[t_once].main;
}
int vk_once_end(VkCommandBuffer cb) {
    (void)cb;
    AcquireSRWLockExclusive(&g_lk); uint64_t v = commit_locked(t_once); t_once = -1; flush_locked(); ReleaseSRWLockExclusive(&g_lk);
    int ok = vks_wait(v, 20000000000ull);
    if (!ok) VKRED("one-shot submission %llu did not complete in 20 s", (unsigned long long)v);
    return ok ? 0 : -1;
}
