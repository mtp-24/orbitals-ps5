// from nxnative dm/gfx/nvn/nvn_mtl.h (MIT, (c) seedds), the backend interface the NVN recording layer calls; mtl_* renamed gfx_*.
// Backends: null (gfx_null.c), Vulkan (src/nxrt/vk). Keep in step with nxnative's header when porting fixes.
// (nxnative) Metal execution layer of the NVN null device (C interface): memory pool = zero-copy MTLBuffer, submit = MTLCommandBuffer, sync = MTLSharedEvent.
// Ordering convention (to avoid repeating the GO_MAP_SHARE corrupted-picture mistake of the x86 route): every visible effect of "GPU completion" (sync object ready, event values, counters)
// happens only after the Metal command buffer has actually completed; CPU-side waits look only at the completed value of the MTLSharedEvent.
#pragma once
#include <stdint.h>
#include <stddef.h>

void gfx_init(void);
void gfx_vbuf_stats(uint64_t *resolve, uint64_t *reuse, uint64_t *set, uint64_t *skip, uint64_t *copies, uint64_t *copy_bytes);
void gfx_set_depth_zero(int on);          // NVN depth mode: 1 = near is 0 (D3D / Metal), 0 = near is -w (GL, NVN's default); picks the vertex shaders' entry point (see shader_load in nvn_mtl.m)
void gfx_set_origin_lower_left(int on);   // NVN window origin: 1 = lower left (GL, NVN's default), 0 = upper left (D3D / Metal); see nvn_mtl.m
void gfx_set_queue_origin_lower_left(int on); // Raster flip captured at NVN queue creation; selected under the submit lock.
void bf_want_note(const char *key);

// Memory pool: [mem, mem+size) is expanded outward to page boundaries to build a zero-copy buffer; look up the buffer and offset by GPU address (= CPU address)
void gfx_pool_add(const void *mem, uint64_t size);
void gfx_pool_del(const void *mem);
// memory pool Finalize: evict the textures built on this pool (pool object address) from the storage-sharing table
void gfx_alias_drop_pool(const void *pool);
int gfx_addr(uint64_t addr, uint64_t len, void **buf, uint64_t *off);   // 1 on success; buf is a (__bridge) id<MTLBuffer>

typedef struct {
    uint32_t pso, cps, shaders, dss;
    uint32_t view_nonnull, view_slots, live_tex, sview_nonnull;
    uint32_t pools;
    uint64_t pool_adds;
    uint32_t c1_bufs; uint64_t c1_alloc, c1_data;   // Shader c1 constant segment: buffer count (4 MiB blocks + dedicated 64 KiB), allocated bytes, actual bytes
} gfx_res_count;
void gfx_res_counts(uint32_t tick, const char *why);   // Print one line of resource counts (the host calls it per tick / event, see dm_res_report_register in dm.h)
void gfx_res_snapshot(gfx_res_count *out);

// One submit: begin -> several operations -> commit (returns the fence value at which this submit completes)
void gfx_prepare(void);                                // the first submission's prepare step (prewarm, pipeline prebuild): no GPU work, called outside the graphics gate
void gfx_sub_begin(void);
void gfx_queue_activate(uint64_t serial);              // submit lock held: restore this queue's persistent GPU state
void gfx_queue_forget(uint64_t serial);                // finalize: discard its state, including guest object pointers
void gfx_sub_copy(uint64_t src, uint64_t dst, uint64_t n);               // Buffer copy in GPU ordering
void gfx_sub_event(volatile uint32_t *val, uint32_t mode, uint32_t v);   // Write the event value after completion (0 write / 1 add)
void gfx_sub_counter(uint64_t addr, uint32_t type);                       // Write the counter record after completion
uint64_t gfx_sub_commit(void);
// Parallel translation (NXRT_VK_PARALLEL): two workers translate consecutive submissions of one queue at once; their commits keep the order
int gfx_parallel(void);                                                  // 1 when the backend has the second worker's state ready
void gfx_worker(int w);                                                  // the calling thread translates as worker w (0 or 1)
void gfx_order(uint64_t ticket);                                         // the calling worker's next submission commits in ticket order (0: no order)
void gfx_state_copy(int from, int to, uint64_t serial);                  // a queue's persistent GPU state from one worker's to the other's
void gfx_state_walk(int w, uint64_t serial, const uint64_t *h, int n, const void *stop);   // worker w's state of that queue advanced over a submission's lists, untranslated (to stop, a record of the last list, when not NULL)
void gfx_exec_stop(const void *stop);                                    // the calling worker's gfx_exec ends at this record of the list it starts with (NULL: at its end); one submission split between the workers
typedef void (*gfx_commit_fn)(void *arg, uint64_t value);
void gfx_on_commit(gfx_commit_fn fn, void *arg);                         // the calling worker's next gfx_sub_commit tells fn its value once committed (it may be later: a parked ticket)

uint64_t gfx_last_fence(void);                       // Fence value of the most recent submit (0 = never submitted)
int gfx_wait(uint64_t fence, uint64_t timeout_ns);   // Returns 1 when the GPU has completed up to fence, 0 on timeout
int gfx_wait_acq(uint64_t fence, uint64_t timeout_ns);   // the same for a sync WindowAcquireTexture handed out (its own line in the wait ledger, DM_NVN_WAITS)
void gfx_finish(void);                               // Wait for all submitted commands to complete
void gfx_drain(void);                                // Wait for all commands on the queue (including presents) to complete: submit an empty command buffer and wait for it
void gfx_xv_window_tex(uint64_t serial);   // Register a window (swapchain) texture: the cross-submit validity ledger never collects it
// External producers (the Vulkan layer, dm/gfx/vk): the shared Metal device; a serial for one of their textures; present it once their event reaches ev_val (ticket for gfx_present_wait)
void *gfx_device(void);
void *gfx_device_classic(void);   // the same for a layer that draws only on classic queues: a device without Metal 4 (a virtual Mac) starts too, and its presents are dropped
uint64_t gfx_ext_tex(void *tex);
uint64_t gfx_present_ext(uint64_t serial, double period, void *ev, uint64_t ev_val, const int crop[4]);   // crop: x, y, w, h of the texture to show (NULL = all of it)
void gfx_present_wait(uint64_t ticket);   // as in nvn_obj.h: wait until that present has been handed to the GPU
