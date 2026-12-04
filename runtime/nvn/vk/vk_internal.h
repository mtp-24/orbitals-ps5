// The Vulkan backend's shared state (src/nxrt/vk; docs/m5-vulkan.md). One device, one universal queue, one GPU timeline.
#pragma once
#include "vk_fn.h"
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// The most translation workers (NXRT_VK_PARALLEL, NXRT_VK_SPLIT_WAYS): one replay copy each (vk_replay_select.c), with its own recording slot (vk_submit.c),
// memory tables (vk_mem.c) and fence list (gfx_vk.c), chosen by swr_tls.vkr
enum { VKR_COPIES = 4 };

#ifdef __cplusplus
extern "C" {
#endif

// The runtime's log (host/log.c) and clock; tests that run without nxrt_core supply their own (tests/vk_test.h)
void nxrt_logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
uint64_t now_ns(void);
#define VKLOG(...) nxrt_logf("[vk] " __VA_ARGS__)
// at most 8 lines per call site: a failure that repeats every frame must not become the log (500,000 lines of out-of-memory cost more than the failures)
#define VKRED(...) do { static int n_; if (n_ < 8) { n_++; nxrt_logf("[vk] [RED] " __VA_ARGS__); } } while (0)

// Optional device extensions and features the replay (M5-C) will want; 1 = enabled on this device
typedef struct {
    int mesh_shader, custom_border, custom_border_noformat, xfb, xfb_streams, depth_clip_control, index_u8, cond_render, provoking_last, null_descriptor,
        eds2_logic_op, eds2_patch_points, eds3, viewport_swizzle_nv, memory_budget, present_id, present_wait, swap_maint1, line_raster,
        vertex_divisor, prim_list_restart, stencil_export, fs_interlock, blend_adv, gs_passthrough_nv, viewport_array2_nv, feedback_loop,
        color_write_enable, view_min_lod, mem_report, depth_clamp_01, push_descriptor, gpl, sparse_buffer, sparse_aliased, sparse_image, bc, astc_ldr, mirror_clamp_edge,
        minmax_filter, debug_utils, surface_maint1, fmt_4444, vertex_input_dynamic, device_fault, pipe_exec,
        ext_mem_host;   // VK_EXT_external_memory_host: guest memory imported as a pool's memory (vk_mem.c, the PS5 only)
    int checkpoints;   // VK_NV_device_diagnostic_checkpoints: 1 = before each dispatch, 2 = draws too (NXRT_VK_CHECKPOINTS=all), 0 = off (=0, or not NVIDIA)
    int corpus_ok;   // everything the translated corpus declares (docs/m5-record-shaders.md section 7): draw parameters, subgroup ballot / vote / shuffle, formatless storage images, gather, geometry
    uint32_t subgroup_stages, subgroup_ops, subgroup_size;
} vk_caps;

typedef enum {
    VK_NO_CONTRACTION_OFF,
    VK_NO_CONTRACTION_HULL,
    VK_NO_CONTRACTION_GRAPHICS,
} vk_no_contraction;

typedef struct {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue q;
    uint32_t qfam, api;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceTexelBufferAlignmentProperties texel_align;
    uint32_t max_push_desc;                   // VK_KHR_push_descriptor: maxPushDescriptors (0 without the extension)
    int shared_volatile;                      // make translated shared-memory accesses volatile (vkspv_volatile_shared)
    int warp_sync;                            // scoped workaround for the particle sort (vk_shader.c)
    vk_no_contraction no_contraction;         // arithmetic precision workaround for materials and world-space transforms
    VkShaderStageFlags sg32_stages;           // stages eligible for 32 lanes (requiredSubgroupSize), as NVN's: 0 = none
    int compute32_particle_sort_only;         // RADV NAVI10/NAVI14: other compute shaders keep native subgroups
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg32;   // the chained structure (requiredSubgroupSize 32)
    VkPhysicalDeviceMemoryProperties memp;
    VkPhysicalDeviceFeatures f10;             // enabled core 1.0 features
    VkPhysicalDeviceVulkan11Features f11;
    VkPhysicalDeviceVulkan12Features f12;
    VkPhysicalDeviceVulkan13Features f13;
    vk_caps has;
    VkDebugUtilsMessengerEXT dbg;
    int validation;
    _Atomic uint32_t val_errors, val_warnings;   // validation messages (tests require 0 errors)
    SRWLOCK qlock;                    // external synchronisation of the queue: submits, sparse binds, presents
    VkSemaphore tl;                   // the GPU timeline: submission k signals k
    _Atomic uint64_t tl_assigned;     // highest value handed out (gfx_sub_commit's fence)
    _Atomic uint64_t tl_submitted;    // highest value submitted to the queue
    _Atomic uint64_t tl_done;         // highest value whose GPU work and CPU side effects are complete
    VkPipelineCache pcache;
    _Atomic uint64_t presents;        // presents handed to the GPU: retirement also waits 3 of them (the present thread samples images without the timeline)
    _Atomic int presenting;
    _Atomic int lost;                 // the device was lost (reported once by vk_lost)
    int up;                           // device usable
} vk_device;
extern vk_device g_vk;

typedef struct { int validation; int headless; const char *device_hint; } vk_dev_opts;
int vk_dev_open(const vk_dev_opts *o, const char *const *inst_exts, uint32_t n_inst_exts);   // 0 = up; -1 = no usable Vulkan 1.3 device (logged)
void vk_dev_close(void);
const char *vk_vendor_name(uint32_t vendor);
int vk_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);   // -1 = none
void vk_name(uint64_t handle, VkObjectType type, const char *name);   // debug-utils object name (validation builds)
// A lost device (#12, #17): the first VK_ERROR_DEVICE_LOST logs what the GPU was doing (the checkpoints each stage reached) and the driver's fault report
void vk_lost(const char *where, VkResult r);
void vk_report_checkpoints(void);                             // a progress snapshot can also be taken during a stall
uint64_t vk_checkpoint(VkCommandBuffer cb, char kind, const char *key, uint32_t x, uint32_t y, uint32_t z, int indirect);   // the checkpoint's number, 0 when off
uint64_t vk_ck_next(void);
const char *vk_ck_describe(uint64_t s, char *out, size_t n);   // a checkpoint as vk_lost prints it
void vk_ck_note(uint64_t s, const char *text);                 // what that draw bound, printed with it after a loss
// NVIDIA Nsight Aftermath (vk_aftermath.c, NXRT_VK_AFTERMATH=1): dumps on, before the device; the device's diagnostics config; every shader module goes through vk_module
int vk_am_init(void);
int vk_am_on(void);
const char *vk_am_dir(void);
void *vk_am_device_chain(void *next);
int vk_am_wait(int max_s);
VkResult vk_module(const VkShaderModuleCreateInfo *ci, VkShaderModule *m, const char *key, const char *what);
void vk_ck_args(VkCommandBuffer cb, uint64_t seq, VkBuffer b, VkDeviceSize o, uint32_t n);   // outside a pass: the GPU's own copy of a draw's indirect arguments, for the freeze report   // kind 'c' dispatch, 'd' draw

// One-shot command buffers on the universal queue (uploads at bring-up, readbacks, tests): begin, record, then submit and wait
VkCommandBuffer vk_once_begin(void);
int vk_once_end(VkCommandBuffer cb);   // submits, waits for completion; 0 on success

// Timeline helpers
int vk_tl_wait(uint64_t value, uint64_t timeout_ns);   // 1 = reached
uint64_t vk_tl_value(void);

// Barriers
void vk_image_barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                      VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
void vk_mem_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

// Device memory: blocks sub-allocated first-fit; big requests get a dedicated allocation
uint64_t vk_device_used(void);   // bytes this process holds in device-local allocations, by its own count
typedef struct { VkDeviceMemory mem; VkDeviceSize off, size; void *map; int block, sys, dev; } vk_alloc;   // sys: taken from system memory because device memory was full
uint64_t vk_sys_used(void);
extern _Thread_local int vk_rt_alloc;   // set around a render target's vk_alloc_mem: it stays in device memory past the budget (textures make way, evict_old)
int vk_alloc_mem(const VkMemoryRequirements *r, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, vk_alloc *out);
void vk_free_mem(vk_alloc *a);
void vk_alloc_stats(uint64_t *blocks, uint64_t *block_bytes, uint64_t *used_bytes, uint64_t *dedicated_bytes);
int vk_budget(uint64_t *device_local_budget, uint64_t *device_local_usage);   // VK_EXT_memory_budget; 0 when not available

// Deferred destruction: freed after the GPU passes the timeline value current at the call (vk_retire_poll runs them)
void vk_retire(void (*fn)(void *), void *arg);
void vk_retire_poll(void);

// SWR_TRACE spans (nvn_glue.c): a span from VTR0 to VTR1 on the calling thread while the trace window is open; names are string literals
extern volatile int g_swr_trace_on; unsigned long long swr_trace_ts(void); void swr_trace_span(const char *name, unsigned long long t0);
#define VTR0() unsigned long long vtr0_ = g_swr_trace_on ? swr_trace_ts() : 0
#define VTR1(name) do { if (vtr0_) swr_trace_span(name, vtr0_); } while (0)

#ifdef __cplusplus
}
#endif
