// NXRT_VK_BW_PROBE=1 (measurement, once at start): the GPU's write and copy bandwidth into the device memory every render target lives in. On the
// PS5 every buffer and image is direct memory of one type (radv_ps5_platform.c), measured as CPU-cached and coherent; if the GPU reaches it slower
// than its own memory, every pass at a high scene resolution pays for it (GPU time 16 -> 19 -> 29 ms from 1440p to 1620p to 1800p, steeper than the
// pixels). One fill of 256 MB and one 256 MB copy, timed with timestamps; a GPU of this class writes several hundred GB/s
#include "vk_internal.h"
#include <stdlib.h>

void vk_bw_probe(void) {
    const char *e = getenv("NXRT_VK_BW_PROBE"); if (!e || *e != '1') return;
    const VkDeviceSize n = 256ull << 20;
    VkBuffer b[2] = {0}; vk_alloc m[2] = {0}; int ok = 1;
    for (int i = 0; i < 2 && ok; i++) {
        VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
        if (vkCreateBuffer(g_vk.dev, &ci, NULL, &b[i]) != VK_SUCCESS) { ok = 0; break; }
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_vk.dev, b[i], &mr);
        if (vk_alloc_mem(&mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &m[i])) { ok = 0; break; }
        vkBindBufferMemory(g_vk.dev, b[i], m[i].mem, m[i].off);
    }
    VkQueryPool qp = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 6, 0};
    if (ok && vkCreateQueryPool(g_vk.dev, &qi, NULL, &qp) != VK_SUCCESS) ok = 0;
    if (ok) {
        VkCommandBuffer cb = vk_once_begin();
        vkCmdResetQueryPool(cb, qp, 0, 6);
        vkCmdFillBuffer(cb, b[0], 0, n, 0);   // warm: first touch of the pages
        vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
        vkCmdFillBuffer(cb, b[1], 0, n, 0x3f800000u);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
        vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 2);
        VkBufferCopy c = {0, 0, n}; vkCmdCopyBuffer(cb, b[1], b[0], 1, &c);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 3);
        if (vk_once_end(cb)) ok = 0;
    }
    uint64_t t[4] = {0};
    if (ok && vkGetQueryPoolResults(g_vk.dev, qp, 0, 4, sizeof t, t, sizeof t[0], VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        double per = g_vk.props.limits.timestampPeriod, fill_ns = (double)(t[1] - t[0]) * per, copy_ns = (double)(t[3] - t[2]) * per;
        VKLOG("bandwidth probe: 256 MB fill %.2f ms (%.0f GB/s written), 256 MB copy %.2f ms (%.0f GB/s read + written)", fill_ns / 1e6,
              fill_ns > 0 ? (double)n / fill_ns : 0.0, copy_ns / 1e6, copy_ns > 0 ? 2.0 * (double)n / copy_ns : 0.0);
    } else VKLOG("bandwidth probe: could not run (no memory or no queries)");
    if (qp) vkDestroyQueryPool(g_vk.dev, qp, NULL);
    for (int i = 0; i < 2; i++) { if (b[i]) vkDestroyBuffer(g_vk.dev, b[i], NULL); if (m[i].mem) vk_free_mem(&m[i]); }
}
