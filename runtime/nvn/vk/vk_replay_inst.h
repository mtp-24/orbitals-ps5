// The replay's copies (NXRT_VK_PARALLEL, vk_replay_select.c): vk_replay.c is compiled once as copy 0 and again as copies 1 to 3 (vk_replay_1.c ..
// vk_replay_3.c), each with all of its file-scope state its own, so up to four translation workers can each replay a submission. Included first by vk_replay.c: every name the replay
// exports becomes its copy's own; the rest of the backend calls the vkr_* of vk_replay.h, which vk_replay_select.c sends to the calling worker's copy
#pragma once
#ifndef VKR_INSTANCE
#define VKR_INSTANCE 0
#endif
#if VKR_INSTANCE == 0
#define VKR_N(n) vkr0_##n
#elif VKR_INSTANCE == 1
#define VKR_N(n) vkr1_##n
#elif VKR_INSTANCE == 2
#define VKR_N(n) vkr2_##n
#else
#define VKR_N(n) vkr3_##n
#endif
#define vkr_init VKR_N(init)
#define vkr_shutdown VKR_N(shutdown)
#define vkr_sub_begin VKR_N(sub_begin)
#define vkr_exec VKR_N(exec)
#define vkr_exec_stop VKR_N(exec_stop)
#define vkr_sub_end VKR_N(sub_end)
#define vkr_queue_activate VKR_N(queue_activate)
#define vkr_queue_forget VKR_N(queue_forget)
#define vkr_set_origin_lower_left VKR_N(set_origin_lower_left)
#define vkr_set_queue_origin_lower_left VKR_N(set_queue_origin_lower_left)
#define vkr_set_depth_zero VKR_N(set_depth_zero)
#define vkr_copy VKR_N(copy)
#define vkr_fill VKR_N(fill)
#define vkr_update VKR_N(update)
#define vkr_fence VKR_N(fence)
#define vkr_fmt_as_ct VKR_N(fmt_as_ct)
#define vkr_stats VKR_N(stats)
#define vkr_counts VKR_N(counts)
#define vkr_frame VKR_N(frame)
#define vkr_gputime_next VKR_N(gputime_next)
#define vkr_passdump_next VKR_N(passdump_next)
#define vkr_rawdump VKR_N(rawdump)
#define vkr_texdump_next VKR_N(texdump_next)
#define vkr_bview_forget VKR_N(bview_forget)
#define vkr_rt_kept VKR_N(rt_kept)
#define vkr_state_walk VKR_N(state_walk)
#define vkr_state_size VKR_N(state_size)
#define vkr_state_get VKR_N(state_get)
#define vkr_state_put VKR_N(state_put)
#define g_cur_sh_pub VKR_N(cur_sh_pub)
#define clear_vert_spv VKR_N(clear_vert_spv)
#define clear_f_frag_spv VKR_N(clear_f_frag_spv)
#define clear_u_frag_spv VKR_N(clear_u_frag_spv)
#define clear_i_frag_spv VKR_N(clear_i_frag_spv)
