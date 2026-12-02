/* SwitchRecomp by MZ Labs, Copyright 2026 MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
#ifndef SWR_AUDIO_H
#define SWR_AUDIO_H
#include "rt.h"
#define SWR_AUDIO_FRAMES 240
extern int g_opt_audio_slowdown;
extern int g_opt_audio_channels;   /* ini audio_channels: 2, or 6 for 5.1 where the host outputs it (PS5) */
void swr_audio_init(void);
int swr_audio_volume(void);
void swr_audio_volume_set(int percent);
void swr_audio_set_low_latency(int on);
/* a source locked to the output: fn adds `frames` frames of `channels` channels into mix when the device takes them, 1 if it had any.
   0 when there is no output worker (the caller keeps pushing through swr_audio_submit_channels) */
int swr_audio_set_pull(int (*fn)(float* mix,unsigned frames,unsigned channels));
/* the picture's delay from the game's present to the screen: the output plays everything that much later (PS5) */
void swr_audio_set_video_delay_ns(u64 ns);
int swr_audio_output_channels(void);   /* 2, or 6 once a 5.1 device is open: what the game is told */
void swr_audio_submit_at(const float* stereo, unsigned frames, u64 sample_end);
/* frames of 2 or 6 (FL FR FC LFE BL BR) channels, converted to the output's */
void swr_audio_submit_channels(const float* samples, unsigned frames, unsigned channels, u64 sample_end);
int swr_audio_read_pcm16(u64 address,unsigned frames,unsigned channels,float volume,float* stereo);
void swr_audio_begin_update(SvcObj* o,unsigned blocks);
void swr_audio_configure_effects(SvcObj* o,const u8* effects,u32 count,u32 stride);
void swr_audio_destroy(SvcObj* o);
int swr_audio_mix(SvcObj* o,const u8* voices,u32 count,u32 stride,
  const u8* resources,u32 resources_size,const u8* mixes,u32 mixes_size,
  const u8* sinks,u32 sinks_size,u8* status,float* stereo);
#endif
