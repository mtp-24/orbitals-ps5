/* SwitchRecomp by MZ Labs, Copyright 2026 MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
#ifndef SWR_AUDIO_QUEUE_H
#define SWR_AUDIO_QUEUE_H
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

/* frames of 2 (stereo) or 6 (5.1: FL FR FC LFE BL BR) channels */
#define SWR_AQ_MAX_CHANNELS 6

/* one continuous source timeline, interpolation across IPC packets included. frames that don't fit yet stay with
   the producer */
typedef struct {
  float* pcm;
  unsigned channels;
  unsigned capacity,head,count,waiting;
  uint64_t accepted,consumed;
  double phase,rate;
  float previous[SWR_AQ_MAX_CHANNELS],envelope;
  int primed;
  unsigned reserve,prime;   /* adaptive reserve and start threshold, frames (4800/2400 by default) */
  uint64_t skipped;         /* digital silence dropped above twice the reserve */
} SwrAudioQueue;

static int swr_aq_init_channels(SwrAudioQueue* q,unsigned capacity,unsigned channels){
  memset(q,0,sizeof *q);
  if(channels!=2 && channels!=SWR_AQ_MAX_CHANNELS) return 0;
  q->pcm=calloc((size_t)capacity*channels,sizeof(float));
  q->channels=channels; q->capacity=q->pcm?capacity:0; q->rate=1; q->reserve=4800; q->prime=2400; return q->pcm!=NULL;
}
static int swr_aq_init(SwrAudioQueue* q,unsigned capacity){ return swr_aq_init_channels(q,capacity,2); }
static void swr_aq_free(SwrAudioQueue* q){ free(q->pcm); memset(q,0,sizeof *q); }
/* pcm holds frames of q->channels channels */
static unsigned swr_aq_push(SwrAudioQueue* q,const float* pcm,unsigned frames){
  unsigned take=q->capacity-q->count, nc=q->channels; if(take>frames) take=frames;
  for(unsigned i=0;i<take;i++){
    unsigned at=(q->head+q->count+i)%q->capacity;
    for(unsigned ch=0;ch<nc;ch++){ float x=pcm[i*nc+ch]; q->pcm[at*nc+ch]=isfinite(x)?x:0; }
  }
  q->count+=take; q->accepted+=take; return take;
}
static void swr_aq_pop(SwrAudioQueue* q){
  for(unsigned ch=0;ch<q->channels;ch++) q->previous[ch]=q->pcm[q->head*q->channels+ch];
  q->head=(q->head+1)%q->capacity; q->count--; q->consumed++;
}
static int swr_aq_head_silent(const SwrAudioQueue* q){
  for(unsigned ch=0;ch<q->channels;ch++) if(q->pcm[q->head*q->channels+ch]!=0) return 0;
  return 1;
}
/* out gets frames of q->channels channels */
static void swr_aq_render(SwrAudioQueue* q,float* out,unsigned frames,int smooth){
  const unsigned nc=q->channels;
  /* 100ms is the adaptive reserve. a producer giving half real time ends up around half speed, playback never
     speeds up to throw away backlog */
  /* digital silence queued beyond twice the reserve is only delay (a renderer that ran ahead before a stream
     opened): it goes without being heard, real samples are never dropped */
  while(q->count>2*q->reserve && swr_aq_head_silent(q)){ swr_aq_pop(q); q->skipped++; }
  double target=smooth?(double)q->count/(double)q->reserve:1.0;
  if(target>1) target=1; if(target<.02) target=.02;
  if(!smooth) q->rate=1;
  for(unsigned i=0;i<frames;i++){
    float* o=out+(size_t)i*nc;
    if(!q->primed){
      q->waiting++;
      if(q->count && (q->count>=q->prime || q->waiting>=q->prime)){
        swr_aq_pop(q); q->primed=1; q->envelope=1; q->rate=target;
      } else { for(unsigned ch=0;ch<nc;ch++) o[ch]=0; continue; }
    }
    if(!q->count){
      /* a real stall can't give future samples, so fade the held end to silence without moving the source cursor
         and pick that cursor back up after */
      for(unsigned ch=0;ch<nc;ch++) o[ch]=q->previous[ch]*q->envelope;
      q->envelope-=1.f/240.f; if(q->envelope<0) q->envelope=0; continue;
    }
    if(q->envelope<1){
      q->envelope+=1.f/240.f; if(q->envelope>1) q->envelope=1;
      for(unsigned ch=0;ch<nc;ch++) o[ch]=q->previous[ch]*q->envelope;
      continue;
    }
    for(unsigned ch=0;ch<nc;ch++) o[ch]=q->previous[ch]+(q->pcm[q->head*nc+ch]-q->previous[ch])*(float)q->phase;
    q->rate+=(target-q->rate)*.0005;
    q->phase+=q->rate;
    if(q->phase>=1){ q->phase-=1; swr_aq_pop(q); }
  }
}
#endif
