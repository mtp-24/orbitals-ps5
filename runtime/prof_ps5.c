/* The console's sampling profiler (profile=1). Every 5 ms each guest thread counts as running or waiting (its kernel state:
   blocked in an SVC or not), and each running one's host pc is sampled (SIGPROF through kernel_thread_pc). A pc in the
   recompiled code counts for the game function it is in (the module's entry table, sorted once); one in libkernel counts as
   a host-level wait (a runtime mutex, a condition, a sleep); one in the title's own code (the runtime) counts by its offset
   from the image (64-byte buckets; ps5/prof_symbols.py names them from build/ps5/link/link/llvm-pie.elf, linked at 0); any
   other counts by module (mostly the system's waits). dladdr names nothing in the title, so the title is bounded by its
   image (__ehdr_start) and its data. One window of counters per 10 s, written to <exe dir>/profile-<seconds>.txt, so a test takes
   the windows of its scene. */
#include "rt.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int kernel_threads(KThread** out, int max);
int kernel_thread_pc(KThread* t, u64* pc);

enum { THREADS = 256, FUNCS = 1 << 16, OFFS = 1 << 14, MODS = 16, TICK_NS = 5000000ull, WINDOW_NS = 10000000000ull };

typedef struct { u64 host, guest; } Entry;
static Entry* g_ent; static u32 g_nent; static u64 g_lo, g_hi;
extern char __ehdr_start[];   /* lld: the title's image. Its code ends before its data, so below this file's counters (.bss) */

typedef struct { u64 key; u32 n; } Bucket;   /* open addressing: key 0 is empty */
typedef struct {
  u64 id; char name[32];
  u32 ticks, running, game, runtime, wait, other;
  Bucket fn[64];   /* this thread's hottest game functions (a small table: its top few matter) */
} ThreadCount;

static ThreadCount g_tc[THREADS];   /* (also the end of the title's code for note) */
static Bucket g_fn[FUNCS], g_off[OFFS];
static struct { char name[48]; u32 n; } g_lib[MODS]; static int g_nlib;
static u64 g_samples;

static int ent_cmp(const void* a, const void* b){ u64 x=((const Entry*)a)->host, y=((const Entry*)b)->host; return x<y? -1 : x>y; }

static void count(Bucket* t, u32 size, u64 key){
  u32 k=(u32)((key*0x9E3779B97F4A7C15ull)>>40)&(size-1);
  for(u32 j=0;j<64;j++){ Bucket* b=&t[(k+j)&(size-1)]; if(!b->key || b->key==key){ b->key=key; b->n++; return; } } }

/* the game function a host pc is in, or 0 */
static u64 guest_of(u64 pc){
  if(pc<g_lo || pc>g_hi+0x100000) return 0;
  u32 lo=0, hi=g_nent; while(hi-lo>1){ u32 m=(lo+hi)/2; if(g_ent[m].host<=pc) lo=m; else hi=m; }
  return g_ent[lo].guest; }

static void note(ThreadCount* tc, u64 pc){
  g_samples++;
  u64 g=guest_of(pc);
  if(g){ tc->game++; count(g_fn,FUNCS,g); count(tc->fn,64,g); return; }
  u64 base=(u64)(uintptr_t)__ehdr_start;
  if(pc>=base && pc<(u64)(uintptr_t)g_tc){ tc->runtime++; count(g_off,OFFS,((pc-base)&~63ull)+1); return; }
  Dl_info di; const char* mod="(no module name)";
  if(dladdr((void*)(uintptr_t)pc,&di) && di.dli_fname){ mod=strrchr(di.dli_fname,'/'); mod= mod? mod+1 : di.dli_fname; }
  if(strstr(mod,"libkernel")){ tc->wait++; return; }
  tc->other++;
  int i; for(i=0;i<g_nlib && strcmp(g_lib[i].name,mod);i++);
  if(i==g_nlib && g_nlib<MODS){ snprintf(g_lib[i].name,sizeof g_lib[i].name,"%s",mod); g_lib[i].n=0; g_nlib++; }
  if(i<g_nlib) g_lib[i].n++; }

static void top(FILE* f, Bucket* t, u32 size, u64 total, int rows, const char* fmt){
  for(int r=0;r<rows;r++){
    int best=-1; u32 bn=0; for(u32 s=0;s<size;s++) if(t[s].key && !(t[s].n&0x80000000u) && t[s].n>bn){ bn=t[s].n; best=(int)s; }
    if(best<0 || bn*200ull<total) break;
    fprintf(f,fmt,100.0*bn/(total? total : 1),(unsigned long long)t[best].key); t[best].n|=0x80000000u; }
  for(u32 s=0;s<size;s++) t[s].n&=0x7FFFFFFFu; }

static void write_window(u64 seconds){
  char path[1200]; snprintf(path,sizeof path,"%sprofile-%04llu.txt",g_exedir,(unsigned long long)seconds);
  FILE* f=fopen(path,"w"); if(!f) return;
  fprintf(f,"profile: %llu pc samples in 10 s (one tick every %llu ms)\n\nthreads (of their ticks: running = not blocked in an SVC; "
            "of their pc samples: game code / runtime / libkernel waits / other libraries):\n",(unsigned long long)g_samples,TICK_NS/1000000ull);
  for(int i=0;i<THREADS;i++){ ThreadCount* t=&g_tc[i]; if(!t->ticks || !t->running) continue;
    u32 pcs=t->game+t->runtime+t->wait+t->other;
    fprintf(f,"  thread %3llu %-24s running %3.0f%%   game %3.0f%%  runtime %3.0f%%  waits %3.0f%%  other %3.0f%%\n",(unsigned long long)t->id,t->name,
            100.0*t->running/t->ticks,100.0*t->game/(pcs? pcs : 1),100.0*t->runtime/(pcs? pcs : 1),100.0*t->wait/(pcs? pcs : 1),100.0*t->other/(pcs? pcs : 1)); }
  fprintf(f,"\ngame functions (guest address, %% of all pc samples):\n"); top(f,g_fn,FUNCS,g_samples,40,"  %6.2f%%  %llx\n");
  fprintf(f,"\nruntime (offset in the title + 1, 64-byte buckets, %% of all pc samples):\n"); top(f,g_off,OFFS,g_samples,40,"  %6.2f%%  +%llx\n");
  fprintf(f,"\nother libraries:\n"); for(int i=0;i<g_nlib;i++) fprintf(f,"  %6.2f%%  %s\n",100.0*g_lib[i].n/(g_samples? g_samples : 1),g_lib[i].name);
  fprintf(f,"\nbusiest threads' game functions:\n");
  for(int i=0;i<THREADS;i++){ ThreadCount* t=&g_tc[i]; if(!t->ticks || t->running*2<t->ticks) continue;
    fprintf(f,"  thread %llu %s:\n",(unsigned long long)t->id,t->name); top(f,t->fn,64,t->game+t->runtime+t->wait+t->other,8,"    %6.2f%%  %llx\n"); }
  fclose(f); }

static void* prof_thread(void* arg){
  (void)arg;
  static KThread* th[THREADS];
  u64 start=plat_ns(), window=start;
  for(;;){
    plat_sleep_ns(TICK_NS);
    int n=kernel_threads(th,THREADS);
    for(int i=0;i<n;i++){ KThread* t=th[i]; if(!t || t->state!=1) continue;
      ThreadCount* tc=&g_tc[i];
      if(!tc->ticks){ tc->id=t->id; snprintf(tc->name,sizeof tc->name,"%s",t->name); }
      tc->ticks++;
      if(t->wait_kind) continue;
      tc->running++;
      u64 pc; if(kernel_thread_pc(t,&pc)) note(tc,pc); }
    u64 now=plat_ns();
    if(now-window>=WINDOW_NS){
      write_window((now-start)/1000000000ull);
      window=now; g_samples=0; g_nlib=0;
      memset(g_tc,0,sizeof g_tc); memset(g_fn,0,sizeof g_fn); memset(g_off,0,sizeof g_off); } }
  return NULL; }

void plat_prof_start(int boot){
  (void)boot;
  if(!g_mod || !g_mod->nentries) return;
  g_nent=g_mod->nentries; g_ent=malloc(sizeof *g_ent*g_nent); if(!g_ent) return;
  g_lo=~0ull; g_hi=0;
  for(u32 i=0;i<g_nent;i++){ g_ent[i].host=(u64)(uintptr_t)g_mod->entry_fn[i]; g_ent[i].guest=g_mod->entry_addr[i];
    if(g_ent[i].host<g_lo) g_lo=g_ent[i].host; if(g_ent[i].host>g_hi) g_hi=g_ent[i].host; }
  qsort(g_ent,g_nent,sizeof *g_ent,ent_cmp);
  pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setstacksize(&a,256*1024);
  if(pthread_create(&t,&a,prof_thread,NULL)==0) pthread_detach(t);
  pthread_attr_destroy(&a); }
