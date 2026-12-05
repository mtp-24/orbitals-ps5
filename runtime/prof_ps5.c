/* The console's sampling profiler (profile=1). Every 5 ms each guest thread counts as running or waiting (its kernel state:
   blocked in an SVC or not), and each running one's host pc is sampled (SIGPROF through kernel_thread_pc). A pc in the
   recompiled code counts for the game function it is in (the module's entry table, sorted once); one in libkernel counts as
   a host-level wait (a runtime mutex, a condition, a sleep); one in the title's own code (the runtime) counts by its offset
   from the image (64-byte buckets; ps5/prof_symbols.py names them from build/ps5/link/link/llvm-pie.elf, linked at 0); any
   other counts by module (mostly the system's waits). dladdr names nothing in the title, so the title is bounded by its
   image (__ehdr_start) and its data. One window of counters per 10 s, written to <exe dir>/profile-<seconds>.txt, so a test takes
   the windows of its scene. */
#include "cnt_ps5.h"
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
static Entry* g_ent; static u32 g_nent; static u64 g_lo, g_hi, g_end;   /* g_end: the lifted code's end (lift_end_ps5.c) */
void swr_lifted_end(void);
extern char __ehdr_start[];   /* lld: the title's image. Its code ends before its data, so below this file's counters (.bss) */

typedef struct { u64 key; u32 n; } Bucket;   /* open addressing: key 0 is empty */
typedef struct {
  u64 id; char name[32];
  u32 ticks, running, game, runtime, wait, other;
  Bucket fn[64];   /* this thread's hottest game functions (a small table: its top few matter) */
  Bucket rt[256];  /* its runtime samples by 64-byte bucket (many small ones: prof_symbols.py sums them by function) */
  u32 cpu[16];     /* NXRT_COUNT: its running samples by the CPU they ran on */
  u32 blocked; Bucket blk[64];   /* its blocked ticks by what it waits in: wait kind << 56 | svc << 48 | the game's return address */
} ThreadCount;

static ThreadCount g_tc[THREADS];
void (*prof_tls_report)(FILE*, unsigned long long);   /* set by tls_count_ps5.c in a measurement build */
int g_cnt_on; Cnt g_cnt;
/* NXRT_COUNT: every game-code sample by its offset in the title (64-byte buckets), written whole to hotpc-<s>.txt each window:
   ps5/order_file.py turns them into a linker symbol order (the hot lifted functions together) */
enum { HOTPC = 1 << 18 };
static Bucket* g_hotpc;
static void hotpc_write(u64 seconds){
  if(!g_hotpc) return;
  char path[1200]; snprintf(path,sizeof path,"%shotpc-%04llu.txt",g_exedir,(unsigned long long)seconds);
  FILE* f=fopen(path,"w"); if(!f) return;
  for(u32 i=0;i<HOTPC;i++) if(g_hotpc[i].key) fprintf(f,"%llx %u\n",(unsigned long long)g_hotpc[i].key-1,g_hotpc[i].n);
  fclose(f); memset(g_hotpc,0,sizeof *g_hotpc*HOTPC); }
void cnt_env(void){ const char* e=getenv("NXRT_COUNT"); g_cnt_on= e && *e=='1'; }   /* after Orbitals.env (plat_env_file) */
__attribute__((constructor)) static void cnt_init(void){ cnt_env(); }
static void cpus(FILE* f, const u32* c){ u32 n=0; for(int i=0;i<16;i++) n+=c[i]; if(!n) return;
  fprintf(f,"      on CPUs:"); for(int i=0;i<16;i++) if(c[i]) fprintf(f," %d:%.0f%%",i,100.0*c[i]/n); fprintf(f,"\n"); }
static void cnt_report(FILE* f, unsigned long long frames){
  static Cnt c; memcpy(&c,&g_cnt,sizeof c); memset(&g_cnt,0,sizeof g_cnt);   /* (a count racing the reset can be lost: fine for these) */
  double fr= frames? (double)frames : 1;
  fprintf(f,"\ncounters (NXRT_COUNT), a frame over %llu frames:\n",frames);
  fprintf(f,"  guest kernel lock: taken %.0f, found held %.1f, waited %.3f ms\n",c.klock/fr,c.klock_busy/fr,c.klock_busy_ns/fr/1e6);
  fprintf(f,"  guest waits that blocked %.1f; woken %.1f, wake to running %.3f ms in all (%.1f us each)\n    wake to running:",
          c.waits/fr,c.woken/fr,c.wake_ns/fr/1e6,c.woken? c.wake_ns/1e3/c.woken : 0.0);
  static const char* lb[CNT_LAT_BINS]={"<10us","<25us","<50us","<100us","<250us","<1ms",">=1ms"};
  for(int i=0;i<CNT_LAT_BINS;i++) fprintf(f," %s %.1f",lb[i],c.wake_bin[i]/fr); fprintf(f,"\n");
  static const char* sb[CNT_SLEEP_BINS]={"<50us","<200us","<1ms","<5ms","<20ms",">=20ms"};
  fprintf(f,"  host sleeps (asked / got, average us; count a frame):\n");
  for(int i=0;i<CNT_SLEEP_BINS;i++) if(c.sleep_n[i]) fprintf(f,"    %-7s %.1f a frame, asked %.0f us, got %.0f us\n",sb[i],c.sleep_n[i]/fr,c.sleep_req[i]/1e3/c.sleep_n[i],c.sleep_got[i]/1e3/c.sleep_n[i]);
  /* the three guest threads with the most game-code samples this window (the game thread first, as a rule) */
  int top3[3]={-1,-1,-1};
  for(int i=0;i<THREADS;i++){ if(!g_tc[i].ticks || !g_tc[i].game) continue;
    for(int k=0;k<3;k++) if(top3[k]<0 || g_tc[i].game>g_tc[top3[k]].game){ for(int j=2;j>k;j--) top3[j]=top3[j-1]; top3[k]=i; break; } }
  for(int k=0;k<3 && top3[k]>=0;k++){ const ThreadCount* t=&g_tc[top3[k]]; unsigned s=(unsigned)(t->id%CNT_T);
    fprintf(f,"  of these, thread %llu (game samples %u, %s): lock found held %.1f, waited %.3f ms; woken %.1f, wake to running %.3f ms\n",
            (unsigned long long)t->id,t->game,k? "next busiest" : "the busiest",c.t_busy[s]/fr,c.t_busy_ns[s]/fr/1e6,c.t_woken[s]/fr,c.t_wake_ns[s]/fr/1e6); }
  /* every thread in the table, by id (at most 48), its 6 pairs with the most blocked time: the busiest threads' waits lead
     to others' (a thread woken once a frame decides when the frame goes on) */
  u64 ids[48]; int nid=0; u32 nw0=sizeof c.wk/sizeof *c.wk;
  for(u32 i=0;i<nw0;i++){ if(!c.wk[i].n) continue; int j=0; while(j<nid && ids[j]!=c.wk[i].id) j++;
    if(j==nid && nid<48){ int q=nid++; while(q>0 && ids[q-1]>c.wk[i].id){ ids[q]=ids[q-1]; q--; } ids[q]=c.wk[i].id; } }
  for(int k=0;k<nid;k++){ u64 id=ids[k]; int best[6]; int nb=0; u32 nw=nw0;
    for(u32 i=0;i<nw;i++){ if(!c.wk[i].n || c.wk[i].id!=id) continue;   /* the 6 with the most blocked time, most first */
      int j;
      if(nb<6) j=nb++; else if(c.wk[best[5]].blocked_ns<c.wk[i].blocked_ns) j=5; else continue;
      best[j]=(int)i; for(;j>0 && c.wk[best[j]].blocked_ns>c.wk[best[j-1]].blocked_ns;j--){ int x=best[j]; best[j]=best[j-1]; best[j-1]=x; } }
    if(nb) fprintf(f,"  thread %llu woken by (blocked ms a frame, wakes a frame, wake to running us each; its svc and return address <- the waker):\n",(unsigned long long)id);
    for(int j=0;j<nb;j++){ const typeof(c.wk[0])* e=&c.wk[best[j]];
      fprintf(f,"    %6.3f ms %5.2f %6.1f us  svc 0x%x lr %llx <- %s %llu svc 0x%x %s %llx\n",e->blocked_ns/fr/1e6,e->n/fr,e->wake_ns/1e3/e->n,e->svc,(unsigned long long)e->lr,
              e->wid==~0ull? "timeout" : e->wid? "thread" : "runtime",e->wid==~0ull? 0ull : (unsigned long long)e->wid,e->wsvc,e->wid==~0ull? "asked ns" : e->wid? "lr" : "at",(unsigned long long)e->wlr); } }
  if(c.wk_lost) fprintf(f,"  (who-woke table full: %.1f wakes a frame not counted)\n",c.wk_lost/fr);
  fprintf(f,"  GPU waits: %.1f a frame, %.3f ms; of 1.5 ms or more %.2f a frame, %.3f ms\n",c.gpuw_n/fr,c.gpuw_ns/fr/1e6,c.gpuw_long/fr,c.gpuw_long_ns/fr/1e6); }
/* the focus thread: a host thread of the runtime the profile follows on its own (the NVN translation thread registers itself:
   hle_nvn.c aq_main), with its runtime offsets apart */
static void* g_focus; static ThreadCount g_ftc; static Bucket g_foff[OFFS], g_fwait[OFFS];   /* g_fwait: its waits by runtime caller */
int plat_thread_pc_caller(void* h, u64* pc, u64* caller);   /* (also the end of the title's code for note) */
static Bucket g_fn[FUNCS], g_off[OFFS];
static struct { char name[48]; u32 n; } g_lib[MODS]; static int g_nlib;
static u64 g_samples;

/* a system module's name for a pc outside the title (dladdr names nothing on the console): libkernel's module info, cached per
   MB. The info is the PS4's SceKernelModuleInfoEx (its size first, the name at +8); its exact size is not needed, the buffer is
   larger than either form */
int sceKernelGetModuleInfoFromAddr(const void* addr, int flags, void* info);
static struct { u64 mb; char name[40]; } g_where[512];
static const char* module_of(u64 pc){
  u64 mb=pc>>20; u32 k=(u32)(mb*2654435761u)&511;
  if(g_where[k].mb==mb+1) return g_where[k].name;
  static _Alignas(16) unsigned char info[0x800];
  memset(info,0,sizeof info); *(u64*)info=0x1A8;
  const char* name="(no module)";
  if(!sceKernelGetModuleInfoFromAddr((const void*)(uintptr_t)pc,1,info) && info[8]) name=(const char*)info+8;
  g_where[k].mb=mb+1; snprintf(g_where[k].name,sizeof g_where[k].name,"%s",name);
  return g_where[k].name; }

/* libkernel's own functions, by name: a sample inside it counts for the nearest one at or below its pc (dlsym of the names a
   runtime thread is likely in: a lock, a thread-local, a wait, the clock, a protection change) */
static const char* const k_kfn[]={"pthread_mutex_lock","pthread_mutex_unlock","pthread_mutex_trylock","pthread_getspecific","pthread_setspecific",
  "pthread_cond_wait","pthread_cond_timedwait","pthread_cond_signal","pthread_cond_broadcast","pthread_rwlock_rdlock","pthread_rwlock_unlock",
  "pthread_self","sched_yield","nanosleep","usleep","sceKernelUsleep","_umtx_op","clock_gettime","sceKernelMprotect","mprotect","sem_wait",
  "sem_post","sem_timedwait","ioctl","sceKernelWaitEqueue","sceKernelReadTsc","sceKernelGetCurrentCpu","scePthreadMutexLock",
  "scePthreadMutexUnlock","scePthreadGetspecific","__error","sigprocmask","pthread_kill","sceKernelMapDirectMemory","sceKernelQueryMemoryProtection"};
enum { KFN=sizeof k_kfn/sizeof *k_kfn };
static u64 g_kaddr[KFN]; static u32 g_kcnt[KFN], g_kother;
static void kfn_init(void){ for(int i=0;i<KFN;i++){ void* a=dlsym(RTLD_DEFAULT,k_kfn[i]); g_kaddr[i]=(u64)(uintptr_t)a; } }
static void kfn_note(u64 pc){
  int best=-1; u64 bd=~0ull;
  for(int i=0;i<KFN;i++) if(g_kaddr[i] && pc>=g_kaddr[i] && pc-g_kaddr[i]<bd){ bd=pc-g_kaddr[i]; best=i; }
  if(best>=0 && bd<0x4000) g_kcnt[best]++; else g_kother++; }

static int ent_cmp(const void* a, const void* b){ u64 x=((const Entry*)a)->host, y=((const Entry*)b)->host; return x<y? -1 : x>y; }

static void count(Bucket* t, u32 size, u64 key){
  u32 k=(u32)((key*0x9E3779B97F4A7C15ull)>>40)&(size-1);
  for(u32 j=0;j<64;j++){ Bucket* b=&t[(k+j)&(size-1)]; if(!b->key || b->key==key){ b->key=key; b->n++; return; } } }

/* the game function a host pc is in, or 0 */
static u64 guest_of(u64 pc){
  if(pc<g_lo || pc>=g_end) return 0;
  u32 lo=0, hi=g_nent; while(hi-lo>1){ u32 m=(lo+hi)/2; if(g_ent[m].host<=pc) lo=m; else hi=m; }
  return g_ent[lo].guest; }

static void note(ThreadCount* tc, u64 pc){
  g_samples++;
  u64 g=guest_of(pc);
  if(g){ tc->game++; count(g_fn,FUNCS,g); count(tc->fn,64,g);
    if(g_hotpc) count(g_hotpc,HOTPC,((pc-(u64)(uintptr_t)__ehdr_start)&~63ull)+1);
    return; }
  u64 base=(u64)(uintptr_t)__ehdr_start;
  if(pc>=base && pc<(u64)(uintptr_t)g_tc){ tc->runtime++; count(g_off,OFFS,((pc-base)&~63ull)+1); count(tc->rt,256,((pc-base)&~63ull)+1); return; }
  const char* mod=module_of(pc);
  if(strstr(mod,"libkernel")){ tc->wait++; if(tc==&g_ftc) kfn_note(pc); return; }
  tc->other++;
  int i; for(i=0;i<g_nlib && strcmp(g_lib[i].name,mod);i++);
  if(i==g_nlib && g_nlib<MODS){ snprintf(g_lib[i].name,sizeof g_lib[i].name,"%s",mod); g_lib[i].n=0; g_nlib++; }
  if(i<g_nlib) g_lib[i].n++; }

/* the rows with at least 1/cut of total (cut 200: 0.5 %) */
static void top_cut(FILE* f, Bucket* t, u32 size, u64 total, int rows, u64 cut, const char* fmt){
  for(int r=0;r<rows;r++){
    int best=-1; u32 bn=0; for(u32 s=0;s<size;s++) if(t[s].key && !(t[s].n&0x80000000u) && t[s].n>bn){ bn=t[s].n; best=(int)s; }
    if(best<0 || bn*cut<total) break;
    fprintf(f,fmt,100.0*bn/(total? total : 1),(unsigned long long)t[best].key); t[best].n|=0x80000000u; }
  for(u32 s=0;s<size;s++) t[s].n&=0x7FFFFFFFu; }
static void top(FILE* f, Bucket* t, u32 size, u64 total, int rows, const char* fmt){ top_cut(f,t,size,total,rows,200,fmt); }

void plat_prof_add_focus_thread(void* unused){ (void)unused; if(!g_focus) g_focus=plat_thread_self(); }

static void write_window(u64 seconds){
  char path[1200]; snprintf(path,sizeof path,"%sprofile-%04llu.txt",g_exedir,(unsigned long long)seconds);
  FILE* f=fopen(path,"w"); if(!f) return;
  fprintf(f,"profile: %llu pc samples in 10 s (one tick every %llu ms)\n\nthreads (of their ticks: running = not blocked in an SVC; "
            "of their pc samples: game code / runtime / libkernel waits / other libraries):\n",(unsigned long long)g_samples,TICK_NS/1000000ull);
  for(int i=0;i<THREADS;i++){ ThreadCount* t=&g_tc[i]; if(!t->ticks || !t->running) continue;
    u32 pcs=t->game+t->runtime+t->wait+t->other;
    fprintf(f,"  thread %3llu %-24s running %3.0f%%   game %3.0f%%  runtime %3.0f%%  waits %3.0f%%  other %3.0f%%\n",(unsigned long long)t->id,t->name,
            100.0*t->running/t->ticks,100.0*t->game/(pcs? pcs : 1),100.0*t->runtime/(pcs? pcs : 1),100.0*t->wait/(pcs? pcs : 1),100.0*t->other/(pcs? pcs : 1));
    if(g_cnt_on) cpus(f,t->cpu); }
  if(g_focus){ ThreadCount* t=&g_ftc; u32 pcs=t->game+t->runtime+t->wait+t->other;
    fprintf(f,"  focus thread                       samples %5u   game %3.0f%%  runtime %3.0f%%  waits %3.0f%%  other %3.0f%%\n",pcs,
            100.0*t->game/(pcs? pcs : 1),100.0*t->runtime/(pcs? pcs : 1),100.0*t->wait/(pcs? pcs : 1),100.0*t->other/(pcs? pcs : 1));
    if(g_cnt_on) cpus(f,t->cpu);
    fprintf(f,"\nfocus thread's runtime (offset + 1, %% of its samples):\n"); top_cut(f,g_foff,OFFS,pcs,600,10000,"  %6.2f%%  +%llx\n");   /* down to 0.01 %: its time is spread over many 64-byte buckets, and prof_symbols.py sums them by function */
    fprintf(f,"\nfocus thread's libkernel samples by the nearest named function (%% of its samples):\n");
    for(int i=0;i<KFN;i++) if(g_kcnt[i]) fprintf(f,"  %6.2f%%  %s%s\n",100.0*g_kcnt[i]/(pcs? pcs : 1),k_kfn[i],g_kaddr[i]? "" : " (not found)");
    fprintf(f,"  %6.2f%%  (none named within 16 KB)\n",100.0*g_kother/(pcs? pcs : 1));
    fprintf(f,"\nfocus thread's waits by runtime caller (return address + 1, %% of its samples):\n"); top(f,g_fwait,OFFS,pcs,30,"  %6.2f%%  +%llx\n"); }
  fprintf(f,"\ngame functions (guest address, %% of all pc samples):\n"); top(f,g_fn,FUNCS,g_samples,40,"  %6.2f%%  %llx\n");
  fprintf(f,"\nruntime (offset in the title + 1, 64-byte buckets, %% of all pc samples):\n"); top(f,g_off,OFFS,g_samples,40,"  %6.2f%%  +%llx\n");
  { extern int g_frames; static int last; if(prof_tls_report) prof_tls_report(f,(unsigned long long)(g_frames-last)); if(g_cnt_on) cnt_report(f,(unsigned long long)(g_frames-last)); last=g_frames; }
  fprintf(f,"\nother libraries:\n"); for(int i=0;i<g_nlib;i++) fprintf(f,"  %6.2f%%  %s\n",100.0*g_lib[i].n/(g_samples? g_samples : 1),g_lib[i].name);
  fprintf(f,"\nbusiest threads' game functions:\n");
  for(int i=0;i<THREADS;i++){ ThreadCount* t=&g_tc[i]; if(!t->ticks || t->running*2<t->ticks) continue;
    u64 pcs=t->game+t->runtime+t->wait+t->other;
    fprintf(f,"  thread %llu %s:\n",(unsigned long long)t->id,t->name); top(f,t->fn,64,pcs,8,"    %6.2f%%  %llx\n");
    fprintf(f,"   its runtime (offset + 1, %% of its samples):\n"); top_cut(f,t->rt,256,pcs,80,1000,"    %6.2f%%  +%llx\n"); }
  fprintf(f,"\nblocked time of the threads that run at least 20 %% (of their ticks; wait kind 0 SleepThread 1 objects 2 mutex 3 condvar 4 address, the SVC, "
            "the game's return address):\n");
  for(int i=0;i<THREADS;i++){ ThreadCount* t=&g_tc[i]; if(!t->ticks || t->running*5<t->ticks || !t->blocked) continue;
    fprintf(f,"  thread %llu %s: blocked %.0f%%\n",(unsigned long long)t->id,t->name,100.0*t->blocked/t->ticks);
    for(int r=0;r<6;r++){ int best=-1; u32 bn=0; for(int s=0;s<64;s++) if(t->blk[s].key && !(t->blk[s].n&0x80000000u) && t->blk[s].n>bn){ bn=t->blk[s].n; best=s; }
      if(best<0 || bn*50<t->ticks) break;
      u64 k=t->blk[best].key; t->blk[best].n|=0x80000000u;
      fprintf(f,"    %5.1f%%  kind %llu  svc 0x%02llx  lr %llx\n",100.0*bn/t->ticks,(unsigned long long)(k>>56),(unsigned long long)((k>>48)&0xFF),(unsigned long long)(k&0xFFFFFFFFFFFFull)); }
    for(int s=0;s<64;s++) t->blk[s].n&=0x7FFFFFFFu; }
  fclose(f); }

static void* prof_thread(void* arg){
  (void)arg;
  static KThread* th[THREADS];
  u64 start=plat_ns(), window=start;
  for(;;){
    plat_sleep_ns(TICK_NS);
    int n=kernel_threads(th,THREADS);
    /* NXRT_PROF_FOCUS=<guest thread id>: that thread's host thread is the focus thread instead of the NVN translation
       thread (its runtime time and its host waits by caller: where a game thread blocks inside the runtime) */
    static long long focus_id=-2; if(focus_id==-2){ const char* e=getenv("NXRT_PROF_FOCUS"); focus_id= e? atoll(e) : -1; }
    for(int i=0;i<n;i++){ KThread* t=th[i]; if(!t || t->state!=1) continue;
      if(focus_id>=0 && t->id==(u64)focus_id && t->host) g_focus=t->host;
      ThreadCount* tc=&g_tc[i];
      if(!tc->ticks){ tc->id=t->id; snprintf(tc->name,sizeof tc->name,"%s",t->name); }
      tc->ticks++;
      if(!t->wait_kind && t->svc_now==0x0B){ u64 lr=t->svc_lr; count(tc->blk,64,(0x0Bull<<48)|(lr&0xFFFFFFFFFFFFull)); tc->blocked++; }   /* SleepThread: no wait kind (it still counts as running, as before), listed as kind 0 svc 0x0b */
      if(t->wait_kind){ u32 svc=t->svc_now; u64 lr=t->svc_lr; tc->blocked++;
        count(tc->blk,64,((u64)(t->wait_kind&0xFF)<<56)|((u64)(svc&0xFF)<<48)|(lr&0xFFFFFFFFFFFFull)); continue; }
      tc->running++;
      u64 pc; if(kernel_thread_pc(t,&pc)){ note(tc,pc); if(g_cnt_on && plat_last_sample_cpu>=0 && plat_last_sample_cpu<16) tc->cpu[plat_last_sample_cpu]++; } }
    if(g_focus){ u64 pc, caller=0; if(plat_thread_pc_caller(g_focus,&pc,&caller)){ u32 r0=g_ftc.runtime, w0=g_ftc.wait; note(&g_ftc,pc);
        if(g_cnt_on && plat_last_sample_cpu>=0 && plat_last_sample_cpu<16) g_ftc.cpu[plat_last_sample_cpu]++;
        if(g_ftc.runtime!=r0) count(g_foff,OFFS,((pc-(u64)(uintptr_t)__ehdr_start)&~63ull)+1);
        else if(g_ftc.wait!=w0 && caller) count(g_fwait,OFFS,((caller-(u64)(uintptr_t)__ehdr_start)&~15ull)+1); } }
    u64 now=plat_ns();
    if(now-window>=WINDOW_NS){
      write_window((now-start)/1000000000ull); hotpc_write((now-start)/1000000000ull);
      window=now; g_samples=0; g_nlib=0;
      memset(g_tc,0,sizeof g_tc); memset(g_fn,0,sizeof g_fn); memset(g_off,0,sizeof g_off);
      memset(&g_ftc,0,sizeof g_ftc); memset(g_foff,0,sizeof g_foff); memset(g_fwait,0,sizeof g_fwait); memset(g_kcnt,0,sizeof g_kcnt); g_kother=0; } }
  return NULL; }

void plat_prof_start(int boot){
  (void)boot;
  if(!g_mod || !g_mod->nentries) return;
  g_nent=g_mod->nentries; g_ent=malloc(sizeof *g_ent*g_nent); if(!g_ent) return;
  g_lo=~0ull; g_hi=0;
  for(u32 i=0;i<g_nent;i++){ g_ent[i].host=(u64)(uintptr_t)g_mod->entry_fn[i]; g_ent[i].guest=g_mod->entry_addr[i];
    if(g_ent[i].host<g_lo) g_lo=g_ent[i].host; if(g_ent[i].host>g_hi) g_hi=g_ent[i].host; }
  qsort(g_ent,g_nent,sizeof *g_ent,ent_cmp);
  { u64 e=(u64)(uintptr_t)swr_lifted_end;   /* the marker behind the last lifted function; elsewhere (another link order), the old 1 MB */
    g_end= e>g_hi && e-g_hi<0x100000? e : g_hi+0x100000; }
  kfn_init();
  if(g_cnt_on) g_hotpc=calloc(HOTPC,sizeof *g_hotpc);
  if(g_cnt_on){ extern int scePthreadGetaffinity(pthread_t, unsigned long long*); unsigned long long m=0;
    int r=scePthreadGetaffinity(pthread_self(),&m); LOG("counters on (NXRT_COUNT): this thread's CPU mask %#llx (%d)\n",m,r); }
  pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setstacksize(&a,256*1024);
  if(pthread_create(&t,&a,prof_thread,NULL)==0) pthread_detach(t);
  pthread_attr_destroy(&a); }
