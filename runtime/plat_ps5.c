/* Orbitals PS5 — platform layer.
   FreeBSD/Orbis base (pthreads, mmap, clock_gettime) with PS5-specific
   overrides for identity mapping, system integration and crash output.

   Replaces plat.c when building for PS5. The build script selects one. */
#define _GNU_SOURCE
#include "cnt_ps5.h"
#include "rt.h"
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <dlfcn.h>
#include <signal.h>
#include <sched.h>
#include <errno.h>
#include <pthread.h>
#include <pthread_np.h>
#include <setjmp.h>
#include <semaphore.h>
#include <ucontext.h>

/* the SDK's virtual ranges (libps5platform.a): direct memory in 64 KiB units, zeroed at first commit */
#include <ps5platform/shm.h>
#include <ps5platform/kernel.h>
#include <ps5platform/libc.h>

int sceKernelUsleep(uint32_t microseconds);
int sceSystemServiceLoadExec(const char *path, const char *const *argv);

/* ======================================================= shared: logging */

__thread void* tls_thread;
int g_verbose = 1;
static FILE* g_logf;
static PMutex g_logm; static int g_logm_ok;

__thread FILE* g_log_redirect;

void logf_(int lvl, const char* fmt, ...){
  if(!g_logm_ok){ pm_init(&g_logm); g_logm_ok=1; }
  char buf[2048]; va_list ap; va_start(ap,fmt); vsnprintf(buf,sizeof buf,fmt,ap); va_end(ap);
  { FILE* rf=g_log_redirect; if(rf){ fputs(buf,rf); return; } }
  static u64 t0; u64 now=plat_ns(); if(!t0) t0=now;
  char tb[24]; snprintf(tb,sizeof tb,"[%7.2f] ",(double)(now-t0)/1e9);
  pm_lock(&g_logm);
  if(!g_logf){ char p[1200]; snprintf(p,sizeof p,"%s%s.log",g_exedir,g_exename[0]?g_exename:"switchrecomp"); g_logf=fopen(p,"w"); }
  if(g_logf){ static int bol=1; if(bol) fputs(tb,g_logf); fputs(buf,g_logf); size_t L=strlen(buf); bol= L && buf[L-1]=='\n'; fflush(g_logf); }
  if(lvl<=1 || g_verbose>=2) fputs(buf,stderr);
  pm_unlock(&g_logm);
}

void fatal(const char* fmt, ...){
  char buf[4096]; va_list ap; va_start(ap,fmt); vsnprintf(buf,sizeof buf,fmt,ap); va_end(ap);
  logf_(0,"FATAL: %s\n",buf);
  plat_message(buf,1,1);
  plat_exit(1,0);
}

/* A title ends by asking the shell to close it: exit() and returning from _start kill it, and the console then reports
   a crash over a run that worked (PS5_VulkanTemplate ps5/src/platform.c). The shell closes the title, its ports and
   threads with it, so the atexit handlers are not needed; the close is asynchronous, so this never returns. If the shell
   refuses, or has not closed the title within 10 s, _exit: a reported crash beats a title frozen with its threads running */
void plat_exit(int code, int run_atexit){
  (void)run_atexit;
  logf_(1,"exit status %d: asking the shell to close the title\n",code);
  fflush(NULL);
  int rc=sceSystemServiceLoadExec("exit", NULL);
  if(rc<0){ logf_(0,"the shell refused to close the title (0x%08x)\n",(unsigned)rc); fflush(NULL); _exit(code); }
  for(int i=0;i<100;i++) sceKernelUsleep(100000);
  logf_(0,"the shell has not closed the title after 10 s\n"); fflush(NULL);
  _exit(code);
}

/* the CRT's (link-title.sh app_crt.cpp) call after main returns */
void catchReturnFromMain(int status){ plat_exit(status,1); }

/* A title starts without a shell, so the runtime's environment switches (SWR_*, NXRT_*, the ones a PC launcher or shell
   sets) come from a file: one KEY=VALUE a line, # comments. A variable already set wins. Read before anything else
   looks at the environment; the file's lines are logged once the log is open (plat_env_log) */
static char g_env_seen[1024];
static i64 g_spin_ns=-1;   /* NXRT_SLEEP_SPIN_US in ns, -1 not read yet (plat_sleep_ns) */
void plat_env_file(const char* path){
  FILE* f=fopen(path,"r"); if(!f) return; char ln[1024]; size_t used=0;
  while(fgets(ln,sizeof ln,f)){
    if(!strchr(ln,'\n') && !feof(f)){ int ch; while((ch=fgetc(f))!=EOF && ch!='\n'){} continue; }   /* too long: skipped whole */
    char* s=ln; if(!memcmp(s,"\xEF\xBB\xBF",3)) s+=3;   /* a UTF-8 BOM from a Windows editor */
    while(*s==' '||*s=='\t') s++;
    size_t n=strcspn(s,"\r\n"); s[n]=0; if(!*s || *s=='#') continue;
    char* eq=strchr(s,'='); if(!eq || eq==s) continue;
    char* v=eq+1; while(*v==' '||*v=='\t') v++;              /* KEY = value is KEY=value */
    char* ke=eq; while(ke>s && (ke[-1]==' '||ke[-1]=='\t')) ke--; *ke=0;
    if(!*s) continue;
    if(getenv(s)) continue;   /* already set: that value wins, and is not this file's to log */
    setenv(s,v,0);
    int w=snprintf(g_env_seen+used,sizeof g_env_seen-used,"%s%s=%s",used? " " : "",s,v);
    if(w>0 && used+(size_t)w<sizeof g_env_seen) used+=(size_t)w; }
  fclose(f);
  { extern void cnt_env(void); cnt_env(); }   /* switches read before the file (constructors, an early sleep): read again */
  __atomic_store_n(&g_spin_ns,-1,__ATOMIC_RELAXED); }
void plat_env_log(void){ if(g_env_seen[0]) LOG("environment from Orbitals.env: %s\n",g_env_seen); }

/* ======================================================= mutex / condvar */

void pm_init(PMutex* m){ pthread_mutex_init(&m->l,NULL); }

extern PMutex g_klock;
/* NXRT_KLOCK_SPIN=N (200 by default, kernel.c has the sessions; 0 for none): the guest kernel's lock is tried N times (a pause between) before it blocks, as
   recompia's and longshot's locks spin before their system call. Read once, after Orbitals.env (the first pm_lock of it
   comes after: main.c reads the file first) */
static int g_klock_spin=-1;
void pm_lock(PMutex* m){
  if(m!=&g_klock){ pthread_mutex_lock(&m->l); return; }
  if(g_cnt_on) CNT_ADD(klock,1);
  if(!pthread_mutex_trylock(&m->l)) return;
  int spin=__atomic_load_n(&g_klock_spin,__ATOMIC_RELAXED);
  if(spin<0){ const char* e=getenv("NXRT_KLOCK_SPIN"); spin= e? atoi(e) : 200; if(spin<0) spin=0; if(spin>100000) spin=100000; __atomic_store_n(&g_klock_spin,spin,__ATOMIC_RELAXED); }
  u64 t0= g_cnt_on? plat_ns() : 0;
  int got=0;
  for(int i=0;i<spin && !got;i++){ __builtin_ia32_pause(); got= !pthread_mutex_trylock(&m->l); }
  if(!got) pthread_mutex_lock(&m->l);
  if(g_cnt_on){ u64 d=plat_ns()-t0; CNT_ADD(klock_busy,1); CNT_ADD(klock_busy_ns,d);
    KThread* k=kthread_cur(); if(k){ CNT_ADD(t_busy[k->id%CNT_T],1); CNT_ADD(t_busy_ns[k->id%CNT_T],d); } } }

void kernel_wake_flush(void);
void pm_unlock(PMutex* m){ pthread_mutex_unlock(&m->l); if(m==&g_klock) kernel_wake_flush(); }   /* NXRT_WAKE_LATE's wakes */

void pc_init(PCond* c){
  pthread_condattr_t a; pthread_condattr_init(&a);
  pthread_condattr_setclock(&a,CLOCK_MONOTONIC);
  pthread_cond_init(&c->c,&a); pthread_condattr_destroy(&a);
}

void pc_signal(PCond* c){ pthread_cond_signal(&c->c); }

void pc_broadcast(PCond* c){ pthread_cond_broadcast(&c->c); }

int pc_wait(PCond* c, PMutex* m, i64 ns){
  if(ns<0){ pthread_cond_wait(&c->c,&m->l); return 0; }
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  u64 t=(u64)ts.tv_sec*1000000000ull+ts.tv_nsec+(u64)ns;
  ts.tv_sec=t/1000000000ull; ts.tv_nsec=t%1000000000ull;
  return pthread_cond_timedwait(&c->c,&m->l,&ts)==ETIMEDOUT;
}

/* ======================================================= threads */

/* Stacks that grow as they are used (Longshot Oberon's host/ps5 design). libkernel takes a stack of 2 MiB or more from
   the title's flexible memory, about 400 MiB in all (the SDK's thread wrap, platform/src/threads.c), and a guest thread
   asks for 64 MiB: the third one failed (Orbitals' third console boot). Backed whole in direct memory, dozens of them
   would take gigabytes next to the game's heap. So such a stack reserves its whole size and a guard unit below it, and
   backs only its top STACK_FIRST; a page-not-present fault in the reserved part below what is backed backs it down to
   the faulting unit and the access is retried (plat_stack_grow, from the SIGSEGV handlers). Only the stack's own thread
   faults on it, so growing takes no lock; it maps direct memory with the kernel's calls alone, which take no lock
   either, so a stack that grows inside malloc or the SDK's range calls cannot deadlock on them. A thread's stack is
   freed by a reaper once the thread has ended (pthread_join), whether it returned or called plat_thread_exit. */
#define STACK_UNIT  PS5_KERNEL_DIRECT_ALIGNMENT
#define STACK_FIRST (256u<<10)
#define STACK_GROWN (2u<<20)   /* smaller stacks keep the SDK wrap's: 2 MiB in direct memory */
#define STACK_SLOTS 1024
typedef struct { void* base; uintptr_t low, high, backed; int64_t* direct; } GrowStack;   /* usable [low, high) */
static GrowStack g_stacks[STACK_SLOTS];
static pthread_mutex_t g_stacks_lock=PTHREAD_MUTEX_INITIALIZER;

/* backs [from, s->backed) with direct memory, unit by unit; 0 when all of it is backed */
static int stack_back(GrowStack* s, uintptr_t from){
  while(s->backed>from){
    uintptr_t at=s->backed-STACK_UNIT; int64_t start=-1;
    if(sceKernelAllocateDirectMemory(0,sceKernelGetDirectMemorySize(),STACK_UNIT,STACK_UNIT,PS5_KERNEL_DIRECT_TYPE_CPU,&start)) return -1;
    void* mapped=(void*)at;
    if(sceKernelMapDirectMemory(&mapped,STACK_UNIT,PS5_KERNEL_PROT_CPU_READ|PS5_KERNEL_PROT_CPU_WRITE,PS5_KERNEL_MAP_FIXED,start,PS5_KERNEL_PAGE_SIZE)
       || mapped!=(void*)at){ sceKernelReleaseDirectMemory(start,STACK_UNIT); return -1; }
    s->direct[(at-s->low)/STACK_UNIT]=start;
    s->backed=at;
  }
  return 0; }

/* The slot stops matching (high 0) before its range goes back: a new stack can get the same range at once, and its growth
   faults must not find this slot (plat_stack_grow scans without a lock). base stays set, so the slot is reused only once
   all of it is released */
static void stack_free(GrowStack* s){
  uintptr_t high=s->high;
  pthread_mutex_lock(&g_stacks_lock); __atomic_store_n(&s->high,0,__ATOMIC_RELEASE); pthread_mutex_unlock(&g_stacks_lock);
  ps5_vrange_release(s->base,high-(uintptr_t)s->base);   /* unmaps the backed units too */
  for(uintptr_t at=s->backed; at<high; at+=STACK_UNIT) sceKernelReleaseDirectMemory(s->direct[(at-s->low)/STACK_UNIT],STACK_UNIT);
  free(s->direct); s->direct=NULL;
  pthread_mutex_lock(&g_stacks_lock); s->base=NULL; pthread_mutex_unlock(&g_stacks_lock); }

static GrowStack* stack_alloc(size_t size){
  size=(size+STACK_UNIT-1)&~(size_t)(STACK_UNIT-1);
  GrowStack* s=NULL;
  pthread_mutex_lock(&g_stacks_lock);
  for(int i=0;i<STACK_SLOTS && !s;i++) if(!g_stacks[i].high && !g_stacks[i].base) s=&g_stacks[i];
  if(s) s->base=(void*)1;   /* taken while it is set up */
  pthread_mutex_unlock(&g_stacks_lock);
  if(!s) return NULL;
  void* base=NULL; int64_t* direct=calloc(size/STACK_UNIT,sizeof *direct);
  if(!direct || ps5_vrange_reserve(size+STACK_UNIT,NULL,STACK_UNIT,&base)){ free(direct); s->base=NULL; return NULL; }
  s->base=base; s->low=(uintptr_t)base+STACK_UNIT; s->backed=s->low+size; s->direct=direct;   /* the unit below low: the guard */
  if(stack_back(s,s->backed-STACK_FIRST)){
    for(uintptr_t at=s->backed; at<s->low+size; at+=STACK_UNIT) sceKernelReleaseDirectMemory(direct[(at-s->low)/STACK_UNIT],STACK_UNIT);
    ps5_vrange_release(base,size+STACK_UNIT); free(direct); s->base=NULL; return NULL; }
  __atomic_store_n(&s->high,s->low+size,__ATOMIC_RELEASE);
  return s; }

/* a SIGSEGV at addr: 1 when it was a stack growing into its reserved part, now backed down to it (retry the access) */
int plat_stack_grow(void* addr, int not_present){
  if(!not_present) return 0;
  uintptr_t a=(uintptr_t)addr;
  for(int i=0;i<STACK_SLOTS;i++){
    GrowStack* s=&g_stacks[i]; uintptr_t high=__atomic_load_n(&s->high,__ATOMIC_ACQUIRE);
    if(!high || a<s->low || a>=high) continue;
    if(a>=s->backed) return 0;   /* backed already: not a growth fault */
    uintptr_t unit=a&~(uintptr_t)(STACK_UNIT-1), from= unit>s->low? unit-STACK_UNIT : s->low;   /* one unit more, fewer faults */
    stack_back(s,from);
    return s->backed<=unit;   /* the faulting unit is backed, even if the extra one below it could not be */
  }
  return 0; }

typedef struct Reap { struct Reap* next; pthread_t th; GrowStack* stack; } Reap;
static Reap* g_reap; static pthread_mutex_t g_reap_lock=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_reap_wake=PTHREAD_COND_INITIALIZER;
static void* reaper(void* unused){
  (void)unused;
  pthread_mutex_lock(&g_reap_lock);
  for(;;){
    while(!g_reap) pthread_cond_wait(&g_reap_wake,&g_reap_lock);
    Reap* r=g_reap; g_reap=r->next;
    pthread_mutex_unlock(&g_reap_lock);
    pthread_join(r->th,NULL); stack_free(r->stack); free(r);
    pthread_mutex_lock(&g_reap_lock);
  } }
static void reaper_start(void){ pthread_t t; if(!pthread_create(&t,NULL,reaper,NULL)) pthread_detach(t); }
static pthread_once_t g_reaper_once=PTHREAD_ONCE_INIT;

typedef struct { PThreadFn fn; void* arg; Reap* reap; } TArg;

/* every thread gets its own signal stack, so a stack fault (growth or overflow) on any thread reaches a handler */
#define ALT_STACK_BYTES 65536
typedef struct { void* alt; Reap* reap; } ThreadEnd;
static void thread_end(void* p){
  ThreadEnd* e=p;
  if(e->alt){ stack_t off={.ss_flags=SS_DISABLE}; sigaltstack(&off,NULL); free(e->alt); }
  if(e->reap){   /* joined once this thread has ended, so its stack is not freed under it */
    pthread_mutex_lock(&g_reap_lock); e->reap->next=g_reap; g_reap=e->reap; pthread_cond_signal(&g_reap_wake); pthread_mutex_unlock(&g_reap_lock); } }
static void* tstart(void* p){
  TArg a=*(TArg*)p; free(p);
  ThreadEnd e={malloc(ALT_STACK_BYTES),a.reap};
  if(e.alt){ stack_t ss={.ss_sp=e.alt,.ss_size=ALT_STACK_BYTES}; if(sigaltstack(&ss,NULL)){ free(e.alt); e.alt=NULL; } }
  pthread_cleanup_push(thread_end,&e);   /* also runs when the thread ends in plat_thread_exit */
  a.fn(a.arg);
  pthread_cleanup_pop(1);
  return NULL; }

int plat_thread(PThreadFn fn, void* arg, size_t stack){
  TArg* a=malloc(sizeof *a); if(!a) return -1;
  a->fn=fn; a->arg=arg; a->reap=NULL;
  pthread_attr_t at; pthread_attr_init(&at);
  if(stack>=STACK_GROWN){
    pthread_once(&g_reaper_once,reaper_start);
    Reap* r=calloc(1,sizeof *r); GrowStack* s= r? stack_alloc(stack) : NULL;
    if(!s){ free(r); free(a); pthread_attr_destroy(&at); return -1; }
    r->stack=s; a->reap=r;
    pthread_attr_setstack(&at,(void*)s->low,s->high-s->low);   /* a stack of its own: the SDK wrap creates it as asked */
    int e=pthread_create(&r->th,&at,tstart,a); pthread_attr_destroy(&at);
    if(e){ stack_free(s); free(r); free(a); return -1; }
    return 0;
  }
  pthread_attr_setstacksize(&at,stack);
  pthread_attr_setdetachstate(&at,PTHREAD_CREATE_DETACHED);
  pthread_t t; int r=pthread_create(&t,&at,tstart,a); pthread_attr_destroy(&at);
  if(r) free(a);
  return r? -1 : 0;
}

/* the SDK's exit runs the thread's C++ thread_local destructors first (vk_astc.cpp's t_ctx): libkernel's key pass runs
   in no set order and can free their emulated TLS storage before them (ps5platform/libc.h, src/cxa.c) */
void plat_thread_exit(void){ ps5_pthread_exit(NULL); }

/* NXRT_SLEEP_SPIN_US=<us> (0, off, by default): a sleep stops this much short of its end and spins the rest, as dkb's and
   recompia's do (a nanosleep on the console returns late; how late: NXRT_COUNT's host sleeps). Read once */
static i64 spin_ns(void){
  i64 v=__atomic_load_n(&g_spin_ns,__ATOMIC_RELAXED);
  if(v<0){ const char* e=getenv("NXRT_SLEEP_SPIN_US"); v= e? (i64)strtoll(e,NULL,10)*1000 : 0; if(v<0) v=0; __atomic_store_n(&g_spin_ns,v,__ATOMIC_RELAXED); }
  return v; }
void plat_sleep_ns(i64 ns){
  if(ns<=0){ sched_yield(); return; }
  u64 t0= g_cnt_on? plat_ns() : 0;
  i64 spin=spin_ns();
  if(spin){
    u64 end=(t0? t0 : plat_ns())+(u64)ns;
    if(ns>spin){ i64 s=ns-spin; struct timespec ts={s/1000000000,s%1000000000}; while(nanosleep(&ts,&ts)==-1 && errno==EINTR); }
    while(plat_ns()<end) __builtin_ia32_pause();
  } else {
    struct timespec ts={ns/1000000000,ns%1000000000};
    while(nanosleep(&ts,&ts)==-1 && errno==EINTR);
  }
  if(t0){ int b=cnt_sleep_bin(ns); CNT_ADD(sleep_n[b],1); CNT_ADD(sleep_req[b],ns); CNT_ADD(sleep_got[b],plat_ns()-t0); }
}

void plat_yield(void){ sched_yield(); }

void plat_thread_low_priority(void){
  /* PS5 priority is 256 (highest) to 767 (lowest); default is ~700 */
  pthread_setprio(pthread_self(), 750);
}

/* NXRT_PIN="main:0x1,guest:0x1ffc,xlate:0x1f00,gpu:0x1f00,t127:0x4": each thread sets its own CPU mask at its
   start by role (main = the game's main thread, guest = its other threads, xlate = the NVN translation threads, gpu = submit,
   completion and present), or by guest thread id (tN, before its role). Masks within the title's CPUs 0-12 (0x1fff).
   NXRT_PIN_PRIO="xlate:700,gpu:700": the role's priority after its own (256 highest .. 767; 700 the default, 640 the
   translation threads' own).
   Default (NXRT_PIN unset): the game's threads on CPUs 0-7 and ours on 8-12, each group on one CCX with its own L3 (recompia's
   split; session pin1/pin2: +1.2-1.4 fps moving; the main thread alone on a core lost 1-2.5). NXRT_PIN=off: no masks */
#define PIN_DEFAULT "main:0xff;guest:0xff;xlate:0x1f00;gpu:0x1f00"
int32_t scePthreadSetaffinity(pthread_t thread, uint64_t mask);
static u64 pin_lookup(const char* env, const char* key){
  const char* s=getenv(env);
  if(!s) s= !strcmp(env,"NXRT_PIN")? PIN_DEFAULT : "";
  size_t n=strlen(key);
  for(const char* p=s; *p; ){
    if(!strncmp(p,key,n) && p[n]==':') return strtoull(p+n+1,NULL,0);
    p+=strcspn(p,",;"); if(!*p) break; p++; }   /* ',' or ';' between entries (session.py splits a run's settings on ',') */
  return 0; }
void plat_pin(int role, u64 guest_id){
  static const char* const names[]={"main","guest","xlate","gpu"};
  if(role<0 || role>3) return;
  char key[32]; snprintf(key,sizeof key,"t%llu",(unsigned long long)guest_id);
  u64 m= guest_id? pin_lookup("NXRT_PIN",key) : 0;
  if(!m) m=pin_lookup("NXRT_PIN",names[role]);
  m&=0x1fffull;
  if(m){ int r=scePthreadSetaffinity(pthread_self(),m);
    static int said[4], failed; if(!said[role] || (r && !failed)){ said[role]=1; if(r) failed=1; LOG("pin: %s thread%s%s to CPUs %#llx (%d)\n",names[role],guest_id? " " : "",guest_id? key : "",(unsigned long long)m,r); } }
  u64 pr=pin_lookup("NXRT_PIN_PRIO",names[role]);
  if(pr>=256 && pr<=767) pthread_setprio(pthread_self(),(int)pr); }

void plat_thread_high_priority(void){
  pthread_setprio(pthread_self(), 650);
}

/* ======================================================= time */

/* The monotonic clock from the time stamp counter (invariant on the console's Zen 2), on CLOCK_MONOTONIC's scale from the
   first read: clock_gettime is a system call there, and the runtime reads the time tens of thousands of times a frame (the
   NVN layer's timing, plat_now_ns). MKW Pit Stop's PS5 clock is the same (ps5_loader_io.c plat_now_ns) */
u64 sceKernelGetTscFrequency(void);
static u64 g_tsc_base_ns, g_tsc_base, g_tsc_mul;   /* ns per tick << 40 */
static pthread_once_t g_tsc_once=PTHREAD_ONCE_INIT;
static inline u64 read_tsc(void){ u32 lo, hi; __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi)); return ((u64)hi<<32)|lo; }
static void tsc_init(void){
  u64 hz=sceKernelGetTscFrequency();
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  g_tsc_base_ns=(u64)ts.tv_sec*1000000000ull+ts.tv_nsec; g_tsc_base=read_tsc();
  if(hz) __atomic_store_n(&g_tsc_mul,(u64)(((__uint128_t)1000000000ull<<40)/hz),__ATOMIC_RELEASE); }
u64 plat_ns(void){
  pthread_once(&g_tsc_once,tsc_init);
  u64 mul=__atomic_load_n(&g_tsc_mul,__ATOMIC_ACQUIRE);
  if(!mul){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec; }
  u64 c=read_tsc(), d= c>g_tsc_base? c-g_tsc_base : 0;
  return g_tsc_base_ns+(u64)(((__uint128_t)d*mul)>>40);
}

u64 plat_thread_cpu_ns(void){
  struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
  return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec;
}

u64 plat_process_cpu_ns(void){
  struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts);
  return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec;
}

i64 plat_unix_time(void){ return (i64)time(NULL); }

/* The console's own time zone: its settings (SystemService params 4 and 5 on the PS5: the zone in minutes east of UTC, and
   whether summer time is on), which its clock shows. Read on the old PS5 set to UTC+10 without summer time: 4=600, 5=0;
   1-3 are the language and the date and time formats (the PS4's numbering, one lower from the zone on). libkernel's
   sceKernelConvertUtcToLocaltime is the fallback, as local - utc (36000 there): its zone table ends in 1992 (its record's
   last change, the third argument's i64 before u32 standard and summer seconds) and its dst output (3600) is not whether
   summer time is on now */
int sceSystemServiceParamGetInt(int id, int* value);
int sceKernelConvertUtcToLocaltime(time_t utc, time_t* local, void* record, int* dst_seconds);
i64 plat_tz_offset(void){
  enum { PARAM_TIME_ZONE = 4, PARAM_SUMMERTIME = 5 };
  int zone=0, summer=0;
  if(!sceSystemServiceParamGetInt(PARAM_TIME_ZONE,&zone) && !sceSystemServiceParamGetInt(PARAM_SUMMERTIME,&summer) && zone>=-14*60 && zone<=14*60)
    return (i64)(zone+(summer? 60 : 0))*60;
  time_t t=time(NULL), local=t; struct { long long last_change; unsigned standard, summer; } rec={0}; int dst=0;
  return sceKernelConvertUtcToLocaltime(t,&local,&rec,&dst)? 0 : (i64)(local-t);
}

/* ======================================================= virtual memory
   Anonymous mappings are charged to the title's small flexible budget and freed pages keep their contents, so guest
   memory lives in the SDK's virtual ranges: committed memory is direct memory, zero at its first commit, and a
   decommit that only partly covers a 64 KiB unit zeroes that part and keeps it accessible (mem.c works in 4 KiB
   steps, the kernel protects 16 KiB pages). */

int g_ww_ok;

int plat_ww_collect(u8* base, u64 size, void (*cb)(u64)){
  (void)base; (void)size; (void)cb; return -1;
}

u8* plat_vm_reserve(u64 size){
  void* base=NULL;
  return ps5_vrange_reserve(size,NULL,0x10000,&base)? NULL : (u8*)base;
}

/* Guest memory the GPU shares (an imported pool, nvn/host/vm_ps5.c) is never given to the SDK's commit or decommit: they set the CPU's access
   only, which would take the GPU's from under the pool, if only for a moment. Its pages are committed already (the import needs them) */
static int commit_gap(uintptr_t lo, uintptr_t hi, void* prot){ return ps5_vrange_commit((void*)lo,hi-lo,*(int*)prot)? -1 : 0; }
static int commit_shared(uintptr_t lo, uintptr_t hi, void* prot){
  return swr_ps5_gpu_protect(lo,hi,*(int*)prot==PS5_SHM_READ? PS5_KERNEL_PROT_CPU_READ : PS5_KERNEL_PROT_CPU_READ|PS5_KERNEL_PROT_CPU_WRITE); }

int plat_vm_commit(u8* p, u64 size){
  int prot=PS5_SHM_READ|PS5_SHM_WRITE;
  return swr_ps5_split(p,size,commit_gap,commit_shared,&prot,1);
}

static int decommit_gap(uintptr_t lo, uintptr_t hi, void* ctx){ (void)ctx; return ps5_vrange_decommit((void*)lo,hi-lo)? -1 : 0; }
/* a part of a shared page: zeroed as a decommit would, through the dirty tracker (nvn/nvn_dirty.c dm_guest_write_prepare unprotects the pages
   it holds and marks them written, keeping the GPU's access: host/vm_ps5.c), so no protection is changed behind its back */
static int decommit_shared(uintptr_t lo, uintptr_t hi, void* ctx){
  (void)ctx;
  extern void dm_guest_write_prepare(void* addr, size_t len);
  static int said; if(said++<8) logf_(1,"memory: decommit of %p+%#llx inside the pages of an imported pool: zeroed in place\n",(void*)lo,(unsigned long long)(hi-lo));
  dm_guest_write_prepare((void*)lo,hi-lo);
  memset((void*)lo,0,hi-lo);
  return 0; }

void plat_vm_decommit(u8* p, u64 size){
  swr_ps5_split(p,size,decommit_gap,decommit_shared,NULL,1);
}

void plat_vm_readonly(u8* p, u64 size){
  int prot=PS5_SHM_READ;
  swr_ps5_split(p,size,commit_gap,commit_shared,&prot,1);
}

/* The NVN layer on RADV is the console's only renderer and needs guest address == host address: each region of
   rt.h's console layout is reserved exactly where the game is told it is (mem_init keeps the gaps from the game). */
int plat_identity_early(void){
  extern int g_identity_mem;
  static const struct { const char* name; u64 lo, hi; } region[]={
    {"alias",PS5_ALIAS_BASE,PS5_ALIAS_BASE+PS5_ALIAS_SIZE}, {"heap and stack",HEAP_BASE,PS5_STACK_BASE+STACK_SIZE},
    {"code",PS5_CODE_BASE,CODE_END}, {"kernel",PS5_KERN_BASE,PS5_KERN_END}};
  for(int i=0;i<(int)(sizeof region/sizeof region[0]);i++){
    int rc=ps5_vrange_reserve_at((void*)(uintptr_t)region[i].lo,region[i].hi-region[i].lo);
    if(rc) fatal("Could not reserve the game's %s region (%llx-%llx): 0x%08x.",region[i].name,
                 (unsigned long long)region[i].lo,(unsigned long long)region[i].hi,(unsigned)rc);
    LOG("memory: %s region %llx-%llx reserved\n",region[i].name,(unsigned long long)region[i].lo,(unsigned long long)region[i].hi);
  }
  g_identity_mem=1;
  return 1;
}

/* ======================================================= dynamic loading */

void* plat_dl_open(const char* path){ return dlopen(path,RTLD_NOW|RTLD_LOCAL); }

void* plat_dl_sym(void* h, const char* n){ return dlsym(h,n); }

/* ======================================================= filesystem */

int plat_mkdir(const char* p){ return mkdir(p,0755); }

int plat_is_dir(const char* p){ struct stat s; return !stat(p,&s) && S_ISDIR(s.st_mode); }

typedef struct { DIR* d; char path[1024]; } PD_;

int plat_dir_open(PDir* d, const char* path){
  PD_* p=malloc(sizeof *p); p->d=opendir(path);
  if(!p->d){ free(p); return -1; }
  strncpy(p->path,path,1023); p->path[1023]=0; d->h=p; return 0;
}

int plat_dir_next(PDir* d){
  PD_* p=d->h; struct dirent* e;
  while((e=readdir(p->d))){
    if(!strcmp(e->d_name,".")||!strcmp(e->d_name,"..")) continue;
    strncpy(d->name,e->d_name,511); d->name[511]=0;
    char f[1600]; snprintf(f,sizeof f,"%s/%s",p->path,e->d_name);
    struct stat s; if(stat(f,&s)) continue;
    d->is_dir=S_ISDIR(s.st_mode); d->size=(u64)s.st_size; return 1;
  }
  return 0;
}

void plat_dir_close(PDir* d){ PD_* p=d->h; closedir(p->d); free(p); }

u64 plat_file_size(const char* p){ struct stat s; if(stat(p,&s)) return 0; return (u64)s.st_size; }

int plat_pread(FILE* f, void* buf, u64 size, u64 off){
  return (int)pread(fileno(f),buf,size,(off_t)off);
}

/* ======================================================= system info */

int plat_ncpu(void){
  /* a title's threads run on CPUs 0-12 (MKW Pit Stop ps5_threads.c, from the SDK's PROBE.md) */
  return 13;
}

void plat_battery(int* pct, int* chg){
  /* Console: always powered. */
  *pct=100; *chg=1;
}

/* ======================================================= crash guard */

__thread void* plat_guard_rec;

void plat_guard_enter(void* rec){ plat_guard_rec=rec; }

void* plat_guard_get(void){ return plat_guard_rec; }

volatile int g_driver_recovered;

static void sighandler(int sig, siginfo_t* si, void* uc_){
  /* a stack growing into its reserved part (the page-fault error code's bit 0 clear: not present) */
  if(sig==SIGSEGV && plat_stack_grow(si->si_addr,!(((ucontext_t*)uc_)->uc_mcontext.mc_err&1))) return;
  plat_jmpbuf* b=(plat_jmpbuf*)plat_guard_get();
  if(b){
    { extern void gpu_crash_note(void); gpu_crash_note(); }
    plat_guard_enter(NULL); g_driver_recovered++;
    logf_(0,"  (signal %d inside the video driver, recovered: only that effect is missing)\n",sig);
    siglongjmp(*b,1);
  }
  extern void crash_report(void* host_pc, void* fault_addr, int sig);
  void* pc=NULL;
#if defined(__x86_64__)
  ucontext_t* uc=(ucontext_t*)uc_;
  pc=(void*)uc->uc_mcontext.mc_rip;
#elif defined(__aarch64__)
  (void)uc_;
#else
  (void)uc_;
#endif
  crash_report(pc,si->si_addr,sig);
  plat_exit(128+sig,0);
}

void plat_install_crash_handler(void){
  struct sigaction sa; memset(&sa,0,sizeof sa);
  sa.sa_sigaction=sighandler; sa.sa_flags=SA_SIGINFO|SA_ONSTACK;
  static char altstack[65536]; stack_t ss;
  ss.ss_sp=altstack; ss.ss_size=sizeof altstack; ss.ss_flags=0;
  sigaltstack(&ss,NULL);
  sigaction(SIGSEGV,&sa,NULL); sigaction(SIGBUS,&sa,NULL);
  sigaction(SIGILL,&sa,NULL);  sigaction(SIGFPE,&sa,NULL);
}

/* ======================================================= desktop message
   PS5 has no desktop dialogs; log to stderr (which the klog capture picks up). */

void plat_message(const char* text, int error, int wait){
  (void)wait;
  fprintf(stderr, "%s: %s\n", error? "ERROR" : "INFO", text);
  fflush(stderr);
}

/* ======================================================= profiler stubs */

/* plat_prof_start: prof_ps5.c */

/* ======================================================= thread sampling
   SIGPROF-based, same approach as the POSIX build. On PS5's FreeBSD the
   signal context gives the interrupted PC from uc_mcontext.mc_rip. */

typedef struct { pthread_t t; u64 stack_lo, stack_top; } HostThread;   /* its stack (0 0 unknown), bounding the frame walk */
/* A request: the target and its stack, then its number, all published before the signal. The handler reads the number first,
   so what it then reads is that request's (a later request's target or stack would show with that request's target, and the
   check turns it away), and it answers in that number's slot: a late answer to a request that timed out (its post left on the
   semaphore) is neither taken for the next thread's nor written over it */
static volatile u64 g_samp_lo, g_samp_top, g_samp_req; static pthread_t g_samp_target;
static struct { volatile u64 pc, caller, req; volatile int cpu; } g_samp_res[8];
int32_t sceKernelGetCurrentCpu(void);
int plat_last_sample_cpu=-1;
static sem_t g_samp_sem;
extern char __ehdr_start[];   /* lld: the title's image; its code ends before its data (g_samp_res) */
static int g_samp_init;
static pthread_mutex_t g_samp_lk=PTHREAD_MUTEX_INITIALIZER;

static void samp_handler(int s, siginfo_t* si, void* uc){
  (void)s; (void)si;
  u64 r=__atomic_load_n(&g_samp_req,__ATOMIC_ACQUIRE);
  u64 slo=__atomic_load_n(&g_samp_lo,__ATOMIC_ACQUIRE), top=__atomic_load_n(&g_samp_top,__ATOMIC_ACQUIRE);
  if(!pthread_equal(pthread_self(),__atomic_load_n(&g_samp_target,__ATOMIC_ACQUIRE))){ sem_post(&g_samp_sem); return; }   /* a late signal */
  u64 pc=0, caller=0;
#if defined(__x86_64__)
  pc=(u64)((ucontext_t*)uc)->uc_mcontext.mc_rip;
  /* the profiler's caller: the runtime function a sample in a system library (a lock, a wait, a system call) came from, the
     first return address into the title on the frame-pointer chain (the runtime and the libraries linked into the title keep
     rbp frames; a first stack word into the title named lifted functions whose pointers sat on the stack). The interrupted
     sp must be on the thread's own stack (not the signal stack of a fault handler it was in) and each frame above the last,
     below the stack's top: system code keeps other values in rbp, and a read outside the stack faulted in this handler */
  { const ucontext_t* u=(const ucontext_t*)uc; u64 lo=(u64)(uintptr_t)__ehdr_start, hi=(u64)(uintptr_t)g_samp_res;
    u64 sp=(u64)u->uc_mcontext.mc_rsp, fp=(u64)u->uc_mcontext.mc_rbp;
    if(slo && top>=16 && sp>=slo && sp<top)
      for(int i=0;i<16 && fp>=sp && fp<=top-16 && !(fp&7);i++){
        const u64* f=(const u64*)(uintptr_t)fp; u64 ret=f[1];
        if(ret>=lo && ret<hi){ caller=ret; break; }
        if(f[0]<=fp) break;
        fp=f[0]; } }
#else
  (void)uc; (void)slo; (void)top;
#endif
  g_samp_res[r&7].pc=pc; g_samp_res[r&7].caller=caller; g_samp_res[r&7].cpu= g_cnt_on? sceKernelGetCurrentCpu() : -1;
  __atomic_store_n(&g_samp_res[r&7].req,r,__ATOMIC_RELEASE);
  sem_post(&g_samp_sem);
}

void* plat_thread_self(void){
  HostThread* h=malloc(sizeof *h); if(!h) return NULL;
  h->t=pthread_self(); h->stack_lo=h->stack_top=0;
  pthread_attr_t a; void* lo; size_t n;
  if(!pthread_attr_init(&a)){
    if(!pthread_attr_get_np(h->t,&a) && !pthread_attr_getstack(&a,&lo,&n) && lo && n){ h->stack_lo=(u64)(uintptr_t)lo; h->stack_top=h->stack_lo+n; }
    pthread_attr_destroy(&a); }
  return h;
}

void plat_thread_forget(void* h){ free(h); }

int plat_thread_pc_caller(void* hv, u64* pc, u64* caller);
int plat_thread_pc(void* hv, u64* pc){ u64 c; return plat_thread_pc_caller(hv,pc,&c); }
int plat_thread_pc_caller(void* hv, u64* pc, u64* caller){
  HostThread* h=hv; if(!h) return 0;
  pthread_mutex_lock(&g_samp_lk);
  if(!g_samp_init){
    sem_init(&g_samp_sem,0,0);
    struct sigaction sa; memset(&sa,0,sizeof sa);
    sa.sa_sigaction=samp_handler; sa.sa_flags=SA_SIGINFO|SA_RESTART|SA_ONSTACK;   /* a grown stack has no room under its frontier for the frame */
    sigaction(SIGPROF,&sa,NULL);
    g_samp_init=1;
  }
  int ok=0;
  __atomic_store_n(&g_samp_target,h->t,__ATOMIC_RELEASE);
  __atomic_store_n(&g_samp_lo,h->stack_lo,__ATOMIC_RELEASE);
  __atomic_store_n(&g_samp_top,h->stack_top,__ATOMIC_RELEASE);
  u64 req=__atomic_add_fetch(&g_samp_req,1,__ATOMIC_ACQ_REL);
  if(!pthread_kill(h->t,SIGPROF)){
    struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts);
    ts.tv_nsec+=50000000;
    if(ts.tv_nsec>=1000000000){ ts.tv_sec++; ts.tv_nsec-=1000000000; }
    while(!sem_timedwait(&g_samp_sem,&ts))   /* posts of earlier, timed-out requests are drained */
      if(__atomic_load_n(&g_samp_res[req&7].req,__ATOMIC_ACQUIRE)==req){ *pc=g_samp_res[req&7].pc; *caller=g_samp_res[req&7].caller; plat_last_sample_cpu=g_samp_res[req&7].cpu; ok= *pc!=0; break; }
  }
  pthread_mutex_unlock(&g_samp_lk);
  return ok;
}

int plat_addr_module(u64 a, char* name, int n, u64* off){
  Dl_info di; if(!dladdr((void*)(uintptr_t)a,&di) || !di.dli_fname) return 0;
  const char* b=strrchr(di.dli_fname,'/');
  snprintf(name,n,"%s%s%s",b? b+1 : di.dli_fname,
           di.dli_sname? ":" : "", di.dli_sname? di.dli_sname : "");
  *off= di.dli_saddr? a-(u64)(uintptr_t)di.dli_saddr : a-(u64)(uintptr_t)di.dli_fbase;
  return 1;
}

int plat_addr_base(u64 a, char* name, int n, u64* off){
  Dl_info di; if(!dladdr((void*)(uintptr_t)a,&di) || !di.dli_fname) return 0;
  const char* b=strrchr(di.dli_fname,'/');
  snprintf(name,n,"%s",b? b+1 : di.dli_fname);
  *off=a-(u64)(uintptr_t)di.dli_fbase; return 1;
}

int plat_text_input(const u16* def, u16* out, int max){
  (void)def; (void)out; (void)max; return -1;
}
