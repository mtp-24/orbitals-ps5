/* runtime/kernel.c's wake / sleep_nl pattern with NXRT_WAKE_LATE (the signal after the lock is released, queued per waker
   thread, flushed at unlock and before a wait) and NXRT_WAIT_SPIN_US (the waiter watches its flag with the lock released),
   as a model on the Mac: threads that wait (some with timeouts) on one lock, and wakers that hand tokens to them. A lost wake
   leaves a token unclaimed (a waiter with no timeout would hang: the watchdog fails the test). Also the pattern of
   svc_wait_cv: wake another thread, then sleep in the same hold.
   cc -O2 -pthread tests/test_wake_late.c -o /tmp/twl && /tmp/twl   (and with -fsanitize=thread) */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

typedef struct { pthread_cond_t cv; int woken, waiting; uint64_t got; } T;
static pthread_mutex_t g_klock = PTHREAD_MUTEX_INITIALIZER;
static int g_late, g_spin_ns;
enum { NW = 6, NK = 3, ROUNDS = 20000, WQ_N = 64 };
static T g_t[NW];
static __thread T* g_wq[WQ_N];
static __thread int g_wqn;
static uint64_t g_sent;

static uint64_t ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (uint64_t)ts.tv_sec*1000000000ull+ts.tv_nsec; }
static void flush(void){ while(g_wqn>0){ T* t=g_wq[--g_wqn]; pthread_cond_signal(&t->cv); } }
static void lock(void){ pthread_mutex_lock(&g_klock); }
static void unlock(void){ pthread_mutex_unlock(&g_klock); flush(); }
static void wake(T* t){ __atomic_store_n(&t->woken,1,__ATOMIC_RELEASE); if(g_late && g_wqn<WQ_N){ g_wq[g_wqn++]=t; return; } pthread_cond_signal(&t->cv); }
static int pc_wait(T* t, int64_t rel){
  if(rel<0){ pthread_cond_wait(&t->cv,&g_klock); return 0; }
  struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts); uint64_t a=(uint64_t)ts.tv_sec*1000000000ull+ts.tv_nsec+(uint64_t)rel;
  ts.tv_sec=a/1000000000ull; ts.tv_nsec=a%1000000000ull; return pthread_cond_timedwait(&t->cv,&g_klock,&ts); }
/* kernel.c sleep_nl, the same steps */
static int sleep_nl(T* t, int64_t timeout){
  int blocked=!t->woken && timeout!=0;
  if(blocked){
    flush();
    if(g_spin_ns){
      uint64_t now=ns(), stop=now+(uint64_t)g_spin_ns;
      if(timeout>0 && now+(uint64_t)timeout<stop) stop=now+(uint64_t)timeout;
      unlock();
      while(!__atomic_load_n(&t->woken,__ATOMIC_ACQUIRE) && ns()<stop) {}
      lock();
      if(timeout>0){ uint64_t spent=ns()-now; timeout= spent>=(uint64_t)timeout? 0 : timeout-(int64_t)spent; } } }
  if(timeout<0){ while(!t->woken) pc_wait(t,-1); return 1; }
  uint64_t end=ns()+(uint64_t)timeout;
  while(!t->woken){ uint64_t now=ns(); if(now>=end) return 0; pc_wait(t,(int64_t)(end-now)); }
  return 1; }

static int g_stop;
static void* waiter(void* a){
  T* t=a; unsigned seed=(unsigned)(uintptr_t)a;
  while(!__atomic_load_n(&g_stop,__ATOMIC_ACQUIRE)){
    lock();
    int64_t to= rand_r(&seed)%3==0? (int64_t)(rand_r(&seed)%200000) : -1;   /* a third with a timeout up to 200 us */
    t->woken=0; t->waiting=1;
    if(to<0 && __atomic_load_n(&g_stop,__ATOMIC_ACQUIRE)){ t->waiting=0; unlock(); break; }
    int ok=sleep_nl(t,to);
    t->waiting=0;
    if(ok) t->got++;
    unlock(); }
  return NULL; }
static void* waker(void* a){
  unsigned seed=(unsigned)(uintptr_t)a;
  for(int r=0;r<ROUNDS;r++){
    lock();
    T* t=&g_t[rand_r(&seed)%NW];
    if(t->waiting && !t->woken){ wake(t); __atomic_add_fetch(&g_sent,1,__ATOMIC_RELAXED); }
    if(rand_r(&seed)%4==0){   /* svc_wait_cv's shape: wake one, then sleep in the same hold (here: a short timed sleep) */
      T* u=&g_t[rand_r(&seed)%NW];
      if(u->waiting && !u->woken){ wake(u); __atomic_add_fetch(&g_sent,1,__ATOMIC_RELAXED); }
      pthread_cond_t c=PTHREAD_COND_INITIALIZER; flush();
      struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts); ts.tv_nsec+=20000; if(ts.tv_nsec>=1000000000){ ts.tv_sec++; ts.tv_nsec-=1000000000; }
      pthread_cond_timedwait(&c,&g_klock,&ts); }
    unlock(); }
  return NULL; }

static int run(int late, int spin_us){
  g_late=late; g_spin_ns=spin_us*1000; __atomic_store_n(&g_stop,0,__ATOMIC_RELEASE); g_sent=0;
  for(int i=0;i<NW;i++){ pthread_cond_init(&g_t[i].cv,NULL); g_t[i].woken=0; g_t[i].waiting=0; g_t[i].got=0; }
  pthread_t w[NW], k[NK];
  for(int i=0;i<NW;i++) pthread_create(&w[i],NULL,waiter,&g_t[i]);
  for(int i=0;i<NK;i++) pthread_create(&k[i],NULL,waker,(void*)(uintptr_t)(i+1));
  for(int i=0;i<NK;i++) pthread_join(k[i],NULL);
  /* every waiter still waiting without a timeout must be woken by a wake, never by itself: wake each once more, then stop */
  __atomic_store_n(&g_stop,1,__ATOMIC_RELEASE);
  uint64_t t0=ns();
  for(;;){
    int left=0; lock();
    for(int i=0;i<NW;i++) if(g_t[i].waiting){ left++; if(!g_t[i].woken){ wake(&g_t[i]); g_sent++; } }
    unlock();
    if(!left) break;
    if(ns()-t0>5000000000ull){ printf("FAIL late=%d spin=%d: a waiter did not wake in 5 s (a lost wake)\n",late,spin_us); return 1; }
    usleep(1000); }
  for(int i=0;i<NW;i++) pthread_join(w[i],NULL);
  uint64_t got=0; for(int i=0;i<NW;i++) got+=g_t[i].got;
  /* each wake sets woken on a waiting thread: it returns 1 for it, except a timed wait whose timeout won first is not
     possible (woken is checked before the timeout), so got == sent */
  if(got!=g_sent){ printf("FAIL late=%d spin=%d: %llu wakes sent, %llu taken\n",late,spin_us,(unsigned long long)g_sent,(unsigned long long)got); return 1; }
  printf("ok   late=%d spin=%dus: %llu wakes, all taken\n",late,spin_us,(unsigned long long)got);
  return 0; }

int main(void){
  int bad=0;
  bad|=run(0,0); bad|=run(1,0); bad|=run(0,20); bad|=run(1,20); bad|=run(1,2);
  return bad; }
