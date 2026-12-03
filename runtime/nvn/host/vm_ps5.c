/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* PS5: the Win32 virtual memory of host/linux/windows.h on the SDK's virtual ranges. A title's anonymous mappings are
   charged to its small flexible budget; a range's committed memory is direct memory, zero at its first commit. A
   release is given size 0 (Win32's rule) and the console has no /proc/self/maps, so reservations are remembered here. */
#include <windows.h>
#include <stdatomic.h>
#include <sched.h>
#include <time.h>
#include <ps5platform/shm.h>
#include <ps5platform/kernel.h>

typedef struct { uintptr_t base; size_t bytes; } Reservation;
static Reservation* g_res; static size_t g_nres, g_capres;
static pthread_mutex_t g_res_lock = PTHREAD_MUTEX_INITIALIZER;

static int shm_prot(DWORD p){ return p==PAGE_NOACCESS? 0 : p==PAGE_READONLY? PS5_SHM_READ : PS5_SHM_READ|PS5_SHM_WRITE; }

static int remember(void* base, size_t bytes){
  pthread_mutex_lock(&g_res_lock);
  if(g_nres==g_capres){
    size_t cap= g_capres? g_capres*2 : 64; Reservation* t=realloc(g_res,cap*sizeof *t);
    if(!t){ pthread_mutex_unlock(&g_res_lock); return -1; }
    g_res=t; g_capres=cap; }
  g_res[g_nres++]=(Reservation){(uintptr_t)base,bytes};
  pthread_mutex_unlock(&g_res_lock); return 0; }

static size_t forget(void* base){
  size_t bytes=0;
  pthread_mutex_lock(&g_res_lock);
  for(size_t i=0;i<g_nres;i++) if(g_res[i].base==(uintptr_t)base){ bytes=g_res[i].bytes; g_res[i]=g_res[--g_nres]; break; }
  pthread_mutex_unlock(&g_res_lock); return bytes; }

LPVOID swr_ps5_virtual_alloc(LPVOID a, SIZE_T n, DWORD type, DWORD prot){
  if(a && !(type&MEM_RESERVE))   /* commit inside a reservation */
    return ps5_vrange_commit(a,n,shm_prot(prot))? NULL : a;
  void* base=NULL;
  if(a){ if(ps5_vrange_reserve_at(a,n)) return NULL; base=a; }
  else if(ps5_vrange_reserve(n,NULL,PS5_KERNEL_DIRECT_ALIGNMENT,&base)) return NULL;
  if(remember(base,n) || ((type&MEM_COMMIT) && ps5_vrange_commit(base,n,shm_prot(prot)))){
    forget(base); ps5_vrange_release(base,n); return NULL; }
  return base; }

BOOL swr_ps5_virtual_free(LPVOID a, SIZE_T n, DWORD type){
  if(type==MEM_RELEASE){
    size_t bytes=forget(a);
    return bytes && ps5_vrange_release(a,bytes)==0; }
  return ps5_vrange_decommit(a,n)==0; }

/* Guest memory the GPU reaches at the CPU's address (vk_mem.c pool_import: an imported pool). Its GPU access is part of the page protection, so a
   protection change there (the dirty tracker write-protecting a page for the textures stored in it) keeps GPU read/write, or the GPU would lose
   the pool. Each import's range (whole 16 KiB pages) is an owner, kept sorted in g_olo/g_ohi under g_res_lock and never read without it. Owners
   overlap only when asked (shared 2: a pool imported over the pages of one still retiring); otherwise an insert over a range still there is
   refused and that pool stays mirrored. What the readers see, g_glo/g_ghi, is the owners' union: sorted ranges that neither overlap nor touch,
   rebuilt on each change inside a sequence count, and read from the page-fault path with no lock and no allocation: a reader copies what it
   needs and tries again if the count moved meanwhile (a seqlock). A page stays shared until its last owner is removed */
enum { GPU_RANGES = 8192 };
static uintptr_t g_olo[GPU_RANGES], g_ohi[GPU_RANGES];   /* the owners, sorted by start (then end); duplicates allowed */
static unsigned g_nown;
static _Atomic uintptr_t g_glo[GPU_RANGES], g_ghi[GPU_RANGES];
static _Atomic unsigned g_ngpu;   /* the union's ranges, g_glo/g_ghi[0..g_ngpu) sorted by address */
static _Atomic unsigned g_gseq;   /* odd while a writer changes the union */
/* the first union range ending above x, of n */
static unsigned gpu_first(uintptr_t x, unsigned n){
  unsigned l=0, h=n;
  while(l<h){ unsigned m=(l+h)/2; if(atomic_load_explicit(&g_ghi[m],memory_order_relaxed)<=x) l=m+1; else h=m; }
  return l; }
/* the union of the owners into g_glo/g_ghi, inside the sequence count; g_res_lock held */
static void gpu_union(void){
  atomic_fetch_add_explicit(&g_gseq,1,memory_order_relaxed); atomic_thread_fence(memory_order_release);
  unsigned k=0;
  for(unsigned i=0;i<g_nown;i++){
    if(k && g_olo[i]<=atomic_load_explicit(&g_ghi[k-1],memory_order_relaxed)){
      if(g_ohi[i]>atomic_load_explicit(&g_ghi[k-1],memory_order_relaxed)) atomic_store_explicit(&g_ghi[k-1],g_ohi[i],memory_order_relaxed); }
    else { atomic_store_explicit(&g_glo[k],g_olo[i],memory_order_relaxed); atomic_store_explicit(&g_ghi[k],g_ohi[i],memory_order_relaxed); k++; } }
  atomic_store_explicit(&g_ngpu,k,memory_order_relaxed);
  atomic_fetch_add_explicit(&g_gseq,1,memory_order_release); }
/* shared 1 or 2: add [a, a+n) as an owner; 1 done, 0 when the table is full or (shared 1) the range overlaps a shared one: the caller then does
   not share the range. shared 0: remove one owner of exactly that range (1, or 0 when there is none) */
int swr_ps5_gpu_range(void* a, size_t n, int shared){
  uintptr_t lo=(uintptr_t)a, hi=lo+n; int ok=0;
  pthread_mutex_lock(&g_res_lock);
  unsigned l=0, h=g_nown;   /* the first owner after (lo, hi) in the owners' order */
  while(l<h){ unsigned m=(l+h)/2; if(g_olo[m]<lo || (g_olo[m]==lo && g_ohi[m]<=hi)) l=m+1; else h=m; }
  if(shared){
    unsigned n0=atomic_load_explicit(&g_ngpu,memory_order_relaxed), i=gpu_first(lo,n0);
    if(g_nown<GPU_RANGES && (shared==2 || i==n0 || atomic_load_explicit(&g_glo[i],memory_order_relaxed)>=hi)){
      memmove(&g_olo[l+1],&g_olo[l],(g_nown-l)*sizeof *g_olo); memmove(&g_ohi[l+1],&g_ohi[l],(g_nown-l)*sizeof *g_ohi);
      g_olo[l]=lo; g_ohi[l]=hi; g_nown++; ok=1; } }
  else if(l && g_olo[l-1]==lo && g_ohi[l-1]==hi){
    memmove(&g_olo[l-1],&g_olo[l],(g_nown-l)*sizeof *g_olo); memmove(&g_ohi[l-1],&g_ohi[l],(g_nown-l)*sizeof *g_ohi); g_nown--; ok=1; }
  if(ok) gpu_union();
  pthread_mutex_unlock(&g_res_lock); return ok; }

/* [a, a+n) in address order as the parts outside the shared ranges (gap) and the parts inside them (shared). A gap stops at a shared range's
   whole pages, so a gap's protection never reaches a shared page (the kernel protects whole 16 KiB pages); a shared part is clipped to [a, a+n)
   exactly (callers round it out to its pages, which stay inside the range). When the table keeps changing under a reader, the rest of the run
   counts as shared (GPU access on pages that need none harms nothing; taking it from a pool's would) unless wait is set: then the reader
   waits for the writer (commit and decommit must see each part as it is; the page-fault path must not wait). 0, or -1 when a callback failed */
typedef struct { uintptr_t lo, hi; } Piece;
enum { PIECES = 32 };
/* up to PIECES ranges from the first one ending above x that start below hi, copied consistently; -1 when the table would not hold still
   (never with wait: it yields until the writer is done) */
static int gpu_pieces(uintptr_t x, uintptr_t hi, Piece* out, int wait){
  for(int tries=0;wait || tries<8;tries++){
    unsigned s=atomic_load_explicit(&g_gseq,memory_order_acquire);
    if(s&1){   /* a few yields, then 20 us sleeps: the writer can be below this thread, and a yield on the console gives way only to its own priority or higher */
      if(wait){ if(tries<64) sched_yield(); else { struct timespec ts={0,20000}; nanosleep(&ts,NULL); } }
      else if(tries<7) for(int k=0;k<32<<tries && k<1024;k++) __builtin_ia32_pause();   /* the page-fault path: a short spin, longer each try, so a rebuild of the union (the whole table) is usually over before it gives up */
      continue; }
    unsigned n=atomic_load_explicit(&g_ngpu,memory_order_relaxed), i=gpu_first(x,n); int k=0;
    for(;i<n && k<PIECES;i++){ uintptr_t l=atomic_load_explicit(&g_glo[i],memory_order_relaxed); if(l>=hi) break;
                               out[k++]=(Piece){l,atomic_load_explicit(&g_ghi[i],memory_order_relaxed)}; }
    atomic_thread_fence(memory_order_acquire);
    if(atomic_load_explicit(&g_gseq,memory_order_relaxed)==s) return k; }
  return -1; }
int swr_ps5_split(void* a, size_t n, int (*gap)(uintptr_t lo, uintptr_t hi, void* ctx), int (*shared)(uintptr_t lo, uintptr_t hi, void* ctx), void* ctx, int wait){
  uintptr_t hi=(uintptr_t)a+n, at=(uintptr_t)a;
  if(!atomic_load_explicit(&g_ngpu,memory_order_acquire)) return gap(at,hi,ctx);   /* nothing shared: the usual path */
  Piece ps[PIECES];
  while(at<hi){
    int k=gpu_pieces(at,hi,ps,wait), rc=0;
    if(k<0) return shared(at,hi,ctx);
    if(!k) return gap(at,hi,ctx);
    for(int i=0;i<k && !rc;i++){
      if(ps[i].lo>at) rc=gap(at,ps[i].lo,ctx);
      if(!rc) rc=shared(ps[i].lo>at? ps[i].lo : at, ps[i].hi<hi? ps[i].hi : hi, ctx);
      at=ps[i].hi<hi? ps[i].hi : hi; }
    if(rc) return rc;
    if(k<PIECES && at<hi) return gap(at,hi,ctx); }
  return 0; }
/* [lo, hi) rounded out to its pages, with the CPU's access cpu and the GPU's read/write: a shared part (swr_ps5_split) */
int swr_ps5_gpu_protect(uintptr_t lo, uintptr_t hi, int cpu){
  enum { PG=PS5_KERNEL_PAGE_SIZE };
  uintptr_t l=lo&~(uintptr_t)(PG-1), h=(hi+PG-1)&~(uintptr_t)(PG-1);
  return sceKernelMprotect((void*)l,h-l,cpu|PS5_KERNEL_PROT_GPU_READ|PS5_KERNEL_PROT_GPU_WRITE)? -1 : 0; }

static int protect_gap(uintptr_t lo, uintptr_t hi, void* ctx){ return sceKernelMprotect((void*)lo,hi-lo,*(int*)ctx)? -1 : 0; }
static int protect_shared(uintptr_t lo, uintptr_t hi, void* ctx){ int p=*(int*)ctx; return p? swr_ps5_gpu_protect(lo,hi,p) : sceKernelMprotect((void*)lo,hi-lo,0); }
/* Every part of the run that a shared range holds keeps the GPU's access (a run of the dirty tracker can cover an imported pool whole); no
   access stays no access */
BOOL swr_ps5_virtual_protect(LPVOID a, SIZE_T n, DWORD prot){
  uintptr_t lo=(uintptr_t)a&~(uintptr_t)4095; size_t len=n+((uintptr_t)a&4095);
  int p= prot==PAGE_NOACCESS? 0 : prot==PAGE_READONLY? PS5_KERNEL_PROT_CPU_READ : PS5_KERNEL_PROT_CPU_READ|PS5_KERNEL_PROT_CPU_WRITE;
  if(!len) return TRUE;
  return swr_ps5_split((void*)lo,len,protect_gap,protect_shared,&p,0)==0; }

/* What the callers ask: committed (readable) or not, and how far that goes from a's page */
SIZE_T swr_ps5_virtual_query(LPCVOID a, MEMORY_BASIC_INFORMATION* mi){
  memset(mi,0,sizeof *mi);
  uintptr_t x=(uintptr_t)a&~(uintptr_t)(PS5_KERNEL_PAGE_SIZE-1);
  mi->BaseAddress=(PVOID)x; mi->AllocationBase=(PVOID)x; mi->Type=MEM_PRIVATE;
  void *start=NULL, *end=NULL; uint32_t prot=0;
  if(sceKernelQueryMemoryProtection((void*)x,&start,&end,&prot)==0 && (uintptr_t)end>x){
    if((uintptr_t)start>x){   /* a hole: the kernel names the next mapping above it */
      mi->State=MEM_FREE; mi->Protect=PAGE_NOACCESS; mi->RegionSize=(SIZE_T)((uintptr_t)start-x); return sizeof *mi; }
    mi->State= (prot&PS5_KERNEL_PROT_CPU_READ)? MEM_COMMIT : MEM_RESERVE;
    mi->Protect= (prot&PS5_KERNEL_PROT_CPU_WRITE)? PAGE_READWRITE : (prot&PS5_KERNEL_PROT_CPU_READ)? PAGE_READONLY : PAGE_NOACCESS;
    mi->RegionSize=(SIZE_T)((uintptr_t)end-x);
    return sizeof *mi; }
  mi->State=MEM_FREE; mi->Protect=PAGE_NOACCESS; mi->RegionSize=PS5_KERNEL_PAGE_SIZE;
  return sizeof *mi; }
