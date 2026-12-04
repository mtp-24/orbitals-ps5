/* Profile-guided builds (PS5_PGO=gen, ps5/build_title.py): what clang's -fprofile-instr-generate needs, in place of compiler-rt's
   profile library, which the console's toolchain lacks. The counters sit in the sections __llvm_prf_cnts / __llvm_prf_data /
   __llvm_prf_names (the linker names their ends __start_ / __stop_); this writes them in LLVM's raw format for llvm-profdata.
   After longshot-oberon's host/pgo_rt.c (raw format 10: clang 22, the one that builds the title; 64-byte records).

   NXRT_PGO=<path> (Orbitals.env): counting from the start; NXRT_PGO_FROM=<s> clears the counters that many seconds after the
   writer starts (leaves out the loading); from then on the counters are written to <path> every 10 s (beside it, then renamed),
   so the file a run leaves holds everything since the reset. <path>.dump / <path>.reset put beside it do the same at once.
   tests/test_pgo_raw.sh checks the format against llvm-profdata on the Mac (PGO_HOST_TEST). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

int __llvm_profile_runtime = 0;

#if defined(__APPLE__)   /* the Mac test (Mach-O: the linker's section$start / section$end) */
extern char cnt_b[] __asm("section$start$__DATA$__llvm_prf_cnts");
extern char cnt_e[] __asm("section$end$__DATA$__llvm_prf_cnts");
extern char dat_b[] __asm("section$start$__DATA$__llvm_prf_data");
extern char dat_e[] __asm("section$end$__DATA$__llvm_prf_data");
extern const char nam_b[] __asm("section$start$__DATA$__llvm_prf_names");
extern const char nam_e[] __asm("section$end$__DATA$__llvm_prf_names");
#define PGO_CNT_BEGIN cnt_b
#define PGO_CNT_END cnt_e
#define PGO_DAT_BEGIN dat_b
#define PGO_DAT_END dat_e
#define PGO_NAM_BEGIN nam_b
#define PGO_NAM_END nam_e
#else
/* weak and hidden, as compiler-rt declares them: a build with nothing counted still links */
extern char __start___llvm_prf_cnts[] __attribute__((weak, visibility("hidden")));
extern char __stop___llvm_prf_cnts[] __attribute__((weak, visibility("hidden")));
extern char __start___llvm_prf_data[] __attribute__((weak, visibility("hidden")));
extern char __stop___llvm_prf_data[] __attribute__((weak, visibility("hidden")));
extern const char __start___llvm_prf_names[] __attribute__((weak, visibility("hidden")));
extern const char __stop___llvm_prf_names[] __attribute__((weak, visibility("hidden")));
#define PGO_CNT_BEGIN __start___llvm_prf_cnts
#define PGO_CNT_END __stop___llvm_prf_cnts
#define PGO_DAT_BEGIN __start___llvm_prf_data
#define PGO_DAT_END __stop___llvm_prf_data
#define PGO_NAM_BEGIN __start___llvm_prf_names
#define PGO_NAM_END __stop___llvm_prf_names
#endif

#if !defined(__clang_major__) || __clang_major__ < 19 || __clang_major__ > 22
#error "pgo_ps5.c writes raw profile format 10 (clang 19-22); check LLVM's InstrProfData.inc for this clang"
#endif
enum { DATA_SIZE = 64, RAW_VERSION = 10 };
#ifdef PGO_HOST_TEST
#define PGO_LOG(...) fprintf(stderr, __VA_ARGS__)
#else
void logf_(int lvl, const char* fmt, ...);   /* rt.h's LOG: into Orbitals.log (stderr does not reach it) */
#define PGO_LOG(...) logf_(1, __VA_ARGS__)
#endif

static int pgo_write(const char* path){
  const char *cb=PGO_CNT_BEGIN, *ce=PGO_CNT_END, *db=PGO_DAT_BEGIN, *de=PGO_DAT_END, *nb=PGO_NAM_BEGIN, *ne=PGO_NAM_END;
  if(!cb || !db || !nb || ce<=cb || de<=db) return -1;
  const uint64_t ndata=(uint64_t)(de-db)/DATA_SIZE, ncnt=(uint64_t)(ce-cb)/8, nnames=(uint64_t)(ne-nb);
  const uint64_t header[]={
    0xff6c70726f667281ull,   /* magic: \xfflprofr\x81 */
    RAW_VERSION,
    0,                       /* binary ids */
    ndata, 0, ncnt, 0,
    0, 0,                    /* bitmap */
    nnames,
    (uint64_t)(uintptr_t)cb-(uint64_t)(uintptr_t)db,   /* CountersDelta */
    0,                       /* BitmapDelta */
    (uint64_t)(uintptr_t)nb, /* NamesDelta */
    0, 0,                    /* vtables (count, names size) */
    2,                       /* ValueKindLast */
  };
  char tmp[1100]; snprintf(tmp,sizeof tmp,"%s.part",path);
  FILE* f=fopen(tmp,"wb"); if(!f) return -1;
  fwrite(header,sizeof header,1,f);
  fwrite(db,1,(size_t)(de-db),f);
  fwrite(cb,1,(size_t)(ce-cb),f);
  fwrite(nb,1,(size_t)nnames,f);
  static const char zero[8];
  fwrite(zero,1,(size_t)(-(int64_t)nnames&7),f);
  int bad=ferror(f); fclose(f);
  if(bad || rename(tmp,path)){ remove(tmp); return -1; }
  return 0; }

static void pgo_reset(void){ if(PGO_CNT_BEGIN && PGO_CNT_END>PGO_CNT_BEGIN) memset(PGO_CNT_BEGIN,0,(size_t)(PGO_CNT_END-PGO_CNT_BEGIN)); }

static int exists(const char* p){ return access(p,F_OK)==0; }

static void* pgo_thread(void* arg){
  const char* path=arg; char dump[1100], reset[1100];
  snprintf(dump,sizeof dump,"%s.dump",path); snprintf(reset,sizeof reset,"%s.reset",path);
  const char* fe=getenv("NXRT_PGO_FROM"); long from= fe? atol(fe) : 0;
  int ticks=0, cleared= from<=0, since=0;
  for(;;){
    struct timespec ts={0,500000000}; nanosleep(&ts,NULL); ticks++;
    if(!cleared && ticks>=from*2){ pgo_reset(); cleared=1; since=0; }
    if(exists(reset)){ pgo_reset(); remove(reset); since=0; }
    if(exists(dump)){ pgo_write(path); remove(dump); }
    if(cleared && ++since%20==0) pgo_write(path);
  }
  return NULL; }

/* called once Orbitals.env is applied (main.c, after plat_env_file): the counters' writer, if NXRT_PGO names a file */
void pgo_start(void){
  static int started; const char* e=getenv("NXRT_PGO");
  if(!e || !*e || started) return;
  started=1;
  if(!PGO_CNT_BEGIN || PGO_CNT_END<=PGO_CNT_BEGIN){ PGO_LOG("pgo: NXRT_PGO set, but this build counts nothing (PS5_PGO=gen)\n"); return; }
  pthread_t t; pthread_attr_t a; pthread_attr_init(&a); pthread_attr_setstacksize(&a,128*1024);
  if(!pthread_create(&t,&a,pgo_thread,strdup(e))) pthread_detach(t);
  pthread_attr_destroy(&a);
  PGO_LOG("pgo: counters (%llu bytes) to %s\n",(unsigned long long)(PGO_CNT_END-PGO_CNT_BEGIN),e); }

#ifdef PGO_HOST_TEST
int pgo_host_write(const char* path){ return pgo_write(path); }
#endif
