/* Scripted test input (input_script.h) */
#include "input_script.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static char g_script[2][8192];
static char g_file[1024];
static u64 g_start_ns, g_base_ms;
static int g_steps;

int input_script_ini(const char* k, const char* v){
  if(!strcmp(k,"script")) snprintf(g_script[0],sizeof g_script[0],"%s",v);
  else if(!strcmp(k,"script2")) snprintf(g_script[1],sizeof g_script[1],"%s",v);
  else if(!strcmp(k,"script_file")) snprintf(g_file,sizeof g_file,"%s",v);
  else return 0;
  return 1;
}

/* real time since the first poll without the renderer's shader waits: it stands still during one (the wait is only added to g_swr_stall_ns
   when it ends) and never goes back, so a press is never played twice */
static u64 clock_ms(void){
  extern volatile int g_swr_stalling; extern volatile unsigned long long g_swr_stall_ns;   /* nvn_glue.c */
  static u64 last, stall_base;
  u64 now=plat_ns();
  if(!g_start_ns){ g_start_ns=now; stall_base=g_swr_stall_ns; }   /* both from the same moment: waits before it are not this clock's */
  if(g_swr_stalling) return last;
  u64 ms=(now-g_start_ns)/1000000ull, st=(g_swr_stall_ns-stall_base)/1000000ull, c= ms>st? ms-st : 0;
  if(c>last) last=c;
  return last;
}

static u64 scripted_buttons(const char* s, u64 elapsed){
  u64 buttons=0;
  while(*s){
    char* next;
    u64 at=strtoull(s,&next,10);
    if(*next!=':') break;
    u64 mask=strtoull(next+1,&next,16);
    u64 hold=mask>>40? 1400 : 300;
    if(*next=='/') hold=strtoull(next+1,&next,10);
    if(elapsed>=at && elapsed-at<hold) buttons|=mask;
    if(*next!=',') break;
    s=next+1;
  }
  return buttons;
}

/* a new step when the file's modification time changed and it holds its three lines (a half-written one is read again
   at the next poll); the harness writes it whole and renames it into place */
static void file_poll(void){
  static u64 next; static struct timespec last; static int seen;
  u64 now=plat_ns();
  if(now<next) return;
  next=now+100000000ull;
  struct stat st;
  int have=!stat(g_file,&st);
  if(!seen){ seen=1; if(have) last=st.st_mtim; return; }   /* a step left from an earlier run is not played: only one written after the start */
  if(!have) return;
  if(st.st_mtim.tv_sec==last.tv_sec && st.st_mtim.tv_nsec==last.tv_nsec) return;
  FILE* f=fopen(g_file,"rb"); if(!f) return;
  if(fstat(fileno(f),&st)){ fclose(f); return; }   /* the time of what is read (the harness may have replaced the file since the stat) */
  static char buf[16384]; size_t n=fread(buf,1,sizeof buf-1,f); fclose(f); buf[n]=0;
  char* l[3]={buf,"",""}; int k=0;
  for(char* p=buf;*p && k<2;p++) if(*p=='\n'){ *p=0; l[++k]=p+1; }
  for(int i=0;i<3;i++){ size_t m=strlen(l[i]); while(m && (l[i][m-1]=='\r' || l[i][m-1]=='\n' || l[i][m-1]==' ')) l[i][--m]=0; }
  if(k<2) return;
  last=st.st_mtim;
  snprintf(g_script[0],sizeof g_script[0],"%s",l[1]); snprintf(g_script[1],sizeof g_script[1],"%s",l[2]);
  g_base_ms=clock_ms(); g_steps++;
  LOG("input script file: step %d '%s' from %llu ms\n",g_steps,l[0],(unsigned long long)g_base_ms);
}

static i32 axis(u64 b, int neg, int pos){ return ((b>>pos)&1? 32767:0) - ((b>>neg)&1? 32767:0); }

static void apply(PadState* p, u64 m){
  p->buttons|=m&0xffffff;
  if(m&(5ull<<40)) p->lx=axis(m,40,42);
  if(m&(10ull<<40)) p->ly=axis(m,43,41);
  if(m&(5ull<<44)) p->rx=axis(m,44,46);
  if(m&(10ull<<44)) p->ry=axis(m,47,45);
}

void input_script_apply(PadState* p1, PadState* p2, int* connected1, int* connected2){
  if(!g_file[0] && !g_script[0][0] && !g_script[1][0]) return;
  if(g_file[0]) file_poll();
  if(!g_steps && !g_script[0][0] && !g_script[1][0]) return;   /* a step file set but none written since the start: the pads as they are */
  __atomic_store_n(connected1,1,__ATOMIC_RELEASE);
  __atomic_store_n(connected2,1,__ATOMIC_RELEASE);
  u64 elapsed=clock_ms()-g_base_ms;
  u64 a=scripted_buttons(g_script[0],elapsed), z=scripted_buttons(g_script[1],elapsed);
  apply(p1,a); apply(p2,z);
  static u64 last_a, last_z;
  if(a!=last_a || z!=last_z){
    LOG("input test: %llu ms P1 %llx P2 %llx\n",(unsigned long long)elapsed,(unsigned long long)a,(unsigned long long)z);
    last_a=a; last_z=z;
  }
}
