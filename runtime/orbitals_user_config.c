/* Orbitals PC Recomp, based on SwitchRecomp by MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
/* The game reads Unreal's user config layer from its RomFS (STEAM_DECK_PERFORMANCE.md), so one Game.ini written here and served
   over the RomFS carries every config object the runtime sets. Each part is a section of that one file: the RomFS serves a path
   from one overlay only, and this one is mounted last, so it also stands in for a Game.ini in <data>/romfs_overlay.

   Wwise (audio_job_workers): the game sets no Switch 2 Wwise initialization settings (no [/Script/AkAudio.AkSwitch2Initialization
   Settings] in DefaultGame.ini or Switch2Game.ini), so Wwise renders with its built-in defaults, on two of Unreal's task workers in
   the console runs. Each 512-frame buffer (10.7 ms of sound) cost about 13 ms of their CPU standing and 16 ms while the players move,
   so the game wrote 80 buffers a second instead of 94 while moving: the sysmix stream ran dry and the audio played at 77-81 % speed
   (ps5/drive.py "game speed", 2026-12-02, old PS5). With MaxNumJobWorkers=4 it renders on more workers and holds 100 % moving. */
#include "rt.h"
#include "orbitals_user_config.h"
#include "orbitals_buttons.h"

enum { AUDIO_JOB_WORKERS_MAX=8 };
static int g_audio_job_workers=4;   /* 0: the game's own Wwise settings */
static int g_layout_written;

void orbitals_user_config_ini(const char* k, const char* v){
  if(!strcmp(k,"audio_job_workers")){ int n=atoi(v); g_audio_job_workers= n<0? 0 : n>AUDIO_JOB_WORKERS_MAX? AUDIO_JOB_WORKERS_MAX : n; }
}

const char* orbitals_user_config_overlay(void){
  const char* layout=orbitals_layout_game_ini();
  char wwise[400]="";
  if(g_audio_job_workers)
    snprintf(wwise,sizeof wwise,
      "; audio_job_workers: Wwise renders the audio on this many of Unreal's task workers\n"
      "[/Script/AkAudio.AkSwitch2InitializationSettings]\n"
      "AdvancedSettings=(EnableMultiCoreRendering=True,MaxNumJobWorkers=%d,JobWorkerMaxExecutionTimeUSec=0)\n",g_audio_job_workers);
  if(!layout && !wwise[0]) return NULL;
  static char root[1200];
  char dir[1400], path[1500];
  snprintf(root,sizeof root,"%suser_config",g_exedir); plat_mkdir(root);
  static const char* parts[]={"Orbitals","Saved","Config","Switch2"};
  size_t n=(size_t)snprintf(dir,sizeof dir,"%s",root);
  for(unsigned i=0;i<4 && n<sizeof dir;i++){ n+=(size_t)snprintf(dir+n,sizeof dir-n,"/%s",parts[i]); plat_mkdir(dir); }
  snprintf(path,sizeof path,"%s/Game.ini",dir);
  FILE* f=fopen(path,"wb");
  int ok= f && fputs("; written by the runtime at every start (orbitals_user_config.c): Unreal's user config layer\n",f)>=0 &&
          (!layout || fputs(layout,f)>=0) && fputs(wwise,f)>=0;
  if(f && fclose(f)) ok=0;
  if(!ok){ if(f) remove(path); LOG("Orbitals: could not write the user config %s\n",path); return NULL; }
  g_layout_written= layout!=NULL;
  LOG("Orbitals: Unreal user config from %s:%s%s\n",root,layout? " button layout" : "",
      wwise[0]? " Wwise job workers" : "");
  if(g_audio_job_workers) LOG("Orbitals: Wwise renders on up to %d job workers (audio_job_workers)\n",g_audio_job_workers);
  return root;
}

void orbitals_user_config_mounted(int mounted){ orbitals_layout_overlay_mounted(mounted && g_layout_written); }
