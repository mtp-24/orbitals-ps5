/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* PS5: vk_window.h on the console's display, through RADV's VideoOut WSI (VK_KHR_display). There is no window: the
   surface is a display plane in the mode closest to 1080p at the refresh asked for, the enumeration order of PS5_VulkanTemplate
   base/VulkanSwapChain.cpp @ 91179df.
   The refresh: 120 by default (NXRT_PS5_REFRESH=60 keeps 59.94 Hz). The title declares that it may ask for 119.88 Hz and that
   it supports VRR (sce_sys/param.json attribute3 0x40 | 0x40000, ps5/build_title.py), as recompia-ps5 does: the WSI then asks
   VideoOut for 119.88 Hz when it opens the output, keeps it where the TV takes it (with the console's VRR on, the system makes
   it VRR 119.88 Hz: each frame goes to the TV when it is done) and otherwise stays at 59.94 Hz and offers only that. At 60 the
   WSI is pointed at no declaration (PS5_VIDEOOUT_PARAM_JSON=/dev/null), so the output stays at 59.94 Hz whatever the TV can do */
#include "vk_window.h"
#include "vk_internal.h"
#include <stdlib.h>

static int g_open, g_w, g_h, g_hz;

/* The refresh asked for, set up before the WSI opens VideoOut (it reads PS5_VIDEOOUT_PARAM_JSON once, at the first display query) */
static int wanted_hz(void){
  static int hz;
  if(!hz){
    const char* e=getenv("NXRT_PS5_REFRESH"); hz= e && atoi(e)==60 ? 60 : 120;
    if(hz==60 && setenv("PS5_VIDEOOUT_PARAM_JSON","/dev/null",1)!=0) VKRED("PS5_VIDEOOUT_PARAM_JSON could not be set: the output may go to 119.88 Hz");
    VKLOG("display: %s (NXRT_PS5_REFRESH)", hz==120 ? "119.88 Hz asked for where the TV takes it (VRR where the console has it on), else 59.94" : "59.94 Hz");
  }
  return hz; }

void nvn_window_set(void* hwnd){ (void)hwnd; }
void nvn_window_resized(int w, int h){ (void)w; (void)h; }
int vkw_open(const char* title, int width, int height, int hidden){
  (void)title; (void)width; (void)height; (void)hidden;
  wanted_hz(); g_open=1; return 0; }
void vkw_close(void){}
int vkw_is_open(void){ return g_open; }
const char* const* vkw_instance_exts(uint32_t* n){ wanted_hz(); static const char* const e[]={VK_KHR_SURFACE_EXTENSION_NAME,VK_KHR_DISPLAY_EXTENSION_NAME}; *n=2; return e; }

#define DF(n) PFN_##n n=(PFN_##n)vkGetInstanceProcAddr(inst,#n)

/* how far a mode is from 1920x1080 at the refresh asked for: size first, then refresh */
static uint64_t mode_distance(VkDisplayModeParametersKHR m){
  uint64_t w=m.visibleRegion.width, h=m.visibleRegion.height, hz=m.refreshRate, want=(uint64_t)wanted_hz()*1000;
  uint64_t dw= w<1920? 1920-w : w-1920, dh= h<1080? 1080-h : h-1080, dr= hz<want? want-hz : hz-want;
  return (dw+dh)*1000000+dr; }

int vkw_create_surface(VkInstance inst, VkSurfaceKHR* out){
  DF(vkGetPhysicalDeviceDisplayPropertiesKHR); DF(vkGetPhysicalDeviceDisplayPlanePropertiesKHR);
  DF(vkGetDisplayPlaneSupportedDisplaysKHR); DF(vkGetDisplayModePropertiesKHR);
  DF(vkGetDisplayPlaneCapabilitiesKHR); DF(vkCreateDisplayPlaneSurfaceKHR);
  if(!vkGetPhysicalDeviceDisplayPropertiesKHR || !vkGetPhysicalDeviceDisplayPlanePropertiesKHR || !vkGetDisplayPlaneSupportedDisplaysKHR ||
     !vkGetDisplayModePropertiesKHR || !vkGetDisplayPlaneCapabilitiesKHR || !vkCreateDisplayPlaneSurfaceKHR){ VKRED("no VK_KHR_display"); return -1; }
  uint32_t ndev=1; VkPhysicalDevice dev=VK_NULL_HANDLE;
  if(vkEnumeratePhysicalDevices(inst,&ndev,&dev)<0 || !dev){ VKRED("no GPU for the display"); return -1; }
  uint32_t nd=0, np=0;
  if(vkGetPhysicalDeviceDisplayPropertiesKHR(dev,&nd,NULL)!=VK_SUCCESS || !nd ||
     vkGetPhysicalDeviceDisplayPlanePropertiesKHR(dev,&np,NULL)!=VK_SUCCESS || !np){ VKRED("no display"); return -1; }
  VkDisplayPropertiesKHR* disp=calloc(nd,sizeof *disp); VkDisplayPlanePropertiesKHR* planes=calloc(np,sizeof *planes);
  VkDisplaySurfaceCreateInfoKHR best={0}; uint64_t best_d=UINT64_MAX; uint32_t best_hz=0;
  if(disp && planes && vkGetPhysicalDeviceDisplayPropertiesKHR(dev,&nd,disp)==VK_SUCCESS &&
     vkGetPhysicalDeviceDisplayPlanePropertiesKHR(dev,&np,planes)==VK_SUCCESS){
    for(uint32_t d=0;d<nd;d++){
      if(!(disp[d].supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)) continue;
      uint32_t nm=0; if(vkGetDisplayModePropertiesKHR(dev,disp[d].display,&nm,NULL)!=VK_SUCCESS || !nm) continue;
      VkDisplayModePropertiesKHR* modes=calloc(nm,sizeof *modes);
      if(!modes || vkGetDisplayModePropertiesKHR(dev,disp[d].display,&nm,modes)!=VK_SUCCESS){ free(modes); continue; }
      for(uint32_t p=0;p<np;p++){
        if(planes[p].currentDisplay && planes[p].currentDisplay!=disp[d].display) continue;
        uint32_t ns=0; if(vkGetDisplayPlaneSupportedDisplaysKHR(dev,p,&ns,NULL)!=VK_SUCCESS || !ns) continue;
        VkDisplayKHR* sup=calloc(ns,sizeof *sup); int on=0;
        if(sup && vkGetDisplayPlaneSupportedDisplaysKHR(dev,p,&ns,sup)==VK_SUCCESS) for(uint32_t i=0;i<ns;i++) on|= sup[i]==disp[d].display;
        free(sup); if(!on) continue;
        for(uint32_t m=0;m<nm;m++){
          VkDisplayModeParametersKHR mp=modes[m].parameters;
          if(!mp.visibleRegion.width || !mp.visibleRegion.height || !mp.refreshRate) continue;
          uint64_t dist=mode_distance(mp); if(dist>=best_d) continue;
          VkDisplayPlaneCapabilitiesKHR caps;
          if(vkGetDisplayPlaneCapabilitiesKHR(dev,modes[m].displayMode,p,&caps)!=VK_SUCCESS || !caps.supportedAlpha) continue;
          best=(VkDisplaySurfaceCreateInfoKHR){ .sType=VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR, .displayMode=modes[m].displayMode,
            .planeIndex=p, .planeStackIndex=planes[p].currentStackIndex, .transform=VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, .globalAlpha=1.0f,
            .alphaMode=(VkDisplayPlaneAlphaFlagBitsKHR)(caps.supportedAlpha & (0u-caps.supportedAlpha)), .imageExtent=mp.visibleRegion };
          best_d=dist; best_hz=mp.refreshRate;
        }
      }
      free(modes);
    }
  }
  free(planes); free(disp);
  if(!best.displayMode){ VKRED("no display mode"); return -1; }
  if(vkCreateDisplayPlaneSurfaceKHR(inst,&best,NULL,out)!=VK_SUCCESS){ VKRED("vkCreateDisplayPlaneSurfaceKHR failed"); return -1; }
  g_w=(int)best.imageExtent.width; g_h=(int)best.imageExtent.height; g_hz=(int)((best_hz+500)/1000);
  VKLOG("display %dx%d at %u.%03u Hz (PS5 VideoOut)", g_w, g_h, best_hz/1000, best_hz%1000);
  return 0; }
#undef DF

void vkw_pixel_size(int* w, int* h){ *w=g_w; *h=g_h; }
uint32_t vkw_resize_serial(void){ return 0; }
int vkw_minimized(void){ return 0; }
int vkw_display_hz(void){ return g_hz; }
void vkw_request_size(int w, int h){ (void)w; (void)h; }
void vkw_request_fullscreen(int on){ (void)on; }
void vkw_set_close_handler(void (*fn)(void)){ (void)fn; }
void vkw_set_title(const char* title){ (void)title; }
