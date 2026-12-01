/* Orbitals PS5 — backend: DualSense pad (gyro, haptics), video present.
   Game audio output is handled by audio.c via sceAudioOut (the __PS5__ path).
   The NVN→Vulkan→RADV pipeline handles the actual rendering; this file is the
   host side: input, rumble, and the frame that the compositor receives.

   Based on patterns from MKW Pit Stop (ps5_haptics.c, ps5_audio.c) and
   Longshot Oberon (platform.c). */
#include "rt.h"
#include "orbitals_input.h"
#include "input_script.h"
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <string.h>
#include <pthread.h>

/* ======================================================= PS5 SDK declarations */

int sceKernelUsleep(uint32_t microseconds);
int sceSystemServiceHideSplashScreen(void);

/* Pad */
int scePadInit(void);
int sceUserServiceInitialize(const void *params);
int sceUserServiceGetInitialUser(int32_t *user_id);
typedef struct { int32_t user_id[4]; } UserList;   /* the signed-in users, at most four; unused entries are -1 */
int sceUserServiceGetLoginUserIdList(UserList *list);
int scePadOpen(int32_t user_id, int32_t port_type, int32_t index, const void *params);
int scePadGetHandle(int32_t user_id, int32_t port_type, int32_t index);
int scePadClose(int32_t handle);
int scePadRead(int32_t handle, void *samples, int32_t capacity);
int scePadReadState(int32_t handle, void *sample);   /* the newest state, as one pad_sample */
int scePadSetVibrationMode(int32_t handle, int32_t mode);
int scePadSetVibration(int32_t handle, const void *vibration);
int scePadSetMotionSensorState(int32_t handle, int enabled);

/* Audio (haptics only; game audio is in audio.c) */
int sceAudioOutInit(void);
int sceAudioOutOpen(int32_t user_id, int32_t type, int32_t index,
                    uint32_t grain, uint32_t rate, uint32_t format);
int sceAudioOutOutput(int32_t port, const void *samples);
int sceAudioOutClose(int32_t port);

enum {
  PAD_PORT_CONTROLLER = 0,
  PAD_VIBRATION_COMPATIBLE = 2,
  PAD_VIBRATION_ADVANCED = 1,
  AUDIO_PORT_VIBRATION = 10,
  AUDIO_FMT_S16_STEREO = 1,
  AUDIO_GRAIN = 256,
  AUDIO_RATE = 48000,
};

/* ======================================================= pad sample layout
   120 bytes as the console writes it (Orbis ScePadData). connected/timestamp
   offsets match PS5_VulkanTemplate's platform.c. */

struct pad_touch { uint16_t x, y; uint8_t id; uint8_t reserved[3]; };

struct pad_sample {
  uint32_t buttons;
  uint8_t left_x, left_y, right_x, right_y, l2, r2;   /* 0..255, y down-positive */
  uint8_t reserved0[2];
  float orientation[4];                 /* quaternion */
  float accel_x, accel_y, accel_z;      /* G */
  float gyro_x, gyro_y, gyro_z;         /* angular velocity, rad/s */
  uint8_t touch_count;
  uint8_t reserved1[7];
  struct pad_touch touch[2];            /* 0..1919 x 0..1079 */
  int32_t connected;
  uint64_t timestamp_us;
  uint8_t extension[16];
  uint8_t connected_count;
  uint8_t reserved2[15];
};
_Static_assert(sizeof(struct pad_sample) == 120, "the console's pad samples are 120 bytes");
_Static_assert(offsetof(struct pad_sample, accel_x) == 28, "acceleration sits at 28");
_Static_assert(offsetof(struct pad_sample, gyro_x) == 40, "angular velocity sits at 40");
_Static_assert(offsetof(struct pad_sample, touch_count) == 52, "touch data sits at 52");
_Static_assert(offsetof(struct pad_sample, connected) == 0x4c, "connection state sits at 0x4c");
_Static_assert(offsetof(struct pad_sample, timestamp_us) == 0x50, "the timestamp sits at 0x50");

/* DualSense bits in pad_sample.buttons (PS5_VulkanTemplate platform.h) */
#define DS_L3        0x000002u
#define DS_R3        0x000004u
#define DS_OPTIONS   0x000008u
#define DS_UP        0x000010u
#define DS_RIGHT     0x000020u
#define DS_DOWN      0x000040u
#define DS_LEFT      0x000080u
#define DS_L2        0x000100u
#define DS_R2        0x000200u
#define DS_L1        0x000400u
#define DS_R1        0x000800u
#define DS_TRIANGLE  0x001000u
#define DS_CIRCLE    0x002000u
#define DS_CROSS     0x004000u
#define DS_SQUARE    0x008000u
#define DS_TOUCH_PAD 0x100000u
/* set while the shell has the pad (home screen, system dialog): not input for the title */
#define DS_INTERCEPTED 0x80000000u

/* NpadButton bits the HID service passes to the game */
#define NP_A     (1ull<<0)
#define NP_B     (1ull<<1)
#define NP_X     (1ull<<2)
#define NP_Y     (1ull<<3)
#define NP_L3    (1ull<<4)
#define NP_R3    (1ull<<5)
#define NP_L     (1ull<<6)
#define NP_R     (1ull<<7)
#define NP_ZL    (1ull<<8)
#define NP_ZR    (1ull<<9)
#define NP_PLUS  (1ull<<10)
#define NP_MINUS (1ull<<11)
#define NP_LEFT  (1ull<<12)
#define NP_UP    (1ull<<13)
#define NP_RIGHT (1ull<<14)
#define NP_DOWN  (1ull<<15)

/* ======================================================= state */

/* A player is a signed-in user's controller: the console pairs each controller with a user, and scePadOpen opens a
   user's (Longshot Oberon's host/ps5/platform.c). Player 1 is the user who started the title, and only theirs: until
   their controller opens, each scan tries it again. About once a second the signed-in users are read again (pad_scan):
   player 2 goes to another user only once their controller reads as connected (a user may stay signed in with the
   controller switched off, and scePadOpen still opens it), and is let go when its user signs out or when another user's
   connected controller is waiting while its own has been off for 3 s. Each player's actuators play that player's HD
   rumble (haptics below), and both players' motion sensors feed the gyro aiming (orbitals_input.c), slot n for player
   n+1 as on PC. */
#define PLAYERS 2
#define PAD_LOST_NS 3000000000ull
typedef struct { int32_t user, handle; u64 lost_since; } Player;   /* lost_since: plat_ns() of the first reading without a controller */
static Player g_players[PLAYERS] = {{-1, -1, 0}, {-1, -1, 0}};
static int32_t g_initial_user = -1;
static int g_pad_service;
static u64 g_pad_next_scan;
static int g_pad1_said;   /* player 1's controller would not open: said once, not every scan */
#define DUALSENSE_VID 0x054c
#define DUALSENSE_PID 0x0ce6

/* haptics: each player's actuators play that player's HD rumble (hid_rumble_bands), through a vibration port of the
   player's user and a feeder thread of its own. Started at the player's first rumble, stopped when the player's pad is
   let go (pad_close); both happen on the frontend thread (video_poll), so they never race each other.
   A feeder owns its port and its memory: stopping only clears run, and the feeder closes the port and frees itself on
   its way out. The frontend thread never waits for it (its user may have signed out under an output call), and a new
   pad of the same player gets a feeder of its own meanwhile */
typedef struct {
  int player;
  int32_t port, handle;    /* the port and the pad this feeder drives, taken at the start */
  atomic_int run;          /* cleared by haptic_stop: the feeder winds down */
  atomic_int failed;       /* the port's output kept failing: two-motor rumble for this pad from then on */
  float cur_l[2], cur_h[2], ph_l[2], ph_h[2];
} Feeder;
typedef struct {
  Feeder* feeder;          /* this player's running feeder, frontend thread only */
  int refused;             /* this pad took no haptics (advanced mode or the port refused): two-motor rumble */
} Haptics;
static Haptics g_haptics[2];
#define HAPTIC_MAX_ERRORS 50
#define TWO_PI 6.28318530718f
static void haptic_stop(int player);

/* ======================================================= ini settings */

/* the bands' sum is scaled by it and soft-clipped (tanh): one band reaches near full drive and two loud ones round off
   instead of clipping. 2 is MKW Pit Stop's, felt on a console; halving the sum left the rumble soft on the hand */
static _Atomic float g_haptic_gain = 2.0f;

void backend_ini(const char* k, const char* v){
  if(input_script_ini(k, v)) return;
  if(!strcmp(k, "haptics_strength")){ float f = (float)atof(v); if(f >= 0.5f && f <= 4.0f) atomic_store(&g_haptic_gain, f); }
}

/* ======================================================= video */

int video_has_gl(void){ return 0; }

static int pad_open1(int32_t user, int attempts);
static void pads_poll(void);

void video_init(const char* title){
  (void)title;

  sceSystemServiceHideSplashScreen();
  LOG("PS5: splash dismissed, initialising pad\n");

  /* Pad: player 1 is the user who started the title; player 2 comes from pad_scan */
  sceUserServiceInitialize(NULL);
  int32_t user = -1;
  if(sceUserServiceGetInitialUser(&user) || user < 0){
    WARN("PS5: no signed-in user; pad disabled\n");
  } else if(scePadInit() < 0){
    WARN("PS5: scePadInit failed; pad disabled\n");
  } else {
    g_pad_service = 1; g_initial_user = user;
    /* a title can start before the pad service has published the device (PS5_VulkanTemplate platform.c); pad_scan
       keeps trying after this */
    pad_open1(user, 10);
    g_pad_next_scan = plat_ns() + 1000000000ull;
  }
}

/* a handle becomes the player's pad: motion sensors on (the gyro aiming), advanced vibration (the haptics) */
static void pad_take(int player, int32_t user, int32_t handle){
  g_players[player] = (Player){user, handle, 0};
  scePadSetMotionSensorState(handle, 1);
  scePadSetVibrationMode(handle, PAD_VIBRATION_ADVANCED);
  LOG("PS5: player %d's DualSense opened for user %d (handle %d)\n", player + 1, (int)user, handle);
}

/* player 1's controller: attempts tries 100 ms apart, then a handle this process already holds */
static int pad_open1(int32_t user, int attempts){
  int32_t handle = -1;
  for(int attempt = 0; attempt < attempts && handle < 0; attempt++){
    handle = scePadOpen(user, PAD_PORT_CONTROLLER, 0, NULL);
    if(handle < 0 && attempt + 1 < attempts) sceKernelUsleep(100000);
  }
  if(handle < 0) handle = scePadGetHandle(user, PAD_PORT_CONTROLLER, 0);
  if(handle < 0){
    if(!g_pad1_said++) WARN("PS5: scePadOpen failed for player 1 (user %d): 0x%08x, trying again each second\n", (int)user, (unsigned)handle);
    return 0;
  }
  pad_take(0, user, handle);
  return 1;
}

/* Other signed-in users' controllers, held open between scans while their users stay signed in and have no player: a
   controller just opened may not read as connected at once, and one opened and closed every second could never show it */
static struct { int32_t user, handle; } g_probe[4] = {{-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}};

static void probe_drop(int i){ if(g_probe[i].handle >= 0) scePadClose(g_probe[i].handle); g_probe[i].user = g_probe[i].handle = -1; }

/* the user's held controller when it reads as connected (the probe slot is then left for the caller to take or keep), or -1 */
static int pad_probe(int32_t user){
  int i, free_slot = -1;
  for(i = 0; i < 4 && g_probe[i].user != user; i++) if(g_probe[i].user < 0 && free_slot < 0) free_slot = i;
  if(i == 4){
    if(free_slot < 0) return -1;
    int32_t handle = scePadOpen(user, PAD_PORT_CONTROLLER, 0, NULL);
    if(handle < 0) return -1;
    i = free_slot; g_probe[i].user = user; g_probe[i].handle = handle;
  }
  struct pad_sample s;
  return scePadReadState(g_probe[i].handle, &s) == 0 && s.connected ? i : -1;
}

static PadState* const g_pad_states[PLAYERS] = {&g_pad, &g_pad2};
/* each controller's own reading, kept between polls (a poll with no new sample keeps it); the game's PadState is this
   plus the test script's input (input_script.h), made again every poll */
static PadState g_read[PLAYERS];
static int* const g_pad_connected[PLAYERS] = {&g_pad1_connected, &g_pad2_connected};

static void pad_close(int player, const char* why){
  Player* p = &g_players[player];
  if(p->handle < 0) return;
  LOG("PS5: player %d's DualSense let go (user %d %s)\n", player + 1, (int)p->user, why);
  haptic_stop(player);   /* its feeder and port first: they drive this handle */
  scePadClose(p->handle);
  *p = (Player){-1, -1, 0};
  g_read[player] = *g_pad_states[player] = (PadState){0};
  __atomic_store_n(g_pad_connected[player], 0, __ATOMIC_RELEASE);
}

/* the signed-in users again (see Player above). A scan that let player 2 go hands it to nobody: the poll between gives
   the player an empty id, so the next pad starts with cleared rumble and gyro state whatever its handle number */
static void pad_scan(void){
  UserList list = {{-1, -1, -1, -1}};
  if(sceUserServiceGetLoginUserIdList(&list) < 0) return;
  if(g_players[0].handle < 0) pad_open1(g_initial_user, 1);
  Player* p2 = &g_players[1];
  /* held probes of users who signed out, or who are now a player, go */
  for(int i = 0; i < 4; i++){
    if(g_probe[i].user < 0) continue;
    int signed_in = 0;
    for(int k = 0; k < 4; k++) signed_in |= list.user_id[k] == g_probe[i].user;
    if(!signed_in || g_probe[i].user == g_initial_user || g_probe[i].user == p2->user) probe_drop(i);
  }
  if(p2->handle >= 0){
    int signed_in = 0;
    for(int i = 0; i < 4; i++) signed_in |= list.user_id[i] >= 0 && list.user_id[i] == p2->user;
    if(!signed_in){ pad_close(1, "signed out"); return; }
  }
  /* player 2 free, or its controller off for a while: the first other user whose controller reads as connected */
  u64 now = plat_ns();
  if(p2->handle >= 0 && !(p2->lost_since && now - p2->lost_since >= PAD_LOST_NS)) return;
  for(int i = 0; i < 4; i++){
    int32_t user = list.user_id[i];
    if(user < 0 || user == g_initial_user || user == p2->user) continue;
    int slot = pad_probe(user);
    if(slot < 0) continue;
    if(p2->handle >= 0){ pad_close(1, "controller off, a connected one waiting"); return; }   /* (the probe stays held: the next scan hands it over) */
    int32_t handle = g_probe[slot].handle;
    g_probe[slot].user = g_probe[slot].handle = -1;   /* the player's now */
    pad_take(1, user, handle);
    return;
  }
}

void video_present_rgba(const u32* px, int w, int h, int stride){
  /* The NVN→Vulkan→RADV pipeline presents directly through the Vulkan
     swapchain. This callback is for the software-rendered fallback path
     (screenshots, headless) and can be a no-op when Vulkan is active. */
  (void)px; (void)w; (void)h; (void)stride;
}

/* ======================================================= pad reading */

/* 0..255 (128 at rest) → -32768..32767, Switch y up-positive, same dead zone as backend_x11.c */
static i32 stick_axis(uint8_t raw, int flip){
  i32 v = ((i32)raw - 128) * 256;
  if(flip) v = -v;
  if(v > 32767) v = 32767;
  return (v > -7000 && v < 7000) ? 0 : v;
}

static u64 ds_to_npad(uint32_t ds){
  u64 n = 0;
  /* by position, as backend_x11.c: right face = A, bottom = B, top = X, left = Y */
  if(ds & DS_CIRCLE)   n |= NP_A;
  if(ds & DS_CROSS)    n |= NP_B;
  if(ds & DS_TRIANGLE) n |= NP_X;
  if(ds & DS_SQUARE)   n |= NP_Y;
  if(ds & DS_L1)       n |= NP_L;
  if(ds & DS_R1)       n |= NP_R;
  if(ds & DS_L2)       n |= NP_ZL;
  if(ds & DS_R2)       n |= NP_ZR;
  if(ds & DS_L3)       n |= NP_L3;
  if(ds & DS_R3)       n |= NP_R3;
  if(ds & DS_OPTIONS)  n |= NP_PLUS;
  if(ds & DS_TOUCH_PAD) n |= NP_MINUS;
  if(ds & DS_UP)       n |= NP_UP;
  if(ds & DS_DOWN)     n |= NP_DOWN;
  if(ds & DS_LEFT)     n |= NP_LEFT;
  if(ds & DS_RIGHT)    n |= NP_RIGHT;
  return n;
}

/* DualSense bits in SDL's gamepad button order (SDL_GamepadButton), which orbitals_input.c's gyro_button reads. The
   touch pad's click is the game's Minus here (the console keeps Create and mute to itself), so SDL's touchpad button,
   the default gyro button, is a finger resting on the touch pad: holding it pauses the gyro without pressing Minus */
static u32 ds_to_sdl(const struct pad_sample* s){
  static const struct { uint32_t ds; int sdl; } map[] = {
    {DS_CROSS, 0}, {DS_CIRCLE, 1}, {DS_SQUARE, 2}, {DS_TRIANGLE, 3}, {DS_OPTIONS, 6}, {DS_L3, 7}, {DS_R3, 8}, {DS_L1, 9},
    {DS_R1, 10}, {DS_UP, 11}, {DS_DOWN, 12}, {DS_LEFT, 13}, {DS_RIGHT, 14} };
  u32 b = 0;
  for(size_t i = 0; i < sizeof map / sizeof *map; i++) if(s->buttons & map[i].ds) b |= 1u << map[i].sdl;
  if(s->touch_count > 0) b |= 1u << 20;
  return b;
}

/* one player's controller into its PadState, and its motion samples into the gyro aiming (slot = player) */
static void pad_read(int player, PadState* pad, int* connected){
  /* the console keeps up to 64 readings between polls, oldest first: drain them all, use the newest usable one */
  static struct pad_sample samples[64];
  Player* p = &g_players[player];
  int n = scePadRead(p->handle, samples, 64);
  if(n < 0){
    *pad = (PadState){0};
    __atomic_store_n(connected, 0, __ATOMIC_RELEASE);
    if(!p->lost_since) p->lost_since = plat_ns();
    return;
  }
  if(n == 0) return;
  const struct pad_sample* s = &samples[n - 1];
  for(int i = n - 1; i >= 0; i--)
    if(samples[i].connected && !(samples[i].buttons & DS_INTERCEPTED)){ s = &samples[i]; break; }
  __atomic_store_n(connected, s->connected != 0, __ATOMIC_RELEASE);
  if(!s->connected){ if(!p->lost_since) p->lost_since = plat_ns(); } else p->lost_since = 0;
  int usable = s->connected && !(s->buttons & DS_INTERCEPTED);
  if(orbitals_gyro_wanted()){
    /* every reading's sensors, in SDL's units (orbitals_input.h): the DualSense gives rad/s and G on the same axes */
    PadMotion m[64]; int k = 0;
    for(int i = 0; i < n; i++){
      const struct pad_sample* r = &samples[i];
      if(!r->connected || (r->buttons & DS_INTERCEPTED)) continue;
      m[k++] = (PadMotion){(u64)r->timestamp_us * 1000ull, {r->gyro_x, r->gyro_y, r->gyro_z},
                           {r->accel_x * 9.80665f, r->accel_y * 9.80665f, r->accel_z * 9.80665f}};
    }
    orbitals_gyro_pad(player, s->connected ? (u32)p->handle + 1 : 0, DUALSENSE_VID, DUALSENSE_PID, usable ? ds_to_sdl(s) : 0,
                      usable ? (u16)(s->l2 * 32767u / 255u) : 0, m, k, 1, usable);
  }
  if(!usable){
    *pad = (PadState){0};
  } else {
    pad->lx = stick_axis(s->left_x, 0);
    pad->ly = stick_axis(s->left_y, 1);
    pad->rx = stick_axis(s->right_x, 0);
    pad->ry = stick_axis(s->right_y, 1);
    pad->buttons = ds_to_npad(s->buttons);
    /* the touch pad is no touch screen here, as on the PC backends: a thumb resting on it is the gyro button
       (ds_to_sdl), and as a touch it would also tap the game's screen */
    pad->touch = 0;
  }
}

void video_poll(void){
  if(g_pad_service) pads_poll();
  /* made aside and stored once: the game thread reading between a copy and the script's buttons would see a release */
  PadState cur[PLAYERS] = {g_read[0], g_read[1]};
  input_script_apply(&cur[0], &cur[1], &g_pad1_connected, &g_pad2_connected);
  for(int player = 0; player < PLAYERS; player++) *g_pad_states[player] = cur[player];
}

static void pads_poll(void){
  u64 now = plat_ns();
  if(now >= g_pad_next_scan){ g_pad_next_scan = now + 1000000000ull; pad_scan(); }
  for(int player = 0; player < PLAYERS; player++){
    int32_t handle = g_players[player].handle;
    if(handle >= 0) pad_read(player, &g_read[player], g_pad_connected[player]);
    else if(orbitals_gyro_wanted()) orbitals_gyro_pad(player, 0, 0, 0, 0, 0, NULL, 0, 0, 0);   /* no pad: the slot starts over */
    /* the only way backend_rumble is reached (svc_hid.c): every poll, id 0 for an empty player (as backend_x11.c), so a
       pad that took the player over starts from a cleared rumble */
    hid_rumble_update(player, handle >= 0 ? (u32)handle + 1 : 0, !g_quit);
  }
}

void backend_list_gamepads(void){
  puts("backend\tPS5");
  for(int player = 0; player < PLAYERS; player++) if(g_players[player].handle >= 0) gamepad_report("DualSense", 1);
}

/* ======================================================= haptics
   HD rumble → DualSense voice-coil actuators via an AudioOut vibration port.
   Two sine bands per side, amplitude-ramped across each grain to avoid clicks.
   Same approach as MKW Pit Stop's ps5_haptics.c. */

static float haptic_freq(float f){ return f < 20 ? 20 : f > 1300 ? 1300 : f; }

/* one grain of both actuators from the game's HD rumble: bands[side] = {low amp, low Hz, high amp, high Hz}, side 0 the
   left actuator (the port's first channel) */
static void haptic_synth(Feeder* h, int16_t* out, const float bands[2][4]){
  const float gain = atomic_load(&g_haptic_gain);
  for(int s = 0; s < 2; s++){
    float tl = bands[s][0];
    float th = bands[s][2];
    float dl = TWO_PI * haptic_freq(bands[s][1]) / AUDIO_RATE;
    float dh = TWO_PI * haptic_freq(bands[s][3]) / AUDIO_RATE;
    for(int i = 0; i < AUDIO_GRAIN; i++){
      float t = (float)(i + 1) / AUDIO_GRAIN;
      float a = h->cur_l[s] + (tl - h->cur_l[s]) * t;
      float b = h->cur_h[s] + (th - h->cur_h[s]) * t;
      float v = tanhf(gain * (a * sinf(h->ph_l[s]) + b * sinf(h->ph_h[s])));
      h->ph_l[s] += dl; h->ph_h[s] += dh;
      if(h->ph_l[s] >= TWO_PI) h->ph_l[s] -= TWO_PI;
      if(h->ph_h[s] >= TWO_PI) h->ph_h[s] -= TWO_PI;
      out[2 * i + s] = (int16_t)(v * 32767);
    }
    h->cur_l[s] = tl;
    h->cur_h[s] = th;
  }
}

static void* haptic_feeder(void* arg){
  Feeder* h = arg;
  int16_t buf[AUDIO_GRAIN * 2];
  int errors = 0;
  uint64_t last_mode = 0;

  while(atomic_load_explicit(&h->run, memory_order_acquire)){
    if(atomic_load_explicit(&h->failed, memory_order_acquire)){ sceKernelUsleep(100000); continue; }   /* idle until stopped */
    /* the game's values as they are now, each grain (5.3 ms, about the game's own update rate) */
    float bands[2][4];
    if(!hid_rumble_bands(h->player, bands) || g_quit) for(int s = 0; s < 2; s++){ bands[s][0] = bands[s][2] = 0; }

    uint64_t now = plat_ns();
    /* Re-arm advanced mode periodically (the system resets it on pad reconnect). */
    if(now - last_mode > 2000000000ull){
      scePadSetVibrationMode(h->handle, PAD_VIBRATION_ADVANCED);
      last_mode = now;
    }

    haptic_synth(h, buf, bands);
    int rc = sceAudioOutOutput(h->port, buf);
    if(rc >= 0){ errors = 0; continue; }
    if(++errors == 1) WARN("PS5: player %d's haptic output failed 0x%08x\n", h->player + 1, (unsigned)rc);
    if(errors >= HAPTIC_MAX_ERRORS){
      /* as MKW's ps5_haptics.c: give the pad back to two-motor rumble while this pad is the player's */
      WARN("PS5: player %d's haptic output keeps failing, using compatible rumble\n", h->player + 1);
      scePadSetVibrationMode(h->handle, PAD_VIBRATION_COMPATIBLE);
      atomic_store_explicit(&h->failed, 1, memory_order_release);
      continue;
    }
    sceKernelUsleep(5000);
  }

  if(!atomic_load_explicit(&h->failed, memory_order_acquire)){ memset(buf, 0, sizeof buf); sceAudioOutOutput(h->port, buf); }
  sceAudioOutClose(h->port);
  free(h);
  return NULL;
}

/* at a player's first rumble: a feeder playing, or this pad marked for two-motor rumble */
static void haptic_start(int player){
  Haptics* h = &g_haptics[player];
  int32_t handle = g_players[player].handle;
  /* a pad that refuses advanced mode never plays the vibration port (MKW Pit Stop ps5_haptics.c) */
  int mode = scePadSetVibrationMode(handle, PAD_VIBRATION_ADVANCED);
  if(mode < 0){
    WARN("PS5: player %d's pad refused advanced vibration 0x%08x, using compatible rumble\n", player + 1, (unsigned)mode);
    scePadSetVibrationMode(handle, PAD_VIBRATION_COMPATIBLE);
    h->refused = 1;
    return;
  }
  /* the audio system may not be up yet (audio.c opens its port at its first output): already up is 0x8026000e (MKW Pit
     Stop's ps5_haptics.c does the same) */
  int rc = sceAudioOutInit();
  if(rc < 0 && rc != (int)0x8026000e) WARN("PS5: sceAudioOutInit for the haptics failed 0x%08x\n", (unsigned)rc);
  int32_t port = sceAudioOutOpen(g_players[player].user, AUDIO_PORT_VIBRATION, 0, AUDIO_GRAIN, AUDIO_RATE, AUDIO_FMT_S16_STEREO);
  if(port < 0){
    WARN("PS5: player %d's haptic AudioOut port failed 0x%08x, using compatible rumble\n", player + 1, (unsigned)port);
    scePadSetVibrationMode(handle, PAD_VIBRATION_COMPATIBLE);
    h->refused = 1;
    return;
  }
  Feeder* f = calloc(1, sizeof *f);
  pthread_t thread; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
  int started = 0;
  if(f){
    f->player = player; f->port = port; f->handle = handle;
    atomic_store_explicit(&f->run, 1, memory_order_release);
    started = !pthread_create(&thread, &at, haptic_feeder, f);
  }
  pthread_attr_destroy(&at);
  if(!started){
    WARN("PS5: player %d's haptic thread failed to start, using compatible rumble\n", player + 1);
    free(f);
    sceAudioOutClose(port);
    scePadSetVibrationMode(handle, PAD_VIBRATION_COMPATIBLE);
    h->refused = 1;
    return;
  }
  h->feeder = f;
  LOG("PS5: player %d's haptic port %d opened (DualSense voice-coil actuators)\n", player + 1, port);
}

/* the player's pad is let go: its feeder winds down on its own (closing its port, freeing itself), and the next pad
   starts over at its first rumble */
static void haptic_stop(int player){
  Haptics* h = &g_haptics[player];
  if(h->feeder) atomic_store_explicit(&h->feeder->run, 0, memory_order_release);
  h->feeder = NULL;
  h->refused = 0;
}

int backend_rumble(int player, u16 low, u16 high, u32 duration_ms){
  if(player < 0 || player >= PLAYERS || g_players[player].handle < 0) return 0;
  (void)duration_ms;
  Haptics* h = &g_haptics[player];
  if(!h->feeder && !h->refused && (low || high)) haptic_start(player);
  /* playing: the feeder reads the game's bands itself (hid_rumble_bands), these two-motor values are only its summary */
  if(h->feeder && !atomic_load_explicit(&h->feeder->failed, memory_order_acquire)) return 1;

  /* Fallback: compatible two-motor rumble. */
  uint8_t vib[4] = {(uint8_t)(low >> 8), (uint8_t)(high >> 8), 0, 0};
  scePadSetVibration(g_players[player].handle, vib);
  return 1;
}

/* ======================================================= frame tick */

void frontend_frame(void){}
