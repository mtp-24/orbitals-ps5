/* Scripted test input for the console (backend_ps5.c): both players' pads played from a script, so a harness can take
   the game from boot to a level with nobody holding the controllers. The same formats as backend_win32.c's, so the
   PC's scripts and tools (tools/steamdeck/coop-path.script, tools/claude_laptop/drive_step.py) work as they are:

     script=<script>        player 1 from the title's start; script2=<script> player 2
     script_file=<path>     steps written by a harness: a step name, player 1's script, player 2's script (three lines),
                            timed from the moment the file is read again (its modification time changes)

   A script is "ms:hexmask[/hold_ms],..." on the script clock. Mask bits 0-23 are the Switch's buttons (svc_hid.c's
   order: 0 A, 1 B, 2 X, 3 Y ... 10 Plus, 11 Minus, 12-15 the d-pad), bits 40/42 the left stick x-/x+, 43/41 y-/y+,
   44/46 the right stick x-/x+, 47/45 y-/y+. A hold defaults to 300 ms (1400 ms with stick bits). The clock leaves out
   the renderer's waits for shaders (g_swr_stall_ns). While a script is set (with script_file, from the first step written
   after the start) both players read as connected, real pads or not, and a real pad's input still counts. Off (no key set): nothing here runs. */
#pragma once
#include "rt.h"

/* the ini keys above; 1 when k was one of them */
int  input_script_ini(const char* k, const char* v);
/* the scripted input of this poll over the players' pads, after the real pads were read */
void input_script_apply(PadState* p1, PadState* p2, int* connected1, int* connected2);
