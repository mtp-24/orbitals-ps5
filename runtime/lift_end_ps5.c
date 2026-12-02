/* The end of the lifted code in the PS5 title. build_title.py compiles this unit after the generated ones and links it right
   behind them, so this function follows the last lifted function and the linked libraries (RADV first) follow it. The profiler
   (prof_ps5.c) counts a sample at or above it as not the game's: with no end, the 1 MB after the last lifted entry it allowed
   held 2,600 RADV functions, counted as the last game function. */
__attribute__((used, noinline)) void swr_lifted_end(void) { __asm__ volatile(""); }
