# The default PGO profile (orbitals.profdata)

`ps5/build_title.py` builds the runtime and the lifted code with `orbitals.profdata` unless `PS5_PGO_USE` names another
profile or is `off`. It holds counts for the lifted functions two co-op gameplay profiles sampled (11,870), made from the code of `879ba85`. Gains, moving fps:
- 5 December, 3,000 hottest functions: +1.2 (47.3 to 48.5, session pgo2, A-B-A-B against the same commit with `PS5_PGO_USE=off`).
- 5 December, all 9,417 sampled functions, made from the new lifter's code: +0.6 over the old profile on that code (48.65 to
  49.25, session pgo4, B-C-B-C).
- 5 December, remade after the FP inlining and host memcpy (`879ba85`), the functions of both profiles (11,870): +0.2 over the
  stale profile (49.4 to 49.6, session pgo6), steadier runs. This is the current file.

A function that changed since the profile was made builds as if there were no profile, because clang skips a function
whose shape no longer matches. Make a new profile after the lifter or the generated code changes.

## Making a new one

1. Hot functions. They come from a run with `NXRT_COUNT=1` and `profile=1` in Orbitals.ini. The profiler writes the
   hotpc files only when `profile=1` is set. Make the list from those files and the symbol list of the same build.

       python3.14 ps5/session.py hot --ini display_resolution=0,scene_resolution=0,ue_fps=60,profile=1 count:NXRT_COUNT=1
       /opt/homebrew/opt/llvm@22/bin/llvm-nm -n --defined-only build/ps5/link/link/llvm-pie.elf > syms.txt   # that build, before building again
       python3.14 ps5/order_file.py syms.txt build/ps5/runs/hot/count/hotpc-*.txt -o build/ps5/order/order.txt --pgo-list 12000

   `--pgo-list` writes `order.txt.pgo-list` with each function `F_x` and its body `F_x_b` (runtime/cpu.h `SWR_FN`).
   Without the body, only the wrapper's entry is counted.

2. The counting build. It counts the lifted code only. A counting runtime (`rt`, `nvn`) froze the game at the title
   every time.

       PS5_PGO=gen PS5_PGO_PARTS=lift PS5_PGO_LIST=build/ps5/order/order.txt.pgo-list \
           python3.14 ps5/build_title.py --game games/orbitals
       mkdir -p build/ps5/order && cp build/ps5/title/dist/PPSA99300/eboot.bin build/ps5/order/eboot-pgogen.bin

3. The profile, from one gameplay session. The writer (runtime/pgo_ps5.c) clears the counters 60 s in and writes
   the file every 10 s.

       python3.14 ps5/session.py pgo1 --eboot build/ps5/order/eboot-pgogen.bin --fetch pgo.profraw \
           --ini display_resolution=0,scene_resolution=0,ue_fps=60,profile=1 \
           gen:NXRT_PGO=/data/orbitals/pgo.profraw,NXRT_PGO_FROM=60
       /opt/homebrew/opt/llvm@22/bin/llvm-profdata merge -o ps5/pgo/orbitals.profdata build/ps5/runs/pgo1/gen/pgo.profraw

   `llvm-profdata show` should report internal block counts. If it reports only one block per function, the list
   lacks the `_b` bodies.

4. Check the gain. Build with the profile and with `PS5_PGO_USE=off` from the same commit, then run them A-B-A-B with
   `session.py` (`LABEL@EBOOT` runs).
