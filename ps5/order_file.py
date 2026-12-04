"""A linker symbol order from NXRT_COUNT runs: the hot lifted functions placed together (lld --symbol-ordering-file).

  order_file.py SYMBOLS HOTPC... [-o build/ps5/order.txt] [--min N]

SYMBOLS: `llvm-nm -n --defined-only` of build/ps5/link/link/llvm-pie.elf from the build that wrote the hotpc files (their
offsets are in that build's layout: save the listing before building again). HOTPC: hotpc-*.txt of a run (runtime/prof_ps5.c,
"<offset> <samples>" per 64-byte bucket of game code). Functions with at least --min samples, the most sampled first.
"""
import argparse, bisect, sys
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('symbols'); ap.add_argument('hotpc', nargs='+')
    ap.add_argument('-o', default=str(Path(__file__).resolve().parent.parent / 'build/ps5/order.txt'))
    ap.add_argument('--min', type=int, default=1)
    ap.add_argument('--pgo-list', type=int, default=0, metavar='N',
                    help='also write <o>.pgo-list: the first N lifted functions as clang -fprofile-list lines (PS5_PGO_LIST)')
    a = ap.parse_args()
    addrs, names = [], []
    for line in open(a.symbols):
        p = line.split()
        if len(p) == 3 and p[1] in 'tT':
            addrs.append(int(p[0], 16)); names.append(p[2])
    hits, total, missed = Counter(), 0, 0
    for f in a.hotpc:
        for line in open(f):
            off, n = line.split(); off, n = int(off, 16), int(n); total += n
            i = bisect.bisect_right(addrs, off) - 1
            if i < 0: missed += n; continue
            hits[names[i]] += n
    keep = [(n, s) for s, n in hits.items() if n >= a.min]
    keep.sort(key=lambda t: (-t[0], t[1]))
    Path(a.o).parent.mkdir(parents=True, exist_ok=True)
    Path(a.o).write_text(''.join(s + '\n' for _, s in keep))
    if a.pgo_list:
        lst = [s for _, s in keep if s.startswith('F_')][:a.pgo_list]
        # each lifted function F_x is a wrapper around its body F_x_b (runtime/cpu.h SWR_FN): both, or only the wrapper's entry counts
        Path(a.o + '.pgo-list').write_text('[clang]\n' + ''.join(f'fun:{s}\nfun:{s}_b\n' for s in lst))
        print(f'{len(lst)} lifted functions for PS5_PGO_LIST: {a.o}.pgo-list')
    covered = sum(n for n, _ in keep)
    lifted = sum(1 for _, s in keep if s.startswith('F_'))
    print(f'{len(keep)} functions ({lifted} lifted) hold {covered} of {total} samples ({missed} outside any symbol); {a.o}')
    for frac in (0.5, 0.8, 0.9, 0.99):
        acc = 0
        for i, (n, _) in enumerate(keep):
            acc += n
            if acc >= frac * total: print(f'  {frac:.0%} of samples in the first {i + 1} functions'); break


if __name__ == '__main__':
    sys.exit(main())
