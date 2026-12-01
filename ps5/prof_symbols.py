"""Name the runtime offsets of a console profile (runtime/prof_ps5.c): each "+<offset + 1>" line gets the function of
build/ps5/link/link/llvm-pie.elf (the title before stripping, linked at 0) it falls in.

  prof_symbols.py profile-0310.txt [more...]

After each list of offsets, the same samples summed by function ("by function").
"""
import bisect, subprocess, sys
from pathlib import Path

ELF = Path(__file__).resolve().parent.parent / 'build/ps5/link/link/llvm-pie.elf'
NM = '/opt/homebrew/opt/llvm/bin/llvm-nm'


def symbols():
    out = subprocess.run([NM, '-n', '--defined-only', str(ELF)], capture_output=True, text=True, check=True).stdout
    addrs, names = [], []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in 'tTwW':
            addrs.append(int(parts[0], 16)); names.append(parts[2])
    return addrs, names


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    addrs, names = symbols()
    for path in sys.argv[1:]:
        print(f'== {path}')
        sums, indent = {}, ''

        def flush():
            if len(sums) > 1:
                print(f'{indent}by function:')
                for name, pct in sorted(sums.items(), key=lambda kv: -kv[1])[:15]:
                    print(f'{indent}  {pct:6.2f}%  {name}')
            sums.clear()

        for line in Path(path).read_text().splitlines():
            s = line.strip()
            parts = s.split()
            if s.endswith('%') or '+' not in s or not parts[-1].startswith('+'):
                flush(); print(line); continue
            off = int(parts[-1][1:], 16) - 1
            i = bisect.bisect_right(addrs, off) - 1
            print(f'{line}  {names[i]}+{off - addrs[i]:#x}' if i >= 0 else line)
            if i >= 0 and parts[0].endswith('%'):
                indent = line[:len(line) - len(line.lstrip())]
                sums[names[i]] = sums.get(names[i], 0.0) + float(parts[0][:-1])
        flush()


if __name__ == '__main__':
    main()
