"""Name the runtime offsets of a console profile (runtime/prof_ps5.c): each "+<offset + 1>" line gets the function of
build/ps5/link/link/llvm-pie.elf (the title before stripping, linked at 0) it falls in.

  prof_symbols.py profile-0310.txt [more...]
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
        for line in Path(path).read_text().splitlines():
            s = line.strip()
            if s.endswith('%') or '+' not in s or not s.split()[-1].startswith('+'):
                print(line); continue
            off = int(s.split()[-1][1:], 16) - 1
            i = bisect.bisect_right(addrs, off) - 1
            print(f'{line}  {names[i]}+{off - addrs[i]:#x}' if i >= 0 else line)


if __name__ == '__main__':
    main()
