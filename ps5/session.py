"""A whole benchmark session on the console, hands off: deploy once, then one bench run per setting, each run's log and profile windows
downloaded before the next start, and the console's Orbitals.ini and Orbitals.env put back as they were at the end (also after a failure).

  session.py NAME [--no-deploy] [--eboot PATH] [--ini KEY=VAL,KEY=VAL] [--fetch FILE,FILE] RUN [RUN ...]
  RUN: LABEL or LABEL:KEY=VAL,KEY=VAL  (Orbitals.env lines for that run, beside the driver's own, as bench.py env writes them);
       LABEL@EBOOT[:...] runs that eboot (deployed when it is not the one on the console already), A-B-A-B across builds

  session.py acq --ini display_resolution=0,scene_resolution=0,ue_fps=60,profile=1 \\
      off:NXRT_X=0 on:NXRT_NVN_LATE_NOW=1   (a run needs some KEY=VAL; parallel translation and the split are on by default)

Goes over FTP and the relay (as bench.py --ftp). Writes build/ps5/runs/NAME/: console-before/ (the ini and env it found), and per run
LABEL/ with bench.txt (the bench's lines), Orbitals.log and the profile-*.txt the run wrote. About 8 minutes a run plus 2 for the deploy.
"""
import argparse, contextlib, io, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); import drive, bench


class Tee(io.TextIOBase):
    def __init__(self, *outs): self.outs = outs
    def write(self, s):
        for o in self.outs: o.write(s); o.flush()
        return len(s)


def listing(c):
    """the console folder's profile windows (and NXRT_COUNT's hotpc- files): name -> the LIST line's date (ftpsrv gives minutes), to tell a run's new files from older ones"""
    lines = []; c.ftp().retrlines(f'LIST {drive.DIR}', lines.append)
    return {l.split()[-1]: ' '.join(l.split()[5:8]) for l in lines if ' profile-' in l or ' hotpc-' in l}   # hotpc-: NXRT_COUNT runs


def restart(c):
    print('stop:', drive.relay(c, 'stop').get('ok'), flush=True)
    time.sleep(8)   # a launch right after a stop can fail (0x80940033)
    r = drive.relay(c, 'launch'); print('launch:', r.get('ok'), r.get('error', ''), flush=True)
    if not r.get('ok'): sys.exit('the title did not start')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name'); ap.add_argument('runs', nargs='+')
    ap.add_argument('--ini', default='', help='KEY=VAL,KEY=VAL set in the console\'s Orbitals.ini for the session')
    ap.add_argument('--no-deploy', action='store_true')
    ap.add_argument('--fetch', default='', help='FILE,FILE in the console folder a run writes (timeline.txt): deleted before each run, downloaded after it')
    ap.add_argument('--eboot', default=str(drive.ROOT / 'build/ps5/title/dist/PPSA99300/eboot.bin'))
    ap.add_argument('--console', default=None)
    a = ap.parse_args()
    runs = []
    for r in a.runs:
        label, _, env = r.partition(':')
        label, _, eboot = label.partition('@')
        runs.append((label, [kv for kv in env.split(',') if kv], eboot or a.eboot))
    out = drive.ROOT / 'build/ps5/runs' / a.name
    c = drive.connect(a.console, True)
    before = out / 'console-before'; before.mkdir(parents=True, exist_ok=True)
    saved = {}
    for n in ('Orbitals.ini', 'Orbitals.env'):   # whole and present, or nothing is changed: the restore writes back exactly these bytes
        st = c.stat(f'{drive.DIR}/{n}'); b = c.read(f'{drive.DIR}/{n}', 0, 1 << 20)
        if not st or not st.get('size') or len(b) != st['size']: sys.exit(f'{n}: could not read the console\'s copy whole ({len(b)} of {st and st.get("size")} bytes); nothing was changed')
        saved[n] = b
    for n, b in saved.items(): (before / n).write_bytes(b)
    print(f'saved the console\'s Orbitals.ini ({len(saved["Orbitals.ini"])} bytes) and Orbitals.env in {before}', flush=True)
    try:
        if a.ini: bench.set_ini(c, [kv for kv in a.ini.split(',') if kv])
        on_console = None if not a.no_deploy else a.eboot
        for i, (label, env, eboot) in enumerate(runs):
            print(f'\n== {label}: env {env or "(the driver\'s lines only)"}', flush=True)
            c.write(f'{drive.DIR}/Orbitals.env', '\n'.join(bench.BASE + env) + '\n')
            fetch = [n for n in a.fetch.split(',') if n]
            for n in fetch: c.delete(f'{drive.DIR}/{n}')   # (the title is stopped: a run writes them anew)
            old = listing(c)
            if eboot != on_console: bench.deploy(c, eboot); on_console = eboot
            else: restart(c)
            d = out / label; d.mkdir(parents=True, exist_ok=True)
            try:
                with open(d / 'bench.txt', 'w') as fh, contextlib.redirect_stdout(Tee(sys.__stdout__, fh)):
                    bench.run(c, label, 'title')
            finally:   # the title stopped before listing: its windows stop coming, so none lands in the next run's folder; a failed run's log kept too
                print('stop:', drive.relay(c, 'stop').get('ok'), flush=True)
                c.download(drive.LOG, d)
                for n in fetch:
                    if c.stat(f'{drive.DIR}/{n}'): c.download(f'{drive.DIR}/{n}', d)
                    else: print(f'{label}: no {n} on the console', flush=True)
            new = [n for n, when in listing(c).items() if old.get(n) != when]
            for n in sorted(new): c.download(f'{drive.DIR}/{n}', d)
            print(f'{label}: {len(new)} profile windows and the log in {d}', flush=True)
    finally:
        for n, b in saved.items(): c.write(f'{drive.DIR}/{n}', b)   # the bytes as read
        back = all(c.read(f'{drive.DIR}/{n}', 0, 1 << 20) == b for n, b in saved.items())
        print(f'\nconsole settings put back: {"yes, byte for byte" if back else "NO: check " + str(before)}', flush=True)
        print('stop:', drive.relay(c, 'stop').get('ok'), flush=True)


if __name__ == '__main__':
    main()
