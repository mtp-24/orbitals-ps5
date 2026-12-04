"""Benchmark Orbitals on the console: the co-op route, then frame rate, GPU time, repeated frames and translation time over four 40 s windows
(standing, walking and panning, twice), and a screenshot at the end. Reaches the console as ps5/drive.py does (the PS5Upload engine, or FTP
and the relay with --ftp / $ORBITALS_FTP=1).

  bench.py env [KEY=VAL ...]      the console's Orbitals.env: the driver's lines plus these (applies at the next start)
  bench.py ini KEY=VAL ...        set existing keys in the console's Orbitals.ini (display_resolution, scene_resolution, ue_fps, ...)
  bench.py deploy [EBOOT]         FTP mode: stop the title, upload EBOOT (default build/ps5/title/dist/PPSA99300/eboot.bin), start it
  bench.py run LABEL              the route from the title screen (--from SCREEN), then the four windows; one line per window

The title must be running (deploy, or launched by hand) and set up for the driver (drive.py setup, once). One run takes about 7 minutes.
Compare like with like: the same console, settings and view; one run is +-1-2 %.
"""
import argparse, contextlib, ftplib, io, os, re, sys, time, zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); import drive

BASE = ['SWR_STALL_THREAD=82,110,111,113', f'NXRT_VK_SHOT_FILE={drive.SHOT_REQ}', f'NXRT_VK_SHOT_DIR={drive.SHOTS}']
PACE = re.compile(r'\[\s*([\d.]+)\] \[nvn\] frame pacing up to frame \d+: [\d.]+ presents/s; .*?vsyncs that showed no new frame (\d+)')
TR = re.compile(r'\[\s*([\d.]+)\] \[nvn\] translation thread up to frame \d+: ([\d.]+) ms a frame translating \(CPU ([\d.]+) ms\)')


def tail(c):
    return c.log_tail(400000)


def now(c):
    return float(re.findall(r'^\[\s*([\d.]+)\]', tail(c)[-20000:], re.M)[-1])


def run(c, label, start):
    if not drive.coop(c, 0, start):
        sys.exit('route failed')
    time.sleep(10)
    for name, move in (('standing', False), ('moving', True), ('standing', False), ('moving', True)):
        a = now(c); buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            drive.measure(c, 40, move=move)
        b = now(c); m = [l for l in buf.getvalue().splitlines() if l.startswith('measure')]
        t = tail(c)
        tr = [(float(w), float(cpu)) for ts, w, cpu in TR.findall(t) if a < float(ts) <= b]
        miss = sum(int(n) for ts, n in PACE.findall(t) if a < float(ts) <= b)
        extra = f', REPEATED FRAMES {miss}' + (f', translation {sum(x[0] for x in tr) / len(tr):.1f} ms (CPU {sum(x[1] for x in tr) / len(tr):.1f})' if tr else '')
        print(f"[{label}] {name}: {m[0].split(': ', 1)[1] if m else 'no measure'}{extra}", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        shot = drive.shot(c, f'{label}-end')
    print(f'[{label}] shot {shot}', flush=True)


def set_ini(c, pairs):
    ini = c.read(f'{drive.DIR}/Orbitals.ini', 0, 1 << 20).decode()
    for kv in pairs:
        k, v = kv.split('=', 1)
        ini, n = re.subn(rf'^{re.escape(k)}=.*$', f'{k}={v}', ini, flags=re.M)
        if not n:
            sys.exit(f'no {k} in the console\'s Orbitals.ini')
    c.write(f'{drive.DIR}/Orbitals.ini', ini); print('ini:', pairs)


def deploy(c, eboot):
    if not isinstance(c, drive.FtpConsole):
        sys.exit('deploy is for FTP mode; with the PS5Upload engine use its app or tools (stop, upload, launch)')
    print('stop:', drive.relay(c, 'stop').get('ok'), flush=True)
    time.sleep(8)   # a launch right after a stop can fail (0x80940033)
    dest = f'/data/homebrew/{drive.TITLE}/eboot.bin'
    for attempt in range(3):   # the connection sometimes breaks mid-upload (BrokenPipe, about 1 in 8 on 2026-12-03): a fresh one, from the start
        try:
            c.delete(dest)   # ftpsrv v0.22 does not truncate a file STOR overwrites: a shorter build kept the old one's tail
            with open(eboot, 'rb') as fh:
                c.ftp().storbinary(f'STOR {dest}', fh, blocksize=1 << 20)
            break
        except (OSError, EOFError, ftplib.Error) as e:
            print(f'upload attempt {attempt + 1} failed ({e!r}); again on a new connection', flush=True)
            c.f = None
            if attempt == 2: raise
            time.sleep(5)
    # checked through the relay: ftpsrv shows a SELF decrypted (another size and other bytes), so SIZE / RETR cannot check it
    data = open(eboot, 'rb').read(); size, crc = len(data), zlib.crc32(data) & 0xffffffff
    r = drive.relay(c, f'crc32 {dest}', timeout=300)
    if r.get('size') != size or r.get('crc32') != crc:
        sys.exit(f'upload of {eboot}: the console has {r.get("size")} bytes crc32 {r.get("crc32")}, here {size} crc32 {crc} (the title was not started)')
    print(f'uploaded {eboot} ({size >> 20} MB, crc32 checked)', flush=True)
    # param.json beside the eboot (attribute3 asks for 120 Hz and VRR): the console reads it when the folder is registered,
    # so a changed one takes effect only after Register in ps5upload
    param = os.path.join(os.path.dirname(eboot), 'sce_sys', 'param.json')
    if os.path.isfile(param):
        pdest = f'/data/homebrew/{drive.TITLE}/sce_sys/param.json'
        new = open(param, 'rb').read()
        if c.read(pdest) != new:
            c.write(pdest, new)
            print(f'param.json changed on the console: register {drive.TITLE} again in ps5upload for it to take effect', flush=True)
    r = drive.relay(c, 'launch'); print('launch:', r.get('ok'), r.get('error', ''), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['env', 'ini', 'deploy', 'run'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--console', default=None, help='the console\'s address (default $PS5_CONSOLE, else 192.168.68.103)')
    ap.add_argument('--ftp', action='store_true', default=None, help='FTP and the relay ($ORBITALS_FTP=1)')
    ap.add_argument('--from', dest='start', default=os.environ.get('BENCH_FROM', 'title'), help='the route\'s first screen')
    a = ap.parse_args()
    c = drive.connect(a.console, a.ftp)
    if a.what == 'env':
        c.write(f'{drive.DIR}/Orbitals.env', '\n'.join(BASE + a.args) + '\n'); print('env:', a.args)
    elif a.what == 'ini':
        set_ini(c, a.args)
    elif a.what == 'deploy':
        deploy(c, a.args[0] if a.args else str(drive.ROOT / 'build/ps5/title/dist/PPSA99300/eboot.bin'))
    elif a.what == 'run':
        if not a.args:
            sys.exit('bench.py run LABEL')
        run(c, a.args[0], a.start)


if __name__ == '__main__':
    main()
