"""Drive Orbitals on a console with nobody at the controllers: the title's scripted test input (runtime/input_script.h) plays both players'
pads, its screenshot trigger (NXRT_VK_SHOT_FILE) shows what is on screen, and the log says how fast it runs. Everything goes through the
ps5upload engine's local API (it must be running on this computer, linked to the console).

  drive.py setup                 the console's Orbitals.ini and Orbitals.env get the step file and the screenshot trigger (once; restart after)
  drive.py coop [--measure S]    from the title screen to two-player gameplay (a save that continues into co-op): each press waits until
                                 its screen shows (drive_screens.json), then S seconds of frame rate and GPU time from the log (default 60)
  drive.py step NAME P1 [P2]     one input step now (the script format of runtime/input_script.h; "" for none)
  drive.py shot NAME             a screenshot of the next frame, saved here and its path printed
  drive.py measure [S]           frame rate and GPU time over S seconds, from the log
  drive.py learn NAME PNG        remember PNG (a screenshot) as the screen NAME; `which PNG` names a screenshot's screen

Start the title first (the title must have been started after `setup`). Screenshots land in build/ps5/drive/. --console picks the console
($PS5_CONSOLE when not given); $PS5UPLOAD_PORT the engine's port (default 19113).
"""
import argparse, base64, json, os, re, struct, sys, time, urllib.error, urllib.request, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'build/ps5/drive'
REFS = Path(__file__).resolve().parent / 'drive_screens.json'   # each screen's colour grid (drive.py learn)
DIR = '/data/orbitals'
STEP, SHOT_REQ, SHOTS, LOG = f'{DIR}/step.txt', f'{DIR}/shot.req', f'{DIR}/shots', f'{DIR}/Orbitals.log'
A, B = '1', '2'                                          # Switch buttons (svc_hid.c order)
LEFT, RIGHT = '10000000000', '40000000000'              # left stick x-, x+ (bits 40, 42)


class Console:
    def __init__(self, addr, port):
        self.addr, self.base = addr, f'http://127.0.0.1:{port}'

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps({'addr': self.addr, **body}).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={'content-type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b'null')

    def write(self, path, text):
        """the whole file at once: written beside, then moved over it (the title reads these files while they are written)"""
        tmp = path + '.tmp'
        r = self.call('POST', '/api/ps5/fs/write-bytes', {'path': tmp, 'bytes_b64': base64.b64encode(text.encode()).decode()})
        if not r.get('ok'):
            sys.exit(f'cannot write {tmp}: {r}')
        r = self.call('POST', '/api/ps5/fs/move', {'from': tmp, 'to': path, 'overwrite': True})
        if not (r or {}).get('ok', True):
            sys.exit(f'cannot move {tmp} to {path}: {r}')

    def stat(self, path):
        try:
            return self.call('POST', '/api/ps5/fs/stat', {'path': path})
        except urllib.error.HTTPError:
            return None

    def read(self, path, offset=0, size=262144):
        """up to 256 KiB of a console file; b'' when it is not there"""
        try:
            r = self.call('POST', '/api/ps5/fs/read-preview', {'path': path, 'offset': offset, 'max_bytes': size})
        except urllib.error.HTTPError:
            return b''
        return base64.b64decode(r.get('base64', ''))

    def download(self, path, dest):
        dest.mkdir(parents=True, exist_ok=True)
        job = self.call('POST', '/api/transfer/download', {'src_path': path, 'dest_dir': str(dest), 'kind': 'file'})['job_id']
        for _ in range(600):
            j = self.call('GET', f'/api/jobs/{job}')
            st = (j.get('job') or j).get('status')
            if st == 'done':
                return dest / Path(path).name
            if st in ('failed', 'cancelled'):
                sys.exit(f'download of {path} {st}: {j}')
            time.sleep(0.2)
        sys.exit(f'download of {path} timed out')

    def delete(self, path):
        try:
            self.call('POST', '/api/ps5/fs/delete', {'path': path})
        except urllib.error.HTTPError:
            pass

    def log_tail(self, n=200000):
        n = min(n, 262144)   # what one read-preview returns
        st = self.stat(LOG)
        size = st['size'] if st else 0
        return self.read(LOG, max(0, size - n), n).decode('utf-8', 'replace')


def step(c, name, p1, p2=''):
    c.write(STEP, f'{name}\n{p1}\n{p2}\n')
    print(f'step {name}: P1 {p1 or "-"}  P2 {p2 or "-"}', flush=True)


def shot(c, name, n=[0]):
    """the next presented frame as a PNG here (the console's copy is deleted: 8 MB each); None when nothing was presented in 30 s"""
    n[0] += 1
    path = f'{SHOTS}/{int(time.time())}-{n[0]:02d}-{name}.png'
    c.write(SHOT_REQ, path)
    for _ in range(150):   # written at the next present (a slow frame or a load can take seconds)
        st = c.stat(path)
        if st and st.get('size'):
            time.sleep(0.5)   # the writer is done when the size stops changing
            if (c.stat(path) or {}).get('size') == st['size']:
                break
        time.sleep(0.2)
    else:
        print(f'shot {name}: no frame presented in 30 s', flush=True)
        return None
    p = c.download(path, OUT)
    c.delete(path)
    return p


# ---------- Which screen is showing: a coarse colour grid of the screenshot against the grids learnt from known screens ----------
def png_rgb(path):
    """(width, height, bytes per pixel, pixels) of an 8-bit RGB or RGBA PNG (vk_shot.c writes RGBA)"""
    d = Path(path).read_bytes()
    i, idat, w, h, ct = 8, b'', 0, 0, 6
    while i < len(d):
        n, = struct.unpack('>I', d[i:i + 4]); t = d[i + 4:i + 8]; body = d[i + 8:i + 8 + n]; i += 12 + n
        if t == b'IHDR': w, h, _, ct = struct.unpack('>IIBB', body[:10])
        elif t == b'IDAT': idat += body
    raw = zlib.decompress(idat); bpp = 4 if ct == 6 else 3; stride = w * bpp
    out = bytearray(h * stride); prev = bytearray(stride); p = 0
    for y in range(h):
        f = raw[p]; line = bytearray(raw[p + 1:p + 1 + stride]); p += 1 + stride
        if f == 1:
            for x in range(bpp, stride): line[x] = (line[x] + line[x - bpp]) & 255
        elif f == 2:
            for x in range(stride): line[x] = (line[x] + prev[x]) & 255
        elif f == 3:
            for x in range(stride): line[x] = (line[x] + ((line[x - bpp] if x >= bpp else 0) + prev[x]) // 2) & 255
        elif f == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0; b = prev[x]; cc = prev[x - bpp] if x >= bpp else 0
                pa, pb, pc = abs(b - cc), abs(a - cc), abs(a + b - 2 * cc)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else cc)) & 255
        out[y * stride:(y + 1) * stride] = line; prev = line
    return w, h, bpp, out


GW, GH = 32, 18
def grid(path):
    w, h, bpp, px = png_rgb(path); g = []
    for gy in range(GH):
        for gx in range(GW):
            acc = [0, 0, 0]; n = 0
            for y in range(gy * h // GH, (gy + 1) * h // GH, 6):
                row = y * w * bpp
                for x in range(gx * w // GW, (gx + 1) * w // GW, 6):
                    o = row + x * bpp; acc[0] += px[o]; acc[1] += px[o + 1]; acc[2] += px[o + 2]; n += 1
            g += [a // n for a in acc]
    return g


def dist(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def refs():
    return json.loads(REFS.read_text()) if REFS.exists() else {}


def learn(name, png):
    r = refs(); r[name] = grid(png)
    REFS.write_text(json.dumps(r, separators=(',', ':')))
    print(f'learnt {name} from {png}')


# A screen matches when its grid is within MATCH of the learnt one and clearly nearer than any other (the join screen before and after
# both players joined differ in two buttons only: about 6 apart). Animated screens (the title's stars) sit near 16 from their grid
MATCH, MARGIN = 25, 2.5
def which(png, r):
    g = grid(png)
    ds = sorted((dist(g, v), k) for k, v in r.items())
    if ds and ds[0][0] < MATCH and (len(ds) < 2 or ds[1][0] - ds[0][0] > MARGIN):
        return ds[0][1], ds
    return None, ds


def wait_screen(c, want, timeout):
    r = refs(); t0 = time.time(); seen = None
    while time.time() - t0 < timeout:
        p = shot(c, want)
        if not p:
            continue
        got, ds = which(p, r)
        if got != seen:
            print(f'  screen: {got or "?"} ({", ".join(f"{k} {d:.0f}" for d, k in ds[:2])})', flush=True); seen = got
        if got == want:
            final = p.with_name(f'{int(time.time())}-{want}.png'); p.rename(final)
            print(f'screen {want}: {final}', flush=True)
            return True
        p.unlink()
        time.sleep(1)
    print(f'screen {want}: not reached in {timeout} s (last: {seen or "?"})', flush=True)
    return False


REPLAY = re.compile(r'\[\s*([\d.]+)\] \[vk\] replay up to frame (\d+), per frame: ([\d.]+) draws')
GPU = re.compile(r'\[\s*([\d.]+)\] \[vk\] GPU time up to frame \d+: ([\d.]+) ms per frame')


def samples(text):
    return [(float(t), int(f), float(d)) for t, f, d in REPLAY.findall(text)]


def measure(c, seconds):
    """frames per second from the replay lines written during the next `seconds` (log time), with the draws and GPU time of the same lines"""
    t0 = time.time(); start = None
    while start is None and time.time() - t0 < 30:   # the newest line so far: only later ones count
        s = samples(c.log_tail(20000))
        if s: start = s[-1][0]
        else: time.sleep(2)
    if start is None:
        print('measure: no replay lines in the log', flush=True); return
    time.sleep(seconds)
    text = c.log_tail(262144)
    s = [x for x in samples(text) if x[0] > start]
    gpu = [float(g) for t, g in GPU.findall(text) if float(t) > start]
    if len(s) < 2 or s[-1][0] <= s[0][0]:
        print('measure: too few replay lines in the window', flush=True); return
    (ta, fa, _), (tb, fb, _) = s[0], s[-1]
    draws = sum(x[2] for x in s) / len(s)
    g = f'{sum(gpu) / len(gpu):.1f} ms a frame' if gpu else 'n/a'
    print(f'measure: {(fb - fa) / (tb - ta):.1f} fps over {tb - ta:.0f} s, {draws:.0f} draws a frame, GPU {g}', flush=True)


def still_on(c, screen, seconds):
    """1 when the screen is still `screen` after `seconds` (the press was not taken)"""
    time.sleep(seconds)
    p = shot(c, screen)
    if not p:
        return False
    got, _ = which(p, refs()); p.unlink()
    return got == screen


ROUTE = [('title', 180, f'200:{A}', ''), ('menu', 60, f'200:{A}', ''), ('join', 30, f'200:{A}', f'1200:{A}'),
         ('joined', 30, f'200:{A}', ''), ('save', 60, f'200:{A}', ''),
         ('characters', 60, f'200:{LEFT}/400,2500:{A}', f'1000:{RIGHT}/400,3500:{A}')]


def skip_to_gameplay(c, timeout=420):
    """from character select to the level: its cutscenes are skipped by holding B on both pads (the game's "hold B to skip" wants both
    players); the first one a save plays cannot be skipped and runs about 3 minutes"""
    t0 = time.time(); r = refs(); n = 0
    while time.time() - t0 < timeout:
        time.sleep(4)
        p = shot(c, 'level')
        if not p:
            continue
        got, ds = which(p, r)
        if got == 'gameplay':
            final = p.with_name(f'{int(time.time())}-gameplay.png'); p.rename(final)
            print(f'screen gameplay: {final}', flush=True)
            return True
        p.unlink(); n += 1
        step(c, f'skip-{n}', '100:2/6000', '100:2/6000')
        time.sleep(6)
    print(f'screen gameplay: not reached in {timeout} s', flush=True)
    return False


def coop(c, seconds, start='title'):
    # Each press waits for its screen (drive_screens.json) and a moment more (a menu takes no input while it fades in), and is made again
    # while its screen stays: the game's own times vary (a sketch animation after the title, loads)
    names = [r[0] for r in ROUTE]
    for screen, timeout, p1, p2 in ROUTE[names.index(start):]:
        if not wait_screen(c, screen, timeout):
            return False
        time.sleep(1.5)
        for attempt in range(3):
            step(c, f'{screen}' + (f'-again{attempt}' if attempt else ''), p1, p2)
            if screen == 'characters' or not still_on(c, screen, 4):
                break
            print(f'  {screen}: the press was not taken, again', flush=True)
    if not skip_to_gameplay(c):
        return False
    if seconds:
        measure(c, seconds)
    return True


def setup(c):
    env = c.read(f'{DIR}/Orbitals.env').decode()
    for line in (f'NXRT_VK_SHOT_FILE={SHOT_REQ}', f'NXRT_VK_SHOT_DIR={SHOTS}'):
        if line.split('=')[0] + '=' not in env:
            env = env.rstrip('\n') + '\n' + line + '\n'
    c.write(f'{DIR}/Orbitals.env', env)
    ini = c.read(f'{DIR}/Orbitals.ini').decode()
    if 'script_file=' not in ini:
        ini = ini.rstrip('\n') + ('\n' if '[Other]' in ini else '\n\n[Other]\n') + f'script_file={STEP}\n'
        c.write(f'{DIR}/Orbitals.ini', ini)
    if not c.stat(SHOTS):
        c.call('POST', '/api/ps5/fs/mkdir', {'path': SHOTS})
    print('set up: start the title again to use it')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--console', default=os.environ.get('PS5_CONSOLE'), help='the console\'s address (default $PS5_CONSOLE)')
    ap.add_argument('what', choices=['setup', 'coop', 'step', 'shot', 'measure', 'learn', 'which'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--measure', type=int, default=60)
    ap.add_argument('--from', dest='start', default='title', help='the route\'s first screen (coop)')
    a = ap.parse_args()
    if not a.console:
        sys.exit('name the console: --console ADDRESS or $PS5_CONSOLE')
    c = Console(a.console, int(os.environ.get('PS5UPLOAD_PORT', '19113')))
    if a.what == 'setup': setup(c)
    elif a.what == 'coop': sys.exit(0 if coop(c, a.measure, a.start) else 1)
    elif a.what == 'step': step(c, a.args[0], a.args[1] if len(a.args) > 1 else '', a.args[2] if len(a.args) > 2 else '')
    elif a.what == 'shot':
        p = shot(c, a.args[0] if a.args else 'shot'); print(p)
        if p: print('screen:', which(p, refs())[0] or '?')
    elif a.what == 'learn': learn(a.args[0], a.args[1])
    elif a.what == 'which': print(which(a.args[0], refs()))
    elif a.what == 'measure': measure(c, int(a.args[0]) if a.args else 60)


if __name__ == '__main__':
    main()
