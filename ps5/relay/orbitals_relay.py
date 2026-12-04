#!/usr/bin/env python3
"""PS5 relay: lets a Mac that only has FTP to the PS5 ask this Mac (which has PS5Upload) to launch, stop and watch the
Orbitals title (PPSA99300, the old PS5 at 192.168.68.103) and read the kernel log. A copy of the Pokopia relay (the same
requests and FTP server), aimed at this console and title; both can run side by side.

How it works: the other Mac drops a request file into /data/homebrew/PPSA99300/relay/ on the console over FTP
(ftpsrv, port 2121). This script, on the Mac with PS5Upload, looks there every few seconds, does the request through the
PS5Upload engine on this Mac (http://127.0.0.1:19113, loopback only), writes the answer next to it as <name>.out (JSON)
and deletes the request. It also writes relay/heartbeat.json every 30 s so the other side can see it is alive, and
restarts ftpsrv (from the console's Payload Manager) when the FTP server stops answering while the console is up.

A request is a file <name>.req whose first line is one command:
  launch          start PPSA99300 (only this title)
  stop            close PPSA99300 if it runs (only this title)
  status          is PPSA99300 running; the focused app
  register        register /data/homebrew/PPSA99300 again (after its sce_sys/param.json changed); only while it is stopped
  klog [BYTES]    the last BYTES of the kernel log (default 65536, at most 4 MiB), as text in the answer
  crc32 PATH      size and CRC32 of a file under /data/homebrew/PPSA99300 or /data/orbitals, read on the console (ftpsrv shows SELF
                  files decrypted, so SIZE and RETR cannot check an uploaded eboot.bin)
Anything else is refused. Requests run in name order; name them so they sort (e.g. 0001-launch.req).

Run: caffeinate -i python3 ps5/relay/orbitals_relay.py      (caffeinate keeps the Mac from idle sleep while it runs)
Stop: Ctrl-C, or kill the pid in relay.pid.   Log: relay.log beside this file.
"""
from __future__ import annotations

import ftplib
import io
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request

CONSOLE = os.environ.get("ORBITALS_CONSOLE", "192.168.68.103")
FTP_PORT = 2121
TITLE = "PPSA99300"
RELAY_DIR = f"/data/homebrew/{TITLE}/relay"
ENGINE = "http://127.0.0.1:19113"
FTPSRV = "/data/pldmgr/payloads/repo/ftpsrv@e8cce5d1/ftpsrv_v0.22.elf"
POLL_S = 2            # after a request, for BUSY_S
POLL_IDLE_S = 20      # otherwise: every FTP session costs the game frames (a benchmark with a 3 s poll had 179 repeated frames in
BUSY_S = 60           # a 40 s window, 0-5 with no polling); a request waits at most this long for its first answer
HEARTBEAT_S = 60
FTP_DOWN_RESTART_S = 15     # FTP silent this long while the engine still reaches the console: start ftpsrv again
FTPSRV_RESTART_GAP_S = 60
KLOG_DEFAULT, KLOG_MAX = 65536, 4 << 20

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(HERE, "relay.log"), "a", buffering=1)


def log(msg: str) -> None:
    LOG.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def engine(method: str, path: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(ENGINE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return {"ok": False, "http": e.code, **json.loads(e.read().decode() or "{}")}
        except ValueError:
            return {"ok": False, "http": e.code}
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return {"ok": False, "error": f"engine: {e}"}


def title_apps() -> tuple[list[int], dict]:
    f = engine("GET", f"/api/ps5/focus?addr={CONSOLE}")
    ids = sorted({a["app_id"] for a in f.get("apps", []) if a.get("title_id") == TITLE and a.get("app_id")})
    return ids, f


def do(cmd: str, args: list[str]) -> dict:
    if cmd == "status":
        ids, f = title_apps()
        if not f.get("ok"):
            return {"ok": False, "error": f.get("error", "focus failed")}
        return {"ok": True, "running": bool(ids), "app_ids": ids, "focus_app_id": f.get("focus_app_id")}
    if cmd == "launch":
        ids, _ = title_apps()
        if ids:
            return {"ok": False, "error": "already running", "app_ids": ids}
        r = engine("POST", "/api/ps5/app/launch", {"addr": CONSOLE, "title_id": TITLE}, timeout=60)
        return {"ok": bool(r.get("ok")), "engine": r}
    if cmd == "stop":
        ids, f = title_apps()
        if not f.get("ok"):
            return {"ok": False, "error": f.get("error", "focus failed")}
        if not ids:
            return {"ok": True, "note": "not running"}
        res = [engine("POST", "/api/ps5/app/lifecycle", {"addr": CONSOLE, "action": "kill", "app_id": i}, timeout=60) for i in ids]
        return {"ok": all(r.get("ok") for r in res), "app_ids": ids, "engine": res}
    if cmd == "klog":
        n = KLOG_DEFAULT
        if args:
            try:
                n = max(1, min(int(args[0]), KLOG_MAX))
            except ValueError:
                return {"ok": False, "error": "klog takes a byte count"}
        r = engine("GET", f"/api/ps5/klog?addr={CONSOLE}&max_bytes={n}", timeout=60)
        return {"ok": "text" in r, "text": r.get("text", ""), **({} if "text" in r else {"engine": r})}
    if cmd == "crc32":
        path = args[0] if args else ""
        if not (path.startswith(f"/data/homebrew/{TITLE}/") or path.startswith("/data/orbitals/")) or ".." in path:
            return {"ok": False, "error": "crc32 takes a file under the title's folder or /data/orbitals"}
        r = engine("POST", "/api/ps5/fs/hash", {"addr": CONSOLE, "path": path, "algo": "crc32"}, timeout=300)
        return {"ok": "crc32" in r and not r.get("err"), "crc32": r.get("crc32"), "size": r.get("size"), **({} if "crc32" in r else {"engine": r})}
    if cmd == "register":
        # the title's own folder only (the console reads sce_sys/param.json when a folder is registered); not while it runs
        ids, f = title_apps()
        if not f.get("ok"):
            return {"ok": False, "error": f.get("error", "focus failed")}
        if ids:
            return {"ok": False, "error": "running: stop it first", "app_ids": ids}
        r = engine("POST", "/api/ps5/app/register", {"addr": CONSOLE, "src_path": f"/data/homebrew/{TITLE}"}, timeout=300)
        return {"ok": bool(r.get("title_id")) and not r.get("error") and not r.get("err"), "engine": r}
    return {"ok": False, "error": f"unknown command {cmd!r} (launch, stop, status, register, klog [bytes], crc32 path)"}


def ftp() -> ftplib.FTP:
    f = ftplib.FTP()
    f.connect(CONSOLE, FTP_PORT, timeout=10)
    f.login()
    f.set_pasv(True)
    return f


def put(f: ftplib.FTP, name: str, obj: dict) -> None:
    f.storbinary(f"STOR {RELAY_DIR}/{name}", io.BytesIO((json.dumps(obj, indent=1) + "\n").encode()))


def listing(f: ftplib.FTP) -> list[str]:
    lines: list[str] = []
    f.retrlines(f"LIST {RELAY_DIR}", lines.append)   # this server has no NLST
    return [ln.split(None, 8)[-1] for ln in lines if ln and not ln.startswith("d")]


def delete(f: ftplib.FTP, path: str) -> None:
    # ftpsrv v0.22 answers DELE with "226 File deleted", which ftplib.delete() raises on (it expects 250 or 200)
    resp = f.sendcmd(f"DELE {path}")
    if resp[:3] not in ("200", "226", "250"):
        raise ftplib.error_reply(resp)


def ensure_dir(f: ftplib.FTP) -> None:
    try:
        f.mkd(RELAY_DIR)
    except ftplib.error_perm:
        pass


def main() -> None:
    with open(os.path.join(HERE, "relay.pid"), "w") as p:
        p.write(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    log(f"start: console {CONSOLE}, ftp {FTP_PORT}, folder {RELAY_DIR}")
    last_beat = 0.0
    ftp_ok_at = time.time()
    last_restart = 0.0
    busy_until = 0.0
    while True:
        try:
            f = ftp()
            ensure_dir(f)
            ftp_ok_at = time.time()
            for name in sorted(n for n in listing(f) if n.endswith(".req")):
                buf = io.BytesIO()
                f.retrbinary(f"RETR {RELAY_DIR}/{name}", buf.write)
                words = buf.getvalue().decode("utf-8", "replace").strip().split()
                cmd, args = (words[0].lower(), words[1:]) if words else ("", [])
                t0 = time.time()
                res = do(cmd, args)
                res.update({"request": name, "cmd": cmd, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "took_s": round(time.time() - t0, 2)})
                put(f, name[:-4] + ".out", res)
                delete(f, f"{RELAY_DIR}/{name}")
                log(f"{name}: {cmd} {' '.join(args)} -> ok={res.get('ok')} {res.get('error', '')}")
                busy_until = time.time() + BUSY_S
            if time.time() - last_beat >= HEARTBEAT_S:
                put(f, "heartbeat.json", {"alive": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "poll_s": POLL_S, "poll_idle_s": POLL_IDLE_S})
                last_beat = time.time()
            f.quit()
        except (OSError, EOFError, ftplib.Error) as e:
            if isinstance(e, ftplib.Error) and not isinstance(e, ftplib.error_temp):
                log(f"ftp error: {e}")   # a reply we did not expect: logged, the loop goes on
            down = time.time() - ftp_ok_at
            if down >= FTP_DOWN_RESTART_S and time.time() - last_restart >= FTPSRV_RESTART_GAP_S:
                _, fo = title_apps()
                if fo.get("ok"):   # the console answers the engine: only the FTP server is gone
                    r = engine("POST", "/api/ps5/pldmgr/launch", {"host": CONSOLE, "path": FTPSRV}, timeout=60)
                    log(f"ftp down {down:.0f} s ({e}); started ftpsrv again: {r}")
                    last_restart = time.time()
        time.sleep(POLL_S if time.time() < busy_until else POLL_IDLE_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("stop")
