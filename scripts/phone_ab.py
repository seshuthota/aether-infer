#!/usr/bin/env python3
"""Alternate any phone commands in one session, cooled before each run.

    scripts/phone_ab.py OUT.txt --run NAME='adb shell command' --run ... [--rounds 3]

Each round runs every command once; the order is reversed on every other
round (A B, B A, A B, ...), so drift lands on both sides. Before each run
the phone is woken and cooled until zone0 is below --cool, the board
(quiet_therm, which the vendor's caps follow) below --board-cool and the
performance core's cap is back at --min-cap (phone_bench.py's cooldown);
the start/end temperature, both caps and the battery are logged around
every run with its raw output. The session holds /tmp/aether-phone.lock
(the lock scripts/adb-run.sh takes) and stops on battery below
--min-battery. The commands run in /data/local/tmp/aether.
"""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phone_bench import REMOTE, Phone  # noqa: E402


def detached(phone, cmd, limit=3600):
    """Runs `cmd` on the phone apart from the adb connection (nohup, its
    output and exit code in files there) and waits for it: a wireless drop
    mid-run (the phone leaving the network for seconds) loses the shell, not
    the run. Returns (exit code, output); 124 if it outlives `limit`."""
    tag = f"{REMOTE}/.ab-{os.getpid()}"
    phone.sh(f"rm -f {tag}.out {tag}.rc; cd {REMOTE} && (nohup sh -c '({cmd}) > {tag}.out 2>&1; echo $? > {tag}.rc' > /dev/null 2>&1 &)", 60)
    deadline = time.time() + limit
    while time.time() < deadline:
        time.sleep(10)
        rc = phone.shell(f"cat {tag}.rc 2>/dev/null", 60)
        if rc.isdigit():
            text = phone.shell(f"cat {tag}.out; rm -f {tag}.out {tag}.rc", 120)
            return int(rc), text
    return 124, phone.shell(f"cat {tag}.out", 120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--run", action="append", required=True, help="NAME=command (run in /data/local/tmp/aether)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cool", type=float, default=40.0)
    ap.add_argument("--board-cool", type=float, default=37.0, help="quiet_therm (board) °C the run must start below (default 37): the vendor caps follow it")
    ap.add_argument("--min-cap", type=int, default=2_400_000)
    ap.add_argument("--min-battery", type=int, default=45)
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.run]

    # A SIGTERM (a stopped session) unwinds like an exception, so the
    # `finally` below still restores the phone's settings.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    lock = open("/tmp/aether-phone.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    phone = Phone(args.serial, args.cool, args.min_cap, args.board_cool)
    # Hold the screen on for the session (screen-off drops wireless adb and
    # the vendor's clock cap), and put both settings back on every exit,
    # including the battery-floor return. A previous aborted run's values
    # ("never" and stay-on) are not the user's settings: restore the
    # defaults (30 s, off) instead of them. "null" (unset) is kept, and
    # deleted again on exit.
    old_timeout = phone.shell("settings get system screen_off_timeout", 60).strip() or "null"
    if old_timeout == "2147483647":
        old_timeout = "30000"
    old_stayon = phone.shell("settings get global stay_on_while_plugged_in", 60).strip() or "null"
    if old_stayon not in ("0", "null"):
        old_stayon = "0"
    logf = open(args.out, "a", buffering=1)

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    # Keep the phone reachable on battery without anyone at it: Doze off for
    # the session, a wake key every 20 s from the phone itself (no adb
    # needed), and a ping a second from the host so the Wi-Fi radio does not
    # drop into power save. All undone in the `finally`.
    keep = None
    pinger = None
    try:
        phone.sh("settings put system screen_off_timeout 2147483647", 60)
        phone.sh("svc power stayon true", 60)
        phone.sh("dumpsys deviceidle disable", 60)
        keep = f"{REMOTE}/.ab-keepalive"
        phone.sh(f"echo 1 > {keep}; (nohup sh -c 'while [ -f {keep} ]; do input keyevent KEYCODE_WAKEUP; sleep 20; done' > /dev/null 2>&1 &)", 60)
        if ":" in phone.serial:
            pinger = subprocess.Popen(["ping", "-i", "1", phone.serial.split(":")[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log(f"# phone-ab {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: {os.path.basename(args.out)}; {args.rounds} rounds, alternated")
        for name, cmd in runs:
            log(f"# {name}: {cmd}")
        log(f"# cool below {args.cool:.0f} C (zone0) and {args.board_cool:.0f} C (board, quiet_therm); cap floor {args.min_cap / 1e6:.2f} GHz; screen on")
        for r in range(args.rounds):
            order = runs if r % 2 == 0 else list(reversed(runs))
            for name, cmd in order:
                lv, chg = phone.level()
                if lv < args.min_battery and not chg:
                    log(f"# battery {lv} % on battery, below --min-battery {args.min_battery}: stopping")
                    return
                if not phone.cool(log):
                    log(f"# not cool enough, skipping {name} round {r}")
                    continue
                phone.wake()
                t, b, (p, q) = phone.temp(), phone.board(), phone.caps()
                bat = phone.battery().replace("\n", "; ")
                log(f"\n## {name} round {r} {time.strftime('%H:%M:%S')} start {t:.0f} C board {b:.1f} C caps {p / 1e6:.2f}/{q / 1e6:.2f} GHz; {bat}")
                rc, text = detached(phone, cmd)
                log(text.rstrip())
                et, eb, (ep, eq) = phone.temp(), phone.board(), phone.caps()
                log(f"# end {time.strftime('%H:%M:%S')} {et:.0f} C board {eb:.1f} C caps {ep / 1e6:.2f}/{eq / 1e6:.2f} GHz; exit {rc}")
    finally:
        if pinger:
            pinger.terminate()
        if keep:
            phone.sh(f"rm -f {keep}", 60)
        phone.sh("dumpsys deviceidle enable", 60)
        # "null" means it was unset: delete rather than write the word.
        for key, value in (("system screen_off_timeout", old_timeout), ("global stay_on_while_plugged_in", old_stayon)):
            if value == "null":
                phone.sh(f"settings delete {key}", 60)
            else:
                phone.sh(f"settings put {key} {value}", 60)


if __name__ == "__main__":
    main()
