#!/usr/bin/env python3
"""Alternate any phone commands in one session, cooled before each run.

    scripts/phone_ab.py OUT.txt --run NAME='adb shell command' --run ... [--rounds 3]

Each round runs every command once; the order is reversed on every other
round (A B, B A, A B, ...), so drift lands on both sides. Before each run
the phone is woken and cooled until zone0 is below --cool and the
performance core's cap is back at --min-cap (phone_bench.py's cooldown);
the start/end temperature, both caps and the battery are logged around
every run with its raw output. The session holds /tmp/aether-phone.lock
(the lock scripts/adb-run.sh takes) and stops on battery below
--min-battery. The commands run in /data/local/tmp/aether.
"""

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phone_bench import REMOTE, Phone, adb_cmd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--run", action="append", required=True, help="NAME=command (run in /data/local/tmp/aether)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cool", type=float, default=40.0)
    ap.add_argument("--min-cap", type=int, default=2_400_000)
    ap.add_argument("--min-battery", type=int, default=45)
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.run]

    lock = open("/tmp/aether-phone.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    phone = Phone(args.serial, args.cool, args.min_cap)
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

    try:
        phone.sh("settings put system screen_off_timeout 2147483647", 60)
        phone.sh("svc power stayon true", 60)
        log(f"# phone-ab {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: {os.path.basename(args.out)}; {args.rounds} rounds, alternated")
        for name, cmd in runs:
            log(f"# {name}: {cmd}")
        log(f"# cool below {args.cool:.0f} C (zone0); cap floor {args.min_cap / 1e6:.2f} GHz; screen on")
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
                t, (p, q) = phone.temp(), phone.caps()
                bat = phone.battery().replace("\n", "; ")
                log(f"\n## {name} round {r} {time.strftime('%H:%M:%S')} start {t:.0f} C caps {p / 1e6:.2f}/{q / 1e6:.2f} GHz; {bat}")
                rc, text = adb_cmd(phone, f"cd {REMOTE} && {cmd} 2>&1")
                log(text.rstrip())
                et, (ep, eq) = phone.temp(), phone.caps()
                log(f"# end {time.strftime('%H:%M:%S')} {et:.0f} C caps {ep / 1e6:.2f}/{eq / 1e6:.2f} GHz; exit {rc}")
    finally:
        # "null" means it was unset: delete rather than write the word.
        for key, value in (("system screen_off_timeout", old_timeout), ("global stay_on_while_plugged_in", old_stayon)):
            if value == "null":
                phone.sh(f"settings delete {key}", 60)
            else:
                phone.sh(f"settings put {key} {value}", 60)


if __name__ == "__main__":
    main()
