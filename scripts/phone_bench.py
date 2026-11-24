#!/usr/bin/env python3
"""Repeatable phone benchmark: one session, alternating variants, a cooldown
and a temperature/clock check before every run, the median of >= 3 rounds.

    scripts/phone_bench.py OUT.txt [--rounds 3] [--variants ...]

Variants (comma separated; default all six of plans/prompt-speed.md
section 6):
  aether-cpu, aether-gpu, aether-dsp   the Aether build pushed below
  aether-a, aether-b                   two builds already on the phone
                                       ($AETHER_A, $AETHER_B; for a step A/B)
  llama                                llama-bench on the same file
  litert-cpu, litert-gpu               LiteRT-LM's own model and prompt files

Each variant is one job per prompt size and one for decode per round (a
process each, so every size starts on a cooled phone; --all-sizes-per-run
keeps the old single process, where the long sizes were always measured hot
after the short ones). The job order is reversed on
every other round, so drift lands on both ends. Before each job the phone is
woken and cooled (screen on: sleeping drops adb and the vendor's clock cap)
until zone0 is below --cool, the board (quiet_therm, which the vendor's
caps follow) below --board-cool, and the performance core's cap is back at
--min-cap; the start/end temperature, the caps and the battery are written
around every run. Values are parsed from the tools' own output and the
median is printed per (variant, kind, size); the raw log and a CSV stay next
to OUT.

The build is the merged tree unless --skip-build: `cargo build` with vulkan
and hexagon, pushed to $REMOTE/aether-bench-now. Set ANDROID_SERIAL to skip
the mDNS lookup.
"""

import argparse
import glob
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REMOTE = "/data/local/tmp/aether"
LITERT = "/data/local/tmp/litert"
MODEL = f"{REMOTE}/gemma4/gemma-4-E2B-it-Q4_0.gguf"
AETHER = f"{REMOTE}/aether-bench-now"
PROMPTS = [128, 512, 1024, 2048]
DEVS = ("aether-cpu", "aether-gpu", "aether-dsp", "llama", "litert-cpu", "litert-gpu")


def run(cmd, serial=None, timeout=600, check=False):
    argv = ["adb"] + (["-s", serial] if serial else []) + ["shell", cmd]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    if check and p.returncode != 0:
        raise SystemExit(f"{' '.join(argv)}: {p.stderr.strip()}")
    return p.returncode, p.stdout.replace("\r", ""), p.stderr.replace("\r", "")


def host(cmd, timeout=3600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise SystemExit(f"{cmd}: {p.stderr.strip()}")
    return p.stdout


class Phone:
    def __init__(self, serial, cool_c, min_cap, board_c=37.0):
        self.serial = serial or self.discover()
        self.cool_c = cool_c
        self.min_cap = min_cap
        # The vendor's clock caps follow the board, not the SoC: on battery
        # they step 2.75/2.65 -> 2.40/2.44 -> 2.00/2.25 -> 1.79/1.96 GHz as
        # quiet_therm passes ~38, ~41 and ~43 C, while zone0 (the SoC) sits
        # at 50-60 C and cools in seconds (../Aether/results/one-bit/
        # cap-drop-probe-2026-11-22.txt). So a run waits for both.
        self.board_c = board_c
        self.board_zone = None

    def discover(self):
        # An online transport first (wireless adb exposes `ip:port`), then
        # the mDNS record's address, then the environment.
        for line in host("adb devices").splitlines()[1:]:
            f = line.split()
            if len(f) >= 2 and f[1] == "device":
                return f[0]
        for line in host("adb mdns services || true").splitlines():
            f = line.split()
            if len(f) >= 3 and f[1] == "_adb-tls-connect._tcp":
                host(f"adb connect {f[2]} >/dev/null 2>&1 || true")
                return f[2]
        env = os.environ.get("ANDROID_SERIAL")
        if env:
            return env
        # Mid-session (the phone is off the network for a while): keep the
        # serial and let the caller retry, rather than end the session.
        if getattr(self, "serial", None):
            return self.serial
        raise SystemExit("no adb device: set ANDROID_SERIAL or enable wireless debugging")

    def sh(self, cmd, timeout=600, check=False):
        for _ in range(3):
            rc, out, err = run(cmd, self.serial, timeout, check)
            # adb says "device offline", "device 'SERIAL' not found" or "no
            # devices/emulators found" when the transport is gone; any of them
            # means reconnect, not a failed command.
            gone = re.search(r"^(adb|error): .*(offline|device .*not found|no devices)", err, re.M) is not None
            if rc != 124 and not gone:
                return rc, out, err
            time.sleep(3)
            if ":" in self.serial:
                host(f"adb connect {self.serial} >/dev/null 2>&1 || true")
            new = self.discover()
            if new != self.serial:
                self.serial = new
        return rc, out, err

    def shell(self, cmd, timeout=600, check=False):
        return self.sh(cmd, timeout, check)[1].strip()

    def temp(self):
        v = self.shell("cat /sys/class/thermal/thermal_zone0/temp", 60)
        return int(v) / 1000.0 if v.isdigit() else 999.0

    def board(self):
        """The board temperature (the thermal zone named quiet_therm), 0 if
        the phone has none."""
        if self.board_zone is None:
            v = self.shell("grep -l '^quiet_therm$' /sys/class/thermal/thermal_zone*/type", 60).split()
            self.board_zone = v[0].rsplit("/", 1)[0] if v else ""
        if not self.board_zone:
            return 0.0
        v = self.shell(f"cat {self.board_zone}/temp", 60)
        return int(v) / 1000.0 if v.isdigit() else 999.0

    def caps(self):
        v = self.shell("cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_max_freq /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq", 60)
        try:
            a, b = (int(x) for x in v.split())
            return a, b
        except ValueError:
            return 0, 0

    def battery(self):
        return self.shell("dumpsys battery | grep -E 'level:|AC powered'", 60)

    def level(self):
        """Battery level in percent and whether it is charging."""
        v = self.shell("dumpsys battery", 60)
        lv = re.search(r"level:\s*(\d+)", v)
        chg = re.search(r"(AC|USB|Wireless) powered:\s*true", v)
        return (int(lv.group(1)) if lv else 100), bool(chg)

    def wake(self):
        self.sh("input keyevent KEYCODE_WAKEUP", 60)

    def cool(self, log):
        deadline = time.time() + 1800
        while time.time() < deadline:
            t, b, (p, q) = self.temp(), self.board(), self.caps()
            log(f"# cooling {time.strftime('%H:%M:%S')} {t:.0f} C board {b:.1f} C caps {p / 1e6:.2f}/{q / 1e6:.2f} GHz")
            if t < self.cool_c and b < self.board_c and p >= self.min_cap:
                return True
            self.wake()
            time.sleep(20)
        return False


def adb_cmd(phone, cmd, timeout=1800):
    rc, out, err = phone.sh(cmd, timeout)
    return rc, out + ("\n" + err if err.strip() else "")


def sizes(prompts, gen, per_size):
    """The (-p, -n) pairs of one variant's jobs: every prompt size and the
    decode test in one process, or (per_size) one process each, so that every
    size starts on a cooled phone instead of after the sizes before it."""
    if not per_size:
        return [(",".join(map(str, prompts)), gen)]
    return [(str(p), 0) for p in prompts] + ([("0", gen)] if gen else [])


def label(p, n, per_size):
    if not per_size:
        return None
    return f"p{p}" if p != "0" else f"tg{n}"


def jobs(phone, variants, prompts, gen, per_size=True):
    """(variant, size label or None, command, parser) for one round."""
    out = []
    for v in variants:
        if v.startswith("aether-"):
            dev = {"aether-cpu": "cpu", "aether-gpu": "gpu", "aether-dsp": "dsp"}.get(v)
            if v in ("aether-a", "aether-b"):
                dev, bin = "gpu", os.environ.get("AETHER_A" if v == "aether-a" else "AETHER_B", v.replace("aether-", "aether-"))
            else:
                bin = AETHER
            for p, n in sizes(prompts, gen, per_size):
                cmd = f"cd {REMOTE} && ./{os.path.basename(bin)} bench -m {MODEL} -dev {dev} --cores 2-7 -p {p} -n {n} -r 1 2>&1"
                out.append((v, label(p, n, per_size), cmd, parse_bench))
        elif v == "llama":
            for p, n in sizes(prompts, gen, per_size):
                cmd = f"cd {REMOTE} && taskset fc ./llama-bench -m {MODEL} -t 6 -p {p} -n {n} -r 1 2>&1"
                out.append((v, label(p, n, per_size), cmd, parse_bench))
        elif v in ("litert-cpu", "litert-gpu"):
            backend = v.split("-")[1]
            for n in prompts:
                cmd = (
                    f"cd {LITERT} && LD_LIBRARY_PATH=. taskset fc ./litert_lm_main --backend={backend} "
                    f"--model_path=model.litertlm --benchmark --input_prompt_file=p{n}.txt "
                    f"--benchmark_decode_tokens={gen} --max_num_tokens=4096 --async=false "
                    f"--num_cpu_threads=6 --cache_dir={LITERT}/cache 2>&1"
                )
                out.append((v, f"p{n}", cmd, parse_litert))
    return out


BENCH_ROW = re.compile(r"^\|.*\|\s*(pp|tg)(\d+)\s*\|\s*([0-9.]+)", re.M)
LITERT_PP = re.compile(r"Prefill Speed:\s*([0-9.]+)")
LITERT_TG = re.compile(r"Decode Speed:\s*([0-9.]+)")


def parse_bench(text):
    return [("pp" if k == "pp" else "tg", int(n), float(v)) for k, n, v in BENCH_ROW.findall(text)]


def parse_litert(text):
    pp, tg = LITERT_PP.search(text), LITERT_TG.search(text)
    out = []
    if pp:
        out.append(("pp", 0, float(pp.group(1))))
    if tg:
        out.append(("tg", 0, float(tg.group(1))))
    return out


def main():
    os.chdir(Path(__file__).resolve().parent.parent)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cool", type=float, default=40.0, help="zone0 °C the run must start below (default 40)")
    ap.add_argument("--board-cool", type=float, default=37.0, help="quiet_therm (board) °C the run must start below (default 37): the vendor caps follow it")
    ap.add_argument("--min-cap", type=int, default=2_400_000, help="performance core's scaling_max_freq floor (default 2.40 GHz)")
    ap.add_argument("--variants", default=",".join(DEVS))
    ap.add_argument("--prompts", default=",".join(map(str, PROMPTS)))
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--min-battery", type=int, default=45, help="stop the session below this level on battery (the caps drop under ~45 %%)")
    ap.add_argument("--all-sizes-per-run", action="store_true", help="old behaviour: all prompt sizes in one process (later sizes measured hot)")
    ap.add_argument("--only", default="", help="substring filter on the variant names (e.g. aether-a,aether-b)")
    args = ap.parse_args()

    prompts = [int(x) for x in args.prompts.split(",")]
    variants = [v for v in args.variants.split(",") if v and (not args.only or v in args.only.split(","))]
    if not variants:
        raise SystemExit("no variants")
    phone = Phone(args.serial, args.cool, args.min_cap, args.board_cool)
    # Keep the screen on for the whole session: screen-off drops wireless
    # adb and the vendor's clock caps, and this script can run for hours.
    old_timeout = phone.shell("settings get system screen_off_timeout", 60)
    phone.sh("settings put system screen_off_timeout 2147483647", 60)
    phone.sh("svc power stayon true", 60)
    if not args.skip_build and any(v.startswith("aether") for v in variants):
        ndk = glob.glob(os.path.expanduser("~/Android/Sdk/ndk/*/shader-tools/linux-x86_64"))
        if ndk:
            os.environ["PATH"] = ndk[0] + os.pathsep + os.environ["PATH"]
        print("== building aether (vulkan, hexagon)", flush=True)
        host("cargo build -q --release --target aarch64-linux-android --features 'vulkan hexagon' -p aether-cli")
        host(f"adb -s {phone.serial} push target/aarch64-linux-android/release/aether {AETHER} >/dev/null")

    logf = open(args.out, "a", buffering=1)
    csv = open(args.out + ".csv", "w", buffering=1)

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    log(f"# phone-bench {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: {os.path.basename(args.out)}")
    log(f"# model {MODEL}; variants {','.join(variants)}; prompts {args.prompts}; gen {args.gen}; {args.rounds} rounds")
    log(f"# cool below {args.cool:.0f} C (zone0) and {args.board_cool:.0f} C (board, quiet_therm); cap floor {args.min_cap / 1e6:.2f} GHz; screen on")
    csv.write("variant,kind,size,round,value,temp_c,cap_perf_ghz,cap_prime_ghz,end_temp_c,end_cap_perf_ghz,end_cap_prime_ghz\n")
    samples = {}

    low = False
    for r in range(args.rounds):
        if low:
            break
        js = jobs(phone, variants, prompts, args.gen, per_size=not args.all_sizes_per_run)
        if r % 2:
            js = list(reversed(js))
        for variant, size, cmd, parse in js:
            lv, chg = phone.level()
            if lv < args.min_battery and not chg:
                log(f"# battery {lv} % on battery, below --min-battery {args.min_battery}: stopping before {variant} {size or ''} round {r}")
                low = True
                break
            if not phone.cool(log):
                log(f"# not cool enough, skipping {variant} {size or ''} round {r}")
                continue
            phone.wake()
            t, b, (p, q) = phone.temp(), phone.board(), phone.caps()
            bat = phone.battery().replace("\n", "; ")
            log(f"\n## {variant}{'' if size is None else f' {size}'} round {r} {time.strftime('%H:%M:%S')} start {t:.0f} C board {b:.1f} C caps {p / 1e6:.2f}/{q / 1e6:.2f} GHz; {bat}")
            rc, text = adb_cmd(phone, cmd)
            log(text)
            end_t, eb, (ep, eq) = phone.temp(), phone.board(), phone.caps()
            log(f"# end {time.strftime('%H:%M:%S')} {end_t:.0f} C board {eb:.1f} C caps {ep / 1e6:.2f}/{eq / 1e6:.2f} GHz")
            for kind, n, v in parse(text):
                n = n or (int(size[1:]) if size and size.startswith("p") else 0)
                samples.setdefault((variant, kind, n), []).append(v)
                csv.write(f"{variant},{kind},{n},{r},{v},{t:.0f},{p / 1e6:.2f},{q / 1e6:.2f},{end_t:.0f},{ep / 1e6:.2f},{eq / 1e6:.2f}\n")

    lines = ["", "## median of the rounds", "| variant | kind | size | median tok/s | n | min–max |", "| --- | --- | --- | --- | --- | --- |"]
    for (variant, kind, n) in sorted(samples, key=lambda k: (k[0], k[1], k[2])):
        xs = samples[(variant, kind, n)]
        lines.append(f"| {variant} | {kind} | {n or '–'} | {statistics.median(xs):.2f} | {len(xs)} | {min(xs):.2f}–{max(xs):.2f} |")
    log("\n".join(lines))

    logf.close()
    csv.close()
    if old_timeout and old_timeout != "null":
        phone.sh(f"settings put system screen_off_timeout {old_timeout}", 60)


if __name__ == "__main__":
    main()
