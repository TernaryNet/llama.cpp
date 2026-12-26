#!/usr/bin/env python3
"""drive_mac.py WORK MODEL RUN --ram 0 [--answers N]

scripts/speed-tests/drive.py of the branch speed-tests on a Mac: the same questions and the same lines of JSON, with macOS's counters
in the place of Linux's. compare.py takes it as its DRIVE. The directory of drive.py is named by the variable SPEED_TESTS. Memory is
not held back, so --ram has to be 0. Python's standard library only."""

import ctypes
import json
import os
import subprocess
import sys

sys.path.insert(0, os.environ.get("SPEED_TESTS", os.path.dirname(os.path.abspath(__file__))))
import drive  # noqa: E402  (of the other branch)

FIELDS = (
    "user system idle_wakeups interrupt_wakeups pageins wired resident footprint start exit child_user child_system "
    "child_idle_wakeups child_interrupt_wakeups child_pageins child_elapsed read written"
).split()


class Usage(ctypes.Structure):
    """struct rusage_info_v2 of <sys/resource.h>"""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in FIELDS]


class Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


libc = ctypes.CDLL(None, use_errno=True)


def usages(group):
    """The counters of the processes of a group."""
    listed = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "pgid="], stdout=subprocess.PIPE, text=True, check=True).stdout
    for pid, pgid in (map(int, line.split()) for line in listed.splitlines()):
        use = Usage()
        if pgid == group and libc.proc_pid_rusage(pid, 2, ctypes.byref(use)) == 0:
            yield use


def usage(group):
    """GB read from the drive and seconds of processor time (programs, macOS) of the server's processes so far."""
    base = Timebase()
    libc.mach_timebase_info(ctypes.byref(base))
    second = 1e9 * base.denom / base.numer
    use = list(usages(group))
    return sum(u.read for u in use) / 1e9, sum(u.user for u in use) / second, sum(u.system for u in use) / second


def ram_mib(group):
    use = list(usages(group))
    return {"footprint": sum(u.footprint for u in use) // 2**20, "resident": sum(u.resident for u in use) // 2**20}


def main():
    if len(sys.argv) < 6 or "--ram" not in sys.argv:
        sys.exit(__doc__)
    if float(drive.option("--ram", "0")) != 0:
        sys.exit("memory cannot be held back here: --ram 0")
    work, model, run = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    drive.usage, drive.counters, drive.page_commands.ram_mib = usage, dict, ram_mib
    results = os.path.join(work, "out_page")
    os.makedirs(results, exist_ok=True)
    asked = drive.QUESTIONS[: int(drive.option("--answers", "8"))]
    # nothing of an earlier run in the file cache, where that is allowed
    subprocess.run(["sudo", "-n", "purge"], check=False)
    rows = drive.one(work, model, run, 0, asked, 192, os.path.join(results, "drive_0_0.log"))
    with open(os.path.join(results, "drive.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ram": 0, "rows": rows}) + "\n")
    print("DRIVE_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
