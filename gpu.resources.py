#!/usr/bin/env python3
"""Show GPU availability and basic system resource usage.

GPU detection uses the system ``nvidia-smi`` utility for NVIDIA GPUs. The
script uses only Python's standard library and has no Python dependencies.

Examples:
    python gpu_resources.py
    python gpu_resources.py --json
    python gpu_resources.py --interval 2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def memory() -> dict[str, int | None]:
    """Return memory totals in bytes, using psutil or platform APIs."""
    try:
        import psutil  # type: ignore[import-not-found]

        mem = psutil.virtual_memory()
        return {"total": int(mem.total), "available": int(mem.available)}
    except ImportError:
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = Status()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {
                    "total": int(status.ullTotalPhys),
                    "available": int(status.ullAvailPhys),
                }
        except (AttributeError, OSError):
            pass
    elif hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total = page_size * os.sysconf("SC_PHYS_PAGES")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            return {"total": int(total), "available": int(page_size * available_pages)}
        except (ValueError, OSError):
            pass

    return {"total": None, "available": None}


def nvidia() -> tuple[list[dict[str, Any]], str | None]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return [], "nvidia-smi not found"

    query = (
        "name,uuid,driver_version,memory.total,memory.free,memory.used,"
        "utilization.gpu,temperature.gpu"
    )
    try:
        result = subprocess.run(
            [executable, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"Could not run nvidia-smi: {exc}"

    if result.returncode != 0:
        message = result.stderr.strip() or "nvidia-smi returned an error"
        return [], message

    devices = []
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 8:
            continue

        def number(value: str) -> int | None:
            try:
                return int(value)
            except ValueError:
                return None

        devices.append(
            {
                "name": fields[0],
                "uuid": fields[1],
                "driver_version": fields[2],
                "memory_total_mb": number(fields[3]),
                "memory_free_mb": number(fields[4]),
                "memory_used_mb": number(fields[5]),
                "utilization_percent": number(fields[6]),
                "temperature_c": number(fields[7]),
            }
        )
    return devices, None


def report() -> dict[str, Any]:
    cpu_count = os.cpu_count()

    memory_data = memory()
    disk = shutil.disk_usage(Path.cwd())
    devices, nvidia_error = nvidia()

    return {
        "platform": sys.platform,
        "cpu": {"logical_cores": cpu_count},
        "memory": {
            **memory_data,
            "used": (
                memory_data["total"] - memory_data["available"]
                if memory_data["total"] is not None and memory_data["available"] is not None
                else None
            ),
        },
        "disk.current": {
            "path": str(Path.cwd()),
            "total": disk.total,
            "used": disk.used,
            "free": disk.free,
        },
        "gpu": {
            "available": bool(devices),
            "nvidia_devices": devices,
            "nvidia_smi_message": nvidia_error,
        },
    }


def size(value: int | None) -> str:
    if value is None:
        return "unknown"
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if amount < 1024 or unit == "TB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TB"


def display(data: dict[str, Any]) -> None:
    cpu = data["cpu"]
    ram = data["memory"]
    disk = data["disk.current"]
    gpu = data["gpu"]

    print("System resources")
    print(f'  CPU: {cpu["logical_cores"]} logical cores')
    print(
        "  RAM: "
        f'{size(ram["available"])} available / {size(ram["total"])} total'
    )
    print(
        "  Disk: "
        f'{size(disk["free"])} free / {size(disk["total"])} total '
        f'({disk["path"]})'
    )
    print(f'  GPU available: {"yes" if gpu["available"] else "no"}')

    if gpu["nvidia_devices"]:
        for index, device in enumerate(gpu["nvidia_devices"]):
            mem = (
                f'{device["memory_free_mb"]} MB free / {device["memory_total_mb"]} MB total'
                if device["memory_free_mb"] is not None
                else "memory details unavailable"
            )
            print(f'    NVIDIA GPU {index}: {device["name"]} — {mem}')
            print(
                f'      Utilization: {device["utilization_percent"]}% | '
                f'Temperature: {device["temperature_c"]}°C'
            )
    elif gpu["nvidia_smi_message"]:
        print(f'    NVIDIA status: {gpu["nvidia_smi_message"]}')

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--interval",
        type=float,
        default=0,
        metavar="SECONDS",
        help="repeat the report every N seconds (0 means run once)",
    )
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval must be zero or greater")

    try:
        while True:
            data = report()
            if args.json:
                print(json.dumps(data, indent=2))
            else:
                display(data)
            if args.interval == 0:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
