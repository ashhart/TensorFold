"""What this computer is: OS, chip, memory, GPU, and which TensorFold backend it can run."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil

GIB = 1024**3
CUDA_FLOOR = (8, 9)          # the frozen Python line and the aarch64 native archive: Ada and newer
# the native engine's Linux x86_64 archive adds Ampere (8.6: RTX 30, A6000, A10, A40), tested on an RTX 3090 (1.0.5)
CUDA_FLOOR_X86_NATIVE = (8, 6)
SYSFS = Path("/sys")         # where discrete AMD cards are read from (tests point it at a fake tree)


def cuda_floor(arch: str) -> tuple[int, int]:
    return CUDA_FLOOR_X86_NATIVE if arch in ("x86_64", "AMD64", "amd64") else CUDA_FLOOR


@dataclass
class Gpu:
    name: str
    memory_bytes: int | None = None
    compute_capability: str | None = None


@dataclass
class Machine:
    os: str                      # "macOS", "Linux", "Windows"
    os_version: str
    arch: str
    chip: str
    ram_bytes: int
    ram_available_bytes: int
    unified_memory: bool
    gpus: list[Gpu] = field(default_factory=list)
    backend: str = "none"        # "mlx", "cuda", "hip" (a discrete AMD card) or "none"
    backend_note: str = ""
    tensorfold_version: str | None = None
    hostname: str = ""
    gpu_ceiling_bytes: int | None = None   # Apple Silicon: the most the GPU may use, which caps every budget

    def to_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str]) -> str:
    return _query(cmd)[0]


def _query(cmd: list[str]) -> tuple[str, str | None]:
    """A command's output, or the reason there is none: a timeout, an error exit, a binary that cannot run."""

    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except subprocess.TimeoutExpired:
        return "", f"{cmd[0]} did not answer within 5 s"
    except OSError as exc:
        return "", f"{cmd[0]}: {exc}"
    if out.returncode != 0:
        said = (out.stderr or out.stdout).strip().splitlines()
        return "", f"{cmd[0]} exit code {out.returncode}" + (f": {said[-1].strip()}" if said else "")
    return out.stdout.strip(), None


def card_memory(m: Machine) -> dict | None:
    """A discrete card's own memory (the first, largest card): {name, total, used}; None if unified or no card."""

    if not m.gpus or m.unified_memory or m.backend not in ("cuda", "hip"):
        return None
    if m.backend == "hip":
        cards = _amd_cards()
        if not cards:
            return None
        dev = cards[0][0]
        try:
            total, used = (int((dev / f"mem_info_vram_{k}").read_text()) for k in ("total", "used"))
        except (OSError, ValueError):
            return None
        return {"name": m.gpus[0].name, "total": total, "used": used}
    out = _run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits", "-i", "0"])
    try:
        total, used = (int(float(x)) * 1024**2 for x in out.split(","))
    except (ValueError, OverflowError):
        return None
    if total <= 0 or not 0 <= used <= total:
        return None
    return {"name": m.gpus[0].name, "total": total, "used": used}


def with_card(mem: dict, proc: object | None, origin: str | None = None) -> dict:
    """Card row: the engine-reported metric (origin "metric"), else unknown; host RSS fills only the RAM row."""

    card = card_memory(detect())
    if card is None:
        return mem
    card["engine"] = mem["engine"] if origin == "metric" else None
    host = mem["engine"] if origin == "rss" else None
    if host is None and proc is not None:
        try:
            host = psutil.Process(proc.pid).memory_info().rss
        except (psutil.Error, AttributeError):
            pass
    return {**mem, "engine": host, "card": card}


def _amd_cards() -> list[tuple[Path, Gpu]]:
    """Discrete AMD cards from sysfs, largest VRAM first; compute_capability holds the gfx target from KFD."""

    gfx: dict[int, str] = {}
    for node in (SYSFS / "class/kfd/kfd/topology/nodes").glob("*"):
        try:
            lines = (node / "properties").read_text().splitlines()
            props = dict(line.split(None, 1) for line in lines if " " in line)
            ver, loc = int(props.get("gfx_target_version", "0")), int(props.get("location_id", "0"))
        except (OSError, ValueError):
            continue
        if ver:
            gfx[loc] = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    found = []
    for dev in sorted((SYSFS / "bus/pci/devices").glob("*")):
        try:
            if (dev / "vendor").read_text().strip() != "0x1002":
                continue
            vram = int((dev / "mem_info_vram_total").read_text())
            bus, slot, fn = int(dev.name[5:7], 16), int(dev.name[8:10], 16), int(dev.name[11], 16)
        except (OSError, ValueError, IndexError):
            continue
        if vram < 4 * GIB:                         # integrated graphics and their small carve-outs
            continue
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            name = ""
        if not name:
            brackets = re.findall(r"\[([^\]]+)\]", _run(["lspci", "-s", dev.name]))
            name = "AMD " + brackets[-1] if brackets else "AMD GPU"
        found.append((dev, Gpu(name, vram, gfx.get((bus << 8) | (slot << 3) | fn))))
    return sorted(found, key=lambda c: -(c[1].memory_bytes or 0))


def _use_amd(m: Machine) -> bool:
    """Describe the machine by its largest discrete AMD card, when it has one."""

    cards = _amd_cards()
    if not cards:
        return False
    m.gpus = [g for _, g in cards]
    best = m.gpus[0]
    m.chip, m.backend = best.name, "hip"
    m.backend_note = (f"{best.name} ({best.compute_capability or 'AMD'}): TensorFold's HIP engine runs here; "
                      "build it from source and connect it in Settings.")
    return True


def _mac_chip() -> str:
    brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return brand or "Apple Silicon"


def _nvidia_gpus() -> tuple[list[Gpu], str | None]:
    """The cards nvidia-smi lists, and the reason it listed none when it gave no answer at all."""

    if not shutil.which("nvidia-smi"):
        return [], None
    out, err = _query(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                mem = int(float(parts[1])) * 1024 * 1024
            except ValueError:
                mem = None
            gpus.append(Gpu(parts[0], mem, parts[2]))
    return gpus, err


def _product_name() -> str | None:
    """The machine's own name on Linux (DMI), such as GX10 or DGX Spark, when the firmware says it."""

    try:
        name = Path("/sys/devices/virtual/dmi/id/product_name").read_text().strip()
    except OSError:
        return None
    return name if name and name.lower() not in ("default string", "to be filled by o.e.m.", "system product name") else None


def _gpu_ceiling() -> int | None:
    """macOS's recommended working set for the GPU (what `iogpu.wired_limit_mb` sets), through MLX when present."""

    try:
        import mlx.core as mx

        return int(mx.device_info()["max_recommended_working_set_size"])
    except Exception:  # noqa: BLE001 - no MLX in this environment: the verdict uses the RAM fractions alone
        return None


def _tensorfold_version() -> str | None:
    """The native engine's version when its binary is installed, else the frozen Python line's (`0.6.6 (Python)`)."""

    from . import native

    binary = native.find_binary()
    if binary:
        return native.version_of(binary)
    try:
        return importlib.metadata.version("tensorfold") + " (Python)"
    except importlib.metadata.PackageNotFoundError:
        return None


def detect() -> Machine:

    m = _detect()
    m.tensorfold_version = _tensorfold_version()      # a stat per call: an upgrade shows without a restart
    m.ram_available_bytes = int(psutil.virtual_memory().available)
    if m.backend == "mlx":
        m.gpu_ceiling_bytes = _gpu_ceiling()
    return m


_cached: Machine | None = None


def _detect() -> Machine:

    global _cached
    if _cached is None:
        m, settled = _probe()
        if not settled:
            return m
        _cached = m
    return _cached


def _reset() -> None:
    global _cached
    _cached = None


def _is_spark_unified(name: str, cc: tuple[int, int], memory_bytes: int | None) -> bool:
    """Detect GB10 / DGX Spark / OEM RTX Spark (sm_121) unified-memory hosts."""
    low = name.lower()
    is_spark = cc == (12, 1) or "gb10" in low or "dgx spark" in low or "rtx spark" in low
    return is_spark and (memory_bytes is None or memory_bytes >= 100 * GIB)


def _probe() -> tuple[Machine, bool]:
    system = platform.system()
    names = {"Darwin": "macOS", "Linux": "Linux", "Windows": "Windows"}
    vm = psutil.virtual_memory()
    m = Machine(os=names.get(system, system), os_version=platform.mac_ver()[0] if system == "Darwin" else
                platform.release(), arch=platform.machine(), chip=platform.processor() or platform.machine(),
                ram_bytes=int(vm.total), ram_available_bytes=int(vm.available), unified_memory=False,
                tensorfold_version=_tensorfold_version(), hostname=platform.node())
    if system == "Darwin" and m.arch == "arm64":
        m.chip = _mac_chip()
        m.unified_memory = True
        m.backend = "mlx"
        m.backend_note = "Apple Silicon: TensorFold runs on the GPU through MLX."
        m.gpu_ceiling_bytes = _gpu_ceiling()
        return m, True
    if os.environ.get("TENSORFOLD_WEB_GPU", "").lower() == "amd" and _use_amd(m):
        return m, True                             # a machine with both vendors whose engine runs on the AMD card
    m.gpus, smi_error = _nvidia_gpus()
    if m.gpus:
        best = m.gpus[0]
        product = _product_name()
        m.chip = best.name + (f" ({product})" if product and product not in best.name else "")
        try:
            cc = tuple(int(x) for x in (best.compute_capability or "0.0").split("."))
        except ValueError:
            cc = (0, 0)
        floor = cuda_floor(m.arch)
        if cc >= floor:
            m.backend = "cuda"
            if _is_spark_unified(best.name, cc, best.memory_bytes):
                m.unified_memory = True
                m.backend_note = (f"{best.name}: TensorFold's CUDA engine runs here "
                                  f"(compute capability {best.compute_capability}, sm_121 unified 273 GB/s LPDDR5X).")
            else:
                m.backend_note = f"{best.name}: TensorFold's CUDA engine runs here (compute capability {best.compute_capability})."
        else:
            m.backend_note = (f"{best.name} is compute capability {best.compute_capability}; TensorFold needs {floor[0]}.{floor[1]} or newer "
                              + ("(RTX 30 and newer, A6000, A10, A40)." if floor == CUDA_FLOOR_X86_NATIVE else
                                 "(RTX 40, RTX 50, RTX PRO, DGX Spark / RTX Spark)."))
    elif _use_amd(m):
        pass
    elif smi_error:
        m.backend_note = f"nvidia-smi gave no answer ({smi_error}); it is asked again at the next request."
        return m, False
    else:
        m.backend_note = "No Apple Silicon GPU, no NVIDIA GPU and no AMD GPU found. You can still drive a TensorFold running on another machine."
    return m, True
