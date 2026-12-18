# TensorFold vulkan_tf pure-stdlib Python SDK wrapping vulkantf.dll / libvulkantf.so via ctypes.
from __future__ import annotations

import ctypes
import glob
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence

__version__ = "0.1.0"


class _VkTfGenOptions(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("min_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("enable_thinking", ctypes.c_uint8),
        ("use_chat_template", ctypes.c_uint8),
        ("stop_on_eos", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("repetition_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("_reserved", ctypes.c_uint32),
    ]


class _VkTfStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint32),
        ("completion_tokens", ctypes.c_uint32),
        ("rounds", ctypes.c_uint32),
        ("drafts_accepted", ctypes.c_uint32),
        ("drafts_proposed", ctypes.c_uint32),
        ("cached_tokens", ctypes.c_uint32),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("tok_per_sec", ctypes.c_double),
    ]


_TOKEN_CB = ctypes.CFUNCTYPE(
    ctypes.c_uint8,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_char),
    ctypes.c_size_t,
)

_WAVE_CB = ctypes.CFUNCTYPE(
    ctypes.c_uint8,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_char),
    ctypes.c_size_t,
)

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[str] = None
_DLL_DIRS: list[Any] = []


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("vulkantf.dll", "libvulkantf.dll")
    if sys.platform == "darwin":
        return ("libvulkantf.dylib",)
    return ("libvulkantf.so",)


def _cli_filename() -> str:
    return "vulkan_tf.exe" if sys.platform == "win32" else "vulkan_tf"


def _candidate_lib_paths() -> list[str]:
    names = _lib_filenames()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    engine_dir = os.path.abspath(os.path.join(pkg_dir, "..", ".."))
    repo_dir = os.path.abspath(os.path.join(engine_dir, "..", ".."))
    out: list[str] = []

    env_lib = os.environ.get("VULKAN_TF_LIB", "").strip()
    if env_lib:
        expanded = os.path.abspath(os.path.expanduser(env_lib))
        if os.path.isdir(expanded):
            for name in names:
                out.append(os.path.join(expanded, name))
        else:
            out.append(expanded)

    search_dirs = [
        pkg_dir,
        os.path.join(engine_dir, "zig-out", "bin"),
        os.path.join(engine_dir, "zig-out", "lib"),
        os.path.join(repo_dir, "zig-out", "bin"),
        os.path.join(repo_dir, "zig-out", "lib"),
    ]
    for d in search_dirs:
        for name in names:
            p = os.path.join(d, name)
            if p not in out:
                out.append(p)
    return out


def _find_cli_bin() -> Optional[str]:
    env_bin = os.environ.get("VULKAN_TF_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return os.path.abspath(env_bin)
    name = _cli_filename()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    engine_dir = os.path.abspath(os.path.join(pkg_dir, "..", ".."))
    repo_dir = os.path.abspath(os.path.join(engine_dir, "..", ".."))
    candidates = [
        os.path.join(pkg_dir, name),
        os.path.join(engine_dir, "zig-out", "bin", name),
        os.path.join(repo_dir, "zig-out", "bin", name),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _bind_optional(lib: ctypes.CDLL, name: str, argtypes: list[Any], restype: Any) -> bool:
    if not hasattr(lib, name):
        return False
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = restype
    return True


def _load_lib() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    lib: Optional[ctypes.CDLL] = None
    loaded_path: Optional[str] = None
    last_err: Optional[OSError] = None

    for path in _candidate_lib_paths():
        if not path or not os.path.isfile(path):
            continue
        try:
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                _DLL_DIRS.append(os.add_dll_directory(os.path.dirname(path)))
            lib = ctypes.CDLL(path)
            loaded_path = path
            break
        except OSError as exc:
            last_err = exc

    if lib is None:
        for name in _lib_filenames():
            try:
                lib = ctypes.CDLL(name)
                loaded_path = name
                break
            except OSError as exc:
                last_err = exc

    if lib is None:
        target_hint = "x86_64-windows" if sys.platform == "win32" else "x86_64-linux-gnu"
        lib_name = _lib_filenames()[0]
        detail = f" ({last_err})" if last_err else ""
        raise RuntimeError(
            f"{lib_name} not found{detail}. Build TensorFold vulkan_tf with "
            f"`zig build -Dtarget={target_hint} --release=fast` in engines/vulkan_tf "
            f"or set VULKAN_TF_LIB=/path/to/{lib_name}."
        )

    lib.vktf_version.argtypes = []
    lib.vktf_version.restype = ctypes.c_char_p
    lib.vktf_load.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.vktf_load.restype = ctypes.c_void_p
    lib.vktf_load_ex.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint8]
    lib.vktf_load_ex.restype = ctypes.c_void_p
    lib.vktf_free.argtypes = [ctypes.c_void_p]
    lib.vktf_free.restype = None
    lib.vktf_device_name.argtypes = [ctypes.c_void_p]
    lib.vktf_device_name.restype = ctypes.c_char_p
    lib.vktf_arch_name.argtypes = [ctypes.c_void_p]
    lib.vktf_arch_name.restype = ctypes.c_char_p
    lib.vktf_has_wmma.argtypes = [ctypes.c_void_p]
    lib.vktf_has_wmma.restype = ctypes.c_uint8
    lib.vktf_is_uma.argtypes = [ctypes.c_void_p]
    lib.vktf_is_uma.restype = ctypes.c_uint8
    lib.vktf_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_VkTfGenOptions),
        _TOKEN_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_VkTfStats),
    ]
    lib.vktf_generate.restype = ctypes.c_int32
    lib.vktf_serve.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_char_p]
    lib.vktf_serve.restype = ctypes.c_int32
    lib.vktf_serve_host.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_char_p]
    lib.vktf_serve_host.restype = ctypes.c_int32

    # Optional Phase 2 C ABI symbols bound gracefully for forward/backward compatibility.
    _bind_optional(
        lib,
        "vktf_load_full",
        [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ],
        ctypes.c_void_p,
    )
    _bind_optional(lib, "vktf_has_ray_query", [ctypes.c_void_p], ctypes.c_uint8)
    _bind_optional(lib, "vktf_has_vision", [ctypes.c_void_p], ctypes.c_uint8)
    _bind_optional(lib, "vktf_has_dspark", [ctypes.c_void_p], ctypes.c_uint8)
    _bind_optional(lib, "vktf_set_draft_depth", [ctypes.c_void_p, ctypes.c_uint32], None)
    _bind_optional(
        lib,
        "vktf_encode_image",
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ],
        ctypes.c_int32,
    )
    _bind_optional(
        lib,
        "vktf_generate_with_images",
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
            ctypes.POINTER(_VkTfGenOptions),
            _TOKEN_CB,
            ctypes.c_void_p,
            ctypes.POINTER(_VkTfStats),
        ],
        ctypes.c_int32,
    )
    _bind_optional(
        lib,
        "vktf_stream_parallel",
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            _WAVE_CB,
            ctypes.c_void_p,
            ctypes.POINTER(_VkTfStats),
        ],
        ctypes.c_int32,
    )
    _bind_optional(
        lib,
        "vktf_convert",
        [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32],
        ctypes.c_int32,
    )
    _bind_optional(
        lib,
        "vktf_convert_tfq3",
        [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint8,
        ],
        ctypes.c_int32,
    )
    _bind_optional(
        lib,
        "vktf_device_info_json",
        [ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t],
        ctypes.c_int32,
    )

    _LIB = lib
    _LIB_PATH = loaded_path
    return lib


def version() -> str:
    lib = _load_lib()
    raw = lib.vktf_version()
    return raw.decode("utf-8", errors="replace") if raw else __version__


def _parse_cli_device_info(text: str) -> dict[str, Any]:
    info: dict[str, Any] = {"raw": text}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if key == "GPU Name":
            info["name"] = val
        elif key == "Vendor / Device":
            info["vendor_device"] = val
        elif key == "Vulkan API":
            info["vulkan_api"] = val
        elif key == "Memory Topology":
            info["is_uma"] = "UMA=true" in val
            info["has_rebar"] = "ReBAR=true" in val
            info["has_ext_host_mem"] = "ExtHostMem=true" in val
        elif key == "VRAM / Heaps":
            m = re.search(r"device_local=([0-9.]+)\s*GiB", val)
            if m:
                info["device_local_gib"] = float(m.group(1))
        elif key == "Compute Caps":
            m = re.search(r"subgroup=(\d+)", val)
            if m:
                info["subgroup_size"] = int(m.group(1))
            info["has_bf16"] = "BF16=true" in val
            info["has_exec_props"] = "ExecProps=true" in val
            info["has_ray_query"] = "RayQuery=true" in val
        elif key == "Hardware WMMA":
            info["has_wmma"] = "FP16xFP16+F32=true" in val
            info["has_wmma_fp16_f16"] = "FP16xFP16+F16=true" in val
            info["has_wmma_i8_i32"] = "I8xI8+I32=true" in val
        elif key == "Queue Families":
            info["queue_families"] = val
    return info


def device_info(model: Optional["VulkanTfModel"] = None, device: Optional[int] = None) -> dict[str, Any]:
    if model is not None:
        return {
            "name": model.device_name,
            "arch": model.arch_name,
            "has_wmma": model.has_wmma,
            "is_uma": model.is_uma,
            "has_ray_query": model.has_ray_query,
            "has_vision": model.has_vision,
            "has_dspark": getattr(model, "has_dspark", False),
            "version": version(),
        }

    lib: Optional[ctypes.CDLL] = None
    try:
        lib = _load_lib()
    except RuntimeError:
        lib = None

    if lib is not None and hasattr(lib, "vktf_device_info_json"):
        buf = ctypes.create_string_buffer(4096)
        dev_idx = -1 if device is None else int(device)
        rc = lib.vktf_device_info_json(ctypes.c_int32(dev_idx), buf, ctypes.c_size_t(len(buf)))
        if rc == 0:
            data = json.loads(buf.value.decode("utf-8", errors="replace"))
            data.setdefault("version", version())
            return data

    cli = _find_cli_bin()
    if cli is not None:
        cmd = [cli, "info"]
        if device is not None:
            cmd.extend(["--device", str(int(device))])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            data = _parse_cli_device_info(proc.stdout)
            data["version"] = version() if lib is not None else __version__
            return data
        raise RuntimeError(f"vulkan_tf info failed (rc={proc.returncode}): {proc.stderr.strip()}")

    raise RuntimeError(
        "Unable to query device info: pass a loaded VulkanTfModel or build the vulkan_tf CLI binary."
    )


def is_gguf_path(path: str) -> bool:
    return path.lower().endswith(".gguf")


def resolve_model_path(path_or_repo: str, allow_download: bool = True) -> str:
    expanded = os.path.expanduser(path_or_repo)
    if os.path.isdir(expanded) or os.path.isfile(expanded):
        return os.path.abspath(expanded)

    hub_dir = os.path.expanduser(os.environ.get("HF_HUB_CACHE", os.path.join("~", ".cache", "huggingface", "hub")))
    cache_key = "models--" + path_or_repo.strip("/").replace("/", "--")
    snaps = sorted(glob.glob(os.path.join(hub_dir, cache_key, "snapshots", "*")))
    for snap in reversed(snaps):
        if os.path.exists(os.path.join(snap, "config.json")):
            return snap

    if allow_download and "/" in path_or_repo:
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(repo_id=path_or_repo)
        except ImportError:
            pass

    raise FileNotFoundError(
        f"Model '{path_or_repo}' not found locally or in {hub_dir}. "
        "Pass a local directory or install `huggingface_hub` for automatic downloads."
    )
