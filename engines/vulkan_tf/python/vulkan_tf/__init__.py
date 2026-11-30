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
        os.path.abspath("."),
        os.path.abspath(os.path.join("zig-out", "bin")),
        os.path.abspath(os.path.join("zig-out", "lib")),
        os.path.abspath(os.path.join("engines", "vulkan_tf", "zig-out", "bin")),
        os.path.abspath(os.path.join("engines", "vulkan_tf", "zig-out", "lib")),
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
        os.path.abspath(os.path.join("zig-out", "bin", name)),
        os.path.abspath(os.path.join("engines", "vulkan_tf", "zig-out", "bin", name)),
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
        target_hint = "x86_64-windows" if sys.platform == "win32" else "x86_64-linux"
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


@dataclass
class GenerationResponse:
    text: str
    token: int
    prompt_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tokens: int = 0
    generation_tps: float = 0.0
    finish_reason: Optional[str] = None


@dataclass
class ParallelWaveResult:
    texts: list[str]
    token_ids: list[list[int]]
    prefix_tokens: int
    cached_tokens: int
    total_generated: int
    decode_ms: float
    total_ms: float
    tok_per_sec: float


class VulkanTfTokenizer:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.eos_token_ids: set[int] = set()
        self.chat_style: str = "inkling2" if is_gguf_path(model_dir) else "qwen"
        self.has_think_token: bool = is_gguf_path(model_dir)

        tok_p = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tok_p):
            try:
                with open(tok_p, "r", encoding="utf-8") as f:
                    tj = json.load(f)
                for item in tj.get("added_tokens", []):
                    c = item.get("content", "")
                    if c == "<|start_header_id|>":
                        self.chat_style = "llama3"
                    elif c == "<start_of_turn>":
                        self.chat_style = "gemma"
                    elif c == "<|turn>":
                        self.chat_style = "gemma4"
                    elif c == "[INST]":
                        self.chat_style = "mistral"
                    elif c == "<\uff5cUser\uff5c>":
                        self.chat_style = "deepseek"
                    elif c == "<|user|>":
                        self.chat_style = "glm"
                    elif c == "<|message_user|>":
                        self.chat_style = "inkling2"
                    elif c == "<|startoftext|>" and self.chat_style == "qwen":
                        self.chat_style = "lfm2"
                    if c in ("<think>", "<|content_thinking|>"):
                        self.has_think_token = True
            except Exception:
                pass

        cfg_p = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_p):
            with open(cfg_p, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
            for src in (tc, cfg):
                val = src.get("eos_token_id")
                if isinstance(val, int):
                    self.eos_token_ids.add(val)
                elif isinstance(val, list):
                    self.eos_token_ids.update(int(x) for x in val)

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("vulkan_tf passes UTF-8 strings directly to the native Zig BPE tokenizer; use tokenize=False.")
        style = self.chat_style
        parts: list[str] = []

        if style == "llama3":
            parts.append("<|begin_of_text|>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        elif style == "mistral":
            parts.append("<s>")
            sys_prefix = ""
            sys_used = False
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    sys_prefix = content
                elif role == "user":
                    body = f"{sys_prefix}\n\n{content}" if (sys_prefix and not sys_used) else content
                    if sys_prefix:
                        sys_used = True
                    parts.append(f"[INST] {body} [/INST]")
                else:
                    parts.append(f" {content}</s>")
        elif style == "gemma":
            parts.append("<bos>")
            sys_prefix = ""
            sys_used = False
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    sys_prefix = content
                    continue
                r = "model" if role == "assistant" else role
                body = f"{sys_prefix}\n\n{content}" if (sys_prefix and not sys_used and r == "user") else content
                if sys_prefix and r == "user":
                    sys_used = True
                parts.append(f"<start_of_turn>{r}\n{body}<end_of_turn>\n")
            if add_generation_prompt:
                parts.append("<start_of_turn>model\n")
        elif style == "gemma4":
            parts.append("<bos>")
            for msg in messages:
                r = "model" if msg.get("role", "user") == "assistant" else msg.get("role", "user")
                parts.append(f"<|turn>{r}\n{msg.get('content', '')}<turn|>\n")
            if add_generation_prompt:
                parts.append("<|turn>model\n")
        elif style == "deepseek":
            parts.append("<\uff5cbegin\u2581of\u2581sentence\uff5c>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"{content}\n\n")
                elif role == "user":
                    parts.append(f"<\uff5cUser\uff5c>{content}")
                else:
                    parts.append(f"<\uff5cAssistant\uff5c>{content}<\uff5cend\u2581of\u2581sentence\uff5c>")
            if add_generation_prompt:
                parts.append("<\uff5cAssistant\uff5c>")
                if self.has_think_token:
                    parts.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
        elif style == "glm":
            parts.append("[gMASK]<sop>")
            for msg in messages:
                role = msg.get("role", "user")
                tag = "<|system|>" if role == "system" else ("<|assistant|>" if role == "assistant" else "<|user|>")
                parts.append(f"{tag}\n{msg.get('content', '')}")
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
        elif style == "lfm2":
            parts.append("<|startoftext|>")
            for msg in messages:
                parts.append(f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
        elif style == "inkling2":
            effort = "0.9" if enable_thinking else "none"
            has_sys = any(m.get("role") == "system" for m in messages)
            if not has_sys:
                parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    body = content
                    if "Thinking effort level:" not in body:
                        sep = "\n" if body else ""
                        body = f"{body}{sep}Thinking effort level: {effort}"
                    parts.append(f"<|message_system|><|content_text|>{body}<|end_message|>")
                elif role in ("assistant", "model"):
                    parts.append(f"<|message_model|><|content_text|>{content}<|end_message|>")
                elif role == "tool":
                    parts.append(f"<|message_tool|><|content_text|>{content}<|end_message|>")
                else:
                    parts.append(f"<|message_user|><|content_text|>{content}<|end_message|>")
        else:
            for msg in messages:
                parts.append(f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                if self.has_think_token:
                    parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                else:
                    parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class VulkanTfModel:
    def __init__(
        self,
        model_dir: str,
        draft_dir: Optional[str] = None,
        max_context: int = 8192,
        device: int = -1,
        force_simd: bool = False,
        no_pack: bool = False,
        dspark_path: Optional[str] = None,
        draft_depth: int = 7,
    ):
        self._ptr: Optional[ctypes.c_void_p] = None
        self._lib = _load_lib()
        effective_draft = draft_dir if draft_dir is not None else dspark_path
        self.model_dir = model_dir
        self.draft_dir = effective_draft
        self.dspark_path = dspark_path
        self.draft_depth = max(1, min(7, int(draft_depth)))
        self.max_context = max_context
        self.device = device

        if hasattr(self._lib, "vktf_load_full"):
            ptr = self._lib.vktf_load_full(
                model_dir.encode("utf-8"),
                effective_draft.encode("utf-8") if effective_draft else None,
                ctypes.c_uint32(max_context),
                ctypes.c_int32(device),
                ctypes.c_uint8(1 if force_simd else 0),
                ctypes.c_uint8(1 if no_pack else 0),
            )
        else:
            if effective_draft:
                raise NotImplementedError("Loaded vulkantf library does not export vktf_load_full for draft_model.")
            ptr = self._lib.vktf_load_ex(
                model_dir.encode("utf-8"),
                ctypes.c_uint32(max_context),
                ctypes.c_int32(device),
                ctypes.c_uint8(1 if force_simd else 0),
            )
        if not ptr:
            raise RuntimeError(f"TensorFold vktf_load failed for '{model_dir}'")

        self._ptr = ctypes.c_void_p(ptr)
        if hasattr(self._lib, "vktf_set_draft_depth"):
            self._lib.vktf_set_draft_depth(self._ptr, ctypes.c_uint32(self.draft_depth))
        self.device_name = self._lib.vktf_device_name(self._ptr).decode("utf-8", errors="replace")
        self.arch_name = self._lib.vktf_arch_name(self._ptr).decode("utf-8", errors="replace")
        self.has_wmma = bool(self._lib.vktf_has_wmma(self._ptr))
        self.is_uma = bool(self._lib.vktf_is_uma(self._ptr))
        self.has_ray_query = bool(self._lib.vktf_has_ray_query(self._ptr)) if hasattr(self._lib, "vktf_has_ray_query") else False
        self.has_vision = bool(self._lib.vktf_has_vision(self._ptr)) if hasattr(self._lib, "vktf_has_vision") else False
        self.has_dspark = bool(self._lib.vktf_has_dspark(self._ptr)) if hasattr(self._lib, "vktf_has_dspark") else False

    def __enter__(self) -> "VulkanTfModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        lib = getattr(self, "_lib", None)
        if ptr and lib is not None:
            lib.vktf_free(ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def encode_image(self, image_path_or_uri: str, max_elems: int = 4096 * 4096) -> tuple[list[float], int, int]:
        if not hasattr(self._lib, "vktf_encode_image"):
            raise NotImplementedError("Loaded vulkantf library does not export vktf_encode_image.")
        if not self.has_vision:
            raise RuntimeError(f"Model '{self.model_dir}' has no vision encoder.")
        buf = (ctypes.c_float * max_elems)()
        nt, hd = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = self._lib.vktf_encode_image(
            self._ptr, image_path_or_uri.encode("utf-8"), buf, max_elems, ctypes.byref(nt), ctypes.byref(hd)
        )
        if rc != 0:
            raise RuntimeError(f"vktf_encode_image failed with rc={rc} for '{image_path_or_uri}'")
        total = int(nt.value) * int(hd.value)
        return list(buf[:total]), int(nt.value), int(hd.value)

    def serve(self, port: int = 8080, host: str = "127.0.0.1", model_name: Optional[str] = None) -> None:
        name_b = (model_name or os.path.basename(self.model_dir)).encode("utf-8")
        rc = self._lib.vktf_serve_host(self._ptr, host.encode("utf-8"), ctypes.c_uint16(port), name_b)
        if rc != 0:
            raise RuntimeError(f"vktf_serve_host exited with code {rc}")


def load(
    path_or_hf_repo: str,
    draft_model: Optional[str] = None,
    max_context: int = 8192,
    device: int = -1,
    force_simd: bool = False,
    no_pack: bool = False,
    allow_download: bool = True,
    dspark_path: Optional[str] = None,
    draft_depth: int = 7,
) -> tuple[VulkanTfModel, VulkanTfTokenizer]:
    mdir = resolve_model_path(path_or_hf_repo, allow_download=allow_download)
    ddir = resolve_model_path(draft_model, allow_download=allow_download) if draft_model else None
    dsp = resolve_model_path(dspark_path, allow_download=allow_download) if dspark_path else None
    model = VulkanTfModel(
        mdir,
        draft_dir=ddir,
        max_context=max_context,
        device=device,
        force_simd=force_simd,
        no_pack=no_pack,
        dspark_path=dsp,
        draft_depth=draft_depth,
    )
    return model, VulkanTfTokenizer(mdir)


def stream_generate(
    model: VulkanTfModel,
    tokenizer: Optional[VulkanTfTokenizer] = None,
    prompt: str = "",
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int = 42,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    stop: Optional[Sequence[str]] = None,
    images: Optional[Sequence[str]] = None,
    use_chat_template: Optional[bool] = None,
    enable_thinking: bool = False,
) -> Iterator[GenerationResponse]:
    del tokenizer
    stop_seqs = [s for s in (stop or []) if s]
    max_stop_len = max((len(s) for s in stop_seqs), default=0)
    img_list = list(images) if images else []
    if img_list and not hasattr(model._lib, "vktf_generate_with_images"):
        raise NotImplementedError("Loaded vulkantf library does not export vktf_generate_with_images.")
    if use_chat_template is None:
        chat_flag = 1 if (img_list and "<|im_start|>" not in prompt and "<start_of_turn>" not in prompt) else 0
    else:
        chat_flag = 1 if use_chat_template else 0

    q: queue.Queue[Optional[tuple[int, str] | Exception]] = queue.Queue()
    stats = _VkTfStats()
    opts = _VkTfGenOptions(
        max_tokens=max_tokens,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        enable_thinking=1 if enable_thinking else 0,
        use_chat_template=chat_flag,
        stop_on_eos=1,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
    )
    cancelled = threading.Event()
    pbytes = prompt.encode("utf-8")
    img_bytes = [p.encode("utf-8") for p in img_list]
    img_arr = (ctypes.c_char_p * len(img_bytes))(*img_bytes) if img_bytes else None

    @_TOKEN_CB
    def _on_token(_ud, tok_id, utf8_ptr, utf8_len):
        if cancelled.is_set():
            return 0
        piece = ctypes.string_at(utf8_ptr, utf8_len).decode("utf-8", errors="replace")
        q.put((int(tok_id), piece))
        return 1

    def _worker():
        try:
            if img_arr is not None:
                rc = model._lib.vktf_generate_with_images(
                    model._ptr,
                    pbytes,
                    len(pbytes),
                    img_arr,
                    ctypes.c_uint32(len(img_bytes)),
                    ctypes.byref(opts),
                    _on_token,
                    None,
                    ctypes.byref(stats),
                )
            else:
                rc = model._lib.vktf_generate(
                    model._ptr,
                    pbytes,
                    len(pbytes),
                    ctypes.byref(opts),
                    _on_token,
                    None,
                    ctypes.byref(stats),
                )
            if rc == -5:
                q.put(ValueError("Prompt encoded to 0 tokens."))
            elif rc == -6:
                q.put(ValueError(f"Prompt exceeds max_context ({model.max_context}). Increase max_context in vulkan_tf.load()."))
            elif rc == -10:
                q.put(RuntimeError(f"Model '{model.model_dir}' does not include a vision encoder."))
            elif rc != 0 and not cancelled.is_set():
                q.put(RuntimeError(f"vktf_generate failed with rc={rc}"))
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(None)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    n_gen = 0
    last_tok = 0
    t_first_tok: Optional[float] = None
    pending = ""
    try:
        while True:
            item = q.get()
            if item is None:
                th.join(timeout=5.0)
                p_tps = (stats.prompt_tokens / (stats.prefill_ms / 1000.0)) if stats.prefill_ms > 0 else 0.0
                g_tps = stats.tok_per_sec if stats.tok_per_sec > 0 else (
                    ((n_gen - 1) / max(time.perf_counter() - t_first_tok, 1e-6)) if (t_first_tok and n_gen > 1) else 0.0
                )
                yield GenerationResponse(
                    text=pending,
                    token=last_tok,
                    prompt_tokens=stats.prompt_tokens,
                    prompt_tps=p_tps,
                    generation_tokens=n_gen,
                    generation_tps=g_tps,
                    finish_reason="length" if n_gen >= max_tokens else "stop",
                )
                break
            if isinstance(item, Exception):
                raise item
            tok_id, piece = item
            n_gen += 1
            last_tok = tok_id
            now = time.perf_counter()
            if t_first_tok is None:
                t_first_tok = now
                cur_tps = 0.0
            else:
                cur_tps = (n_gen - 1) / max(now - t_first_tok, 1e-6)

            if not stop_seqs:
                yield GenerationResponse(
                    text=piece,
                    token=tok_id,
                    prompt_tokens=stats.prompt_tokens,
                    generation_tokens=n_gen,
                    generation_tps=cur_tps,
                )
            else:
                pending += piece
                hit_pos = None
                for s in stop_seqs:
                    idx = pending.find(s)
                    if idx != -1 and (hit_pos is None or idx < hit_pos):
                        hit_pos = idx
                if hit_pos is not None:
                    emit = pending[:hit_pos]
                    pending = ""
                    cancelled.set()
                    yield GenerationResponse(
                        text=emit,
                        token=tok_id,
                        prompt_tokens=stats.prompt_tokens,
                        generation_tokens=n_gen,
                        generation_tps=cur_tps,
                        finish_reason="stop",
                    )
                    break
                safe_len = len(pending) - (max_stop_len - 1)
                if safe_len > 0:
                    emit, pending = pending[:safe_len], pending[safe_len:]
                    yield GenerationResponse(
                        text=emit,
                        token=tok_id,
                        prompt_tokens=stats.prompt_tokens,
                        generation_tokens=n_gen,
                        generation_tps=cur_tps,
                    )
    finally:
        cancelled.set()
        th.join(timeout=5.0)


def generate(
    model: VulkanTfModel,
    tokenizer: Optional[VulkanTfTokenizer] = None,
    prompt: str = "",
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int = 42,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    stop: Optional[Sequence[str]] = None,
    images: Optional[Sequence[str]] = None,
    use_chat_template: Optional[bool] = None,
    enable_thinking: bool = False,
    verbose: bool = False,
) -> str:
    t0 = time.perf_counter()
    chunks: list[str] = []
    last_resp: Optional[GenerationResponse] = None
    for resp in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
        images=images,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
    ):
        last_resp = resp
        if resp.text:
            chunks.append(resp.text)
            if verbose:
                print(resp.text, end="", flush=True)
    text = "".join(chunks)
    if verbose:
        dt = max(time.perf_counter() - t0, 1e-6)
        n_tok = last_resp.generation_tokens if last_resp is not None else 0
        tps = last_resp.generation_tps if (last_resp is not None and last_resp.generation_tps > 0.0) else (n_tok / dt)
        print(f"\n[vulkan_tf | TensorFold] {n_tok} tokens in {dt:.2f}s ({tps:.1f} tok/s) on {model.device_name} [{model.arch_name}]")
    return text


def stream_parallel(
    model: VulkanTfModel,
    shared_prompt: str,
    delta_prompts: Sequence[str],
    max_tokens: int | Sequence[int] = 128,
    temp: float | Sequence[float] = 0.0,
) -> ParallelWaveResult:
    if not hasattr(model._lib, "vktf_stream_parallel"):
        raise NotImplementedError("Loaded vulkantf library does not export vktf_stream_parallel.")
    n = len(delta_prompts)
    if n == 0:
        return ParallelWaveResult([], [], 0, 0, 0, 0.0, 0.0, 0.0)
    shared_b = shared_prompt.encode("utf-8")
    deltas_b = [d.encode("utf-8") for d in delta_prompts]
    d_ptrs = (ctypes.c_char_p * n)(*deltas_b)
    d_lens = (ctypes.c_size_t * n)(*[len(b) for b in deltas_b])
    mt_list = [max_tokens] * n if isinstance(max_tokens, int) else list(max_tokens)
    tp_list = [temp] * n if isinstance(temp, (int, float)) else list(temp)
    mt_arr = (ctypes.c_uint32 * n)(*mt_list)
    tp_arr = (ctypes.c_float * n)(*tp_list)

    texts: list[list[str]] = [[] for _ in range(n)]
    toks: list[list[int]] = [[] for _ in range(n)]
    stats = _VkTfStats()

    @_WAVE_CB
    def _on_wave(_ud, sidx, tok_id, utf8_ptr, utf8_len):
        texts[sidx].append(ctypes.string_at(utf8_ptr, utf8_len).decode("utf-8", errors="replace"))
        toks[sidx].append(int(tok_id))
        return 1

    rc = model._lib.vktf_stream_parallel(
        model._ptr,
        shared_b,
        len(shared_b),
        ctypes.c_uint32(n),
        d_ptrs,
        d_lens,
        mt_arr,
        tp_arr,
        _on_wave,
        None,
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"vktf_stream_parallel failed with rc={rc}")
    return ParallelWaveResult(
        texts=["".join(t) for t in texts],
        token_ids=toks,
        prefix_tokens=stats.prompt_tokens,
        cached_tokens=stats.cached_tokens,
        total_generated=stats.completion_tokens,
        decode_ms=stats.decode_ms,
        total_ms=stats.total_ms,
        tok_per_sec=stats.tok_per_sec,
    )


def serve(
    model_or_path: VulkanTfModel | str,
    port: int = 8080,
    host: str = "127.0.0.1",
    model_name: Optional[str] = None,
    **load_kwargs: Any,
) -> None:
    if isinstance(model_or_path, VulkanTfModel):
        model_or_path.serve(port=port, host=host, model_name=model_name)
        return
    model, _ = load(model_or_path, **load_kwargs)
    try:
        model.serve(port=port, host=host, model_name=model_name)
    finally:
        model.close()


def convert_tfq3(
    hf_path: str,
    out_path: str = "vulkan_tfq3_model",
    bits: int = 3,
    profile: str = "",
    head_bits: int = 0,
    quantize_head: bool = True,
) -> str:
    src = resolve_model_path(hf_path)
    dst = os.path.abspath(os.path.expanduser(out_path))
    lib = _load_lib()
    if hasattr(lib, "vktf_convert_tfq3"):
        rc = lib.vktf_convert_tfq3(
            src.encode("utf-8"),
            dst.encode("utf-8"),
            ctypes.c_uint32(bits),
            profile.encode("utf-8") if profile else None,
            ctypes.c_uint32(head_bits),
            ctypes.c_uint8(1 if quantize_head else 0),
        )
        if rc != 0:
            raise RuntimeError(f"vktf_convert_tfq3 failed with rc={rc} for {src} -> {dst}")
        return dst
    cli = _find_cli_bin()
    if cli is not None:
        cmd = [cli, "convert", src, dst, "--format", "tfq3", "--bits", str(bits)]
        if profile:
            cmd.extend(["--profile", profile])
        if head_bits:
            cmd.extend(["--head-bits", str(head_bits)])
        if not quantize_head:
            cmd.append("--keep-head-bf16")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"vulkan_tf convert (tfq3) failed with rc={proc.returncode}: {proc.stderr.strip()}")
        return dst
    raise NotImplementedError("Loaded vulkantf library does not export vktf_convert_tfq3.")


def convert(
    hf_path: str,
    out_path: str = "vulkan_model",
    q_bits: int = 4,
    q_group_size: int = 64,
    bits: Optional[int] = None,
    group_size: Optional[int] = None,
    format: str = "affine",
    profile: str = "",
    head_bits: int = 0,
    quantize_head: bool = True,
    mlx_path: Optional[str] = None,
) -> str:
    target_path = mlx_path if mlx_path is not None else out_path
    b = bits if bits is not None else q_bits
    if format == "tfq3":
        return convert_tfq3(
            hf_path=hf_path,
            out_path=target_path,
            bits=b,
            profile=profile,
            head_bits=head_bits,
            quantize_head=quantize_head,
        )
    src = resolve_model_path(hf_path)
    dst = os.path.abspath(os.path.expanduser(target_path))
    gs = group_size if group_size is not None else q_group_size
    lib = _load_lib()
    if hasattr(lib, "vktf_convert"):
        rc = lib.vktf_convert(src.encode("utf-8"), dst.encode("utf-8"), ctypes.c_uint32(b), ctypes.c_uint32(gs))
        if rc != 0:
            raise RuntimeError(f"vktf_convert failed with rc={rc} for {src} -> {dst}")
        return dst
    cli = _find_cli_bin()
    if cli is not None:
        cmd = [cli, "convert", src, dst, "--format", "affine", "--bits", str(b), "--group-size", str(gs)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"vulkan_tf convert (affine) failed with rc={proc.returncode}: {proc.stderr.strip()}")
        return dst
    raise NotImplementedError("Loaded vulkantf library does not export vktf_convert.")


Model = VulkanTfModel
VulkanEngine = VulkanTfModel
Tokenizer = VulkanTfTokenizer

__all__ = [
    "__version__",
    "Model",
    "Tokenizer",
    "VulkanEngine",
    "VulkanTfModel",
    "VulkanTfTokenizer",
    "GenerationResponse",
    "ParallelWaveResult",
    "version",
    "device_info",
    "is_gguf_path",
    "resolve_model_path",
    "load",
    "generate",
    "stream_generate",
    "stream_parallel",
    "serve",
    "convert",
    "convert_tfq3",
]
