# TensorFold vulkan_tf pure-stdlib Python SDK wrapping vulkantf.dll / libvulkantf.so via ctypes.
from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import threading
import time
from typing import Any, Iterator, Optional, Sequence

from ._loader import (
    _TOKEN_CB,
    _WAVE_CB,
    _VkTfGenOptions,
    _VkTfStats,
    __version__,
    _bind_optional,
    _candidate_lib_paths,
    _cli_filename,
    _find_cli_bin,
    _lib_filenames,
    _load_lib,
    _parse_cli_device_info,
    device_info,
    is_gguf_path,
    resolve_model_path,
    version,
)
from ._tokenizer import GenerationResponse, ParallelWaveResult, VulkanTfTokenizer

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
