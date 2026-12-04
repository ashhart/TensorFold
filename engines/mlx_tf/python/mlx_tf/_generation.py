"""Streaming generation using the package's existing native binding."""
from __future__ import annotations

import ctypes
import queue
import threading
import time
from typing import Iterator, Optional, Sequence

from . import (
    GenerationResponse, MlxTfModel, ParallelWaveResult,
    _load_dylib, _MlxTfGenOptions, _MlxTfStats, _TOKEN_CB, _WAVE_CB,
)

def stream_generate(
    model: MlxTfModel,
    tokenizer: Optional[MlxTfTokenizer] = None,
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
    """Drop-in streaming generator mirroring `mlx_lm.stream_generate`, with stop-string & VLM image support."""
    del tokenizer
    stop_seqs = [s for s in (stop or []) if s]
    max_stop_len = max((len(s) for s in stop_seqs), default=0)
    img_list = list(images) if images else []
    if use_chat_template is None:
        chat_flag = 1 if (img_list and "<|im_start|>" not in prompt and "<start_of_turn>" not in prompt) else 0
    else:
        chat_flag = 1 if use_chat_template else 0

    q: queue.Queue[Optional[tuple[int, str] | Exception]] = queue.Queue()
    stats = _MlxTfStats()
    opts = _MlxTfGenOptions(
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
                rc = model._lib.mlxtf_generate_with_images(
                    model._ptr, pbytes, len(pbytes), img_arr, ctypes.c_uint32(len(img_bytes)),
                    ctypes.byref(opts), _on_token, None, ctypes.byref(stats),
                )
            else:
                rc = model._lib.mlxtf_generate(
                    model._ptr, pbytes, len(pbytes), ctypes.byref(opts), _on_token, None, ctypes.byref(stats)
                )
            if rc == -5:
                q.put(ValueError("Prompt encoded to 0 tokens."))
            elif rc == -6:
                q.put(ValueError(f"Prompt exceeds max_context ({model.max_context}). Increase max_context in mlx_tf.load()."))
            elif rc == -10:
                q.put(RuntimeError(f"Model '{model.model_dir}' does not include a vision encoder."))
            elif rc != 0:
                q.put(RuntimeError(f"mlxtf_generate failed with rc={rc}"))
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(None)

    t0 = time.perf_counter()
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
                    text=piece, token=tok_id, prompt_tokens=stats.prompt_tokens,
                    generation_tokens=n_gen, generation_tps=cur_tps,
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
                    if emit:
                        yield GenerationResponse(
                            text=emit, token=tok_id, prompt_tokens=stats.prompt_tokens,
                            generation_tokens=n_gen, generation_tps=cur_tps,
                            finish_reason="stop",
                        )
                    break
                safe_len = len(pending) - (max_stop_len - 1)
                if safe_len > 0:
                    emit, pending = pending[:safe_len], pending[safe_len:]
                    yield GenerationResponse(
                        text=emit, token=tok_id, prompt_tokens=stats.prompt_tokens,
                        generation_tokens=n_gen, generation_tps=cur_tps,
                    )
    finally:
        cancelled.set()
        th.join(timeout=5.0)


def generate(
    model: MlxTfModel,
    tokenizer: Optional[MlxTfTokenizer] = None,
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
    """Drop-in replacement for `mlx_lm.generate(...)` with optional multimodal `images=` support."""
    t0 = time.perf_counter()
    chunks: list[str] = []
    n_tok = 0
    for resp in stream_generate(
        model, tokenizer, prompt=prompt, max_tokens=max_tokens,
        temp=temp, top_p=top_p, top_k=top_k, min_p=min_p, seed=seed,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
        images=images,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
    ):
        chunks.append(resp.text)
        n_tok += 1
        if verbose:
            print(resp.text, end="", flush=True)
    text = "".join(chunks)
    if verbose:
        dt = max(time.perf_counter() - t0, 1e-6)
        print(f"\n[mlx_tf · TensorFold] {n_tok} tokens in {dt:.2f}s ({n_tok / dt:.1f} tok/s) on {model.device_name} [{model.arch_name}]")
    return text


def stream_parallel(
    model: MlxTfModel,
    shared_prompt: str,
    delta_prompts: Sequence[str],
    max_tokens: int | Sequence[int] = 128,
    temp: float | Sequence[float] = 0.0,
) -> ParallelWaveResult:
    """Zero-copy prefix-forked lockstep multi-stream wave (up to 16 streams in 1 tensor tile)."""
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
    stats = _MlxTfStats()

    @_WAVE_CB
    def _on_wave(_ud, sidx, tok_id, utf8_ptr, utf8_len):
        texts[sidx].append(ctypes.string_at(utf8_ptr, utf8_len).decode("utf-8", errors="replace"))
        toks[sidx].append(int(tok_id))
        return 1

    rc = model._lib.mlxtf_stream_parallel(
        model._ptr, shared_b, len(shared_b), ctypes.c_uint32(n),
        d_ptrs, d_lens, mt_arr, tp_arr, _on_wave, None, ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"mlxtf_stream_parallel failed with rc={rc}")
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
