"""System HTTP routes."""

from __future__ import annotations

import json

from fastapi import HTTPException, Request, Response

from . import (
    __version__,
    fit,
    hardware_estimator,
    history,
    living,
    usage,
)
from .catalog import capacity_of
from .machine import detect
from .server_security import probes


def _estimate_detected_machine(machine_info, context_tokens: int) -> hardware_estimator.EstimateReport:
    """Translate detected local host hardware into a capacity estimate report."""
    gib = hardware_estimator.GIB
    raw_backend = (getattr(machine_info, "backend", "") or "").strip().lower()
    ram_bytes = getattr(machine_info, "ram_bytes", 0) or 0
    unified = bool(getattr(machine_info, "unified_memory", False))
    gpus = getattr(machine_info, "gpus", None) or []
    chip = getattr(machine_info, "chip", "") or ""
    os_name = getattr(machine_info, "os", "") or "Host"

    if raw_backend in ("mlx", "metal"):
        if ram_bytes < gib:
            raise HTTPException(409, "Unable to determine host memory for hardware estimation")
        backend, memory_gb, gpu_count, unified = "metal", ram_bytes / gib, 1, True
        label = chip or "This Mac"
    elif raw_backend in ("cuda", "hip", "rocm"):
        backend = "hip" if raw_backend == "rocm" else raw_backend
        gpu_count = max(1, len(gpus))
        if unified:
            if ram_bytes < gib:
                raise HTTPException(409, "Unable to determine host memory for hardware estimation")
            memory_gb = ram_bytes / gib
        else:
            gpu_mems = [
                g.memory_bytes for g in gpus
                if isinstance(getattr(g, "memory_bytes", None), int) and not isinstance(g.memory_bytes, bool) and g.memory_bytes > 0
            ]
            if not gpus or len(gpu_mems) != len(gpus) or min(gpu_mems) < gib:
                raise HTTPException(409, f"Unable to determine {backend.upper()} GPU memory for hardware estimation")
            memory_gb = min(gpu_mems) / gib
        first_gpu = getattr(gpus[0], "name", "") if gpus else ""
        label = first_gpu or chip or f"This {backend.upper()} host"
    elif raw_backend == "vulkan":
        if unified:
            if ram_bytes < gib:
                raise HTTPException(409, "Unable to determine Vulkan device memory for hardware estimation")
            mem_bytes = ram_bytes
            selected_gpu = getattr(gpus[0], "name", "") if gpus else ""
        else:
            gpu_mems = [
                g.memory_bytes for g in gpus
                if isinstance(getattr(g, "memory_bytes", None), int) and not isinstance(g.memory_bytes, bool) and g.memory_bytes > 0
            ]
            if not gpus or len(gpu_mems) != len(gpus) or min(gpu_mems) < gib:
                raise HTTPException(409, "Unable to determine Vulkan device memory for hardware estimation")
            min_idx = min(range(len(gpus)), key=lambda idx: gpu_mems[idx])
            mem_bytes = gpu_mems[min_idx]
            selected_gpu = getattr(gpus[min_idx], "name", "")
        backend, memory_gb, gpu_count = "vulkan", mem_bytes / gib, 1
        label = selected_gpu or chip or "This Vulkan host"
    else:
        if ram_bytes < gib:
            raise HTTPException(409, "Unable to determine host memory for hardware estimation")
        backend, memory_gb, gpu_count = "cpu", ram_bytes / gib, 1
        label = chip or f"{os_name} CPU"

    return hardware_estimator.estimate_hardware(
        backend=backend, memory_gb=memory_gb, gpu_count=gpu_count, context_tokens=context_tokens,
        unified_memory=unified, label=label,
    )


def install(app, cat, kept, s, used, eng, notice=None):
    @app.on_event("startup")
    async def _startup():
        kept.start()
        if notice:
            notice.kick()

    @app.on_event("shutdown")
    async def _shutdown():
        kept.stop()

    @app.get("/api/history")
    def figures_history(window: int = 1800):
        if not 60 <= window <= int(history.KEEP_S):
            raise HTTPException(400, f"window must be 60 to {int(history.KEEP_S)} seconds")
        return kept.since(window)

    @app.get("/api/usage")
    def usage_view(days: int = 30):
        """What the engine served by day and by hour, by model, kept across engine and TensorFold Web restarts."""

        if not 1 <= days <= usage.KEEP_DAYS:
            raise HTTPException(400, f"days must be 1 to {usage.KEEP_DAYS}")
        return used.summary(days)

    @app.get("/api/machine")
    @probes
    def machine():
        m = detect()
        cap = capacity_of(m)
        running = getattr(eng, "mock_version", None) or m.tensorfold_version
        return {**m.to_dict(), "studio_version": __version__,
                **({"tensorfold_version": eng.mock_version} if getattr(eng, "mock_version", None) else {}),
                "release": notice.view(running) if notice else None,
                "budget": {"default_fraction": cap.fraction if cap else fit.DEFAULT_FRACTION,
                           "raised_fraction": cap.raised if cap else fit.RAISED_FRACTION,
                           "current_fraction": s.budget_fraction or (cap.fraction if cap else fit.DEFAULT_FRACTION),
                           "reserve_bytes": cap.reserve_bytes if cap else fit.PROCESS_RESERVE,
                           "ceiling_bytes": cap.ceiling_bytes if cap else None,
                           "capacity_bytes": cap.bytes if cap else None, "basis": cap.basis if cap else "none"}}

    @app.get("/api/hardware/estimator/presets")
    def hardware_estimator_presets():
        """Return real-world hardware presets and canonical backend metadata for the capacity estimator."""
        payload = {
            "presets": [preset.to_dict() for preset in hardware_estimator.HARDWARE_PRESETS],
            "backends": sorted(hardware_estimator.SUPPORTED_BACKENDS),
            "backend_aliases": dict(hardware_estimator.BACKEND_ALIASES),
            "default_context_tokens": hardware_estimator.DEFAULT_CONTEXT_TOKENS,
            "vulkan_max_context": hardware_estimator.VULKAN_MAX_CONTEXT,
            "cuda_release_sms": sorted(hardware_estimator.CUDA_RELEASE_SMS),
        }
        return Response(content=json.dumps(payload, allow_nan=False), media_type="application/json")

    @app.get("/api/hardware/estimator")
    @probes
    def hardware_estimator_get(
        preset_id: str | None = None,
        backend: str | None = None,
        memory_gb: float | None = None,
        gpu_count: int | None = None,
        unified_memory: bool | None = None,
        context_tokens: int = hardware_estimator.DEFAULT_CONTEXT_TOKENS,
        cuda_sm: int | None = None,
    ):
        """Estimate model fit for a named preset, custom hardware spec, or the detected local host."""
        has_custom = any(v is not None for v in (backend, memory_gb, gpu_count, unified_memory, cuda_sm))
        if preset_id is not None and has_custom:
            raise HTTPException(400, "Specify either preset_id or custom hardware parameters, not both")
        try:
            if preset_id is not None:
                report = hardware_estimator.estimate_preset(preset_id, context_tokens=context_tokens)
            elif has_custom:
                if backend is None or memory_gb is None:
                    raise HTTPException(400, "Custom hardware queries require both backend and memory_gb")
                report = hardware_estimator.estimate_hardware(
                    backend=backend, memory_gb=memory_gb, gpu_count=1 if gpu_count is None else gpu_count,
                    context_tokens=context_tokens, unified_memory=unified_memory, cuda_sm=cuda_sm,
                )
            else:
                report = _estimate_detected_machine(detect(), context_tokens)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(content=report.to_json(), media_type="application/json")

    @app.post("/api/hardware/estimator")
    async def hardware_estimator_post(request: Request):
        """Evaluate a JSON hardware capacity query with explicit iterative depth and numeric bounds."""
        raw_bytes = await request.body()
        if len(raw_bytes) > hardware_estimator.MAX_JSON_BYTES:
            raise HTTPException(413, f"Hardware query exceeds maximum size ({hardware_estimator.MAX_JSON_BYTES} bytes)")
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "Hardware query must be valid UTF-8 JSON") from exc
        try:
            report = hardware_estimator.estimate_from_json(raw_text)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(content=report.to_json(), media_type="application/json")

    @app.post("/api/catalog/discover")
    def catalog_discover():
        cat.refresh_sizes_async()
        return {"refreshing": True}

    @app.post("/api/catalog/refresh")
    def catalog_refresh():
        """Re-read model sizes from Hugging Face via POST so cross-site GETs cannot trigger refreshes."""

        cat.refresh_sizes(force=True)
        return catalog_view()

    @app.get("/api/catalog")
    @probes
    def catalog_view():
        m = detect()
        return {"models": cat.view(m, fraction=s.budget_fraction), "sizes_known": bool(cat._sizes),
                "refreshing": cat.refreshing, "refreshed_at": cat.refreshed_at}

    @app.get("/api/catalog/{ref}/verdicts")
    @probes
    def copy_verdicts(ref: str):
        """A Living Weights copy (``living:<name>``) takes the memory of the model it was copied from."""

        if not ref.startswith(living.PREFIX):
            raise HTTPException(404, "unknown model")
        try:
            base = living.base_of(ref.removeprefix(living.PREFIX), [])
        except ValueError as exc:
            raise HTTPException(404, "unknown copy") from exc
        if not base or "/" not in base:
            raise HTTPException(404, "the model this copy came from is not known")
        return verdicts(*base.split("/", 1))

    @app.get("/api/catalog/{owner}/{name}/verdicts")
    @probes
    def verdicts(owner: str, name: str):
        """The verdict at every budget from the default to the raised one, each one for exactly that budget."""

        m = detect()
        cap = capacity_of(m)
        repo = f"{owner}/{name}"
        entry = next((e for e in cat.entries if e.id == repo), None)
        if entry is None:
            raise HTTPException(404, "unknown model")
        if cap is None:
            raise HTTPException(409, "no supported GPU on this machine")
        weights, workspace, _ = cat.fit_inputs(entry)
        if not weights:
            raise HTTPException(409, "size unknown yet")
        out = []
        lo, hi = round(cap.fraction * 100), round(cap.raised * 100)
        for pct in range(lo, hi + 1, 5):
            v = cat.verdict_of(entry, m, weights, workspace, pct / 100, strict=True)
            out.append({"fraction": pct / 100, **v.to_dict()})
        return {"model": repo, "weights_bytes": weights, "verdicts": out}
    return machine
