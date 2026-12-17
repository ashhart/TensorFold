"""Settings HTTP routes."""

from __future__ import annotations

import subprocess
from typing import Any

from fastapi import HTTPException, Request

from . import settings as settings_mod
from .gate import Busy
from .server_http import (
    ENGINE_SETTINGS,
    owner_request,
)

# whether Myelin changes kernels at all, and the Hive's trust: who may sign the kernels this machine accepts
OWNER_SETTINGS = ("myelin", "myelin_hive", "myelin_hive_publishers", "myelin_synth_external", "myelin_synth_endpoint")


HIVE_ENGINE_SETTINGS = ("engine_url", "remote", "api_key")
OWNER_ONLY_DETAIL = (
    "Myelin's and its Hive's settings change from this machine only, not through a share link or a proxy"
)


def _hive_engine_change_blocked(patch: dict[str, Any], s, is_owner: bool, *, held: bool | None = None) -> bool:
    if is_owner:
        return False
    hive_on = patch.get("myelin_hive", s.myelin_hive)
    if not hive_on:
        return False
    if any(k in patch for k in HIVE_ENGINE_SETTINGS):
        return True
    # Sharing with no key auto-mints s.api_key once put_settings holds the engine gate.
    will_mint = any(k in patch for k in ENGINE_SETTINGS) if held is None else held
    return bool(patch.get("share", s.share)) and not s.api_key and will_mint


def _engine_flags(native, binary: str) -> dict[str, dict]:
    try:
        return native.serve_flags(binary)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        # the engine's fault, not the caller's: answered as /api/engine/flags answers it
        raise HTTPException(502, "the engine did not describe its flags, so extra_args cannot be checked: "
                                 f"{exc}") from exc


def install(app, eng, gate, s, save_settings, user_settings) -> None:
    @app.get("/api/settings")
    def get_settings():
        return user_settings()

    @app.put("/api/settings")
    def put_settings(body: dict[str, Any], request: Request):
        try:
            patch = settings_mod.validate(body)
            is_owner = owner_request(request.client.host if request.client else None, request.headers)
            if (any(k in patch for k in OWNER_SETTINGS) or _hive_engine_change_blocked(patch, s, is_owner)) and not is_owner:
                raise HTTPException(403, OWNER_ONLY_DETAIL)
            if patch.get("extra_args"):
                from . import native
                binary = native.find_binary()
                if binary:                               # checked against the flags this engine offers
                    patch["extra_args"] = native.check_extra(patch["extra_args"], _engine_flags(native, binary))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        held = False
        if any(k in patch for k in ENGINE_SETTINGS):
            try:
                gate.take("a settings change")              # compared and applied under the gate, never before it
                held = True
            except Busy as exc:
                # something drives the engine: its settings stay as that leaves them; the rest of the patch applies
                if any(patch[k] != getattr(s, k) for k in ENGINE_SETTINGS if k in patch):
                    raise HTTPException(409, f"the engine's settings are not changed now: {exc}") from exc
                patch = {k: v for k, v in patch.items() if k not in ENGINE_SETTINGS}
        try:
            # Recheck effective Hive/share/key authorization atomically with target and Hive mutations.
            with eng.target_lock:
                if _hive_engine_change_blocked(patch, s, is_owner, held=held):
                    raise HTTPException(403, OWNER_ONLY_DETAIL)
                target_changed = any(k in patch and patch[k] != getattr(s, k) for k in ("engine_url", "remote"))
                if target_changed and eng.owned:  # its key and process belong to the address it was given
                    raise HTTPException(409, f"this TensorFold Web runs {eng.model} at {s.engine_url}: stop it before "
                                             "pointing TensorFold Web at another engine")
                before = (s.engine_url, s.api_key, s.remote)
                for key, value in patch.items():
                    setattr(s, key, value)
                if held and s.share and not s.api_key:
                    s.api_key = settings_mod.new_api_key()      # sharing without a key is never offered
                if (s.engine_url, s.api_key, s.remote) != before:
                    eng.retargeted()
                if target_changed:
                    eng.reset_target()                       # nothing read from the previous engine applies here
            save_settings()
            hive = getattr(app.state, "myelin_hive", None)
            if hive is not None:
                hive.sync_daemon()
        finally:
            if held:
                gate.give()
        return {**user_settings(), "key_pending_restart": eng.key_pending_restart()}

    @app.post("/api/settings/api-key")
    def rotate_api_key(request: Request):
        """A new key for the engine's next start; an engine already running keeps the one it was started with."""

        is_owner = owner_request(request.client.host if request.client else None, request.headers)
        if s.myelin_hive and not is_owner:
            raise HTTPException(403, OWNER_ONLY_DETAIL)

        try:
            with gate.hold("a new engine key"):              # a comparison restarting the engine would take it midway
                with eng.target_lock:
                    if s.myelin_hive and not is_owner:
                        raise HTTPException(403, OWNER_ONLY_DETAIL)
                    s.api_key = settings_mod.new_api_key()
                    eng.retargeted()
                save_settings()
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        pending = eng.key_pending_restart()
        return {"api_key_set": True, "key_pending_restart": pending,
                "note": "the running engine keeps its previous key until it restarts" if pending else
                        "applies to the engine at its next start"}
