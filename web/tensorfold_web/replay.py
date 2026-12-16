"""Replay a conversation on another configuration, then compare: the bridge from the Chat to the Bench."""

from __future__ import annotations

import contextlib
import math
import statistics
import threading
import time

import httpx
from httpx import HTTPError

from . import bench, compare, conversations
from . import settings as settings_mod
from .engine_metrics import model_capabilities


def _positive_budget(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _supports_thinking_budget(client, base: str, headers: dict[str, str], model: str) -> bool:
    """Whether the target engine's /v1/models entry for ``model`` explicitly advertises thinking_budget."""

    with contextlib.suppress(HTTPError, ValueError):
        r = client.get(base + "/v1/models", headers=headers)
        if r.status_code == 200:
            caps = model_capabilities(r.json(), model)
            return bool(caps and caps.get("thinking_budget") is True)
    return False


def label(target: dict) -> str:
    if target.get("kind") == "address":
        return f"{target.get('model')} on {target.get('label') or target.get('url')}"
    return f"{target.get('model') or 'the served model'}, drafts {'off' if target.get('drafts') is False else 'on'}"


class Replays:
    """Runs replays in a thread, one at a time; each turn's reply is saved as it arrives."""

    def __init__(self, chats, served) -> None:
        self.chats, self.served = chats, served          # served() -> (base URL, key, model, engine name)
        self.current: dict | None = None
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._starting = threading.Lock()                # the busy check and the worker's start, one request at a time

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, cid: str, target: dict) -> dict:
        with self._starting:
            return self._start(cid, target)

    def _start(self, cid: str, target: dict) -> dict:
        if self.busy():
            raise RuntimeError("a replay is already going; wait for it or stop it")
        src = self.chats.get(cid)
        if src is None:
            raise KeyError(cid)
        turns = [i for i, m in enumerate(src["messages"]) if m["role"] == "user"]
        if not turns:
            raise ValueError("this conversation has no question to replay")
        if uses_tools(src):
            raise ValueError("this conversation used tools or a reply format (the workshop): a replay sends questions "
                             "only, so it would measure another conversation; replay one without them")
        if target.get("kind") == "address":
            if not isinstance(target.get("url"), str) or not target.get("model"):
                raise ValueError("another engine needs its address and a model")
            # a user or password in the address would be kept in the replay's title, settings and exports
            url = settings_mod.engine_root(settings_mod._engine_url(target["url"]))
            target = {**target, "url": url}
            base, key, model, engine = url, target.get("key") or None, target["model"], target.get("label") or url
        else:
            base, key, model, engine = self.served()
            if not model:
                raise RuntimeError("no model is being served; start one from Models")
        public = {k: v for k, v in target.items() if k != "key"}           # the key is used, never kept
        public.setdefault("model", model)
        settings = {**(src.get("settings") or {}), "replay_of": cid, "target": public, "engine": engine,
                    "temperature": 0.0}
        # a replay of a replay is titled after the first conversation, not "Replay: Replay: …"
        first, seen = src, {cid}
        while (up := (first.get("settings") or {}).get("replay_of")) and up not in seen and (o := self.chats.get(up)):
            first = o
            seen.add(up)
        doc = self.chats.create({"messages": [], "settings": settings,
                                 "title": f"Replay: {first['title'][:50]} ({label(public)})"[:200]})
        self.current = {"id": doc["id"], "of": cid, "done": 0, "total": len(turns), "status": "running"}
        self._cancel.clear()
        self._thread = threading.Thread(target=self._go, args=(doc["id"], doc["rev"], src, base, key, model, engine,
                                                                target),
                                        name="replay", daemon=True)
        self._thread.start()
        return {**doc, "progress": self.current}

    def _show(self, rep) -> None:
        """What the reply being written says so far, for a page that watches it (the last 20,000 characters)."""

        if self.current:
            self.current["live_text"] = rep.text[-20000:]
            self.current["live_reasoning"] = rep.reasoning[-20000:]

    def cancel(self) -> bool:
        if not self.busy():
            return False
        self._cancel.set()
        return True

    def _go(self, rid: str, rev: int, src: dict, base: str, key: str | None, model: str, engine: str,
            target: dict) -> None:

        headers = {"Authorization": f"Bearer {key}"} if key else {}
        st = src.get("settings") or {}
        preset = st.get("preset") or {}
        out: list[dict] = []
        try:
            with httpx.Client(trust_env=False, timeout=httpx.Timeout(600.0, connect=5.0)) as client:
                supports_budget: bool | None = None
                msgs = src["messages"]
                for i, m in enumerate(msgs):
                    if m["role"] != "user":
                        continue
                    if self._cancel.is_set():
                        self.current["status"] = "cancelled"
                        break
                    history = [{"role": x["role"], "content": x["content"]} for x in msgs[: i + 1]
                               if x["role"] in ("user", "assistant", "system")]
                    # Use recorded reply settings; only old records fall back to conversation settings.
                    reply = msgs[i + 1] if i + 1 < len(msgs) and msgs[i + 1].get("role") == "assistant" else {}
                    req = reply.get("request") if isinstance(reply.get("request"), dict) else None
                    system = req.get("system") if req else preset.get("system")
                    thinking = req.get("thinking") if req else st.get("thinking")
                    budget = _positive_budget(req.get("budget") if req else st.get("budget"))
                    if budget and thinking != "off" and supports_budget is None:
                        supports_budget = _supports_thinking_budget(client, base, headers, model)
                    sent_budget = budget if thinking != "off" and supports_budget else None
                    max_tokens = req.get("max_tokens") if req else preset.get("max_tokens") or 2048
                    if system:
                        history = [{"role": "system", "content": system}, *history]
                    # Force greedy replays: independently sampled replies cannot establish token-for-token equality.
                    body = {"model": model, "messages": history, "temperature": 0.0, "top_p": 1.0, "stream": True,
                            "stream_options": {"include_usage": True}}
                    if max_tokens:
                        body["max_tokens"] = max_tokens
                    # of the sampling, only the stops still matter without randomness: they end the reply
                    stop = (req.get("stop") if req else preset.get("stop")) or []
                    if stop:
                        body["stop"] = stop
                    if thinking in ("on", "off"):
                        body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
                    if sent_budget is not None:
                        body["thinking_budget"] = sent_budget
                    if target.get("kind") != "address" and target.get("drafts") is False:
                        body["draft"] = False
                    self.current.update(turn=i, question=m["content"][:2000], live_text="", live_reasoning="")
                    rep = bench.stream_once(client, base + "/v1/chat/completions", headers, body, self._cancel,
                                            on_text=self._show)
                    if rep.error == "cancelled":
                        self.current["status"] = "cancelled"
                        break
                    mm = bench.measure(rep)
                    outcome = "error" if rep.error else "length" if rep.finish == "length" else "done"
                    out += [{"role": "user", "content": m["content"], "turn": i},
                            {"role": "assistant", "content": rep.text, "reasoning": rep.reasoning, "model": model,
                             "engine": engine, "turn": i, "outcome": outcome, "error": rep.error,
                             "thinking": thinking, "at": time.time(),
                             "request": {**(req or {}), "thinking": thinking, "budget": sent_budget,
                                         "system": system or "", "max_tokens": max_tokens,
                                         "stop": stop, "temperature": 0.0},
                             "stats": {"tokens": mm["tokens"], "tps": mm["tps"], "ttft": mm["ttft"],
                                       "prompt": mm["prompt_tokens"], "measured": "engine" if rep.usage else "counted",
                                       "timing": "engine" if mm["timing"] == "engine" else "page", "sha": mm["sha"],
                                       "drafts": (mm["runtime"] or {}).get("drafts"),
                                       "drafted": (mm["runtime"] or {}).get("drafted")}}]
                    rev = self.chats.update(rid, {"messages": out}, rev=rev)["rev"]
                    self.current["done"] += 1
                else:
                    self.current["status"] = "done"
        except conversations.Conflict:
            self.current["status"] = "stopped"
            self.current["error"] = "the replay was edited in a page meanwhile; it stopped there and kept the edit"
        except Exception as exc:  # noqa: BLE001 - the replay keeps what it has and says why it stopped
            self.current["status"], self.current["error"] = "failed", str(exc)[:300]
        with contextlib.suppress(conversations.Conflict, KeyError):     # an edit since keeps its place
            self.chats.update(rid, {"settings": {**(self.chats.get(rid) or {}).get("settings", {}),
                                                 "replay_status": self.current["status"]}}, rev=rev)


def _rate(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _measured(stats: dict) -> dict:
    """A reply's figures, its token count and speed dropped when they were stream events counted by the page."""

    return {**stats, "tokens": None, "tps": None} if stats.get("measured") == "counted" else stats


def uses_tools(doc: dict) -> bool:
    """Whether a conversation leaned on the workshop (tools, a reply format, tool turns): a replay cannot rebuild it."""

    ws = (doc.get("settings") or {}).get("workshop") or {}
    if ws.get("tools") or ws.get("output") not in (None, "text"):
        return True
    # Recorded tool turns and request formats detect workshop use even after settings change.
    return any(m.get("role") == "tool" or m.get("tool_calls") or m.get("json") is not None
               or any(k in (m.get("request") or {}) for k in ("tools", "response_format"))
               or (m.get("request") or {}).get("output") not in (None, "text")
               for m in doc.get("messages") or [])


def _same_tokens(ma: dict, mb: dict, asked_off: tuple[bool, bool]) -> bool | None:

    sa, sb = ma.get("stats") or {}, mb.get("stats") or {}
    complete = ("done", "length")                 # an error, a stop, an interruption: the reply is not whole
    if ma.get("outcome", "done") not in complete or mb.get("outcome", "done") not in complete:
        return None
    if not sa.get("sha") or not sb.get("sha"):
        return None
    for asked, st in zip(asked_off, (sa, sb)):    # each side as it was asked: off confirmed off, on confirmed on
        evidence = {"drafts": st.get("drafts"), "drafted": st.get("drafted")}   # the Bench's rules, contradictions too
        if asked is True and not bench.drafts_off_confirmed(evidence):
            return None
        if asked is False and not bench.drafts_on_confirmed(evidence):
            return None
    return sa["sha"] == sb["sha"]


def compare_replies(a: dict, b: dict) -> dict:
    """Two conversations, turn by turn: the same question's replies side by side, speed and sameness tested."""

    # the same question pairs the replies, whether the conversation is a replay or the original
    ra, rb = _by_question(a), _by_question(b)
    # A plain replay counts only when the engine confirms drafts off; absent flags remain unknown.
    off_a, off_b = ({False: True, True: False}.get(((d.get("settings") or {}).get("target") or {}).get("drafts"))
                    for d in (a, b))
    rows = []
    for q, ma in ra.items():
        mb = rb.get(q)
        if mb is None:
            continue
        # a reply kept before tokens were told from stream events ("counted") has no token figure to compare
        sa, sb = (_measured(m.get("stats") or {}) for m in (ma, mb))
        ta, tb = _rate(sa.get("tps")), _rate(sb.get("tps"))
        complete = all(m.get("outcome", "done") in ("done", "length") for m in (ma, mb))
        text, rank = q
        change = (tb / ta - 1) if complete and ta is not None and tb is not None else None
        if change is not None and not math.isfinite(change):
            change = None
        rows.append({"question": (text if rank == 0 else f"{text} ({rank + 1})")[:200], "a": {"text": ma.get("content", ""), "tps": ta, "ttft": sa.get("ttft"),
                                                "tokens": sa.get("tokens"), "sha": sa.get("sha"), "outcome": ma.get("outcome")},
                     "b": {"text": mb.get("content", ""), "tps": tb, "ttft": sb.get("ttft"), "tokens": sb.get("tokens"),
                           "sha": sb.get("sha"), "outcome": mb.get("outcome")},
                     "same_text": bool(ma.get("content")) and ma.get("content") == mb.get("content"),
                     "same_tokens": _same_tokens(ma, mb, (off_a, off_b)),
                     "change": change})
    changes = [r["change"] for r in rows if r["change"] is not None]
    up, down = sum(1 for c in changes if c > 0), sum(1 for c in changes if c < 0)
    p = compare.binomial_two_sided(up, up + down)
    med = statistics.median(changes) if changes else None
    if med is not None and not math.isfinite(med):
        med = statistics.median([change / 2 for change in changes]) * 2
    return {"a": {"id": a["id"], "title": a["title"], "settings": a.get("settings")},
            "b": {"id": b["id"], "title": b["title"], "settings": b.get("settings")}, "turns": rows,
            "speed": {"median_change": med, "b_faster": up, "b_slower": down, "p": p,
                      "within_noise": med is None or abs(med) < compare.SAME_SPEED or p >= compare.NOISE_P},
            "same_text": sum(1 for r in rows if r["same_text"]), "same_tokens": sum(1 for r in rows if r["same_tokens"]),
            "checked": sum(1 for r in rows if r["same_tokens"] is not None)}


def _by_question(doc: dict) -> dict[tuple[str, int], dict]:

    out: dict[tuple[str, int], dict] = {}
    seen: dict[str, int] = {}
    q = None
    for m in doc.get("messages", []):
        if m["role"] == "user":
            n = seen.get(m["content"], 0)
            seen[m["content"]] = n + 1
            q = (m["content"], n)
        elif m["role"] == "assistant" and q is not None:
            out[q] = m
    return out
