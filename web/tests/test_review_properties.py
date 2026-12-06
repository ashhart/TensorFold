"""Generated storage, benchmark and replay cases for the five-fix review."""
import itertools
import json
import random
import sqlite3
import statistics
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from tensorfold_web import bench, conversations, replay, storage


def _clean_after_edits(directory, writer, schedule, days, now, monkeypatch):
    called = []

    def commit_edits():
        for doc, edit in schedule:
            if edit is not None:
                writer.update(doc["id"], edit)

    class AtDelete(sqlite3.Connection):
        def before(self, sql):
            if sql.lower().lstrip().startswith("delete from conversations") and not called:
                called.append(True)
                pool.submit(commit_edits).result(timeout=10)

        def execute(self, sql, *args):
            self.before(sql)
            return super().execute(sql, *args)

        def executemany(self, sql, values):
            self.before(sql)
            return super().executemany(sql, values)

    with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as m:
        m.setattr(storage, "_connect", lambda path: sqlite3.connect(path, factory=AtDelete))
        receipt = storage.clean(directory, "conversations", days, dry_run=False, now=now)
    assert called
    return receipt


def test_retention_matches_committed_pin_and_content_edits(tmp_path, monkeypatch):
    now, day = 2_000_000_000, 86400
    clock = [now]
    monkeypatch.setattr(conversations.time, "time", lambda: clock[0])
    edits = [None, {"pinned": True}, {"pinned": False}, {"messages": [{"role": "user", "content": "fresh"}]}]

    for case, (days, first, second) in enumerate(itertools.product([None, 1], edits, edits)):
        directory = tmp_path / str(case)
        chats = conversations.Conversations(directory / "chat.sqlite")
        writer = conversations.Conversations(chats.path)
        clock[0] = now - 2 * day
        docs = [chats.create({"pinned": pin}) for pin in (False, True, False)]
        clock[0] = now - day
        boundary = chats.create({})
        clock[0] = now
        # An independent connection commits both user edits after any read of candidates,
        # just before cleanup executes its DELETE. There is always one old unmodified candidate.
        schedule = [(docs[0], first), (docs[1], second)]
        receipt = _clean_after_edits(directory, writer, schedule, days, now, monkeypatch)
        expected = {boundary["id"]} if days is not None else set()
        for doc, edit in schedule:
            pinned = (edit or {}).get("pinned", doc.get("pinned", False))
            if pinned or (days is not None and edit and "messages" in edit):
                expected.add(doc["id"])
        with sqlite3.connect(chats.path) as db:
            actual = {item[0] for item in db.execute("select id from conversations")}
        assert actual == expected, ("wrong retained conversations", days, first, second)
        assert receipt["matched"] == receipt["removed"] == len(docs) + 1 - len(expected)


def test_gain_uses_the_same_confirmed_prompt_occurrences_across_suites():
    for seed in range(40):
        rng = random.Random(seed)
        groups, valid = [], []
        for suite, prompt in itertools.product(("one", "two"), ("shared", "another")):
            drafted, plain = [], []
            for occurrence in range(3):
                # The first pair gives each suite a real control in every generated schedule.
                eligible = occurrence == 0 or rng.choice([True, False])
                mode = "valid" if eligible else rng.choice(["draft error", "plain error", "wrong mode", "unverified"])
                on, off = rng.randrange(12, 99), rng.randrange(9, 51)
                for rows, arm, rate in ((drafted, True, on), (plain, False, off)):
                    rows.append({"suite": suite, "prompt": prompt, "draft": arm, "same": mode != "unverified",
                                 "compared_by": "unverified" if mode == "unverified" else "token_sha",
                                 "error": "unavailable" if mode == ("draft error" if arm else "plain error") else None,
                                 "m": {"tps": rate, "tokens": 1, "ttft": 0.2, "prefill_s": 0.1,
                                       "gap_p50": 0.01, "gap_p95": 0.02, "runtime": {
                                     "drafts": arm if mode != "wrong mode" else True,
                                     "drafted": 4 if arm else 0,
                                 }}})
                if eligible:
                    valid.append((suite, on, off))
            groups.extend([drafted, plain])
        # Preserve each arm's occurrence order while interleaving suites, prompts and arms.
        rows = []
        while groups:
            group = rng.choice(groups)
            rows.append(group.pop(0))
            if not group:
                groups.remove(group)
        result = bench.summarize(rows)
        for key in (None, "one", "two"):
            pairs = [(on, off) for suite, on, off in valid if key is None or key == suite]
            on_rate, off_rate = (statistics.median(values) for values in zip(*pairs, strict=True))
            block = result["overall"] if key is None else result["suites"][key]
            assert block["gain"] == pytest.approx(on_rate / off_rate - 1), ("unmatched benchmark gain", seed, key)
            assert (block["gain_pairs"], block["tps_paired"], block["tps_no_drafts"]) == (len(pairs), on_rate, off_rate)


@pytest.mark.parametrize("matches", [[], [True], [False], [True, False], ["true"]])
def test_replay_sends_only_supported_budgets_for_each_recorded_turn(tmp_path, monkeypatch, matches):
    sent = []
    target = "worker"
    models = [{"id": "another", "capabilities": {"thinking_budget": True}}]
    models += [{"id": target, "capabilities": {"thinking_budget": value}} for value in matches]

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": models})
        assert request.url.path == "/v1/chat/completions"
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(replay, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(respond), **kw), Timeout=httpx.Timeout))
    chats = conversations.Conversations(tmp_path / "chat.sqlite")
    messages, expected = [], []
    for index, (thinking, budget) in enumerate(itertools.product(("default", "on", "off"), (None, 0, 1, 107, 4096))):
        messages.extend([{"role": "user", "content": str(index)}, {"role": "assistant", "content": "original",
                         "request": {"thinking": thinking, "budget": budget}}])
        expected.append(budget if matches == [True] and thinking != "off" and budget else None)
    original = chats.create({"messages": messages})
    worker = replay.Replays(chats, lambda: ("http://source.test", None, "source", "source"))
    result = worker.start(original["id"], {"kind": "address", "url": "http://target.test", "model": target})
    worker._thread.join(10)
    assert not worker.busy() and worker.current["status"] == "done", worker.current
    assert len(sent) == len(expected)
    for body, limit in zip(sent, expected, strict=True):
        assert ("thinking_budget" in body, body.get("thinking_budget")) == (limit is not None, limit), "wrong outgoing budget"
    stored = chats.get(result["id"])["messages"]
    assert [m["request"]["budget"] for m in stored if m["role"] == "assistant"] == expected
