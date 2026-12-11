"""Deterministic wire and campaign evidence for EK host regressions."""
import copy
import json
import sys
from pathlib import Path

BOXQ = Path(__file__).resolve().parents[1] / "boxq"
sys.path.insert(0, str(BOXQ))
import ek_cells
import ek_parse
import ek_prompts


def frames(ids=(10, 11, 12, 13, 14, 15), stride=3):
    ids, out = list(ids), []
    for at in range(0, len(ids), stride):
        batch = ids[at:at + stride]
        out.append(dict(object="tensorfold.token.chunk", version=1, id="cmpl-test", model="ek", offset=at, token_ids=batch))
        out.append(dict(id="cmpl-test", model="ek", choices=[{"text": "x"}],
                        tensorfold_stream=dict(version=1, token_count=at + len(batch), token_id=batch[-1])))
    out.append(dict(id="cmpl-test", model="ek", choices=[],
                    tensorfold_stream=dict(version=1, token_count=len(ids), token_id=ids[-1] if ids else None),
                    usage=dict(completion_tokens=len(ids), prompt_tokens=2, prompt_tokens_details=dict(cached_tokens=0)),
                    tensorfold=dict(token_ids=ids, token_sha256=ek_prompts.digest(ids)),
                    speculative=dict(rounds=2, accepted=2, drafted=3)))
    return out


def lines(fs):
    return ["data: " + json.dumps(f) for f in fs] + ["data: [DONE]"]


def sample(**kw):
    ids = list(range(10, 16))
    r = dict(cell="gate", label="solo-plain", batch=1, context=4096, sampler="greedy", draft="off", stream=0,
             prompt="json-4096", expected_tokens=6, prompt_sha256=ek_prompts.digest([1, 2]), request_id="cmpl-test",
             model="ek", sent=9, finished=12, done=True, error=None, token_ids=ids, final_token_ids=ids[:],
             final_ids_match=True, batches=[[10, 0, 3], [11, 3, 3]], anchors=[[1, 3, 12], [1, 6, 15], [1, 6, 15]],
             stream_version=1, runtime=dict(token_sha256=ek_prompts.digest(ids)),
             usage=dict(completion_tokens=6, prompt_tokens=2, prompt_tokens_details=dict(cached_tokens=0)),
             speculative=dict(accepted=2, drafted=3, rounds=2), probe="json-4096:greedy", role="probe", cell_id="c0")
    r.update(kw)
    return r


def write_run(root, rows, manifest=None):
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if manifest is not None:
        (root / "campaign.json").write_text(json.dumps(manifest))


def manifest_for(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["cell_id"], []).append(r)
    cells = []
    for cid, rs in groups.items():
        first = rs[0]
        cells.append(dict(id=cid, server="test", mode=first["cell"], status="complete", exit_code=0,
                          label=first["label"], batch=first["batch"], context=first["context"],
                          sampler=first["sampler"], draft=first["draft"], model="ek",
                          expected=[{k: copy.deepcopy(r[k]) for k in ("probe", "stream", "prompt", "sampler", "role",
                                                                    "expected_tokens", "prompt_sha256", "model")} for r in rs]))
    return dict(schema=2, status="finished", model="ek", servers=[dict(name="test", status="ready", exit_code=None, startup_bytes=0)],
                cells=cells, mandatory_checks=[p[2] for p in ek_parse.PAIRS] + ["resumed == fresh"])


def complete_campaign():
    from ek_campaign import make_manifest
    import subprocess
    names = [f"{kind}-{ctx}" for kind in ["json", "code", "prose", "recall"] for ctx in [4096, 32768]]
    doc = dict(schema=1, generate=6, prompts={n: dict(ids=[1, 2]) for n in [*names, "tool", "admit-16384"]})
    plan = subprocess.check_output(["bash", str(BOXQ / "ek_matrix.sh"), "--model", "m", "--out", "o", "--batches", "1,4",
                                    "--contexts", "4096", "--long", "4096", "--plan"], text=True)
    manifest = make_manifest(plan, doc)
    manifest["status"] = "finished"
    rows = []
    for server in manifest["servers"]:
        server.update(status="ready", startup_bytes=0)
    for c in manifest["cells"]:
        c.update(status="complete", exit_code=0)
        for expected in c["expected"]:
            n = expected["expected_tokens"]
            ids, cut = [10] * n, n // 2
            r = sample(cell_id=c["id"], cell=c["mode"], label=c["label"], batch=c["batch"], context=c["context"],
                       draft=c["draft"], **expected)
            r.update(token_ids=ids, final_token_ids=ids[:], batches=[[10, 0, cut], [11, cut, n - cut]],
                     anchors=[[1, cut, 10], [1, n, 10]], runtime=dict(token_sha256=ek_prompts.digest(ids)),
                     usage=dict(completion_tokens=n, prompt_tokens=2, prompt_tokens_details=dict(cached_tokens=0)))
            if r["role"] == "resumed":
                r.update(resumed_from=f"json-{c['context']}", original_expected_tokens=6, resume_offset=3, peer_count=1)
                r["usage"]["prompt_tokens_details"]["cached_tokens"] = 3
            rows.append(r)
    return rows, manifest
