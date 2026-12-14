"""Deterministic wire and campaign evidence for EK host regressions."""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

BOXQ = Path(__file__).resolve().parents[1] / "boxq"
sys.path.insert(0, str(BOXQ))
import ek_cells
import ek_parse
import ek_prompts
from ek_campaign import make_manifest, plan_comparisons

HEAD = "0123456789abcdef0123456789abcdef01234567"
# ek_matrix.sh --model m --out o --batches 1,4 --contexts 4096 --long 4096 --plan (test_bench_ek_matrix keeps it current)
PLAN = (Path(__file__).resolve().parent / "fixtures" / "ek-plan.txt").read_text()


def posix_bash():
    """A bash that runs ek_matrix.sh on this checkout's paths, or None. On Windows a bare "bash" resolves to the WSL
    launcher (System32 before PATH, or a WindowsApps alias), which runs another OS; use Git Bash, on PATH or beside git."""
    if os.name != "nt":
        return shutil.which("bash")
    folders = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    git = shutil.which("git")
    folders += [str(p / "bin") for p in Path(git).parents][:3] if git else []
    windows = os.path.normcase(os.environ.get("SYSTEMROOT", "C:\\Windows")).rstrip("\\") + "\\"
    for folder in folders:
        bash = os.path.join(folder, "bash.exe")
        where = os.path.normcase(os.path.abspath(bash))
        if not where.startswith(windows) and "\\windowsapps\\" not in where and os.path.isfile(bash):
            return bash
    return None


BASH = posix_bash()


def hermetic_env(stubs, **pinned):
    """The host environment minus everything the EK harness reads (EK_*, CUDA_*, TENSORFOLD_*), the stub folder first on
    PATH, and one pinned device and engine head, so a campaign test runs alike on a Mac, a GPU-less box and a GPU box."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EK_", "CUDA_", "TENSORFOLD_"))}
    env.update(PATH=str(stubs) + os.pathsep + os.environ.get("PATH", ""), EK_GPU="0", CUDA_VISIBLE_DEVICES="0", EK_HEAD=HEAD)
    return dict(env, **pinned)
PROMPTS = dict(schema=1, generate=6, prompts={n: dict(ids=[1, 2], sha256=ek_prompts.digest([1, 2])) for n in
               [f"{k}-{c}" for k in ("json", "code", "prose", "recall") for c in (4096, 32768)] + ["tool", "admit-16384"]})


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
    if manifest is not None:  # with the run's receipts: engine head, binary, device, prompts and one index line per cell
        (root / "campaign.json").write_text(json.dumps(manifest))
        if manifest.get("intended_plan") is not None:  # ek_run writes the plan text first, then builds the campaign
            (root / "plan.txt").write_text(manifest["intended_plan"] + "\n")
        (root / "meta.json").write_text(json.dumps(dict(head=HEAD, binary_sha256="b" * 64, device="0")))
        (root / "prompts.json").write_text(json.dumps(PROMPTS))
        (root / "prompts.sha256").write_text(hashlib.sha256((root / "prompts.json").read_bytes()).hexdigest() + "\n")
        (root / "index.tsv").write_text("".join(f"{c['label']}\t{c['server']}\t0\t0\t0\t0\t{c['batch']}\t{c['context']}\t{c['id']}\n"
                                                for c in manifest["cells"]))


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
                cells=cells, comparisons=plan_comparisons(cells))


def complete_campaign():
    manifest = make_manifest(PLAN, PROMPTS, 4096)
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
                r.update(peer_count=1, prompt_sha256=ek_prompts.digest([1, 2] + [10] * 3))
                r["usage"]["prompt_tokens_details"]["cached_tokens"] = 3
            rows.append(r)
    return rows, manifest
