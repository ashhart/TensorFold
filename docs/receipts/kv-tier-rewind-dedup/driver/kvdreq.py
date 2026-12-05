"""w5req.py - one request with the tier's own resume oracle, its token ids and its timings.

  w5req.py PORT MSGS OUTBASE MAXTOK [HISTOUT|-] [probe-only]

Writes OUTBASE.json (the whole record), OUTBASE.ids (the reply's token ids), OUTBASE.txt (the reply text),
and with HISTOUT the messages plus the assistant reply (the conversation's next history).
Prints one line of measured fact.

The probe is POST /v1/imprint/resume with the identical body: the engine's own answer for where the next
request would resume (none, ram, disk), from how many tokens, and how many bytes it would read.
"""
import hashlib, json, sys, time, urllib.error, urllib.request


def send(port, path, body, timeout=1800):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path), json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), time.time() - t0, None
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, "HTTP %d %s" % (e.code, e.read().decode("utf-8", "replace")[:400])
    except Exception as e:
        return None, time.time() - t0, "%s: %s" % (type(e).__name__, e)


def main(argv):
    port, msgs_path, out, maxt = argv[1], argv[2], argv[3], int(argv[4])
    hist_out = argv[5] if len(argv) > 5 else "-"
    probe_only = len(argv) > 6 and argv[6] == "probe-only"
    msgs = json.load(open(msgs_path))["messages"]
    body = {"messages": msgs, "max_tokens": maxt, "temperature": 0, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True}
    probe, _, perr = send(port, "/v1/imprint/resume", body, timeout=1800)
    if perr:
        if "404" in perr or "501" in perr:
            probe = {"resume_from": "off", "error": perr}
        else:
            print("PROBE-ERROR", perr)
            return 3
    open(out + ".probe.json", "w").write(json.dumps(probe))
    if probe_only:
        print("PROBE prompt_tokens", probe.get("tokens"), "resume_from", probe.get("resume_from"),
              "disk_tokens", probe.get("disk_tokens"), "disk_bytes", probe.get("disk_bytes"),
              "ram_tokens", probe.get("ram_tokens"), "wait_seconds", probe.get("wait_seconds"))
        return 0
    r, wall, err = send(port, "/v1/chat/completions", body)
    if err:
        print("HTTP-ERROR", err, "after", round(wall, 3))
        return 3
    tf = r.get("tensorfold") or {}
    ids = tf.get("token_ids") or []
    text = r["choices"][0]["message"].get("content") or ""
    rec = {"prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"],
           "ttft": tf.get("time_to_first_token"), "prefill": tf.get("prefill_seconds"), "wall": wall,
           "ids": ids, "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16],
           "text": text, "probe": probe, "finish_reason": r["choices"][0].get("finish_reason")}
    open(out + ".json", "w").write(json.dumps(rec))
    open(out + ".ids", "w").write(json.dumps(ids))
    open(out + ".txt", "w").write(text)
    if hist_out != "-":
        m = json.load(open(msgs_path))
        m["messages"] = list(m["messages"]) + [{"role": "assistant", "content": text}]
        m["reply"] = {"prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"]}
        json.dump(m, open(hist_out, "w"))
    print("REQ prompt_tokens", rec["prompt_tokens"], "completion_tokens", rec["completion_tokens"],
          "ttft", round(rec["ttft"] or 0, 4), "prefill_seconds", round(rec["prefill"] or 0, 4),
          "wall", round(wall, 3), "ids", len(ids), "ids_sha16", rec["ids_sha256"],
          "finish", rec["finish_reason"],
          "probe_from", probe.get("resume_from"), "disk_tokens", probe.get("disk_tokens"),
          "disk_bytes", probe.get("disk_bytes"), "ram_tokens", probe.get("ram_tokens"),
          "wait", probe.get("wait_seconds"), "text", json.dumps(text[:70]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
