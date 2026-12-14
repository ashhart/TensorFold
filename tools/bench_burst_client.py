import hashlib
import http.client
import json
import socket
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request_body(item, rows):
    catalog = "".join(f"Item {j} contains {13*j+7} units.\n" for j in range(rows))
    system = "Use this inventory to answer. Give just the item number.\n" + catalog
    return dict(model="burst", messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": f"Which item contains {13*item+7} units?"},
    ], max_tokens=16, temperature=0, stream=True, return_token_ids=True,
        stream_options=dict(tensorfold_token_stream_version=1, include_usage=True))


class LocalHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def exchange(path, endpoint, body=None, receive=json.load, timeout=180):
    conn = LocalHTTP(path, timeout)
    try:
        conn.request("GET" if body is None else "POST", endpoint, body,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{endpoint} returned {response.status}")
            return receive(response)
    finally:
        conn.close()


def parse(stream, start):
    ids, parts = [], []
    finish = usage = first = None
    for line in stream:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        event = json.loads(line[6:])
        if "error" in event:
            raise ValueError("Stream failed")
        if event.get("object") == "tensorfold.token.chunk":
            if event["version"] != 1 or event["offset"] != len(ids):
                raise ValueError("Discontinuous committed stream")
            ids.extend(event["token_ids"])
            if first is None and ids:
                first = time.monotonic() - start
        for c in event.get("choices", []):
            parts.append(c.get("delta", {}).get("content") or "")
            finish = c.get("finish_reason") or finish
        usage = event.get("usage") or usage
    else:
        raise ValueError("No completion boundary")
    if not finish or first is None or not usage or len(ids) != usage["completion_tokens"]:
        raise ValueError("Incomplete receipt")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if not 0 <= cached <= usage["prompt_tokens"]:
        raise ValueError("Invalid reused length")
    return dict(first=first, ids=ids, finish=finish, usage=usage, text="".join(parts))


def measure(path, item, rows, barrier):
    body = json.dumps(request_body(item, rows)).encode()
    barrier.wait(timeout=20)
    start = time.monotonic()
    result = exchange(path, "/v1/chat/completions", body, lambda r: parse(r, start))
    elapsed = time.monotonic() - start
    text = result.pop("text")
    return dict(item=item, request_sha=digest(body), correct=text.strip() == str(item),
                reply_sha=digest(text.encode()), seconds=elapsed, **result)


def preload(path, item, rows):
    payload = request_body(item, rows)
    del payload["stream_options"]
    payload["stream"] = False
    body = json.dumps(payload).encode()
    start = time.monotonic()
    state = exchange(path, "/v1/imprint/resume", body)
    if state["ram_tokens"] or not state["disk_tokens"]:
        raise ValueError("Expected a disk-only prefix before preloading")
    loaded = exchange(path, "/v1/imprint/load", body)
    if loaded["loaded_tokens"] != state["disk_tokens"]:
        raise ValueError("Preload fell short of the offered prefix")
    return dict(seconds=time.monotonic()-start, tokens=loaded["loaded_tokens"], disk_bytes=state["disk_bytes"])
