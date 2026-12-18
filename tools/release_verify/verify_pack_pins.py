"""Verify explicit Hub pins and release checksum/attestation metadata with the standard library."""

import argparse
import base64
import binascii
import hashlib
import http.client
import json
from pathlib import Path
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request


MAX_JSON_BYTES = 4 * 1024 * 1024
CANONICAL_REPO = "ashhart/TensorFold"
REPO_URI = "https://github.com/" + CANONICAL_REPO
PAYLOAD_TYPE = "application/vnd.in-toto+json"
STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://slsa.dev/provenance/v1"


class VerificationError(ValueError):
    """An input cannot establish the required integrity or metadata constraints."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def object_value(value, label):
    require(isinstance(value, dict), label + " must be an object")
    return value


def nonempty_list(value, label):
    require(isinstance(value, list) and bool(value), label + " must be a non-empty list")
    return value


def hex_value(value, length, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{%d}" % length, value),
            label + " must be %d hex characters" % length)
    return value.lower()


def byte_length(value):
    require(type(value) is int and value >= 0, "size must be a non-negative integer")
    return value


def filename(value, flat=False):
    require(isinstance(value, str) and 0 < len(value) <= 1024, "invalid filename")
    parts = value.split("/")
    require(not flat or len(parts) == 1, "asset names must be basenames")
    require(all(part not in ("", ".", "..") and len(part) <= 255
                and re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts), "invalid filename")
    return value


def repo_id(value):
    require(isinstance(value, str) and len(value) <= 193, "invalid repository ID")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value)
            and ".." not in value and "--" not in value, "invalid repository ID")
    return value


def hf_url(value):
    require(isinstance(value, str) and value.isascii()
            and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
            and "\\" not in value and "#" not in value, "Hub URL refused")
    try:
        parsed = urllib.parse.urlsplit(value)
    except ValueError:
        raise VerificationError("Hub URL refused") from None
    require(parsed.scheme == "https" and parsed.netloc == "huggingface.co"
            and not parsed.fragment, "Hub URL must use HTTPS and exactly huggingface.co")
    return value


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse_json(data):
    require(len(data) <= MAX_JSON_BYTES, "JSON exceeds size limit")
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        value = json.loads(text, object_pairs_hook=unique_object,
                           parse_constant=lambda _: require(False, "non-finite JSON number"))
        stack = [(value, 0)]
        while stack:
            node, depth = stack.pop()
            require(depth <= 64, "JSON nesting exceeds limit")
            children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
            stack.extend((child, depth + 1) for child in children)
        return value
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise VerificationError("invalid JSON: " + (str(exc) if isinstance(exc, VerificationError)
                                                   else "decode failure")) from None


def read_bytes(path):
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_JSON_BYTES + 1)
        require(len(data) <= MAX_JSON_BYTES, "input exceeds size limit")
        return data
    except (OSError, ValueError) as exc:
        if isinstance(exc, VerificationError):
            raise
        raise VerificationError("cannot read input") from None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise VerificationError("Hub redirect refused")


def fetch_snapshot(pin):
    repo = repo_id(pin["repo_id"])
    revision = hex_value(pin["revision"], 40, "revision")
    url = hf_url("https://huggingface.co/api/models/" + repo + "/revision/" + revision + "?blobs=true")
    request = urllib.request.Request(url, headers={"Accept": "application/json",
                                     "Accept-Encoding": "identity", "User-Agent": "pack-pin-verifier/1"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect(),
                                        urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    try:
        with opener.open(request, timeout=15) as response:
            require(response.status == 200 and response.geturl() == url, "unexpected Hub response")
            require(response.headers.get_content_type() == "application/json", "Hub response is not JSON")
            require(response.headers.get("Content-Encoding", "identity") == "identity",
                    "encoded Hub response refused")
            length = response.headers.get("Content-Length")
            if length is not None:
                require(length.isascii() and length.isdecimal() and int(length) <= MAX_JSON_BYTES,
                        "Hub response exceeds size limit or has invalid length")
            data = response.read(MAX_JSON_BYTES + 1)
            require(length is None or len(data) == int(length), "Hub response length mismatch")
        return parse_json(data)
    except (OSError, urllib.error.URLError, ValueError, http.client.HTTPException) as exc:
        if isinstance(exc, VerificationError):
            raise
        raise VerificationError("Hub request failed; revision may be missing or inaccessible") from None


def parse_manifest(data):
    if isinstance(data, dict):
        require(set(data) == {"pins"}, "manifest must contain only pins")
        data = data["pins"]
    pins = []
    seen = set()
    for raw in nonempty_list(data, "pins"):
        raw = object_value(raw, "pin")
        require({"repo_id", "revision", "files"} <= set(raw) <= {"repo_id", "revision", "files", "url"},
                "pin requires repo_id, revision and files; unknown fields refused")
        repo = repo_id(raw["repo_id"])
        revision = hex_value(raw["revision"], 40, "revision")
        if "url" in raw:
            require(hf_url(raw["url"]) == "https://huggingface.co/" + repo, "pin URL differs from repository")
        require((repo, revision) not in seen, "duplicate pin")
        seen.add((repo, revision))
        files = {}
        for entry in nonempty_list(raw["files"], "files"):
            entry = object_value(entry, "file")
            require(set(entry) == {"filename", "size", "sha256"}, "file requires filename, size and sha256")
            name = filename(entry["filename"])
            require(name not in files, "duplicate manifest filename")
            files[name] = {"size": byte_length(entry["size"]),
                           "sha256": hex_value(entry["sha256"], 64, "SHA-256")}
        pins.append({"repo_id": repo, "revision": revision, "files": files})
    return sorted(pins, key=lambda pin: (pin["repo_id"], pin["revision"]))


def snapshot_catalog(data):
    data = object_value(data, "snapshot catalog")
    if "snapshots" in data:
        require(set(data) == {"snapshots"}, "catalog must contain only snapshots")
        snapshots = nonempty_list(data["snapshots"], "snapshots")
    else:
        snapshots = [data]
    result = {}
    for snapshot in snapshots:
        snapshot = object_value(snapshot, "snapshot")
        repo = repo_id(snapshot.get("id"))
        revision = hex_value(snapshot.get("sha"), 40, "snapshot revision")
        require((repo, revision) not in result, "duplicate snapshot")
        result[(repo, revision)] = snapshot
    return result


def verify_snapshot(pin, snapshot):
    snapshot = object_value(snapshot, "snapshot")
    require(snapshot.get("id") == pin["repo_id"], "snapshot repository mismatch")
    require(hex_value(snapshot.get("sha"), 40, "snapshot revision") == pin["revision"],
            "snapshot revision mismatch")
    observed = {}
    for entry in nonempty_list(snapshot.get("siblings"), "snapshot siblings"):
        entry = object_value(entry, "snapshot file")
        name = filename(entry.get("rfilename"))
        require(name not in observed, "duplicate snapshot filename")
        observed[name] = entry
    for name, expected in sorted(pin["files"].items()):
        require(name in observed, "missing file: " + name)
        entry = observed[name]
        require(byte_length(entry.get("size")) == expected["size"], "file size mismatch: " + name)
        lfs = object_value(entry.get("lfs"), "file SHA-256 metadata")
        require(byte_length(lfs.get("size")) == expected["size"], "LFS size mismatch: " + name)
        digest = hex_value(lfs.get("sha256"), 64, "file SHA-256")
        require(digest == expected["sha256"], "file SHA-256 mismatch: " + name)
    return "%d file pins match Hub metadata" % len(pin["files"])


def parse_checksums(data):
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeError:
        raise VerificationError("checksums must be ASCII") from None
    require(bool(lines), "empty checksum list")
    result = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *]([^\s]+)", line)
        require(match is not None, "invalid SHA256SUMS line")
        digest, name = match.groups()
        name = filename(name, flat=True)
        require(name not in result, "duplicate checksum asset")
        result[name] = digest.lower()
    return result


def decode_base64(value, label):
    require(isinstance(value, str) and bool(value) and len(value) <= MAX_JSON_BYTES, "invalid " + label)
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise VerificationError("invalid " + label) from None
    require(bool(decoded) and base64.b64encode(decoded).decode("ascii") == value, "invalid " + label)
    return decoded


def workflow_uri(value):
    require(isinstance(value, str) and re.fullmatch(
        re.escape(REPO_URI) + r"/\.github/workflows/[A-Za-z0-9_.-]+\.ya?ml@refs/(heads|tags)/[A-Za-z0-9_./-]+",
        value) is not None, "builder workflow URI must identify the canonical repository")
    return value


def verify_attestation(envelope, checksums):
    envelope = object_value(envelope, "attestation envelope")
    require(set(envelope) == {"payloadType", "payload", "signatures"}, "unexpected envelope fields")
    require(envelope["payloadType"] == PAYLOAD_TYPE, "unexpected attestation payload type")
    for signature in nonempty_list(envelope["signatures"], "signatures"):
        signature = object_value(signature, "signature")
        require({"sig"} <= set(signature) <= {"sig", "keyid"}, "unexpected signature fields")
        require(isinstance(signature.get("keyid", ""), str), "invalid signature key ID")
        decode_base64(signature["sig"], "signature encoding")
    statement = object_value(parse_json(decode_base64(envelope["payload"], "payload encoding")), "statement")
    require(set(statement) == {"_type", "subject", "predicateType", "predicate"}, "unexpected statement fields")
    require(statement["_type"] == STATEMENT_TYPE and statement["predicateType"] == PREDICATE_TYPE,
            "unexpected provenance statement type")
    subjects = {}
    for subject in nonempty_list(statement["subject"], "subjects"):
        subject = object_value(subject, "subject")
        require(set(subject) == {"name", "digest"}, "unexpected subject fields")
        name = filename(subject["name"], flat=True)
        require(name not in subjects, "duplicate attestation subject")
        digest = object_value(subject["digest"], "subject digest")
        require(set(digest) == {"sha256"}, "subject requires only SHA-256")
        subjects[name] = hex_value(digest["sha256"], 64, "subject SHA-256")
    require(subjects == checksums, "attestation subjects differ from checksum assets or digests")
    predicate = object_value(statement["predicate"], "predicate")
    require(set(predicate) == {"buildDefinition", "runDetails"}, "unexpected predicate fields")
    definition = object_value(predicate["buildDefinition"], "build definition")
    require(set(definition) == {"buildType", "externalParameters"}, "unexpected build definition fields")
    require(definition["buildType"] == "https://actions.github.io/buildtypes/workflow/v1",
            "unexpected build type")
    parameters = object_value(definition["externalParameters"], "external parameters")
    require(set(parameters) == {"workflow"}, "unexpected external parameters")
    workflow = object_value(parameters["workflow"], "workflow")
    require(set(workflow) == {"repository", "path", "ref"}, "unexpected workflow fields")
    require(workflow["repository"] == REPO_URI, "provenance repository mismatch")
    require(isinstance(workflow["path"], str) and isinstance(workflow["ref"], str), "invalid workflow")
    uri = workflow_uri(REPO_URI + "/" + workflow["path"] + "@" + workflow["ref"])
    run = object_value(predicate["runDetails"], "run details")
    require(set(run) == {"builder"}, "unexpected run details fields")
    builder = object_value(run["builder"], "builder")
    require(set(builder) == {"id"} and builder["id"] == uri, "builder workflow URI mismatch")
    return uri


def asset_digest(path):
    require(not path.is_symlink() and path.is_file(), "asset missing or not a regular file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_release(artifacts, checksum_path, attestation_path):
    checksums = parse_checksums(read_bytes(checksum_path))
    root = Path(artifacts)
    require(not root.is_symlink() and root.is_dir(), "artifact directory missing or invalid")
    children = list(root.iterdir())
    require({child.name for child in children} == set(checksums), "missing or extra release assets")
    for name, digest in sorted(checksums.items()):
        require(asset_digest(root / name) == digest, "release asset SHA-256 mismatch: " + name)
    uri = verify_attestation(parse_json(read_bytes(attestation_path)), checksums)
    return "%d assets match; signed metadata consistent; signature authentication not performed; %s" % (
        len(checksums), uri)


def check_result(kind, target, action):
    try:
        return {"kind": kind, "target": target, "status": "pass", "detail": action()}
    except (VerificationError, OSError) as exc:
        detail = str(exc) if isinstance(exc, VerificationError) else "cannot read release assets"
        return {"kind": kind, "target": target, "status": "fail", "detail": detail}


def run_checks(args):
    checks = []
    if args.manifest:
        pins = parse_manifest(parse_json(read_bytes(args.manifest)))
        catalog = snapshot_catalog(parse_json(read_bytes(args.snapshot_json))) if args.snapshot_json else None
        if catalog is not None:
            expected = {(pin["repo_id"], pin["revision"]) for pin in pins}
            require(not set(catalog) - expected, "catalog contains unexpected repository or drifted revision")
        for pin in pins:
            def action(pin=pin):
                if catalog is None:
                    snapshot = fetch_snapshot(pin)
                else:
                    key = (pin["repo_id"], pin["revision"])
                    require(key in catalog, "snapshot revision missing")
                    snapshot = catalog[key]
                return verify_snapshot(pin, snapshot)
            checks.append(check_result("pin", pin["repo_id"] + "@" + pin["revision"], action))
    if args.artifacts:
        checks.append(check_result("release_metadata", CANONICAL_REPO,
                                   lambda: verify_release(args.artifacts, args.checksums, args.attestation)))
    return {"schema_version": 1, "ok": all(check["status"] == "pass" for check in checks), "checks": checks}


def render_report(report, as_json=False):
    if as_json:
        return json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    rows = [("CHECK", "RESULT", "TARGET", "DETAIL")]
    rows.extend((row["kind"], row["status"].upper(), row["target"], row["detail"]) for row in report["checks"])
    widths = [max(len(row[index]) for row in rows) for index in range(3)]
    return "\n".join("  ".join(row[index].ljust(widths[index]) for index in range(3))
                     + "  " + row[3] for row in rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="verify_pack_pins.py", description=__doc__)
    parser.add_argument("--manifest", help="explicit pin manifest or JSON recipe list")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot-json", help="saved Hub model response or snapshot catalog")
    source.add_argument("--online", action="store_true", help="anonymous read-only HTTPS Hub requests")
    parser.add_argument("--artifacts", help="directory containing exactly the checksum assets")
    parser.add_argument("--checksums", help="SHA256SUMS file outside the artifact directory")
    parser.add_argument("--attestation", help="DSSE metadata envelope outside the artifact directory")
    parser.add_argument("--json", action="store_true", help="emit a deterministic JSON report")
    args = parser.parse_args(argv)
    if bool(args.manifest) != bool(args.snapshot_json or args.online):
        parser.error("--manifest requires exactly one of --snapshot-json or --online, and conversely")
    if any((args.artifacts, args.checksums, args.attestation)) and not all(
            (args.artifacts, args.checksums, args.attestation)):
        parser.error("release checks require --artifacts, --checksums and --attestation together")
    if not args.manifest and not args.artifacts:
        parser.error("provide pin inputs or release inputs")
    try:
        report = run_checks(args)
    except (VerificationError, OSError) as exc:
        detail = str(exc) if isinstance(exc, VerificationError) else "cannot read inputs"
        report = {"schema_version": 1, "ok": False, "checks": [
            {"kind": "input", "target": "inputs", "status": "fail", "detail": detail}]}
    print(render_report(report, args.json), end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
