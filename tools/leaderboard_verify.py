#!/usr/bin/env python3
"""Verify Ed25519-signed TensorFold benchmark receipts against an allowlist of trusted public keys."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

SCHEMA_VERSION = 1
DOMAIN_TAG = b"tensorfold-leaderboard-receipt-v1\n"
REQUIRED_STR_FIELDS = ("model", "checkpoint_sha256", "hardware", "backend", "engine_commit", "key_id")
REQUIRED_PARITY_FIELDS = (
    "plain_digest",
    "drafted_digest",
    "fresh_digest",
    "resumed_digest",
    "solo_digest",
    "concurrent_digest",
)


def canonical_payload(receipt: dict) -> bytes:
    """Serialize the signed payload deterministically (sorted keys, compact ASCII JSON, domain prefix)."""
    body = {k: v for k, v in receipt.items() if k != "signature_b64"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return DOMAIN_TAG + encoded


def load_trusted_keys(path: Path) -> dict[str, str]:
    """Load an allowlist mapping key_id -> Ed25519 public key PEM from a JSON file or directory of .pem files."""
    if path.is_dir():
        keys: dict[str, str] = {}
        for pem in sorted(path.glob("*.pem")):
            keys[pem.stem] = pem.read_text(encoding="utf-8")
        return keys
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip() for k, v in data.items()):
        raise ValueError("trusted keys JSON must be an object mapping non-empty key_id strings to PEM strings")
    return data


def openssl_supports_ed25519() -> bool:
    """Return True when system OpenSSL supports raw Ed25519 pkeyutl signing/verification (OpenSSL 3+)."""
    try:
        res = subprocess.run(["openssl", "version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except OSError:
        return False
    out = res.stdout.decode("utf-8", errors="replace")
    return res.returncode == 0 and not out.startswith("LibreSSL")


def verify_ed25519(public_key_pem: str, message: bytes, signature_b64: str) -> tuple[bool, str]:
    """Verify a raw Ed25519 signature via system OpenSSL; always fails closed."""
    if not openssl_supports_ed25519():
        return False, "system openssl lacks Ed25519 -rawin support (OpenSSL 3+ required)"
    try:
        sig_bytes = base64.b64decode(signature_b64, validate=True)
    except Exception:
        return False, "invalid base64 signature"
    if len(sig_bytes) != 64:
        return False, "invalid Ed25519 signature length"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pub_path = tmp / "pub.pem"
        msg_path = tmp / "msg.bin"
        sig_path = tmp / "sig.bin"
        pub_path.write_text(public_key_pem, encoding="utf-8")
        msg_path.write_bytes(message)
        sig_path.write_bytes(sig_bytes)
        res = subprocess.run(
            [
                "openssl", "pkeyutl", "-verify",
                "-pubin", "-inkey", str(pub_path),
                "-rawin", "-in", str(msg_path),
                "-sigfile", str(sig_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return (True, "") if res.returncode == 0 else (False, "ed25519 signature verification failed")


def sign_ed25519(private_key_pem: str, message: bytes) -> str:
    """Sign a canonical receipt payload with an Ed25519 private key via system OpenSSL."""
    if not openssl_supports_ed25519():
        raise RuntimeError("system openssl lacks Ed25519 -rawin support (OpenSSL 3+ required)")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        priv_path = tmp / "priv.pem"
        msg_path = tmp / "msg.bin"
        sig_path = tmp / "sig.bin"
        priv_path.write_text(private_key_pem, encoding="utf-8")
        msg_path.write_bytes(message)
        subprocess.run(
            [
                "openssl", "pkeyutl", "-sign",
                "-inkey", str(priv_path),
                "-rawin", "-in", str(msg_path),
                "-out", str(sig_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return base64.b64encode(sig_path.read_bytes()).decode("ascii")


def _finite_number(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) and f >= 0.0 else None


def verify_receipt(
    receipt: object,
    trusted_keys: dict[str, str],
    *,
    require_exact: bool = True,
    max_kl_micro: int = 0,
) -> tuple[bool, str]:
    """Validate schema, trusted-key Ed25519 signature, and reported parity digests without crashing."""
    if not isinstance(receipt, dict):
        return False, "receipt must be a JSON object"
    if isinstance(receipt.get("schema"), bool) or receipt.get("schema") != SCHEMA_VERSION:
        return False, f"unsupported schema: {receipt.get('schema')}"
    for key in REQUIRED_STR_FIELDS:
        val = receipt.get(key)
        if not isinstance(val, str) or not val.strip():
            return False, f"missing or invalid string field: {key}"
    if _finite_number(receipt.get("decode_tps")) is None:
        return False, "missing or non-finite numeric field: decode_tps"
    if _finite_number(receipt.get("ttft_ms")) is None:
        return False, "missing or non-finite numeric field: ttft_ms"

    key_id = receipt["key_id"]
    trusted_pem = trusted_keys.get(key_id)
    if trusted_pem is None:
        return False, f"untrusted key_id: {key_id}"

    sig = receipt.get("signature_b64")
    if not isinstance(sig, str) or not sig:
        return False, "missing signature_b64"

    try:
        msg = canonical_payload(receipt)
    except (TypeError, ValueError) as exc:
        return False, f"non-canonical receipt payload: {exc}"
    sig_ok, sig_err = verify_ed25519(trusted_pem, msg, sig)
    if not sig_ok:
        return False, sig_err

    parity = receipt.get("parity")
    if not isinstance(parity, dict):
        return False, "missing or non-object field: parity"
    if require_exact:
        for field in REQUIRED_PARITY_FIELDS:
            val = parity.get(field)
            if not isinstance(val, str) or not val.strip():
                return False, f"missing or invalid parity digest: {field}"
        if parity["drafted_digest"] != parity["plain_digest"]:
            return False, "reported parity mismatch: drafted_digest != plain_digest"
        if parity["resumed_digest"] != parity["fresh_digest"]:
            return False, "reported parity mismatch: resumed_digest != fresh_digest"
        if parity["concurrent_digest"] != parity["solo_digest"]:
            return False, "reported parity mismatch: concurrent_digest != solo_digest"

    raw_kl = parity.get("paired_kl_micro", 0)
    if isinstance(raw_kl, bool) or not isinstance(raw_kl, int) or raw_kl < 0:
        return False, "invalid paired_kl_micro (must be a non-negative integer)"
    if raw_kl > max_kl_micro:
        return False, f"paired_kl_micro {raw_kl} exceeds limit {max_kl_micro}"
    return True, hashlib.sha256(msg).hexdigest()[:16]


def escape_md(value: object) -> str:
    """Escape Markdown special characters and flatten newlines so untrusted text cannot break tables."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    for ch in ("\\", "|", "`", "*", "_", "[", "]", "<", ">"):
        text = text.replace(ch, "\\" + ch)
    return text


def render_markdown(rows: list[dict], *, reverified: bool = False) -> str:
    """Render verified receipts sorted by decode throughput descending with escaped cells."""
    ordered = sorted(rows, key=lambda r: float(r["decode_tps"]), reverse=True)
    parity_label = "Re-verified Locally" if reverified else "Self-Reported (Digests Match)"
    lines = [
        "| Model | Hardware | Backend | Decode (tok/s) | TTFT (ms) | Parity Status | Signer | Receipt Hash |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in ordered:
        lines.append(
            f"| {escape_md(row['model'])} | {escape_md(row['hardware'])} | {escape_md(row['backend'])} | "
            f"{float(row['decode_tps']):.1f} | {float(row['ttft_ms']):.1f} | "
            f"{parity_label} | {escape_md(row['key_id'])} | {escape_md(row['receipt_id'])} |"
        )
    return "\n".join(lines) + "\n"


def verify_file(
    path: Path,
    trusted_keys: dict[str, str],
    *,
    require_exact: bool = True,
    max_kl_micro: int = 0,
) -> tuple[bool, dict | str]:
    """Read and verify one receipt file, returning (False, reason) on any parse or I/O error."""
    try:
        raw = path.read_text(encoding="utf-8")
        def _reject_const(tok: str) -> None:
            raise ValueError(f"non-standard JSON constant: {tok}")

        data = json.loads(raw, parse_constant=_reject_const)
    except Exception as exc:
        return False, f"malformed receipt JSON ({exc})"
    ok, info = verify_receipt(data, trusted_keys, require_exact=require_exact, max_kl_micro=max_kl_micro)
    if not ok:
        return False, info
    entry = dict(data)
    entry["receipt_id"] = info
    return True, entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify TensorFold Ed25519 benchmark receipts against a trusted key allowlist.")
    parser.add_argument("receipts", nargs="+", help="Receipt JSON files or directories")
    parser.add_argument("--trusted-keys", required=True, help="JSON map or directory of trusted Ed25519 public key PEMs")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown leaderboard table")
    parser.add_argument("--json-out", action="store_true", help="Emit verified JSON list")
    parser.add_argument("--reverified", action="store_true", help="Label rows as locally re-verified (only when re-run by us)")
    args = parser.parse_args(argv)

    try:
        trusted_keys = load_trusted_keys(Path(args.trusted_keys))
    except Exception as exc:
        print(f"ERROR loading trusted keys: {exc}", file=sys.stderr)
        return 2
    if not trusted_keys:
        print("ERROR: trusted key allowlist is empty", file=sys.stderr)
        return 2

    files: list[Path] = []
    for item in args.receipts:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        else:
            files.append(p)

    if not files:
        print("ERROR: no receipt JSON files found", file=sys.stderr)
        return 2

    verified: list[dict] = []
    failures = 0
    for path in files:
        ok, res = verify_file(path, trusted_keys)
        if ok and any(v["receipt_id"] == res["receipt_id"] for v in verified):
            print(f"SKIP {path}: duplicate of receipt {res['receipt_id']}", file=sys.stderr)
        elif ok:
            verified.append(res)  # type: ignore[arg-type]
        else:
            failures += 1
            print(f"REJECT {path}: {res}", file=sys.stderr)

    if args.json_out:
        print(json.dumps(verified, indent=2))
    else:
        print(render_markdown(verified, reverified=args.reverified))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
