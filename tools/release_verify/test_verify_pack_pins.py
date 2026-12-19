"""Deterministic integrity and refusal tests; every test blocks socket creation."""

import base64
import contextlib
import copy
from email.message import Message
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest import mock
import urllib.error


SPEC = importlib.util.spec_from_file_location("pack_pin_verifier", Path(__file__).with_name("verify_pack_pins.py"))
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)
REVISION = "a" * 40
DIGEST = hashlib.sha256(b"pack").hexdigest()
WORKFLOW_PATH = ".github/workflows/release.yml"
WORKFLOW_REF = "refs/tags/v1.0.0"
WORKFLOW_URI = verify.REPO_URI + "/" + WORKFLOW_PATH + "@" + WORKFLOW_REF


def manifest():
    return {"pins": [{"repo_id": "TensorFold/sample-pack", "revision": REVISION, "files": [
        {"filename": "weights.bin", "size": 4, "sha256": DIGEST}]}]}


def snapshot():
    return {"id": "TensorFold/sample-pack", "sha": REVISION, "siblings": [
        {"rfilename": "weights.bin", "size": 4, "lfs": {"size": 4, "sha256": DIGEST}}]}


def statement():
    return {"_type": verify.STATEMENT_TYPE, "predicateType": verify.PREDICATE_TYPE,
            "subject": [{"name": "runtime.tar.gz", "digest": {"sha256": DIGEST}}],
            "predicate": {"buildDefinition": {
                "buildType": "https://actions.github.io/buildtypes/workflow/v1",
                "externalParameters": {"workflow": {"repository": verify.REPO_URI,
                    "path": WORKFLOW_PATH, "ref": WORKFLOW_REF}}},
                "runDetails": {"builder": {"id": WORKFLOW_URI}}}}


def envelope(payload=None):
    encoded = json.dumps(statement() if payload is None else payload, sort_keys=True).encode()
    return {"payloadType": verify.PAYLOAD_TYPE, "payload": base64.b64encode(encoded).decode(),
            "signatures": [{"keyid": "fixture-key", "sig": base64.b64encode(b"fixture-signature").decode()}]}


class VerifierTests(unittest.TestCase):
    def setUp(self):
        for name in ("socket", "create_connection"):
            patcher = mock.patch.object(socket, name, side_effect=AssertionError("network forbidden in tests"))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest_path = self.write_json("pins.json", manifest())
        self.snapshot_path = self.write_json("snapshot.json", snapshot())
        self.artifacts = self.root / "assets"
        self.artifacts.mkdir()
        (self.artifacts / "runtime.tar.gz").write_bytes(b"pack")
        self.checksums = self.root / "SHA256SUMS"
        self.checksums.write_text(DIGEST + "  runtime.tar.gz\n", encoding="ascii")
        self.attestation = self.write_json("attestation.json", envelope())

    def write_json(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def pin(self):
        return verify.parse_manifest(manifest())[0]

    def cli(self, args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = verify.main([str(arg) for arg in args])
        return code, output.getvalue()

    def pin_args(self):
        return ["--manifest", self.manifest_path, "--snapshot-json", self.snapshot_path]

    def release_args(self):
        return ["--artifacts", self.artifacts, "--checksums", self.checksums, "--attestation", self.attestation]

    def release(self):
        return verify.verify_release(self.artifacts, self.checksums, self.attestation)

    def response(self, value=None, body=None, headers=None, status=200, url=None):
        body = json.dumps(snapshot() if value is None else value).encode() if body is None else body
        response = io.BytesIO(body)
        response.status = status
        response.headers = Message()
        response.headers["Content-Type"] = "application/json"
        for key, value in (headers or {}).items():
            response.headers[key] = value
        response.geturl = lambda: url or ("https://huggingface.co/api/models/TensorFold/sample-pack/revision/"
                                         + REVISION + "?blobs=true")
        return response

    def fetch(self, response):
        opener = mock.Mock()
        opener.open.return_value = response
        with mock.patch.object(verify.urllib.request, "build_opener", return_value=opener):
            result = verify.fetch_snapshot(self.pin())
        return result, opener

    def test_valid_pin_match(self):
        self.assertIn("1 file pins match", verify.verify_snapshot(self.pin(), snapshot()))
        self.assertEqual(self.cli(self.pin_args())[0], 0)

    def test_drifted_revision(self):
        observed = snapshot()
        observed["sha"] = "b" * 40
        with self.assertRaisesRegex(verify.VerificationError, "revision mismatch"):
            verify.verify_snapshot(self.pin(), observed)
        self.write_json("snapshot.json", observed)
        code, output = self.cli(self.pin_args() + ["--json"])
        self.assertEqual(code, 1)
        self.assertIn("drifted revision", output)

    def test_missing_revision(self):
        observed = snapshot()
        del observed["sha"]
        with self.assertRaisesRegex(verify.VerificationError, "revision"):
            verify.snapshot_catalog(observed)

    def test_drifted_size(self):
        observed = snapshot()
        observed["siblings"][0]["size"] = 5
        with self.assertRaisesRegex(verify.VerificationError, "file size mismatch"):
            verify.verify_snapshot(self.pin(), observed)

    def test_drifted_lfs_size(self):
        observed = snapshot()
        observed["siblings"][0]["lfs"]["size"] = 5
        with self.assertRaisesRegex(verify.VerificationError, "LFS size mismatch"):
            verify.verify_snapshot(self.pin(), observed)

    def test_drifted_digest(self):
        observed = snapshot()
        observed["siblings"][0]["lfs"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(verify.VerificationError, "SHA-256 mismatch"):
            verify.verify_snapshot(self.pin(), observed)
        self.write_json("snapshot.json", observed)
        self.assertEqual(self.cli(self.pin_args())[0], 1)

    def test_missing_file_and_missing_sha256(self):
        for siblings in ([{"rfilename": "other.bin"}], [{"rfilename": "weights.bin", "size": 4,
                                                       "blobId": "a" * 40}]):
            with self.subTest(siblings=siblings):
                observed = snapshot()
                observed["siblings"] = siblings
                with self.assertRaises(verify.VerificationError):
                    verify.verify_snapshot(self.pin(), observed)

    def test_url_refusals(self):
        urls = ["http://huggingface.co/model", "https://huggingface.co.evil.invalid/model",
                "https://huggingface.co@evil.invalid/model", "https://evil.invalid" + "@" + "huggingface.co/model",
                "https://huggingface.co:444/model", "https://huggingface.co:443/model",
                "https://huggingface.co./model", "https://huggingface.co\\@evil.invalid/model",
                "https://huggingface.co/model#fragment", "https://huggingface.co/model#",
                "https://[", "https://huggingface.co/\x7fmodel", "https://huggingface.co/\nmodel",
                "file:weights.bin", "//huggingface.co/model", "https://huggingface.co\x00/model"]
        for url in urls:
            with self.subTest(url=url), self.assertRaises(verify.VerificationError):
                verify.hf_url(url)
        self.assertEqual(verify.hf_url("https://huggingface.co/model"), "https://huggingface.co/model")

    def test_manifest_url_bound_to_repo(self):
        data = manifest()
        data["pins"][0]["url"] = "https://huggingface.co/TensorFold/sample-pack"
        self.assertEqual(len(verify.parse_manifest(data)), 1)
        for url in ("http://huggingface.co/TensorFold/sample-pack", "https://huggingface.co/other/pack",
                    "https://huggingface.co/TensorFold/sample-pack?token=fixture"):
            data["pins"][0]["url"] = url
            with self.subTest(url=url), self.assertRaises(verify.VerificationError):
                verify.parse_manifest(data)

    def test_malformed_revision_refused_before_network(self):
        for revision in ("main", "a" * 39, "a" * 41, "g" * 40, "a" * 39 + "\n", None, 40):
            data = manifest()
            data["pins"][0]["revision"] = revision
            with self.subTest(revision=revision), self.assertRaises(verify.VerificationError):
                verify.parse_manifest(data)
        data = manifest()
        data["pins"][0]["revision"] = REVISION.upper()
        self.assertEqual(verify.parse_manifest(data)[0]["revision"], REVISION)

    def test_incomplete_and_unknown_manifest_fields(self):
        for key in ("repo_id", "revision", "files"):
            data = manifest()
            del data["pins"][0][key]
            with self.subTest(key=key), self.assertRaises(verify.VerificationError):
                verify.parse_manifest(data)
        data = manifest()
        data["pins"][0]["token"] = "fixture"
        with self.assertRaises(verify.VerificationError):
            verify.parse_manifest(data)

    def test_bad_repo_filename_size_and_digest(self):
        mutations = [("repo_id", "https://evil.invalid/model"), ("repo_id", "org/../model"),
                     ("filename", "../weights.bin"), ("filename", "weights\\data.bin"),
                     ("filename", "weights%2fdata.bin"), ("size", True), ("size", -1),
                     ("size", 4.0), ("sha256", "g" * 64), ("sha256", "a" * 63)]
        for key, value in mutations:
            data = manifest()
            target = data["pins"][0] if key == "repo_id" else data["pins"][0]["files"][0]
            target[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(verify.VerificationError):
                verify.parse_manifest(data)

    def test_empty_and_duplicate_pin_lists(self):
        for data in ([], {"pins": []}, {"pins": [manifest()["pins"][0]] * 2}):
            with self.subTest(data=data), self.assertRaises(verify.VerificationError):
                verify.parse_manifest(data)
        data = manifest()
        data["pins"][0]["files"] *= 2
        with self.assertRaisesRegex(verify.VerificationError, "duplicate"):
            verify.parse_manifest(data)

    def test_duplicate_snapshot_file(self):
        observed = snapshot()
        observed["siblings"] *= 2
        with self.assertRaisesRegex(verify.VerificationError, "duplicate"):
            verify.verify_snapshot(self.pin(), observed)

    def test_catalog_and_recipe_list(self):
        self.write_json("pins.json", manifest()["pins"])
        self.write_json("snapshot.json", {"snapshots": [snapshot()]})
        self.assertEqual(self.cli(self.pin_args())[0], 0)
        with self.assertRaisesRegex(verify.VerificationError, "duplicate snapshot"):
            verify.snapshot_catalog({"snapshots": [snapshot(), snapshot()]})

    def test_multiple_revisions_and_sorted_reports(self):
        data = manifest()
        other = copy.deepcopy(data["pins"][0])
        other["revision"] = "b" * 40
        data["pins"].insert(0, other)
        observed = snapshot()
        observed["sha"] = other["revision"]
        self.write_json("pins.json", data)
        self.write_json("snapshot.json", {"snapshots": [observed, snapshot()]})
        code, output = self.cli(self.pin_args() + ["--json"])
        self.assertEqual(code, 0)
        targets = [row["target"] for row in json.loads(output)["checks"]]
        self.assertEqual(targets, sorted(targets))

    def test_no_implicit_network_and_invalid_cli_exit(self):
        invocations = [[], ["--manifest", self.manifest_path], ["--online"],
                       ["--snapshot-json", self.snapshot_path], ["--artifacts", self.artifacts],
                       self.pin_args() + ["--online"]]
        for args in invocations:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    self.cli(args)
                self.assertEqual(caught.exception.code, 2)

    def test_duplicate_json_nonfinite_and_oversized_inputs(self):
        for data in (b'{"pins":[],"pins":[]}', b'{"size":NaN}', b'\xff', b'{',
                     '{"pins":[]}'.encode("utf-16"),
                     b'[' * 2000 + b']' * 2000):
            with self.subTest(data=data[:40]), self.assertRaises(verify.VerificationError):
                verify.parse_json(data)
        with mock.patch.object(verify, "MAX_JSON_BYTES", 8):
            with self.assertRaisesRegex(verify.VerificationError, "size limit"):
                verify.read_bytes(self.manifest_path)

    def test_json_failure_is_stable_and_does_not_echo_paths(self):
        self.manifest_path.write_text("{", encoding="ascii")
        code, output = self.cli(self.pin_args() + ["--json"])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(output)["ok"])
        self.assertNotIn(str(self.root), output)
        self.assertEqual((code, output), self.cli(self.pin_args() + ["--json"]))

    def test_online_request_is_bounded_anonymous_and_pinned(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "fixture-token", "HTTPS_PROXY": "https://proxy.invalid"}):
            data, opener = self.fetch(self.response())
        self.assertEqual(data, snapshot())
        request = opener.open.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertIn("/revision/" + REVISION + "?blobs=true", request.full_url)
        self.assertNotIn("authorization", {key.lower() for key, _ in request.header_items()})
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 15)

    def test_redirects_refused(self):
        handler = verify.NoRedirect()
        with self.assertRaisesRegex(verify.VerificationError, "redirect refused"):
            handler.redirect_request(None, None, 302, "", {}, "https://evil.invalid/pack")
        with self.assertRaisesRegex(verify.VerificationError, "unexpected Hub response"):
            self.fetch(self.response(url="https://evil.invalid/pack"))

    def test_online_size_encoding_and_status_limits(self):
        for response in (self.response(headers={"Content-Length": "99999999"}),
                         self.response(headers={"Content-Length": "-1"}),
                         self.response(headers={"Content-Length": "1"}),
                         self.response(headers={"Content-Encoding": "gzip"}), self.response(status=404)):
            with self.subTest(response=response), self.assertRaises(verify.VerificationError):
                self.fetch(response)
        with mock.patch.object(verify, "MAX_JSON_BYTES", 8):
            with self.assertRaisesRegex(verify.VerificationError, "size limit"):
                self.fetch(self.response(body=b" " * 9))

    def test_online_missing_revision_and_timeout_fail_closed(self):
        errors = [urllib.error.HTTPError("https://huggingface.co/model", 404, "missing", {}, None),
                  TimeoutError(), urllib.error.URLError("fixture failure"),
                  verify.http.client.IncompleteRead(b"{"), verify.http.client.BadStatusLine("fixture")]
        for error in errors:
            opener = mock.Mock()
            opener.open.side_effect = error
            with self.subTest(error=error), mock.patch.object(verify.urllib.request, "build_opener", return_value=opener):
                code, output = self.cli(["--manifest", self.manifest_path, "--online", "--json"])
            self.assertEqual(code, 1)
            self.assertIn("revision may be missing", output)

    def test_transport_disables_proxies_and_uses_validated_tls(self):
        opener = mock.Mock()
        opener.open.return_value = self.response()
        with mock.patch.object(verify.urllib.request, "build_opener", return_value=opener) as build:
            verify.fetch_snapshot(self.pin())
        proxy, redirect, https = build.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsInstance(redirect, verify.NoRedirect)
        self.assertTrue(https._context.check_hostname)
        self.assertEqual(https._context.verify_mode, verify.ssl.CERT_REQUIRED)

    def test_non_json_and_invalid_remote_json_fail_closed(self):
        response = self.response()
        response.headers.replace_header("Content-Type", "text/html")
        with self.assertRaisesRegex(verify.VerificationError, "not JSON"):
            self.fetch(response)
        with self.assertRaisesRegex(verify.VerificationError, "invalid JSON"):
            self.fetch(self.response(body=b"{"))

    def test_catalog_missing_one_requested_revision(self):
        data = manifest()
        other = copy.deepcopy(data["pins"][0])
        other["revision"] = "b" * 40
        data["pins"].append(other)
        self.write_json("pins.json", data)
        code, output = self.cli(self.pin_args() + ["--json"])
        report = json.loads(output)
        self.assertEqual(code, 1)
        self.assertEqual([row["status"] for row in report["checks"]], ["pass", "fail"])
        self.assertIn("snapshot revision missing", output)

    def test_valid_provenance_bundle(self):
        detail = self.release()
        self.assertIn("1 assets match", detail)
        self.assertIn("signature authentication not performed", detail)
        self.assertEqual(self.cli(self.release_args())[0], 0)

    def test_tampered_release_asset(self):
        (self.artifacts / "runtime.tar.gz").write_bytes(b"tampered")
        with self.assertRaisesRegex(verify.VerificationError, "asset SHA-256 mismatch"):
            self.release()
        self.assertEqual(self.cli(self.release_args())[0], 1)

    def test_tampered_attestation_digest(self):
        data = statement()
        data["subject"][0]["digest"]["sha256"] = "0" * 64
        self.write_json("attestation.json", envelope(data))
        with self.assertRaisesRegex(verify.VerificationError, "subjects differ"):
            self.release()

    def test_wrong_repository_empty_builder_and_mismatched_workflow(self):
        for change in ("repository", "builder", "workflow"):
            data = statement()
            if change == "repository":
                data["predicate"]["buildDefinition"]["externalParameters"]["workflow"]["repository"] += "-copy"
            elif change == "builder":
                data["predicate"]["runDetails"]["builder"]["id"] = ""
            else:
                data["predicate"]["runDetails"]["builder"]["id"] = WORKFLOW_URI.replace("release.yml", "other.yml")
            with self.subTest(change=change), self.assertRaises(verify.VerificationError):
                verify.verify_attestation(envelope(data), {"runtime.tar.gz": DIGEST})

    def test_missing_and_extra_release_assets(self):
        asset = self.artifacts / "runtime.tar.gz"
        asset.unlink()
        with self.assertRaisesRegex(verify.VerificationError, "missing or extra"):
            self.release()
        asset.write_bytes(b"pack")
        extra = self.artifacts / "extra.bin"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(verify.VerificationError, "missing or extra"):
            self.release()
        extra.unlink()
        asset.unlink()
        asset.symlink_to(self.manifest_path)
        with self.assertRaisesRegex(verify.VerificationError, "regular file"):
            self.release()

    def test_extra_duplicate_and_missing_attestation_subjects(self):
        for subjects in ([statement()["subject"][0]] * 2, [], statement()["subject"] + [
                {"name": "extra.bin", "digest": {"sha256": DIGEST}}]):
            data = statement()
            data["subject"] = subjects
            with self.subTest(subjects=subjects), self.assertRaises(verify.VerificationError):
                verify.verify_attestation(envelope(data), {"runtime.tar.gz": DIGEST})

    def test_unsigned_or_malformed_envelope_refused(self):
        for changes in ({"signatures": []}, {"payload": "%%%"}, {"payloadType": "text/plain"},
                        {"signatures": [{"sig": ""}]}, {"signatures": [{"sig": "%%%"}]},
                        {"unexpected": True}):
            data = envelope()
            data.update(changes)
            with self.subTest(changes=changes), self.assertRaises(verify.VerificationError):
                verify.verify_attestation(data, {"runtime.tar.gz": DIGEST})

    def test_unverified_metadata_extras_and_wrong_types_refused(self):
        for location in ("predicate", "definition", "digest"):
            data = statement()
            target = {"predicate": data["predicate"], "definition": data["predicate"]["buildDefinition"],
                      "digest": data["subject"][0]["digest"]}[location]
            target["extra"] = True
            with self.subTest(location=location), self.assertRaises(verify.VerificationError):
                verify.verify_attestation(envelope(data), {"runtime.tar.gz": DIGEST})
        for key in ("_type", "predicateType"):
            data = statement()
            data[key] = "unexpected"
            with self.subTest(key=key), self.assertRaises(verify.VerificationError):
                verify.verify_attestation(envelope(data), {"runtime.tar.gz": DIGEST})

    def test_bad_checksum_paths_duplicates_and_formats(self):
        for text in ("", DIGEST + "  ../runtime.tar.gz\n", DIGEST + "  runtime.tar.gz\n" +
                     DIGEST + "  runtime.tar.gz\n", "a" * 63 + "  runtime.tar.gz\n",
                     DIGEST + "  folder/runtime.tar.gz\n", DIGEST + "  runtime.tar.gz\n\n"):
            with self.subTest(text=text), self.assertRaises(verify.VerificationError):
                verify.parse_checksums(text.encode())
        self.assertEqual(verify.parse_checksums((DIGEST + " *runtime.tar.gz\n").encode()),
                         {"runtime.tar.gz": DIGEST})

    def test_deterministic_json_and_human_table(self):
        args = self.pin_args() + self.release_args()
        first = self.cli(args + ["--json"])
        self.assertEqual(first, self.cli(args + ["--json"]))
        self.assertEqual(first[0], 0)
        report = json.loads(first[1])
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["checks"]), 2)
        self.assertEqual(first[1], json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
        code, table = self.cli(args)
        self.assertEqual(code, 0)
        for label in ("CHECK", "RESULT", "TARGET", "DETAIL", "PASS", "release_metadata"):
            self.assertIn(label, table)


if __name__ == "__main__":
    unittest.main()
