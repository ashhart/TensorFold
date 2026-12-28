"""Release workflow boundaries: the signing key, write tokens and container publishing stay apart."""
from pathlib import Path
import re
import unittest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def jobs(name):
    """Each top-level job's block of text, keyed by job id (no YAML dependency on the CI runner)."""
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([A-Za-z0-9_-]+):\n", body)
    return text, {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def permissions(block):
    found = re.search(r"(?m)^    permissions:\n((?:      .*\n)+)", block)
    return dict(re.findall(r"(?m)^      ([a-z-]+): ([a-z]+)$", found.group(1))) if found else None


class RuntimeFeedWorkflow(unittest.TestCase):
    def setUp(self):
        self.text, self.jobs = jobs("runtime-feed.yml")

    def test_signing_key_reaches_only_the_read_only_signing_job(self):
        holders = [job for job, block in self.jobs.items() if "secrets.TF_RUNTIME_SIGNING_KEY" in block]
        self.assertEqual(holders, ["publish"])
        block = self.jobs["publish"]
        self.assertEqual(permissions(block), {"contents": "read"})
        self.assertIn("environment: runtime-release", block)
        self.assertIn("publish.mjs \"$RUNNER_TEMP/runtime-candidate\" --publish", block)
        self.assertNotIn("--upload", block)

    def test_the_write_token_job_uploads_without_the_key(self):
        writers = {job for job, block in self.jobs.items() if (permissions(block) or {}).get("contents") == "write"}
        self.assertEqual(writers, {"upload"})
        block = self.jobs["upload"]
        self.assertNotIn("TF_RUNTIME_SIGNING_KEY", block)
        self.assertNotIn("environment:", block)
        self.assertIn("--upload", block)
        self.assertRegex(self.text, r"(?m)^permissions:\n  contents: read$")

    def test_signing_runs_after_upload_or_when_only_renewing(self):
        block = self.jobs["publish"]
        self.assertIn("needs: [prepare, upload]", block)
        self.assertIn("needs.upload.result == 'skipped'", block)
        self.assertIn("!cancelled()", block)


class ContainerReleaseWorkflow(unittest.TestCase):
    def setUp(self):
        self.text, self.jobs = jobs("container-release.yml")

    def test_publishing_job_is_protected_and_limited_to_main_or_tags(self):
        block = self.jobs["publish"]
        self.assertIn("environment: container-release", block)
        self.assertIn("github.ref == 'refs/heads/main'", block)
        self.assertIn("startsWith(github.ref, 'refs/tags/v')", block)
        self.assertEqual(permissions(block), {"packages": "write"})

    def test_dispatched_publish_from_another_ref_stops_in_prepare(self):
        block = self.jobs["prepare"]
        self.assertIn('[ "$GITHUB_EVENT_NAME" = workflow_dispatch ] && [ "$REQUEST_PUBLISH" = true ]', block)
        self.assertIn("refs/heads/main|refs/tags/v*) ;;", block)
        self.assertIn("exit 1", block.split("refs/heads/main|refs/tags/v*) ;;", 1)[1].split("esac", 1)[0])


if __name__ == "__main__":
    unittest.main()
