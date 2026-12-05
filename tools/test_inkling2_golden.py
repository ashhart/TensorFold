"""The Inkling 2 Mini golden token hash reference: a device base run fills it; until then it keeps the gate red."""
import json
from pathlib import Path
import re
import unittest
import perf_receipt as pr
from test_perf_receipt import make_valid_receipt

REFERENCE = pr.TOOLS_DIR.parent / "docs/receipts/inkling2-cuda-static-graph/golden-reference.json"
RECEIPT = REFERENCE.parent / "perf-receipt.json"
SHA64 = re.compile(r"[0-9a-f]{64}")


def load(path):
    """Read a JSON file as UTF-8."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class InklingGoldenReferenceTests(unittest.TestCase):
    def test_reference_names_every_challenge_prompt_of_the_pinned_checkpoint(self):
        reference = load(REFERENCE)
        checkpoint = load(RECEIPT)["environment"]["checkpoint_id"]
        pack, _ = pr.load_pack(pr.DEFAULT_PACK)
        self.assertEqual(list(reference), [checkpoint])
        self.assertEqual(sorted(reference[checkpoint]), sorted(p["id"] for p in pack["prompts"]))

    def test_entries_are_unfilled_or_full_token_hashes(self):
        for entries in load(REFERENCE).values():
            for pid, want in entries.items():
                self.assertTrue(want is None or SHA64.fullmatch(want), pid)

    def test_unfilled_entries_keep_the_required_golden_gate_red(self):
        reference = load(REFERENCE)
        (checkpoint, entries), = reference.items()
        receipt = make_valid_receipt()
        receipt["environment"]["checkpoint_id"] = checkpoint
        # a filled entry is compared with a head hash set equal to it, so only unfilled entries may fail
        for pid, want in entries.items():
            if want is not None:
                receipt["prompts"][pid]["head"]["token_sha256"] = want
        errors, meta = pr.verify_receipt(receipt, golden=reference, require_golden=True, require_speedup=False)
        self.assertTrue(meta["golden_checked"])
        failed = {e.rsplit(":", 1)[1] for e in errors if e.startswith(f"golden token_sha256 mismatch on {checkpoint}:")}
        self.assertEqual(failed, {pid for pid, want in entries.items() if want is None})


if __name__ == "__main__":
    unittest.main()
