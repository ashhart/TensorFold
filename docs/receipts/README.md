# Receipts

Historical device and host receipts (pre-v1.4.9, ~86 MB) are preserved in git history and in the
GitHub release artifacts rather than in the working tree. Read them with:

```sh
git log -- docs/receipts/
git show <commit>:docs/receipts/<slug>/README.md
```

The directory itself stays so `test -d docs/receipts` and `tools/evidence_index.py` keep working;
with no run directory holding a `README.md` the receipts source contributes zero records, and the
ledger, conformance-profile, recipe and known-issue sources still fill the index.

## New receipts

Write a new receipt to `docs/receipts/<slug>/` as before, with a `README.md` stating the source
commit, date, grade and measured numbers, plus the JSON sidecars the tool generated. It is tracked
and indexed like any other source. See `CONTRIBUTING.md` for the perf-receipt workflow that
`tools/perf_receipt.py` writes and verifies.

## Fixtures

Small fixture files that live tests read are under `tools/tests/fixtures/evidence/`, not here, so a
test never depends on the size of the receipt archive.
