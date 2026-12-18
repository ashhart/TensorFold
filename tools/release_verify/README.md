# HF pack-pin integrity and release provenance metadata verifier

`verify_pack_pins.py` is a standalone Python standard-library tool. It compares
explicit Hugging Face file pins with saved or live Hub metadata and validates
release bytes against checksums and a strict signed-attestation metadata profile.
Python 3.9 or newer is required. No package installation or Zig build is needed.

## Pin inputs

Use a JSON object containing only `pins`, or a bare JSON recipe list. Every pin
requires `repo_id`, a full 40-hex `revision`, and a non-empty `files` list. Each
file requires `filename`, integer byte `size`, and a full 64-hex `sha256`.
An optional `url` must equal `https://huggingface.co/` followed by that repo ID.
Other manifest fields are refused. Hex values are normalized to lowercase.

This synthetic example describes the four bytes `pack`; its revision is fictional:

```json
{
  "pins": [
    {
      "repo_id": "TensorFold/sample-pack",
      "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "files": [
        {
          "filename": "weights.bin",
          "size": 4,
          "sha256": "4862f447f2c7f272fa2f4aaf89dadb3b1ac09105bd5864f8d1a0c9452bb0a226"
        }
      ]
    }
  ]
}
```

A saved snapshot uses the Hub model-info response shape. Save this synthetic
response as `snapshot.json`, and the manifest above as `pins.json`:

```json
{
  "id": "TensorFold/sample-pack",
  "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "siblings": [
    {
      "rfilename": "weights.bin",
      "size": 4,
      "lfs": {
        "size": 4,
        "sha256": "4862f447f2c7f272fa2f4aaf89dadb3b1ac09105bd5864f8d1a0c9452bb0a226"
      }
    }
  ]
}
```

```sh
python3 tools/release_verify/verify_pack_pins.py \
  --manifest pins.json --snapshot-json snapshot.json
python3 tools/release_verify/verify_pack_pins.py \
  --manifest pins.json --snapshot-json snapshot.json --json
```

For multiple pins, use `{"snapshots": [response, response]}`. Catalog entries are
indexed by repository and revision, so distinct revisions of the same repository
are supported. Missing entries, extra entries, duplicate pins, duplicate filenames,
and duplicate JSON keys fail. Unpinned files in a Hub repository are permitted;
the manifest defines the files being checked. Both observed file size and LFS
size must equal the manifest, and the LFS SHA-256 must be present and equal.
A Git blob SHA-1 is never treated as SHA-256. Small files without SHA-256 metadata
fail closed; this tool does not download model file bodies.

## Live anonymous verification

After replacing the synthetic inputs with reviewed real pins, opt in explicitly:

```sh
python3 tools/release_verify/verify_pack_pins.py --manifest pins.json --online --json
```

The tool sends anonymous GET requests to the pinned model-info endpoint
`https://huggingface.co/api/models/{repo_id}/revision/{revision}?blobs=true`.
It verifies the returned repository and revision before checking file metadata.
Only HTTPS with the exact `huggingface.co` authority is allowed. User information,
ports, alternate hosts, redirects, fragments and control characters are refused.
Proxy environment variables, Hub tokens, saved credentials, and custom Hub endpoint
settings are unused. TLS uses the standard system certificate validation.
There is a 15-second socket timeout, a 4 MiB response/input limit, and a JSON
nesting limit of 64. Compressed responses and non-JSON content are refused.
Missing revisions, private/gated repositories, request failures, missing SHA-256
metadata, and drift produce a failing result without an authenticated retry.

Pin verification establishes agreement with the selected catalog or Hub metadata.
It does not prove the bytes of a separately downloaded model, authenticate a
saved catalog, or identify a newly published branch head. A pinned commit's continued
availability is checked; moving branches require a separate policy decision.

The [Hub API reference](https://huggingface.co/docs/hub/api) and
[model-info documentation](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.model_info)
describe the public metadata API used here.

## Release checksum and attestation metadata profile

Place only release assets in a directory such as `release-assets`. Keep
`SHA256SUMS` and `attestation.json` outside it. Checksum lines use either
`DIGEST  basename` or `DIGEST *basename`. Names must be unambiguous ASCII basenames;
paths, whitespace, duplicate names, blank lines and malformed hashes are refused.
The directory must contain exactly those regular, non-symlink files. The verifier
streams each asset through SHA-256 and compares its digest with the checksum list.

```sh
python3 tools/release_verify/verify_pack_pins.py \
  --artifacts release-assets --checksums SHA256SUMS \
  --attestation attestation.json --json
```

The attestation file must be a single DSSE envelope containing exactly:

| Field | Required value |
| --- | --- |
| `payloadType` | `application/vnd.in-toto+json` |
| `payload` | Canonical base64 encoding of the UTF-8 statement JSON |
| `signatures` | Non-empty list of objects containing a non-empty base64 `sig` and optional string `keyid` |

The decoded payload follows this deliberately narrow
[SLSA provenance v1](https://slsa.dev/provenance/v1) and in-toto Statement v1 profile:

```json
{
  "_type": "https://in-toto.io/Statement/v1",
  "subject": [
    {
      "name": "runtime.tar.gz",
      "digest": {
        "sha256": "4862f447f2c7f272fa2f4aaf89dadb3b1ac09105bd5864f8d1a0c9452bb0a226"
      }
    }
  ],
  "predicateType": "https://slsa.dev/provenance/v1",
  "predicate": {
    "buildDefinition": {
      "buildType": "https://actions.github.io/buildtypes/workflow/v1",
      "externalParameters": {
        "workflow": {
          "repository": "https://github.com/ashhart/TensorFold",
          "path": ".github/workflows/release.yml",
          "ref": "refs/tags/v1.0.0"
        }
      }
    },
    "runDetails": {
      "builder": {
        "id": "https://github.com/ashhart/TensorFold/.github/workflows/release.yml@refs/tags/v1.0.0"
      }
    }
  }
}
```

There must be exactly one subject per checksum asset, with the same SHA-256.
The workflow repository is exactly `ashhart/TensorFold` at its canonical GitHub URI.
The builder ID must be the same workflow URI formed from that repository, a YAML
workflow under `.github/workflows`, and a non-empty `refs/heads/` or `refs/tags/` ref.
All fields shown above are required. Additional fields at every displayed level
are refused, including extra digest algorithms, subjects, dependencies and run
metadata. General SLSA documents, JSONL streams and certificate/transparency bundles
need a separately reviewed adapter before they can use this strict profile.

**This is a signed-envelope metadata/schema check. It does not authenticate the
signature, signer identity, certificate, transparency log, or builder execution.**
The signature bytes are checked only for presence and encoding. A forged but
internally consistent envelope can pass. Authenticate the original envelope with
your trusted signature-verification process before relying on its provenance;
never rewrite an authenticated payload to fit this profile. Every successful
release result explicitly says that signature authentication was not performed.
The included tests use synthetic signature bytes solely to exercise the schema.

## Reports and CI

The default output is a table with `CHECK`, `RESULT`, `TARGET`, and `DETAIL` columns.
`--json` emits one compact object with sorted keys, no timestamps, and stable check
ordering by repository/revision, followed by the release check when supplied:

```json
{"checks":[],"ok":false,"schema_version":1}
```

That example shows only the report shape; actual invocations require at least one
check and populate `checks` with `kind`, `target`, `status`, and `detail` fields.
Pin and release inputs may be combined in one invocation. CI should gate on the
exit status and `ok`, and retain release details with their stated trust limitation.

| Exit | Meaning |
| --- | --- |
| `0` | Every requested integrity and metadata check passed |
| `1` | Input cannot establish integrity or metadata consistency |
| `2` | Invalid command-line combination or argument |

Run the deterministic zero-network suite from the repository root:

```sh
python3 -m unittest discover -s tools/release_verify -p 'test_*.py' -v
```

The uniquely named `test_verify_pack_pins.py` also supports normal pytest discovery
when pytest is already installed. Each test blocks socket creation, and transport
coverage uses in-memory responses. The tool and tests import only the standard
library. Existing build and workflow configuration is unchanged.

## Existing pin sources

`zig/src/cli/catalog.zig` records repository IDs, optional full revisions, recipe
links, and aggregate download sizes. `docs/supported-models.md` and recipe pages
record revision-pinned pull commands. For example,
`docs/recipes/ernie-5.5-flash-cuda.md` describes a pack repository's per-shard
`SHA256SUMS`. `zig/src/cli/pull_tfq5_manifest.zig` describes filename/byte records
with a different checksum algorithm; some receipt manifests record selected file
SHA-256 digests without complete byte lengths.

These inputs do not share a complete per-file SHA-256 schema. Prepare an explicit
JSON pin manifest using the reviewed revision, expected file list, byte lengths,
and SHA-256 values. Aggregate model size, abbreviated revisions, absent digests,
and other checksum algorithms cannot substitute for those required values.
This additive tool does not infer missing pins or change existing catalogs.
