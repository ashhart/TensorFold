# TensorFold Myelin Hive registry

A registry for `myelin.pckg.v2` kernel genomes. It stores a genome only when:

- its Ed25519 signature (WebCrypto) verifies against a publisher key pinned in the registry's configuration;
- its source matches its `code_sha256`;
- its proof says its output bytes matched its baseline.

The signature covers every field except `signature` and the registry's own `hive` notes. That includes the genome id,
the target shape, the dispatch fields, the source and the publisher key. A `genome_id` already stored never takes other
content (HTTP 409). Consensus counts verified signed vote envelopes and ignores unsigned legacy voter arrays; a vote
counts only from a pinned key, and only for the code the genome holds. The publisher counts only while the stored
genome still verifies against the pinned keys. A tampered genome or a revoked publisher suppresses all its votes;
new votes for that genome are refused. Records whose genome id differs from their storage key are not served.

With no pinned keys, every write is refused.

## Deploy to Cloudflare Workers

```bash
cd hive-server
npx wrangler kv namespace create HIVE_KV
# Paste the returned id into wrangler.toml, and list the publisher keys you accept in PUBLISHER_KEYS
npx wrangler deploy
```

## Signing bytes for the Zig client

Sign the UTF-8 bytes of the following message with Ed25519. The message is ASCII after encoding.
Use exactly one LF byte (`0a`) between the domain and value, with no BOM, whitespace or final newline:

```text
genome: "myelin.pckg.v2\n" + canonical(all top-level fields except "signature" and "hive")
vote:   "myelin.vote.v2\n" + canonical({genome_id, code_sha256, chip_norm, gain_pct})
```

The genome's `schema` and `publisher_pubkey` remain inside its signed object. Extra fields and nested fields named
`signature` or `hive` remain signed; only those two names at the top level are excluded. Object insertion order is ignored.
For votes, `voter_pubkey`, `signature` and extra fields are outside the message. The verification key binds the voter.
An absent vote field encodes as null; the API still requires a valid string id, matching digest and numeric gain.
An omitted `chip_norm` therefore encodes like an explicit null, and is persisted as null.

`canonical` recursively emits these bytes, without spaces:

| JSON value | Encoding |
| --- | --- |
| null | `n` |
| true / false | `t` / `f` |
| number | `d` followed by the 16 lowercase hex digits of its IEEE 754 binary64 bits in big-endian order |
| string | `s` followed by the lowercase hex digits of its UTF-8 bytes |
| array | `[` + comma-separated encoded elements in their original order + `]` |
| object | `{` + comma-separated encoded key, `:`, encoded value pairs + `}` |

Object keys must be ASCII and sort lexicographically by their ASCII bytes before encoding as strings.
Empty arrays and objects are `[]` and `{}`. Strings have no Unicode normalization; reject lone UTF-16 surrogates
instead of replacing them. All numbers, including JSON integers, encode as binary64 after parsing. Reject non-finite
numbers and negative zero in every signed field; negative zero loses its sign during JSON persistence. Use positive zero.
For example, `{"gain_pct":12.5}` encodes as `{s6761696e5f706374:d4029000000000000}`.

Publisher and voter keys are 32-byte Ed25519 public keys written as 64 hex digits; signatures are 64 bytes written
as 128 hex digits. Key matching is case-insensitive, but the genome's original publisher string is signed unchanged.
Source digests must be lowercase SHA-256 hex strings over the exact UTF-8 source bytes. Ids must match
`[A-Za-z0-9_-]{1,64}`. Both publish and vote gains must be finite numbers in the inclusive range 0 through 500.

The fixed public test key, exact vote message and known signature in [signed_votes.test.mjs](signed_votes.test.mjs)
are interoperability fixtures. That file also sends fixed genome and vote signatures through the Worker itself.
Use those vectors when implementing the Zig client; these tests do not execute a Zig implementation.

## Stored votes and reads

Store each signed envelope at `vote:<genome_id>:<lowercase voter key>`, retaining `genome_id`, `code_sha256`,
`chip_norm`, `gain_pct`, `voter_pubkey` and `signature`. Each read rechecks the genome, storage id, current pins,
vote identity, digest, gain and Ed25519 signature. Consensus is the set of unique keys, including the verified publisher
once. Unsigned legacy vote records and client-supplied `hive.voters` or `hive.verifications` never establish consensus.

KV listing is eventually consistent, so counts may lag writes. Independent vote keys survive stale genome metadata
writes. KV has no conditional create: the same-id conflict check protects observed existing records, but concurrent
first publications require external serialization to guarantee a single winner. Client engines must still compile and
compare output bytes before running received source; signatures authenticate claims rather than proving kernel behavior.

## Tests

```sh
node --test hive-server/*.test.mjs
```

Run this command from the repository root with Node 22. No deployment is needed for the tests.
