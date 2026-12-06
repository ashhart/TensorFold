# TensorFold Myelin Hive registry

A registry for `myelin.pckg.v2` kernel genomes. It stores a genome only when:

- its Ed25519 signature (WebCrypto) verifies against a publisher key pinned in the registry's configuration;
- its source matches its `code_sha256`;
- its proof says its output bytes matched its baseline.

The signature covers every field except `signature` and the registry's own `hive` notes. That includes the genome id,
the target shape, the dispatch fields, the source and the publisher key. A `genome_id` already stored never takes other
content (HTTP 409). A vote counts only from a pinned key, and only for the code the genome holds.

With no pinned keys, every write is refused.

## Deploy to Cloudflare Workers

```bash
cd hive-server
npx wrangler kv namespace create HIVE_KV
# Paste the returned id into wrangler.toml, and list the publisher keys you accept in PUBLISHER_KEYS
npx wrangler deploy
```

## Run a self-hosted registry

```bash
cd web
.venv/bin/python -m tensorfold_web.myelin_hive_registry --host 127.0.0.1 --port 8787 --publisher-key <64 hex digits>
```

A TensorFold Web node uses a registry only when its Myelin Hive is on in Settings. It accepts a registry over HTTPS,
or over plain HTTP to its own loopback only. It also pins its own publisher keys, so a registry can't widen what a node
trusts. Before anything runs, the node's engine compiles the genome and compares its output bytes against the kernel it
replaces. See [docs/myelin-web.md](../docs/myelin-web.md).
