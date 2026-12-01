# TensorFold Global Myelin Hive Server

Zero-trust Proof-Carrying Kernel Genome (`myelin.pckg.v1`) registry with **RFC 8032 Ed25519** signature verification, SHA-256 code/bundle integrity checking, per-IP rate limiting, and deduplicated cross-node 0-ULP consensus voting.

## Deploy to Cloudflare Workers (`hive.tensorfold.dev`)

```bash
cd hive-server
npx wrangler kv namespace create HIVE_KV
# Paste the returned id into wrangler.toml
npx wrangler deploy
```

## Run a Self-Hosted / Local Team Hive Registry

```bash
cd web
.venv/bin/python -m tensorfold_web.myelin_hive_registry --host 0.0.0.0 --port 8787
```

Then point any TensorFold Web node (`#myelin` -> **Global Myelin Hive** -> **Registry URL**) at `https://hive.tensorfold.dev` or `http://<host>:8787`. Every downloaded genome is cryptographically verified (Ed25519 + SHA-256) and locally 0-ULP GPU re-verified in `<200 ms` inside the node's own Metal 4 sandbox before activation.
