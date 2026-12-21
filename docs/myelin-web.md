# Myelin in TensorFold Web

Myelin's kernel search runs in the engine on macOS (`tensorfold serve --myelin`). TensorFold Web adds a screen for it,
a kernel synthesizer and the Myelin Hive. Every part is off until you turn it on.

**An installed kernel runs inside the serving engine's process.** It runs on the same GPU queue as everyone's requests,
next to their data. Before installing a kernel, the engine compiles it and compares its output bytes with the kernel it
replaces on the check's test inputs. Only a kernel whose bytes match is installed. That comparison covers those inputs
only: it is not a proof about every input, and it is not a sandbox.

## Switches, all off by default

| Switch | Where | What off means | How a request is refused |
| --- | --- | --- | --- |
| Myelin kernel search | Settings, Engine (`myelin`): adds `--myelin` at the next engine start | The engine starts without `--myelin`. It installs nothing and answers `/v1/myelin/*` with "Start tensorfold serve with --myelin" | The engine's own refusal, HTTP 501 |
| Installing a kernel from outside (editor, synthesizer, Hive) | The engine's `/v1/myelin/install` | Without `--myelin`, without `--allow-myelin-install`, without API keys on the engine, or without an admin key, the engine refuses it | The engine refuses (HTTP 501 or 403). A TensorFold Web relay of `/engine/v1/myelin/install`, `uninstall`, `mode`, `reset`, `step`, `check`, `profile`, `graph/fuse` or `graph/inspect` from anyone but a caller on this machine is HTTP 403. A tool holding the engine's own API key may call them; the engine then checks that key's scope |
| Synthesizer | Myelin screen (`/api/myelin/synth/config`, `enabled`) | No requests to any model and no installs. While it is on, it pauses whenever `/v1/load` shows a request running or waiting, or can't be read | Changing it from anyone but a caller on this machine is HTTP 403 |
| External synthesizer endpoint | Settings, Engine (`myelin_synth_external` and `myelin_synth_endpoint`) | Synthesizer talks only to the local engine or a loopback endpoint; external URLs are refused | Non-loopback URLs return HTTP 409 unless `myelin_synth_external` is on and `myelin_synth_endpoint` matches (`https://` only); changing either from anyone but a caller on this machine is HTTP 403 |
| Myelin Hive | Settings, Engine (`myelin_hive`) | No key file, no network, no genomes listed to peers | Every Hive change is HTTP 409 while off, and HTTP 403 from anyone but a caller on this machine. Turning it on or off is HTTP 403 from anyone else too |
| Hive publishers | Settings, Engine (`myelin_hive_publishers`): Ed25519 public keys | Empty: no genome verifies except this machine's own | A genome with no signature, an unpinned key or a bad signature is refused on ingest, sync, verify and activate. Changing the keys from anyone but a caller on this machine is HTTP 403 |
| Auto-publish | Myelin screen, Hive (`auto_publish`) | Nothing is published unless you press Publish | Off with the Hive |
| Auto-pull | Hive config (`auto_pull`) | Nothing is fetched from peers or the registry unless you press Sync | Off with the Hive |
| Auto-activate | Hive config (`auto_activate_verified`, with `auto_pull`) | A pulled genome is installed only when you press Verify | Off with the Hive |
| Hive daemon | Runs while the Hive is on and `auto_pull` or `auto_publish` is on; `idle_cadence_s` (2 to 600, default 30) and `thermal_budget_ms_per_min` (200 to 60,000, default 5,000) shape it | No background thread | `/api/myelin/hive/tick` (one cycle now) is HTTP 409 while the Hive is off and HTTP 403 from anyone but a caller on this machine |

"A caller on this machine" means a connection from loopback to a loopback name with no proxy headers. A one-time share
link gives a device TensorFold Web's token, but none of these changes.

## The synthesizer

When on, it asks a model for a faster version of the hottest kernel and sends the reply to the engine's install route.
The model is the local engine by default (or a loopback endpoint on this machine). Sending requests to an external host
requires explicitly enabling `myelin_synth_external` and pinning `myelin_synth_endpoint` (`https://`) in owner-only
Settings. When opted in, the outbound prompt carries the active kernel's Metal source, chip name, dispatch geometry,
recent timings and compiler/exactness failure messages; it never sends user prompts, outputs or API keys.

## The Hive

A genome is a kernel's source with its target shape, dispatch fields, chip, timings and receipt hash, signed with
Ed25519 (`cryptography`). The signature covers every field but `signature` and the node's local notes, including the
genome id and the publisher key. A genome id already stored with other content is refused, never replaced. A genome
must name its chip and its backend (`hardware.chip_norm`, `hardware.backend`): one missing either is refused, and it
matches no running model. A node accepts only genomes signed by keys it pins, plus its own key.

Turning the Hive on creates this machine's key file (`hive_ed25519.hex`, owner-only from the first byte) the first time
it signs. A published genome carries the chip name, the model's architecture name, the kernel source, timings and this
machine's Hive public key. It carries no host name and no prompts. A registry URL must be `https://`, or `http://` to
this machine's loopback. See [hive-server/README.md](../hive-server/README.md) for running a registry.

The daemon does what the Sync, Verify and Publish buttons do, on a timer. Each cycle pulls genomes for this chip and
backend (`metal`, `cuda` or `rocm`) and stores only those that verify against the pinned keys. With
`auto_activate_verified`, it asks the engine to install the stored genomes that match a live path, highest gain first,
through the engine's own byte check. It does that only while `/v1/load` shows `running` and `waiting` at 0 (an error
counts as busy), and it stops once installs have taken the minute's thermal budget. With `auto_publish`, it publishes
this engine's byte-exact winners while idle.
