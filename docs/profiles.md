# Native configuration profiles

`tensorfold serve MODEL --profile stable` explicitly selects today's defaults. Omitting `--profile` selects
the same profile. It enables no additional optimization and supplies no new environment values.

This is the foundation of [#1660](https://github.com/ashhart/TensorFold/issues/1660), beginning with the CUDA KV
switches in its first table, their `_ALL` companions, the shared prompt store, GLM's and Nemotron's paging policies,
the Dory, Gemma 4 and Spark2.5 pool-page switches, and Nemotron's paging on Metal. The registry also covers grouped learning modes.
It does not migrate every `TF_*` or `TENSORFOLD_*` variable yet. Other settings keep their existing readers. `fast-exact` is
refused by name pending its token gates; `fast` is not planned: a speed mode that changes output tokens is not shipped.

## Explicit environment values win

Registered readers use the shared [core registry and resolver](../zig/src/core/profile.zig). An explicitly set
environment value wins byte for byte, including `0`, an empty string, or a value the family will reject. The
resolver does not coerce values, mutate the environment, or replace the family's parser and validation errors.
With a variable absent, `stable` leaves it absent so the reader keeps its existing default.

The following command has exactly the same engine options as the command without `--profile stable`:

```sh
TF_QWEN_KV_PAGES=256 TF_QWEN_KV_SHARE=16 tensorfold serve MODEL --profile stable
```

Use these variables only with a checkpoint/backend that supports them, following its recipe and cache admission
requirements. The profile does not waive memory, page-size, tensor-parallel, drafter, or learning restrictions.

## Inspect the registry

```sh
tensorfold capabilities --json
```

The top-level `env` array lists selected documented variables. It is not a complete inventory of runtime environment
readers. `profiles.registered_switches` covers the profile registry in this build, including variables absent from
`env`; it is also not an inventory of every family-specific runtime setting. Consult each family's recipe for those.

The `profiles` object contains `default`, `available`, and `registered_switches`. Every row identifies its switch,
backend, model types, class, effect, evidence link number, syntax, and stable fallback. A null fallback means the
profile supplies no value. Registry metadata comes directly from the table. Registered readers can use its raw-value resolver; adding metadata does not migrate an existing reader.

Coverage includes:

- Qwen3.5 dense/MoE on CUDA: `TF_QWEN_KV_PAGES`, `TF_QWEN_KV_PAGES_ALL`, `TF_QWEN_KV_SHARE`.
- GLM on CUDA: `TF_KV_PAGES`, `TF_GLM_KV_HOST`, `TF_GLM_KV_HOST_SHARED`, `TF_GLM_KV_SPLIT` (`1`, `on` or `owner`),
  `TF_GLM_PROMPT_TAIL`, and the exact 0/1 switches `TF_GLM_HOST_CACHE`, `TF_GLM_VISION_HOST`,
  `TF_GLM_PAIR_EXPERTS` (off unless `1`) and `TF_GLM_PDL`,
  `TF_GLM_PROMPT_STEPS`, `TF_GLM_SHARED` (on unless `0`).
- Nemotron and Nemotron Omni on CUDA: `TF_KV_PAGES`, with their existing default-on parser.
- Gemma 4, Bienenelfe-1, Spark2.5, Dory and GLM on the core CUDA page adapter: `TF_KV_SHARE`, where the adapter is served.
  On CUDA, Spark2.5 (`spark2_5`) and Kolibri-1 (`kolibri1`) share prompt pages by default, provided there is
  no usable automatic SSD store and the cache can hold a page and a state. For an enabled cache the startup line
  gives the prefix page and state limits or the reason for using copies.
  Both limits come from the copy budget left after stream admission, including any `--prompt-cache-gib`
  setting. The page store keeps sliding windows in that same budget and holds at most 64 states by default.
  A smaller `--checkpoint-slots` caps the count. Kolibri-1 prices each state's worst-case exact tail (sliding
  rings and the last partial page, at most five pages), so its turns resume at the saved row, and the startup
  line says `share by default with exact tails`. Sharing remains opt-in for Kolibri 1.1 (`kolibri1_1`), whose
  variable-size index blocks have no tail bound.

  Spark2.5 keeps automatic SSD spill where available so conversations can resume after a restart. The startup
  line reports `automatic SSD spill (#3619)` when the server chooses that path. Shared pages
  live only until the engine closes. With `--prompt-cache-gib 0` or plain `--confidential`, no prompts are
  retained even when disk is unavailable. Bounded confidential retention keeps its existing rules. Explicit disk
  use, per-key cache salts and disabled paging keep the copy path where supported.
  CUDA still refuses standalone `--learn`. A positive `TF_KV_SHARE=n`
  requests the existing page store with up to `n` states and retains its mode restrictions. Set `TF_KV_SHARE=0`
  for copies. As before, setting this variable also bypasses automatic spill.

  Dory's `TF_KV_SHARE` also puts its full-attention caches in pool pages, as `TENSORFOLD_DORY_KV_PAGES=1` does;
  with `TENSORFOLD_DORY_KV_PAGES=0` it refuses to load, by both names. With the switch unset, the startup line
  shows `TENSORFOLD_DORY_KV_PAGES=1 (arithmetic, TF_KV_SHARE)` and kept states carry the same identity as `=1`.
- Flash Next on CUDA: `TF_KV_SHARE` with `TF_FLASHNEXT_KV_PAGES` on one GPU puts every stream on pool pages and keeps
  prompts (an image prompt under its cache key) as those pages, copying only DeltaNet states and n-gram tails. Without
  `TF_FLASHNEXT_KV_PAGES`, at `--tp` above 1, or with `TF_FLASHNEXT_KEEP_INPASS=1` (its states keep at a pass's marks),
  it refuses to load by name; `--prompt-cache-gib 0` leaves it off, and the startup line names no prompt cache.
- Every CUDA family whose host prompt cache the CUDA host builds (Nemotron, Nemotron Omni, GLM, MiniMax M3, Qwen3.5
  dense/MoE, Flash Next, Bienenelfe-1, Gemma 4, Spark2.5, Dory, LFM2.5-24B-A2B, Muse Spark Open, Ling,
  Ripple, Inkling 2 Mini):
  `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS`, exact `1` only.
- Flash Next on CUDA: `TF_FLASHNEXT_KV_PAGES`, `TF_FLASHNEXT_KV_PAGES_ALL`, `TF_FLASHNEXT_STATE_PAGES` (exact `1`, with
  `TF_FLASHNEXT_KV_PAGES`).
- Flash Next on CUDA: `TF_FLASHNEXT_PENALTIES`, presence and frequency penalties served by default, where exact `0`
  refuses a nonzero penalty as before; zero penalties launch nothing.
- Flash Next on CUDA with `--loop-adapter` at two passes or more: `TF_FLASHNEXT_LOOP_GRAPHS`, verify, shared-window
  and rollback CUDA graphs, and `TF_FLASHNEXT_LOOP_LATE`, a pending-row log per extra DeltaNet slot; both on by
  default, where exact `0` runs the windows eagerly or replays a partial keep.
- Bienenelfe-1 and 1.1 on CUDA: `TENSORFOLD_KOLIBRI_GRAPHS`, decode steps and multi-row rounds as CUDA graphs
  by default, where exact `0` runs them eagerly.
- Dory on CUDA: `TENSORFOLD_DORY_GRAPHS`, decode forwards as CUDA graphs by default, where exact `0` runs them eagerly.
- Gemma 4 and Gemma 4 Unified on CUDA: `TENSORFOLD_GEMMA4_GRAPHS`, decode forwards as CUDA graphs by default, where
  exact `0` runs them eagerly.
- Spark2.5 on CUDA: `TENSORFOLD_SPARK_GRAPHS`, decode forwards as CUDA graphs by default, where exact `0` runs them
  eagerly.
- Dory on CUDA: `TENSORFOLD_DORY_KV_PAGES`, full-attention caches in pool pages unless it is exactly `0`; unset,
  every stream's caches are contiguous and made at open.
- Gemma 4 on CUDA: `TENSORFOLD_GEMMA4_KV_PAGES`, global caches in pool pages by default, where `0` keeps them linear.
- Spark2.5 on CUDA: `TENSORFOLD_SPARK25_KV_PAGES`, full caches in pool pages by default, where `0` keeps them linear.
- LFM2.5-24B-A2B on CUDA: `TENSORFOLD_LFM2_KV_PAGES`, attention caches in pool pages by default, where `0` gives
  each stream fixed pages made at open.
- LFM3-1.7B on CUDA: `TENSORFOLD_LFM3_KV_PAGES`, full-attention caches in pool pages by default, where `0` gives
  each stream fixed pages made at open.
- Flash Next on XPU (`qwen4_exp`): `XPU_MTP`, MTP drafting on by default, where exact `0` disables it.
- Nemotron-H on XPU: `TENSORFOLD_XPU_MTP`, where only exact `0` keeps the `mtp-4bit` draft head out.
- Nemotron-H on Metal: `TF_NEMOTRON_METAL_KV_PAGES`, where exactly `1` puts keys
  and values in the core pool's pages.
- Qwen3.5-2B on the CPU engine (`zig build native-cpu`): `TF_QWEN35_CPU_WINDOWS`, where exactly `1` admits verify
  windows of up to 16 rows once the engine's exactness check against one-row steps passes at load.
- Qwen on Metal: `TF_QWEN27_METAL_KV_PAGES` (the 27B) and `TF_QWEN35_METAL_KV_PAGES`, where exactly `1` puts keys and
  values in the core pool's pages; `arithmetic` until a main-against-branch token-hash run says otherwise.
- GLM-5.3-Flash on Metal: `GLM_ROUTE` and `GLM_POOL`, on by default where `0` splits the fused route or gives each
  stream its own pool; `GLM_COPY`, an off-by-default copy-draft count; `GLM_DRY`, a load probe; and `GLM_LAYERS`, an
  experimental first-N-layers subset.
- GLM-5.3-Flash on Metal: `GLM_MTP` and `GLM_PROMPT`, on by default where `0` drops the draft head or the chunked
  prompt; `GLM_RESIDENCY`, a strict 0/1 buffer-residency policy; `GLM_SPARSE_NAX`, where `0` takes the prompt's row
  kernel (`arithmetic`); and the debug switches `GLM_RANKS`, `GLM_EP_TRACE`, `GLM_WINDOWS`, `GLM_NO_WARMUP` and
  `GLM_ROUND_PROF` (a verify-window summary at stream end).
- Gemma 4 on Metal: `GEMMA_DRAFT_TRACE`, a per-hold draft trace on stderr.
- Flash Next on Metal: `FLASHNEXT_NO_LONE` and `FLASHNEXT_NO_RESIDENCY`, presence probes that keep the lone lane
  and the residency hold off.
- Qwen4 `TF_QWEN4_FAST_PROJ` reports both `0` and `1` for CUDA `qwen4_moe` and `qwen4_moe_text`.
  With no override, UTQ checkpoints select every fast projection. Eligible GB10 block-FP8 Qwen4-35B-A3B runs select
  fast aligned BF16 projections with K ≥ 512 for one row and for target verification windows totaling 2–16 rows.
  The loader reports availability separately for one row, 2–8 verification rows and 9–16 verification rows. Other Qwen4 CUDA and Metal scopes report only `1`.
- Qwen4 on Metal and CUDA: `TF_QWEN4_FUSED_ARGMAX` and `TF_QWEN4_LAZY_MAPS`, exact-1
  identical switches scoped to `qwen4`/`qwen4_text` on both backends and `qwen4_moe`/`qwen4_moe_text` on Metal only.
- Qwen3.5 on CUDA (`qwen3_5` and `qwen3_5_moe`): `TF_MTP_TREES` and `TF_NO_TREES`, where exactly `1` turns tree
  drafting on or keeps chains only, and `TF_MTP_BATCH`, batched draft forwards by default where exact `0` keeps one
  stream at a time. `TF_MTP_BATCH` also applies to `sensenova_loop` on CUDA; tree switches do not. Drafted tokens
  still verify, so the emitted text is unchanged.
- SenseNova-Loop on Metal: `TF_MTP_PLAIN_GUARD`, a plain-round fallback alongside MTP on by default, where exact
  `0` drops it.
- DeepSeek V4.1 on CUDA: the settings below, with no stable fallback.

`identical` records the existing switch's token-preserving design and linked evidence; it is not a claim that the
switch is faster for every shape, device, or workload. The `*_ALL` checks stay `debug`; Flash Next paging remains
`experimental`. No class turns a switch on. GLM's existing automatic paging default is preserved; Gemma 4's and
Spark2.5's default-on paging is registered here, where `0` keeps the linear caches; other default-on paging outside
this registry is unchanged. The two GLM host-memory switches carry
[#1795](https://github.com/ashhart/TensorFold/pull/1795)'s identical tokens at TP=2 on two GB10s, and
`TF_GLM_PROMPT_TAIL` carries [#2226](https://github.com/ashhart/TensorFold/pull/2226)'s. `TF_GLM_KV_HOST_GIB` stays
outside the registry: it sizes those pages rather than choosing a policy, and its reader keeps its own default.

`TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1` ([#2346](https://github.com/ashhart/TensorFold/issues/2346)) changes which
prompt states are kept, never a token. A new state may then evict only its own conversation's states: kept states
whose tokens begin the new prompt, that no lookup borrows and that aren't a shared cut or a branch point. A state
that fits only by evicting another conversation's isn't kept: it counts as refused, one line names its size and the
budget no kept state holds, and every kept state stays. The lookup that makes room before a pass, and learned and
disk states read back, follow the same rule. Memory-pressure shedding and a new stream's memory still take any
state. A conversation is known only by its tokens, so one whose history is rewritten (compacted, trimmed to fit
`--context`, or edited and sent again) no longer owns its older states, and with the switch on those can keep its
new states out until memory pressure sheds them. Unset, empty or `0` keeps today's eviction order. Only the CUDA host's prompt cache reads the switch; the
shared paged store (`TF_KV_SHARE`) and the Metal, HIP and XPU caches don't, and a Metal server ignores it.

A reader that resolves its switch by name uses `core.profile.lookup`: a registered name comes from this registry, and
every other name keeps the libc lookup and default it had. GLM's rank settings read that way, and their fingerprint
still carries each resolved value, so ranks that disagree still stop before weights load.

## Qwen4 DFlash2 prices on CUDA

No profile supplies `TF_QWEN4_DFLASH_PRICES_MS`. To opt in on GB10 with Qwen4-35B-A3B-FP8,
use a block-8 DFlash2 `--drafter`, `--parallel 1` and lone heads. For example,

```sh
unset TF_QWEN4_DFLASH_SHARED_2
export TF_QWEN4_DFLASH_PRICES_MS=35.0107201,38.7893131,43.8333317,48.4093216,54.4279267,58.1307397,61.5319985,65.1658432,9.79382056
```

The first eight values are forward times in milliseconds for verifier widths 1 through 8.
The ninth covers a full draft block including selection. The initial cost for depth zero is the
width-1 forward alone. Each positive depth adds the block cost once to the forward at width
`depth + 1`, even when few output tokens remain. The lane still adapts depth and considers copies.
The target verifies every proposal.

Use measurements for the same device, checkpoint, drafter and projection settings. A valid table
leaves multi-slot runs unpriced. Shared heads and incompatible block sizes cause a named startup
refusal. To restore the default, `unset TF_QWEN4_DFLASH_PRICES_MS`. An empty value is invalid.
See [environment validation](environment.md) for accepted forms.

## Additional arithmetic and learning settings

[#2370](https://github.com/ashhart/TensorFold/issues/2370) adds metadata without adding defaults:

| Registry id | Backend and family | Class | Explicit values reported as overrides |
| --- | --- | --- | --- |
| `TENSORFOLD_KOLIBRI_KV_PAGES` | CUDA, Kolibri-1 | arithmetic | Exact `0`, which disables otherwise requested pages |
| `TENSORFOLD_DORY_KV_PAGES` | CUDA, Dory | arithmetic | Every present value except exact `0`, including empty text |
| `TF_GLM_VISION_FUSED` | CUDA, GLM | arithmetic | Exact `1`, which runs the vision tower's attention as the towers' shared full-attention kernel |
| `GEMMA_DRAFT_BF16` | Metal, Gemma 4 | debug | `all`, `fc`, `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.o_proj`, `mlp.gate_proj`, `mlp.down_proj` |
| `TF_ANE_COLUMNS` | Metal, Qwen3.5 dense adapter | experimental | Nonzero columns; admission still decides whether the share is supported |
| `TF_PROMPT_ROWS` | Metal, Qwen3.5 dense/MoE adapter | arithmetic | Every explicit native prompt width |
| `slide_learn_mode` | CUDA Nemotron/Qwen3.5 and Metal Nemotron, as its `scopes` list states | experimental | The real member names described below |

The grouped slide row has `backend: "multiple"` and exact family/backend pairs in `scopes`.
Ordinary rows retain their single `backend`/`families` scope and have null `scopes` and `members`.
Group `members` lists `TF_SLIDE_POCKET_KEY` with `auto` reporting syntax and `TF_SLIDE_EDIT`,
`TF_SLIDE_PROBE`, `TF_SLIDE_ROUTED` with `present` syntax. Presence counts even for empty text or `0`.
The startup line prints each real member name, never a `slide_learn_mode` environment assignment.
Lookup of a member resolves its own raw bytes; there is no synthetic group value and no group default.
The CUDA Qwen learner uses the pocket key but has no routed sites or edit/probe modes.
Those three members therefore carry a Nemotron-only `families` restriction and are omitted from Qwen startup output.
The CUDA Qwen MoE adapter does not expose a learner, so it is outside the group; the ANE share is dense-only.

`present` reports any explicit value; `not_zero` reports every value except exact `0`.
Gemma's listed values identify the first member of each drafter stack; `1` is not a BF16 selector.
These entries describe potentially changed arithmetic or learning, not new fidelity qualifications.
See [environment validation](environment.md) for strict numeric forms and deliberately lenient switches.

Kept-state identities include each applicable non-identical row. A grouped row hashes its real member names
and values in their family/backend scope, rather than looking up the synthetic group name. Explicit prompt
widths remain distinct from the default and from each other. Dory's unset and exact `0` share the disabled
identity; every other value shares the enabled identity. Existing count, exact-one and auto encodings are unchanged.

## Startup reporting

The serving process prints its profile and applicable registered overrides, for example:

```text
[tensorfold] profile: stable; registered overrides: TF_QWEN_KV_PAGES=256 (identical, env); TF_QWEN_KV_SHARE=16 (identical, env)
```

When no applicable registered setting meets its reporting rule, it prints `registered overrides: none`. This is
explicitly the registry's coverage, not an assertion that the whole environment is at defaults. Settings for another
model type/backend and arbitrary environment variables are omitted. Numeric zero for count switches and disabled exact-one
flags do not count as changes. Dependency checks still determine whether a configured switch can be used.

For GLM CUDA, `TF_KV_PAGES` uses the registry's `auto` syntax: unset or exactly `auto` leaves the family's automatic choice,
while every other explicit value is a policy override, including `off` and `0`. An explicit policy may select the
same storage as automatic mode at a particular rank count. The GLM selection line below reports that distinction;
the generic registry line does not infer rank count or precision from the environment.
The registry has separate CUDA rows for GLM and Nemotron's same-named setting, with disjoint family scopes.
`capabilities --json` lists both rows under `registered_switches`; select a row by `id`, family and backend rather
than assuming the environment name alone identifies its policy. Lookup remains shared and returns the raw value.
An optional `report_values` list takes precedence over `syntax` for reporting exact overrides; null retains the
existing syntax rule. Nemotron's row lists `0` and `all`, while GLM's row keeps its `auto` rule. Dory's row keeps
the `not_zero` syntax: every value except exactly `0`, empty text included, adds an override.

For Nemotron (`nemotron_h` and `nemotron_h_omni`), paging is on by default. Exactly `TF_KV_PAGES=0` disables it;
exactly `TF_KV_PAGES=all` puts every stream on pages for checks. Those two values appear as registered overrides.
Every other value, including empty text, `on`, `off`, `auto`, `00`, uppercase spellings and whitespace, keeps
Nemotron's existing `on` policy and adds no override to the line. In particular, use `0`, not `off`, to disable
Nemotron paging. These are its existing parser rules, not new aliases or defaults. The later load/admission path
can still select windows for learning or a Triton-backed engine; this line reports the environment policy.

Values are bounded and terminal controls are escaped. Credentials, paths, server addresses, and unrelated environment
variables are never enumerated by this report. Each process's environment remains authoritative on restart; idle
reloads use the same existing family readers.

## DeepSeek CUDA settings

[Issue #2370](https://github.com/ashhart/TensorFold/issues/2370) adds these rows for `deepseek_v41` on CUDA.
Their `present` syntax reports every configured value, including `0` and values equal to a current default.
Defaults can depend on the caller or other settings, so this is a record of explicit configuration, not proof
that each setting changed a reply. Each stable fallback is null. The release backend has separate readers.

| Class | Variables |
| --- | --- |
| `arithmetic` | `TF_DSV41_NUCLEUS`, `TF_DSV41_CONTEXT`, `TF_DSV41_ROWS_CAP`, `TF_DSV41_POOL_TOKENS`, `TF_DSV41_KV_SPLIT`, `TF_DSV41_KV_SPLIT_UNION_MIB` |
| `debug` | `TF_DSV41_LAYERS`, `TF_DSV41_NEEDS_POOL` |
| `experimental` | `TF_DSV41_EXPERT_TOPP`, `TF_DSV41_OWN_PREFILL`, `TF_DSV41_PREFILL_PIECES`, `TF_DSV41_SLOTS`, `TF_DSV41_MHC_DEFER`, `TF_DSV41_DRAFTS`, `TF_DSV41_SAMPLING`, `TF_DSV41_IMAGES`, `TF_DSV41_BIAS_VL`, `TF_DSV41_ENGRAM_DIR`, `TF_DSV41_SCHEMA_PROMPT`, `TF_DSV41_TOOL_GRAMMAR`, `TF_DSV41_COPY_DRAFTER` |

The DeepSeek-V4.1 Metal server also reads `TF_DSV41_PREFILL_PIECES`: there `1` runs a prompt in steps between the
other streams' rounds ([environment](environment.md)); `stable` leaves it absent, so prompts run in steps when more
than one slot is served and whole with one. A prompt that asks for its rows (`prompt_logprobs`) runs whole either
way.

The pool settings have separate rows because each can be set independently. `NEEDS_POOL` forces pool geometry
in the AOT asset planner; it does not select the served engine's pool. Its class is therefore `debug`.
The other pool classes conservatively retain the audit's `arithmetic` classification, without claiming exactness.
Images and vision bias also have independent rows. `ENGRAM_DIR` is reported as `<set>`; its path is never printed
by the registry line. The legacy `TF_DSV41_TOOL_GRAMMAR` alias has a server-wide reader, although this row covers
DeepSeek CUDA. A present `TENSORFOLD_TOOL_GRAMMAR` takes precedence and suppresses the masked legacy row.
`FLOAT_LINEAR` is off by default and is not one of this table's rows: with it unset a projection a pack keeps as a
float matrix alone is refused, as before.

All 82 `TF_DSV41_*` settings that DeepSeek validates are rows of the shared startup table in
`zig/src/platform/environment.zig` (see [environment settings](environment.md)). Their readers read through that
table; the served-knob readers of `PREFILL_ROWS` and `INDEX_BUDGET_MIB` keep their own stricter refusals after it.
`Model.open` and the AOT planner check those rows before any allocation, device or checkpoint work, and a later
direct read refuses the same text. The refusal names the variable, supplied value and accepted forms.

Empty or whitespace-only values mean unset, as for every other row: the reader's default applies. The one exception
is `TF_DSV41_LOOKUP`, whose blank value has always turned lookup drafts off while unset leaves them on; it keeps that.
Blank `MHC_DEFER`, `COEF_LATE`, `LOOKUP_PLAN` and `BIAS_VL` read as off, which is also their unset default.
Unset defaults and canonical `0`/`1` values are unchanged, and default-on switches stay on when unset or blank.
Only the four switches that already read words accept case-insensitive word forms: `LOOKUP` and `LOOKUP_PLAN`
take `true`/`on`/`yes` and `false`/`off`/`no`, and `MHC_DEFER` and `COEF_LATE` take the same except `no`, which
their old readers read as on and which is now refused. The others read any text but `0` as on before, so a word
form there is refused by name rather than read the other way.
Other switches take exactly `0` or `1`, with their existing whitespace trims.
`TF_DSV41_COPY_DRAFTER=1` turns the lookup planner on regardless of `TF_DSV41_LOOKUP_PLAN`, and refuses when
`TF_DSV41_LOOKUP` is blank or off.

The served-knob accessor also treats empty and whitespace-only values as absent, so knobs outside the table,
such as `PF_TBO`, `PREFILL` and `PROMPT_TAIL`, keep their defaults. The table's intentional refusals include
generation streams 0, an extra layer-range tail, and image modes other than `native` or `0`.

`ROWS_CAP` accepts the existing reader buckets: 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48 and 64.
The table row, the batch reader and the planner use that list, and a host test keeps it equal to the batch's buckets.
Every floor reader shares its row's space trim and named refusal. The hard floor has one reader in the KV budget,
used by the pool, graph room, scheduler and prefill path; its unset value remains 4 GiB.

`BIAS_VL` retains its accepted presence forms: unset/blank off, while both `0` and `1` select vision bias.
Other text refuses. Engram queue depth remains 64 by default and permits 0 for serial reads. Reader threads
remain 16 by default and accept 0 through 32; larger values refuse instead of clamping. Generation streams
remain 1 by default.

The server validates the legacy tool-grammar alias once at startup for every family. The canonical variable
still masks it when present, so an invalid masked alias is ignored as before. A bad unmasked alias refuses at
startup, rather than failing each later auto-tools request. Both `deepseek_v41` and `deepseek_v4` model-type
names show the same CUDA registry rows on the startup line.

Configured values are length-delimited raw bytes in the shared identity helper, scoped to `deepseek_v41`/CUDA.
Other family/backend identities keep their existing serialization. These registry rows do not claim to bind
a current DeepSeek disk cache. This change adds no DeepSeek prompt-disk integration.
No parser change qualifies a new kernel, arithmetic mode or profile.

## GLM CUDA paging selection

GLM also logs its resolved KV storage selection on each rank, after connecting rank liveness and resolving settings,
before engine construction. For example, with `TF_KV_PAGES` unset and two BF16 ranks, rank zero reports:

```text
glm kv selection: pool pages; TF_KV_PAGES=auto (default); rank 0 of 2; cache bf16
```

The `default` or `env` label distinguishes an absent variable from an explicit policy. The selected boolean is the
same one passed to engine construction. This is a configuration report; the later load and memory-admission checks
can still refuse startup. The line is printed again when an idle engine reloads.

| `TF_KV_PAGES` | BF16, one rank | BF16, two or more ranks | `--kv-cache fp8`, any rank count |
| --- | --- | --- | --- |
| Unset or exactly `auto` | Window per stream | Pool pages | Window per stream |
| Exactly `off` or `0` | Window per stream | Window per stream | Window per stream |
| Every other value | Pool pages | Pool pages | Refused with `Fp8OnPages` |

These are the existing parser rules, including empty text, `all`, `false`, uppercase spellings and whitespace counting
as `on`. Prefer `auto`, `off` or `on` explicitly. The family line normalizes these choices and never echoes arbitrary
input; the registry line shows bounded, escaped raw overrides. FP8 refusals keep their existing error and peer
notification behavior, and do not print a resolved selection. No paging or FP8 qualification is added by this report;
the existing BF16 paging evidence is [#1322](https://github.com/ashhart/TensorFold/pull/1322).

## Further profile work

Migrate additional switch groups with their existing parsers and tests intact. A future `fast-exact` profile needs
the issue's same-checkpoint token gates: solo, concurrent 1/2/4/8, and resumed runs for every affected family, plus a
measurement where no served cell for that family gets slower. `fast` is not planned: a speed mode that changes output
tokens is not shipped, so the arithmetic class has no profile to join.
The host tests for this foundation establish lookup/CLI/reporting behavior, not those GPU or checkpoint gates.

## Four-rank RoCE relay ceiling

`TF_TP_ROCE_RELAY_MAX_KB` bounds each relay op on an enabled four-rank relay (largest shard per rank per op).
It defaults to 64 KiB and accepts integers from 4 to 1024 KiB. Single-op gathers larger than the ceiling use NCCL;
variable-length gathers with strides up to `TF_TP_ROCE_CHUNKED_KB` still run over the relay in slot-sized ops when
`TF_TP_MAILBOX_MAX_KB` fits `TF_TP_ROCE_RELAY_MAX_KB` (and use NCCL otherwise). `TF_TP_MAILBOX_MAX_KB` still sizes
the slots; the effective per-op relay ceiling is the smaller of the two limits. Changing the relay ceiling does not
resize those slots or change gathered bytes.

This setting is read directly by the TP parser, outside the profile registry. Invalid values refuse by name, and
relay ranks must agree on the value. GLM uses its actual world (`--tp`, or `TF_GLM_WORLD`) and rank for relay validation, so a four-rank
GLM run does not also need `TF_TP_WORLD=4`. With `TF_GLM_ROCE_MULTI=1`, a relay outside four ranks is refused before
weights load.
The relay remains opt-in through `TF_TP_ROCE_RELAY=1`; mesh, two-rank paths and all-reduce routing keep their defaults.

On a verified four-rank verbs relay with no opposite-rank link, `tf-tp-test suite` omits its NCCL send/recv and paired
exchange references, including that exchange in graph replays. NCCL selects those receive ports by channel on this
topology. The suite prints the reason, the two reference types and the number of comparisons left out; all sums,
gathers, remaining graph nodes and timing sweeps still run. Other topologies keep the complete suite.


### Qwen device embedding storage

For Qwen3.8-27B ModelOpt NVFP4 on CUDA, `TF_QWEN_BYTEHINGE_EMBED=1` packs the device-resident BF16 input
embedding at load and reconstructs requested rows on the GPU. Set `--embedding-residency device` to compare
both modes on the same GPU. With the switch unset or set to `0`, the loader uses its usual embedding storage.

### Qwen host KV placement

`TF_QWEN_KV_HOST=1` is an opt-in identical-output placement switch for the dense and MoE CUDA Qwen hybrids (#2637).
It places only KV pages in mapped pinned-host memory; state and verify runs stay on the device.
It requires a discrete GPU, `TF_QWEN_KV_PAGES`, `TF_QWEN_KV_PAGES_ALL=1` and `--parallel 1`.
Integrated GPUs, spill, disk snapshots and `TF_QWEN_KV_SHARE` are refused. The GiB cap is documented in [environment.md](environment.md).
Unset keeps the existing plan and device-page behavior. Host tests prove planning and allocation ownership only;
model token equality, MTP and resumed-prompt equality still require the same-checkpoint device receipt.
