//! The HTTP server's host tests over the CUDA side's modules, and its goldens and fuzz step where macOS does not.
const std = @import("std");
const golden_build = @import("golden.zig");
const kolibri1Module = @import("kolibri.zig").module;

/// Registers the server host steps; returns the template and server test modules the later CUDA host tests import.
pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, mods: anytype, native_modules: anytype, build_options: *std.Build.Step.Options, windows_port: *std.Build.Step, step: *std.Build.Step, server_steps: bool, test_optimize: std.builtin.OptimizeMode) struct { *std.Build.Module, *std.Build.Module } {
    // the HTTP server's unit tests (zig/src/server/root.zig), which the macOS build runs, on Linux hosts too
    b.step("test-qwen35-probe-cache-host", "Actual startup probe cache identity parity, misses and verify controls").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.engines, .filters = &.{"probe cache:"} })).step);
    {
        // zig/src/server/engines.zig is never a build module elsewhere (only a sibling @import of main.zig,
        // idle_unload.zig and device_cli.zig), so its own test block (linkRefusal) never compiled or ran.
        // Give it the same minimal shape as the engine-less CLI build (server.zig's "none" engines module),
        // so --encrypt-link's refusal-when-unsealed gate actually runs on every host, CUDA or not.
        const no_engines = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = host, .optimize = test_optimize, .imports = &.{.{ .name = "engine_api", .module = native_modules.api }} });
        const link_refusal_tests = b.createModule(.{
            .root_source_file = b.path("zig/src/server/engines.zig"),
            .target = host,
            .optimize = test_optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "native_engines", .module = no_engines } },
        });
        b.step("test-encrypt-link-refusal-host", "--encrypt-link refused by a backend that does not seal its ranks' traffic").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = link_refusal_tests, .filters = &.{"engines: --encrypt-link"} })).step);
    }
    const feedback = b.addRunArtifact(b.addTest(.{ .root_module = native_modules.engines, .filters = &.{"the decode feedback switch"} }));
    if (b.top_level_steps.get("test-cuda-decode-feedback-host")) |top| top.step.dependOn(&feedback.step);
    const nanbeige = b.addRunArtifact(b.addTest(.{ .root_module = native_modules.engines, .filters = &.{ "Nanbeige4.3-3B on CUDA:", "keep others:" } }));
    b.step("test-nanbeige43-refusal-host", "Nanbeige4.3-3B CUDA flags refused by name and its host prompt cache row").dependOn(&nanbeige.step);
    step.dependOn(&nanbeige.step);
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = host, .optimize = test_optimize, .link_libc = true });
    const template_checks = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/tests.zig"), .target = host, .optimize = test_optimize, .link_libc = true });
    b.step("test-template-host", "Template string methods and rendering on the host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = template_checks })).step);
    const server_tests = b.createModule(.{
        .root_source_file = b.path("zig/src/server/root.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "living", .module = mods.living }, .{ .name = "core", .module = mods.core } },
    });
    b.step("test-rewind-cuts-host", "Server rewind cuts, continued prompts, warm turns and compaction without sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "rewind_cuts_test", "warm_prefix_test", "compact_test", "prefill_test", "assistant prefill:", "warm_reasoning_test", "warm_hidden_tools_test", "warm_structured_test", "warm_tool_turn_test", "glm_warm_cuts_test" } })).step);
    const pair_fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = host, .link_libc = true });
    pair_fabric.addImport("verbs", @import("tp.zig").verbsModule(b, host, .debug));
    const pair_server = b.createModule(.{ .root_source_file = b.path("zig/pair_health_tests.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "living", .module = mods.living }, .{ .name = "core", .module = mods.core }, .{ .name = "fabric", .module = pair_fabric }, .{ .name = "lanes", .module = mods.lanes } } });
    _ = @import("server.zig").addTo(b, pair_server, host, .debug);
    b.step("test-pair-health-host", "Pair failure status, public health and follower owner shutdown without sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pair_server, .filters = &.{"pair failure:"} })).step);
    const server_json = @import("server.zig").addTo(b, server_tests, host, test_optimize);
    b.step("test-request-hardening-host", "Request limits, reference decode failures and recovery without a GPU")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{
        "request_hardening_test.", "deferred_tools_test.", "slide_key.",      "slide_input.",
        "slide_audit_cli.",        "images_edits_test.",   "GGUF serve:",     "audio_literal_test.",
        "fields.",                 "status_routes.",       "kimi_text_test.", "kimi_http_test.",
        "kimi_reply_test.",
    } })).step);
    b.step("test-http-deadline-speech-host", "Pipelined request budgets, HTTP limits and X-Cfg-Gamma for every f32").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "http deadline:", "HTTP limits:", "speech metadata:" } })).step);
    b.step("test-serve-capacity-host", "--decode-gap and --queue-depth flags, startup capacity and /health capacity").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "serve capacity:", "admission CLI:", "health" } })).step);
    b.step("test-cache-why-host", "Cache miss metadata, metrics and unchanged replies with diagnostics off").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"cache why:"} })).step);
    b.step("test-cache-touch-host", "Authenticated cache handle framing and metadata-only touch route without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "cache handle:", "cache touch:" } })).step);
    b.step("test-parallel-tool-order-host", "Flash Next's positional tool results in call order on every backend").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "parallel tool order:", "Flash Next positional tool results" } })).step);
    b.step("test-stream-context-http-host", "A chat or completion stream over the window: HTTP 400 before its head").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "context http:", "--check-request refuses a 5-image", "context gate: pre-prepare" } })).step);
    // the server tests compile the real server's module, build_options included, so a route's release analyzes too
    server_tests.addOptions("build_options", build_options);
    b.step("test-mem-governor-http-host", "Governor admission reaches real whole/stream HTTP 503 with Retry-After").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"wait reasons HTTP: memory governor"} })).step);
    const lifecycle_tests = b.createModule(.{
        .root_source_file = b.path("zig/src/server/root.zig"),
        .target = host,
        .optimize = test_optimize,
        .link_libc = true,
    });
    // the plan shape is pure host arithmetic: its own step, so it runs on Windows too (the native root is POSIX)
    const plan_shape = b.createModule(.{
        .root_source_file = b.path("zig/src/native/cuda_plan_shape.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "cuda", .module = cuda } },
    });
    const plan_shape_run = b.addRunArtifact(b.addTest(.{ .root_module = plan_shape }));
    b.step("test-cuda-plan-shape-host", "The switch's CUDA plan shape: device and host rooms and the checkpoint's own tower")
        .dependOn(&plan_shape_run.step);
    if (b.top_level_steps.get("test-cuda-host")) |all| all.step.dependOn(&plan_shape_run.step);
    @import("rank_secret_host.zig").cliTests(b, host, server_tests);
    const confidential_cli = b.createModule(.{
        .root_source_file = b.path("zig/src/server/cli.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
    });
    confidential_cli.addImport("engine_api", native_modules.api);
    confidential_cli.addImport("native_engines", native_modules.engines);
    confidential_cli.addImport("core", mods.core);
    confidential_cli.addImport("tokenizer", mods.tokenizer);
    confidential_cli.addImport("template", template);
    confidential_cli.addImport("living", mods.living);
    _ = @import("server.zig").addTo(b, confidential_cli, host, .debug);
    const confidential_admission = b.createModule(.{
        .root_source_file = b.path("zig/confidential_admission_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cli", .module = confidential_cli },
            .{ .name = "native", .module = native_modules.engines },
            .{ .name = "glm_cuda", .module = native_modules.engines.import_table.get("glm_cuda").? },
        },
    });
    b.step("test-confidential-admission-host", "Confidential CLI options through real backend and family refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = confidential_admission, .filters = &.{ "confidential admission:", "CUDA prompt cache admission:" } })).step);
    const reclaim = b.createModule(.{ .root_source_file = b.path("zig/learn_reclaim_host.zig"), .target = host, .optimize = .debug, .link_libc = true });
    reclaim.addImport("cli", confidential_cli);
    reclaim.addImport("engine_api", native_modules.api);
    const paired = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/learned_pair.zig"), .target = host, .link_libc = true });
    paired.addImport("lanes", mods.lanes);
    reclaim.addImport("glm_pair", paired);
    const reclaim_step = b.step("test-learn-reclaim-host", "CLI and environment policy through Rows, Imprint and GLM paired disk accounting");
    reclaim_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = reclaim, .filters = &.{"learn reclaim:"} })).step);
    reclaim_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "stable profile:", "parse and capabilities share the table", "learned disk floor parses once", "an engine is asked for what the flags say", "--spill-gib asks the engine", "--moe-top-k:", "prompt cache disk:", "prompt precision: parsing" } })).step);
    reclaim_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"prompt_imprint_test."} })).step);
    b.step("test-responses-owner-host", "Stored and running Responses stay with their creating API key").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "Responses owner:", "a whole response keeps", "the cancel route's path", "a held name", "with API keys only", "auth scopes:" } })).step);
    const owner_socket = b.addTest(.{ .root_module = server_tests, .filters = &.{"Responses owner socket:"} });
    b.step("check-responses-owner-socket-host", "Compile authenticated Responses transport tests without listening").dependOn(&owner_socket.step);
    b.step("test-responses-owner-socket-host", "Authenticated Responses ownership over local HTTP and WebSocket sockets").dependOn(&b.addRunArtifact(owner_socket).step);
    b.step("test-repetition-api-host", "Repetition factor parsing, greedy defaults and HTTP capability admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"repetition"} })).step);
    b.step("test-prompt-memo-host", "Prepared text prompts by exact key through the actual chat preparation").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lifecycle_tests, .filters = &.{"prompt memo:"} })).step);
    const startup_receipt = b.step("test-startup-receipt-host", "Monotonic startup receipts and fail-closed readiness without devices");
    const startup_spans = b.createModule(.{ .root_source_file = b.path("zig/src/core/startup_receipt.zig"), .target = host, .link_libc = true });
    startup_receipt.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = startup_spans, .filters = &.{"startup receipt:"} })).step);
    startup_receipt.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"startup receipt:"} })).step);
    if (b.top_level_steps.get("test-boot-profile-host")) |top| top.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"boot profile:"} })).step);
    @import("q27_profile_host.zig").steps(b, server_tests);
    b.step("test-myelin-server-host", "Myelin's flags off by default, Day-0 on its own flag and install for admin keys only").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"myelin server:"} })).step);
    b.step("test-share-served-host", "TF_KV_SHARE's store as the server sees it: a prompt cache, message starts, salts").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"share served:"} })).step);
    b.step("test-wait-reasons-server-host", "The ledger's wait, refusal and failure labels in /metrics and /v1/load").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"wait reason ledger:"} })).step);
    b.step("test-inkling2-thinking-budget-host", "Inkling 2 CLI and request thinking budgets close thinking; no-budget tokens stay unchanged").dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = server_tests,
        .filters = &.{"Inkling 2 thinking budget:"},
    })).step);
    // the open-connection limit, one address's share under pressure and its flags (#3048), on Linux hosts too
    b.step("test-connection-admission-host", "Connection limit, per-address share, trusted proxies and idle shedding").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "security: ", "connection CLI:" } })).step);
    b.step("test-managed-log-host", "A managed child's log without keys in the file, its readiness and its startup tail").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "benchmark log:", "benchmark_server_test.", "benchmark_server_log_test." } })).step);
    b.step("test-admission-http-host", "Admission places over HTTP: n choices, refusals and walk-aways return every place").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"admission HTTP:"} })).step);
    b.step("test-adaptive-wire-host", "Adaptive lane evidence in whole and streamed native replies").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"spark_wire_test."} })).step);
    const flush = b.step("test-prompt-cache-flush-host", "The prompt cache flush: its hold, a cold next turn, withdrawal and who may call it");
    flush.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"prompt cache flush:"} })).step);
    flush.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"prompt cache flush"} })).step);
    b.step("test-drama-cfg-host", "Drama CFG CLI, HTTP and voice transitions without GPU execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"CFG"} })).step);
    b.step("test-speech-redraw-deadline-host", "Busy speech redraw expiry without counting an unsubmitted take").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"a busy redraw stops at its latest start"} })).step);
    b.step("test-server-keepalive-host", "Silent engine keepalives and cancellation through the threaded server").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"a silent engine's stream gets keepalives before its first token"} })).step);
    @import("proposal_vocab_host.zig").steps(b, mods.core);
    const eos_policy = b.step("test-eos-policy-host", "Shared EOS, real HfText and HTTP policy without a GPU");
    eos_policy.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"EOS policy:"} })).step);
    eos_policy.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.tokenizer, .filters = &.{"EOS policy:"} })).step);
    eos_policy.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kolibri1Module(b, host, .debug, cuda, mods.core, mods.lanes), .filters = &.{"EOS policy:"} })).step);
    b.step("test-usage-spec-host", "--usage-spec: usage.spec draft counters in OpenAI usage only when a reply drafted").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"usage spec:"} })).step);
    b.step("test-parallel-tool-calls-host", "parallel_tool_calls omitted, true and false on whole and streamed chat replies").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "parallel tool calls:", "single:" } })).step);
    b.step("test-serve-flags-host", "Serve flag parsing, the flat TOML reader and --config expansion, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "auto fit:", "--compact-at:", "--clamp-max-tokens:", "--handover:", "flat TOML:", "serve --config:", "serve --variant" } })).step);
    b.step("test-vision-image-cache-host", "Prepared images kept by model, bytes and cap within --vision-image-cache-mib").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"prepared-image cache:"} })).step);
    b.step("test-request-deadline-host", "deadline_s: the server ends a reply at its deadline with usage and ids").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"request deadline:"} })).step);
    const router = b.addRunArtifact(b.addTest(.{ .root_module = lifecycle_tests, .filters = &.{"serve --router:"} }));
    router.has_side_effects = true; // its children are /bin/sh processes and its fakes loopback sockets
    b.step("test-router-host", "serve --router: config, routing, child lifecycle and byte-for-byte relay with fake children").dependOn(&router.step);
    b.step("test-dory-cli-host", "Dory CUDA loop option forwarding and invalid-value refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"--device and --segments:"} })).step);
    b.step("test-dory-chat-host", "Dory chat template, EOS, reasoning split and qwen3_coder call on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Dory chat:"} })).step);
    b.step("test-embeddings-protocol-host", "Embedding request and response contracts without an admitted model or GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"embeddings protocol:"} })).step);
    b.step("test-embeddings-http-host", "Embedding route capability and borrowed request lifetime without a model or GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"embeddings HTTP:"} })).step);
    @import("rerank_host.zig").steps(b, server_tests);
    b.step("test-ollama-e2e-host", "Ollama routes over a loopback socket with the CPU fake engine").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"ollama HTTP:"} })).step);
    @import("safetensors_header_host.zig").steps(b, mods.core, step);
    b.step("test-runtime-capabilities-host", "Optional library discovery in actual capabilities JSON").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"runtime library:"} })).step);
    b.step("test-vision-cli-host", "Image token budgets through parsing and engine admission options without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"vision image budget:"} })).step);
    windows_port.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"hardware names"} })).step);
    @import("benchmark_group_host.zig").steps(b, &.{ cuda, mods.core, server_tests });
    b.step("test-benchmark-manifest-host", "Manifest identity through the HTTP server without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"manifest"} })).step);
    b.step("test-lesson-questions-host", "Supplied questions through the production lesson without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Lesson questions:"} })).step);
    b.step("test-grammar-metrics-host", "Grammar totals in whole and streamed replies without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"grammar timing:"} })).step);
    b.step("test-slide-input-host", "Text-only lesson admission before any engine work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"slide input:"} })).step);
    b.step("test-slide-subject-host", "Living Weights subject words: own names, questions, numbers and sentence openers").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "a fact's subject", "a told fact's subject", "supplied question", "subject swaps" } })).step);
    b.step("test-pocket-audit-host", "Read-only pocket audit probes, witnesses and CLI on the host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "pocket audit", "audit request:", "audit CLI:", "audit probe bank:", "audit endpoint:" } })).step);
    b.step("test-slide-recovery-host", "Living Weights conversation, stream and refusal-word regressions without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "lesson conversations:", "lesson stream:", "lesson writer:", "lesson refusal:" } })).step);
    b.step("test-issue-934", "Benchmark config admission and receipt regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"issue 934:"} })).step);
    b.step("test-issue-969", "First-EOS classification and incomplete benchmark messages without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"issue 969"} })).step);
    b.step("test-tool-required-host", "Required tool parsing, grammar form and constrained lane replies on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"required tools:"} })).step);
    const q27 = @import("qwen27_required.zig").modules(b, mods.lanes);
    server_tests.addImport("qwen27_mask_fake", q27.fake);
    server_tests.addImport("qwen27_masks", q27.masks);
    for (server_tests.import_table.keys(), server_tests.import_table.values()) |name, module|
        lifecycle_tests.addImport(name, module);
    b.step("test-qwen27-required-host", "Qwen27 required tool routes through the masked lane fake").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"qwen27 tool calls:"} })).step);
    b.step("test-save-graph-host", "Actual graph receipts paired with generic learner persistence failures").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Save recovery:"} })).step);
    b.step("test-slide-metrics-host", "Fixed untaught drift, supplied recall and opt-in lesson gate").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Slide metrics:"} })).step);
    b.step("test-lesson-gate-host", "Production server rounds and earlier-fact retention").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Learning persistence:"} })).step);
    b.step("test-slide-delete-host", "Single and multiple fact deletion without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "delete", "a graph file", "allocation that fails anywhere in recording" } })).step);
    b.step("test-frame-cache-identity-host", "Image frame identities through the actual shared cache").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"Frame cache:"} })).step);
    b.step("test-originals-host", "Model folder snapshots, holds and slide rollback without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{ "originals_test.", "originals_lock_test." } })).step);
    const media_gate = b.step("test-media-request-ownership-host", "Shared request ownership, image frame caches and media expansion on the CPU");
    media_gate.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api })).step);
    media_gate.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "image", "video" } })).step);
    media_gate.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.core, .filters = &.{ "qwen_vl", "video" } })).step);
    b.step("test-http-limits-host", "Total HTTP read deadlines and connection admission without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"HTTP limits:"} })).step);
    b.step("test-request-log-host", "Default text and opt-in JSON access, ended and refused log lines without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "default request log:", "json request log:" } })).step);
    b.step("test-request-log-replies-host", "Request log reply records: off writes nothing, text, usage, timings, refusals, background exclusion and the typed request line, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"request log replies:"} })).step);
    b.step("test-request-log-pdf-host", "Inline document redaction in request and journal records without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"request log:"} })).step);
    b.step("test-server-recovery-host", "Incomplete replies, token allocation and bounded SSE storage without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"Server recovery:"} })).step);
    b.step("test-request-journal-host", "The request journal's records, rotation and crash quarantine on a fake engine").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"request journal:"} })).step);
    b.step("test-prompt-progress-host", "Prompt progress on plain, fanned-out and traced Responses streams without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"prompt progress:"} })).step);
    b.step("test-prompt-interior-host", "Last-user metadata excludes later messages without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"interior prompt:"} })).step);
    const prefill = b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"assistant prefill:"} }));
    prefill.has_side_effects = true; // reads TF_TOKENIZER_DIRS on every run
    prefill.setCwd(b.path("."));
    b.step("test-prefill-host", "Continued final assistant messages on Messages and chat routes and real templates, no devices").dependOn(&prefill.step);
    b.step("test-cors-template-host", "Exact CORS and special-preserving template route regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "CORS", "apply-template:" } })).step);
    const salts = b.step("test-cache-salt-host", "Salted state, disk, Recall and per-key route isolation");
    salts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "salts:", "salts per key:", "two salts never", "a salted text prompt", "the routes:", "cache salt isolation:" } })).step);
    salts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{ "one salt keeps", "the disk store keeps salted", "a salted request neither" } })).step);
    const wsp = b.step("test-wsp-readout-host", "Opt-in readout_only probes: request contract, route refusal and default-off isolation, without devices");
    wsp.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "wsp field:", "wsp routes:" } })).step);
    wsp.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.lanes, .filters = &.{"WSP readout:"} })).step);
    b.step("test-ocr-host", "OCR route readers, shared page steps and dialects without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"ocr "} })).step);
    const stall = b.step("test-lane-stall-host", "--stall-seconds: blocked lane health, admission, recovery and exit, and SSE keepalives, without a device");
    stall.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "lane sentinel", "a silent engine" } })).step);
    const stall_core = b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"lane sentinel"} }));
    stall.dependOn(&stall_core.step);
    const stall_state = b.step("test-lane-stall-state-host", "Stall health, admission, counters and exit decisions without listening sockets");
    stall_state.dependOn(&stall_core.step);
    stall_state.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"lane sentinel"} })).step);
    b.step("test-open-health-host", "Open health identity and spawned-child nonce serialization without sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"the open health"} })).step);
    const server_bin = b.addTest(.{ .root_module = server_tests });
    // Keep compile-only ownership separate so the executable shard runs can receive the shared runtime runner.
    b.step("check-server-cpu-host", "Compile the complete HTTP server test root without executing socket fixtures").dependOn(&b.addTest(.{ .root_module = server_tests }).step);
    var server_runs: [8]*std.Build.Step.Run = undefined;
    inline for (0..server_runs.len) |shard_i| {
        const run = b.addRunArtifact(server_bin);
        run.addArg(std.fmt.comptimePrint("--tf-shard={d}/{d}", .{ shard_i, server_runs.len }));
        server_runs[shard_i] = run;
    }
    const runner_args = b.step("test-server-runner-args-host", "Actual shared server binary accepts runtime auto-fit filters and shard1/2/6 of8");
    const all_fit = b.addRunArtifact(server_bin);
    all_fit.addArg("--tf-filter=auto fit:");
    runner_args.dependOn(&all_fit.step);
    inline for ([_]usize{ 1, 2, 6 }) |shard_i| {
        const probe = b.addRunArtifact(server_bin);
        probe.addArg(std.fmt.comptimePrint("--tf-shard={d}/8", .{shard_i}));
        probe.addArg("--tf-filter=auto fit:");
        runner_args.dependOn(&probe.step);
    }
    // the 512 KiB grammar limit: a sent grammar by its text, tools by the grammar for one call (#3038)
    b.step("test-grammar-size-host", "Grammar and tool size limits before compiling, with the fake grammar library").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "a grammar over the size limit", "tools count once" } })).step);
    @import("request_starts_host.zig").steps(b, native_modules.engines, server_tests);
    const kv8 = b.step("test-inkling2-cuda-kv8-host", "Inkling 2 Mini --kv-cache fp8: FP8 rows, cache layout, window admission and its pre-open refusal, without a GPU");
    kv8.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.engines.import_table.get("inkling2").?, .filters = &.{"Inkling 2 Mini kv8:"} })).step);
    kv8.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.engines, .filters = &.{ "Inkling 2 Mini: --kv-cache fp8", "cuda.open refuses each flag" } })).step);
    const json_test = b.addRunArtifact(b.addTest(.{ .root_module = server_json }));
    const publication = b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"benchmark publication:"} }));
    b.step("test-benchmark-publication-host", "Benchmark command publication boundaries with inert effects").dependOn(&publication.step);
    b.step("test-benchmark-routing-host", "Benchmark command routing from explicit model capabilities").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"benchmark routing:"} })).step);
    b.step("test-benchmark-cancel-host", "A cancelled local benchmark saves its receipt, exits 130 and never publishes").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"a cancelled local run"} })).step);
    b.step("test-chat-cli-host", "tensorfold chat's flags, stream, history, Ctrl-C and serve child against a fake server").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"chat CLI:"} })).step);
    const start_tests = b.createModule(.{
        .root_source_file = b.path("zig/src/server/start_cli_test.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "engine_api", .module = native_modules.api },
            .{ .name = "core", .module = mods.core },
            .{ .name = "json", .module = server_json },
            .{ .name = "checkpoint_cli", .module = @import("cuda.zig").checkpointCli(b, host, .debug, false, native_modules.engines, mods.core) },
        },
    });
    const start_run = b.addRunArtifact(b.addTest(.{ .root_module = start_tests, .filters = &.{"start CLI:"} }));
    start_run.has_side_effects = true;
    const start_step = b.step("test-start-cli-host", "Automatic model choice, download consent, first reply and serve-child cleanup without devices");
    if (host.result.os.tag != .windows) {
        start_step.dependOn(&start_run.step);
        step.dependOn(&start_run.step);
    }
    const windows_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu });
    const windows_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = windows_target, .optimize = .debug, .link_libc = true });
    const windows_start = @import("server.zig").plain(b, "zig/src/server/start_cli.zig", windows_target, .debug, windows_lanes);
    const windows_api = windows_start.import_table.get("engine_api").?;
    const windows_core = windows_start.import_table.get("core").?;
    const windows_none = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = windows_target, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = windows_api }} });
    windows_start.addImport("checkpoint_cli", @import("cuda.zig").checkpointCli(b, windows_target, .debug, false, windows_none, windows_core));
    const windows_check = b.addTest(.{ .root_module = windows_start, .filters = &.{ "start CLI: Windows managed path", "second benchmark Ctrl-C", "quiet inherited writer" } });
    start_step.dependOn(&windows_check.step); // compile only: a Windows test binary is never executed
    const server_step = b.step(
        "test-server-cpu",
        "The HTTP server's unit tests (routes, templates, tool parsing) without a GPU",
    );
    // --allow-switch: the switch's lifecycle, refusals, HTTP surfaces and the review's own regressions
    b.step("test-model-switch-host", "Model switch state, admission, release rule, status surfaces and idle reload without a GPU")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "switch:", "switch text:", "switch review:", "admission:", "release:", "idle switch:", "sioq_switch:" } })).step);
    b.step("test-model-switch-diagnostics-host", "Allocation failures and switch route scope responses without sockets")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "model_switch_diagnostics_test.", "with --allow-switch a flush during a stop" } })).step);
    b.step("test-idle-unload-host", "Idle unload, reload scratch ownership and teardown without a GPU")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lifecycle_tests, .filters = &.{"idle_unload_"} })).step);
    const sleep_wake = b.step("test-sleep-wake-wiring-host", "Live idle_unload sleep/wake lifecycle, disconnect rollback, and framed spill guard wiring without a GPU");
    sleep_wake.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lifecycle_tests, .filters = &.{"sleep/wake wiring:"} })).step);
    const sleep_policy = b.createModule(.{
        .root_source_file = b.path("zig/src/server/model_sleep_wake_test.zig"),
        .target = host,
        .optimize = test_optimize,
    });
    sleep_wake.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sleep_policy })).step);
    for (server_runs) |run| {
        step.dependOn(&run.step);
        server_step.dependOn(&run.step);
    }
    step.dependOn(&json_test.step);
    server_step.dependOn(&json_test.step);
    // server goldens and Cortheon's fuzz step here when the target is not macOS, whose Metal build defines them
    if (server_steps) {
        golden_build.step(b, host, server_tests, native_modules.api, mods.tokenizer, template, native_modules.engines);
        @import("cortheon_fuzz.zig").add(b, host, native_modules.api, mods.tokenizer, template, mods.core, build_options);
        @import("stream_scan_bench.zig").add(b, host, native_modules.api, mods.tokenizer, template, mods.core);
        // the PDF render worker from this host's CUDA tensorfold-native, as metal_targets.zig has it; POSIX only
        if (host.result.os.tag != .windows) {
            const server = @import("cuda.zig").nativeServer(b, host, .debug, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision, mods.tokenizer, mods.living, build_options, false, null);
            const worker_exe = b.addOptions();
            worker_exe.addOptionPath("path", server.getEmittedBin());
            const pdf_worker = b.createModule(.{ .root_source_file = b.path("zig/src/server/pdf_worker_test.zig"), .target = host, .optimize = .debug, .link_libc = true });
            for (server_tests.import_table.keys(), server_tests.import_table.values()) |name, module| pdf_worker.addImport(name, module);
            pdf_worker.addOptions("pdf_worker_exe", worker_exe);
            const pdf_worker_run = b.addRunArtifact(b.addTest(.{ .root_module = pdf_worker, .filters = &.{"tensorfold-native PDF render worker:"} }));
            pdf_worker_run.step.dependOn(&server.step); // a step edge, so sys.zig's walk gives the server its imports
            b.step("test-pdf-worker", "The PDF render worker spawned from tensorfold-native, rendering where libpdfium is found").dependOn(&pdf_worker_run.step);
        }
    }
    @import("mcp_host.zig").add(b, server_tests, native_modules.engines, @import("cuda.zig").checkpointCli(b, host, .debug, false, native_modules.engines, mods.core), step);
    @import("stream_tool_host.zig").serving(b, server_tests);
    return .{ template, server_tests };
}
