//! The server's shared JSON values, available to server and family modules.
const std = @import("std");

/// The web launcher uses fake PATH tools and no model, network or device.
pub fn webHostTests(b: *std.Build, all: *std.Build.Step) void {
    @import("request_access_host.zig").steps(b, all);
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/web_cli.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }) });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    b.step("test-web-cli-host", "Web launcher consent, version pins and fake PATH tools without network").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// Ollama body translation and refusals, no server or device.
pub fn ollamaHostTests(b: *std.Build, all: *std.Build.Step) void {
    const json_mod = json(b, b.graph.host, .Debug);
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/ollama_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "json", .module = json_mod }},
    }) });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    b.step("test-ollama-host", "Ollama request translation, option refusals and NDJSON framing").dependOn(&run.step);
    all.dependOn(&run.step);
    geminiHostTests(b, all);
}

/// Gemini v1beta path parsing, request/response translation and SSE/JSON framing without a server or device.
pub fn geminiHostTests(b: *std.Build, all: *std.Build.Step) void {
    const json_mod = json(b, b.graph.host, .Debug);
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/gemini_translate_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "json", .module = json_mod }},
    }) });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    b.step("test-gemini-translate-host", "Gemini v1beta path parsing, request/response translation and framing").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// The launch command's child environment and refusals, without a network or an agent.
pub fn launchHostTests(b: *std.Build, all: *std.Build.Step) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/launch_cli.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }) });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    b.step("test-launch-cli-host", "Launch agent registry, child environment and refusals without network").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// Boot work a plain serve leaves out, without a GPU, a checkpoint or the server's other modules.
pub fn bootHostTests(b: *std.Build, all: *std.Build.Step) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/boot_host_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }) });
    const run = b.addRunArtifact(tests);
    b.step("test-server-boot-host", "Boot work a plain serve leaves out, without a GPU or a checkpoint").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// --confidential's loader policy over Level Zero: XPU discovery and initialization ask it before any open.
pub fn confidentialXpuHostTests(b: *std.Build, all: *std.Build.Step) void {
    if (b.graph.host.result.os.tag == .windows) return; // Level Zero and std.DynLib: Linux and macOS only
    const ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = b.graph.host, .link_libc = true });
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/xpu/confidential_loader_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "ze", .module = ze }},
    }) });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true;
    b.step("test-confidential-xpu-host", "--confidential refuses Level Zero's loader for XPU discovery and init").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// The server's JSON values as a module (zig/src/server/json.zig), so a family's serving code shares them.
pub fn json(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/server/json.zig"),
        .target = target,
        .optimize = optimize,
    });
}

pub fn startModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, checkpoint: *std.Build.Module, api: *std.Build.Module, core: *std.Build.Module, j: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/server/start_cli.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "checkpoint_cli", .module = checkpoint }, .{ .name = "engine_api", .module = api }, .{ .name = "core", .module = core }, .{ .name = "json", .module = j } },
    });
}

/// Attach the server's shared core, JSON and family modules where the build supplied none.
pub fn addTo(
    b: *std.Build,
    m: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    if (!m.import_table.contains("core")) m.addImport("core", b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    if (!m.import_table.contains("living")) m.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    const j = json(b, target, optimize);
    m.addImport("json", j);
    m.addImport("dsv41_chat", b.createModule(.{
        .root_source_file = b.path("zig/src/families/deepseek_v41/serve/template.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "json", .module = j }},
    }));
    m.addImport("uocr_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/uocr/chat.zig"), .target = target, .optimize = optimize }));
    m.addImport("ernie5_5_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/chat.zig"), .target = target, .optimize = optimize }));
    // Use the engines' ZONOS3 family when built (one module per file), else its host half alone.
    if (if (m.import_table.get("native_engines")) |engines| engines.import_table.get("zonos3") else null) |zonos3| {
        const source = b.addWriteFiles().add("zonos_request.zig",
            \\const r = @import("zonos3").request;
            \\pub const config = r.config;
            \\pub const prompt = r.prompt;
            \\pub const release = r.release;
            \\pub const voices = r.voices;
            \\pub const steering = r.steering;
            \\pub const steer_bundle = r.steer_bundle;
            \\pub const laci = r.laci;
            \\pub const short_text = r.short_text;
            \\pub const edit = r.edit;
            \\pub const edit_plan = r.edit_plan;
            \\pub const difflib = r.difflib;
            \\pub const align_words = r.align_words;
            \\pub const speaker = @import("zonos3").speaker;
            \\pub const temperature = r.temperature;
            \\pub const top_p = r.top_p;
            \\pub const top_k = r.top_k;
            \\pub const silence_frames = r.silence_frames;
            \\pub const reference_frames = r.reference_frames;
        );
        m.addImport("zonos_request", b.createModule(.{ .root_source_file = source, .target = target, .optimize = optimize, .imports = &.{.{ .name = "zonos3", .module = zonos3 }} }));
    } else m.addImport("zonos_request", b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/request.zig"), .target = target, .optimize = optimize }));
    const family = if (m.import_table.get("native_engines")) |engines| engines.import_table.get("drama3") else null;
    if (family) |drama3| {
        const source = b.addWriteFiles().add("drama_prompt.zig",
            \\pub const Reference = @import("drama3").prompt.Reference;
            \\pub const Built = @import("drama3").prompt.Built;
            \\pub const build = @import("drama3").prompt.build;
        );
        m.addImport("drama_prompt", b.createModule(.{
            .root_source_file = source,
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "drama3", .module = drama3 }},
        }));
    } else {
        m.addImport("drama_prompt", b.createModule(.{
            .root_source_file = b.path("zig/src/families/drama3/prompt.zig"),
            .target = target,
            .optimize = optimize,
        }));
    }
    m.addImport("qwen4_release", qwen4Release(b, m, target, optimize));
    if (m.import_table.get("engine_api")) |api| if (api.import_table.get("lanes")) |lanes| m.addImport("lanes", lanes);
    // a build whose engines learn hands the server their own living module; the rest read only its families
    if (m.import_table.get("living") == null) m.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    return j;
}

/// Qwen4's release identity: use the engines' qwen4 when built (one module per file), else the file alone.
pub fn qwen4Release(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const alone = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/tfq_release.zig"), .target = target, .optimize = optimize });
    const engines = m.import_table.get("native_engines") orelse return alone;
    // Metal engines get qwen4 in the closing walk (sys.zig); wire it here as that walk would, so both share it.
    const root = engines.root_source_file orelse return alone;
    if (!engines.import_table.contains("qwen4") and root == .src_path and std.mem.endsWith(u8, root.src_path.sub_path, "native/metal.zig"))
        @import("qwen4.zig").metalNative(b, engines.resolved_target orelse target, engines);
    const family = engines.import_table.get("qwen4") orelse return alone;
    const source = b.addWriteFiles().add("qwen4_release.zig", "pub const v2b = @import(\"qwen4\").family.tfq_release.v2b;\n");
    return b.createModule(.{ .root_source_file = source, .target = target, .optimize = optimize, .imports = &.{.{ .name = "qwen4", .module = family }} });
}

/// Isolated server tests share family limits and checkpoint CLI over the test root's existing core owner.
pub fn testImports(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    m.addImport("nemotron_limits", b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/limits.zig"), .target = target, .optimize = optimize }));
    if (!m.import_table.contains("glm_ocr_processor")) if (m.import_table.get("core")) |core| {
        m.addImport("glm_ocr_processor", b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_ocr/processor.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }));
    };
    if (!m.import_table.contains("checkpoint_cli")) if (m.import_table.get("core")) |core| {
        const api = m.import_table.get("engine_api").?;
        const engines = m.import_table.get("native_engines") orelse b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "engine_api", .module = api }} });
        m.addImport("checkpoint_cli", @import("cuda.zig").checkpointCli(b, target, optimize, null, engines, core));
    };
}

/// Ling 3.2's chat tests in a module of their own: they compile without the rest of the server's tests.
fn lingChat(b: *std.Build, server: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/server/ling_reply_test.zig"),
        .target = server.resolved_target,
        .optimize = server.optimize,
        .link_libc = true,
    });
    var it = server.import_table.iterator();
    while (it.next()) |e| m.addImport(e.key_ptr.*, e.value_ptr.*);
    return m;
}

/// Tool parsing and actual chat visibility checks share the aggregate's real modules.
pub fn toolHostTests(b: *std.Build, parser: *std.Build.Module, server: *std.Build.Module, all: *std.Build.Step) void {
    @import("host_ci.zig").toolGuards(b, server, all);
    b.step("test-chat-render-host", "POST /v1/chat/completions/render: the chat route's prompt ids, refusals and key gate, no run").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "chat render:", "auth scopes:" } })).step);
    const mem_refusal = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"memory refusal contract:"} }));
    b.step("test-memory-refusal-contract-host", "Fail-closed HTTP 500/503/413 JSON refusal contracts under OOM and memory pressure").dependOn(&mem_refusal.step);
    all.dependOn(&mem_refusal.step);
    const prefill_route = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "prefill route:", "auth scopes:" } }));
    b.step("test-prefill-route-host", "POST /v1/prefill: opt-in prefill-ahead, per-key cache isolation, refusals and auth scopes").dependOn(&prefill_route.step);
    all.dependOn(&prefill_route.step);
    b.step("test-muse-glimmer-schema-host", "Muse Glimmer chat templates get a json response_format; HfText and the chat route, no run").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"muse_schema_test."} })).step);
    b.step("test-recipient-grammar-host", "Muse replies under response_format: the grammar the engine gets and the reply read back, no run").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "recipient grammar:", "recipient replies:", "recipient cut:", "structure field:", "tool_grammar.", "tool_grammar_auto_test." } })).step);
    b.step("test-tool-grammar-xml-host", "XML tool parameter schema sanitization and style isolation without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "tool_grammar.", "tool_grammar_xml_schema." } })).step);
    b.step("test-handoff-transport-host", "HTTP handoff transport admission through the real lane host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"completion_prompt_test."} })).step);
    const media = b.step("test-media-prefix-host", "Full media cache identities and literal template markers without devices");
    media.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "media prefix:", "image_key.", "images_video_marker_test.", "audio." } })).step);
    media.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server.import_table.get("engine_api").?, .filters = &.{ "media prefix:", "queued cache:" } })).step);
    b.step("test-qwen4-release-assets-host", "Pinned Qwen4 release tokenizer assets and named refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"Qwen4 release assets:"} })).step);
    const pool_after_warmup = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "CUDA pool after warmup:", "profile line:", "stable profile:", "capability audit: environment" } }));
    pool_after_warmup.has_side_effects = true;
    b.step("test-cuda-pool-report-host", "CUDA sizing device report and counted profile without devices").dependOn(&pool_after_warmup.step);
    const memory_pressure = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"memory pressure: /memory"} }));
    b.step("test-memory-pressure-status-host", "Prompt-cache memory-pressure fields in /memory without devices").dependOn(&memory_pressure.step);
    const strict = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "Responses strict", "Responses custom", "Responses deferred", "Responses foreground streamed failures", "Responses continuation flushes", "Responses interleaved" } }));
    strict.has_side_effects = true;
    b.step("test-responses-strict-host", "Responses default compatibility, explicit strict policy and per-request custom tools").dependOn(&strict.step);
    const complete_server = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "responses_background", "responses_durable", "responses_event_log", "responses_render", "responses_reply", "responses_tools", "responses_translate", "responses_strict", "responses_namespace", "tool_parse.", "tool_specs.", "tool_custom.", "tool_json_cut.", "tool_stream.", "tool_stream_test.", "tool_stream_scale_test.", "tool_streaming.", "tool_required_test.", "kimi_stream_test.", "kimi_reply.", "workspace_test.", "workspace_read.", "workspace_manifest" } }));
    complete_server.has_side_effects = true;
    b.step("test-responses-server-host", "Responses, tool parsers and workspace contracts through the actual server modules").dependOn(&complete_server.step);
    const images = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "image sequence", "image progress:", "images_generations_test." } }));
    b.step("test-images-host", "Image route counts, seeds, step streams, previews and cancellation without devices").dependOn(&images.step);
    b.step("test-serve-drafter-host", "Serve drafter selection without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"serve drafter:"} })).step);
    b.step("test-server-panic-hardening-host", "ReleaseSafe panic hardening across server parsers and status endpoints").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"panic hardening:"} })).step);
    const precog_host = b.step("test-precog-host", "PreCogKV parameter validation, CLI gating, and batch prompt-cache isolation");
    precog_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"precog_param:"} })).step);
    precog_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server.import_table.get("engine_api").?, .filters = &.{"prompt_cache reply keep: external_splice"} })).step);
    const video_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const video_mod = @import("server.zig").plain(b, "zig/src/server/video_tests_root.zig", b.graph.host, .debug, video_lanes);
    const videos_test = b.addTest(.{ .root_module = video_mod, .filters = &.{ "videos_generations_test.", "video_jobs_test.", "videos_auth_test." } });
    const videos = b.addRunArtifact(videos_test);
    b.step("test-videos-host", "Async video jobs: lifecycle, queue, cancellation, TTL, LRU, auth and ownership").dependOn(&videos.step);
    b.step("check-videos-host", "Compile the async video host tests without running them").dependOn(&videos_test.step);
    const media_jobs = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"media jobs:"} }));
    b.step("test-media-jobs-host", "Durable media admission, ownership, cancellation, recovery and retention without devices").dependOn(&media_jobs.step);
    testImports(b, parser, b.graph.host, .debug);
    testImports(b, server, b.graph.host, .debug);
    const delta = b.createModule(.{ .root_source_file = b.path("zig/src/server/keepalive_delta.zig"), .target = b.graph.host, .imports = &.{.{ .name = "json", .module = b.createModule(.{ .root_source_file = b.path("zig/src/server/json.zig"), .target = b.graph.host }) }} });
    b.step("test-keepalive-delta-host", "TF_SSE_KEEPALIVE_DELTA's chunk and pass-through, without the server or sockets").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = delta })).step);
    b.step("test-keepalive-host", "Silent-stream keepalives: comments, pings and the opt-in empty content delta").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"keepalive"} })).step);
    b.step("test-token-stream-host", "Native token streams, semantic anchors and cancellation without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"token stream:"} })).step);
    b.step("test-responses-tool-thinking-host", "Named tool namespaces and open-thinking post-tool prose through HTTP").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"responses tool/thinking:"} })).step);
    b.step("test-thinking-tail-host", "Finished calls before a think close, whole and streamed without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"thinking tail:"} })).step);
    const ling_chat = b.addTest(.{ .root_module = lingChat(b, server), .filters = &.{"Ling chat:"} });
    b.step("test-ling-chat-host", "Ling 3.2 reasoning and tool calls through the chat route, no devices")
        .dependOn(&b.addRunArtifact(ling_chat).step);
    b.step("test-ernie5_5-chat-host", "ERNIE 5.5's built-in chat template against the release's encoder, no devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"ERNIE 5.5 chat:"} })).step);
    const background = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"background Responses:"} }));
    b.step("test-responses-background-host", "Background response completion, cancellation and ownership without sockets").dependOn(&background.step);
    const workspace = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "workspace completions", "workspace warm", "workspace source", "workspace CLI", "workspace tokenizer", "workspace compaction" } }));
    b.step("test-workspace-server-host", "Exact workspace prompt IDs, cache reuse, restart and source refusals").dependOn(&workspace.step);
    const durable = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"durable Responses"} }));
    b.step("test-responses-durable-host", "Owner-bound durable Responses restart, retry and exact history recovery").dependOn(&durable.step);
    const render_receipt = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"Responses render receipt:"} }));
    b.step("test-responses-render-host", "Exact Responses prompt IDs, route parity and admitted-worker identity refusal").dependOn(&render_receipt.step);
    const custom = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "Responses custom", "Responses deferred", "Responses malformed freeform", "Responses drops only", "a call delta that names", "Server recovery: Responses grows" } }));
    b.step("test-responses-custom-host", "Freeform/deferred tool replay, exact custom events and incomplete terminal behavior").dependOn(&custom.step);
    const environment = b.step("test-environment-report-host", "Named environment discovery, new registry rows and startup reporting");
    environment.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: environment", "stable profile:", "profile line:" } })).step);
    b.step("test-spill-age-flags-host", "Retention flag admission and existing day-to-second parsing without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "spill age storage flags:", "--spill-max-age bounds" } })).step);
    const logprobs = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "logprobs_test", "kept_probs", "logprob combinations:", "completions echo:" } }));
    b.step("test-logprob-offers-host", "Logprob and kept-set refusals, entries across reply channels, and echo").dependOn(&logprobs.step);
    const limits = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"limit pins:"} }));
    b.step("test-limit-pins-host", "Documented request and flag limits pinned at their bounds").dependOn(&limits.step);
    const deps = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"flag deps:"} }));
    b.step("test-flag-deps-host", "Flag dependencies: needs, refusals and build gates at the CLI").dependOn(&deps.step);
    const embedding_residency = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "--embedding-residency accepts only", "embedding residency is forwarded only", "EXLR8 variant reaches" } }));
    b.step("test-embedding-residency-cli-host", "Embedding residency choices reach native CUDA requests and reject unknown values").dependOn(&embedding_residency.step);
    all.dependOn(&embedding_residency.step);
    const hc_cascade_cli = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"HC-Cascade CLI:"} }));
    b.step("test-hc-cascade-cli-host", "HC-Cascade CLI flags, mode overrides and request forwarding without devices").dependOn(&hc_cascade_cli.step);
    all.dependOn(&hc_cascade_cli.step);
    const models = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"model discovery"} }));
    b.step("test-model-discovery-host", "Loaded context and reasoning offers for each model discovery entry").dependOn(&models.step);
    b.step("test-decision-context-host", "Decision context classification through actual HTTP errors").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: decision context", "prompt past the context", "System One" } })).step);
    b.step("test-capability-env-host", "Environment discovery subset and complete profile registry").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: environment", "stable profile:", "env defaults:" } })).step);
    b.step("test-model-idle-host", "Model discovery and idle reload snapshots without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: model discovery waits", "idle", "model discovery" } })).step);
    b.step("test-effort-capabilities-host", "CLI effort choices and parsed defaults against request fields").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: effort", "parse and capabilities share the table" } })).step);
    b.step("test-effort-discovery-host", "Effective reasoning defaults and template effort discovery").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "capability audit: model discovery", "model discovery", "effort" } })).step);
    const phases = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "queue phase", "render exposes", "render counts", "metrics name" } }));
    b.step("test-phase-metrics-host", "Off-by-default queue phase rendering and existing metric families").dependOn(&phases.step);
    const offers = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "model discovery", "engine capability reader:" } }));
    b.step("test-model-capabilities-host", "Per-model offers agree with the flags used for request refusals").dependOn(&offers.step);
    const tool_choice = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "tool choice admission:", "required tools:", "structure field:", "auto tools:" } }));
    b.step("test-tool-choice-admission-host", "Required and named tool choices without a grammar refused before prompt work; grammar paths unchanged").dependOn(&tool_choice.step);
    all.dependOn(&tool_choice.step);
    const request_limits = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "request limits:", "model discovery", "capability audit" } }));
    b.step("test-request-limits-host", "Per-request limits in /v1/models and the banner, and --check-request's live refusals").dependOn(&request_limits.step);
    all.dependOn(&request_limits.step);
    const drafts = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"draft sources:"} }));
    b.step("test-draft-line-host", "Serving line draft provenance without devices").dependOn(&drafts.step);
    all.dependOn(&drafts.step);
    const scopes = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"auth scopes"} }));
    scopes.has_side_effects = true;
    b.step("test-key-scopes-host", "Key-file scopes: exact route grants, stateless Responses and refusals over sockets").dependOn(&scopes.step);
    const witnessed = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"execution witness"} }));
    witnessed.has_side_effects = true;
    b.step("test-execution-witness-host", "The opt-in execution witness: parts, scopes, reload epochs and refusals over sockets").dependOn(&witnessed.step);
    const confidential = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"confidential"} }));
    b.step("test-confidential-host", "--confidential: the flags and variables it refuses, and no core dumps").dependOn(&confidential.step);
    const profile_line = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"profile line:"} }));
    profile_line.has_side_effects = true;
    b.step("test-profile-line-host", "Profile start-up line scoping against the tree's real backend names").dependOn(&profile_line.step);
    const admitted = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"admission"} }));
    admitted.has_side_effects = true;
    b.step("test-admission-host", "Opt-in in-flight caps and per-key rates: limits, 429s over sockets, metrics").dependOn(&admitted.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = parser }));
    all.dependOn(&run.step);
    b.step("test-tool-parse-host", "Tool parser visibility, schemas and single-call limits without devices").dependOn(&run.step);
    const normalized = b.addRunArtifact(b.addTest(.{ .root_module = parser, .filters = &.{"schema normalization:"} }));
    b.step("test-tool-schema-normalize-host", "Opt-in lossless schema conversion, refusal budgets and streaming/family parity").dependOn(&normalized.step);
    const http = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"tool visibility HTTP:"} }));
    http.has_side_effects = true;
    b.step("test-tool-visibility-http-host", "Rejected tool envelopes survive actual chat JSON and SSE replies").dependOn(&http.step);
    const glm_commit = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"GLM commit:"} }));
    b.step("test-tool-glm-commit-host", "GLM envelope commitment, whole/SSE parity and kept counters without a socket").dependOn(&glm_commit.step);
    const stream_regressions = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "tool_glm_stream_test.", "tool_stream_test.", "tool_cut_test.", "tool_json_cut_routes_test.", "tool_dsml_stream_test." } }));
    b.step("test-tool-stream-regressions-host", "Tool delta, GLM, DSML and length-cut regressions without devices").dependOn(&stream_regressions.step);
    const finish = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"tool finish:"} }));
    b.step("test-tool-finish-host", "A capped tool reply's finish_reason, whole and streamed, without devices").dependOn(&finish.step);
    const windows = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "Nemotron window:", "model discovery", "thinking reserve" } }));
    b.step("test-nemotron-window-host", "Nemotron advertised capacity and unchanged chat admission without devices").dependOn(&windows.step);
    b.step("test-handover-review-host", "Handover request, error mapping and HTTP lifecycle without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "handover", "--handover:" } })).step);
    b.step("test-handoff-request-host", "Handoff request fields and reply-limit refusals without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "handoff", "remote prefill", "remote prefix", "a pulled prefix" } })).step);
    b.step("test-thinking-request-host", "Client refusals and internal note and lesson requests without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"thinking request:"} })).step);
    b.step("test-thinking-benchmark-host", "Benchmark thinking capability and request bodies without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"thinking benchmark:"} })).step);
    const deepseek = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"DeepSeek chat:"} }));
    deepseek.has_side_effects = true;
    all.dependOn(&deepseek.step);
    b.step("test-server-deepseek-chat-host", "Native DeepSeek prompt goldens, provenance and missing-template HTTP refusal").dependOn(&deepseek.step);
    const inkling = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "Inkling 2 reply:", "Inkling 2 parse:" } }));
    inkling.has_side_effects = true;
    all.dependOn(&inkling.step);
    b.step("test-server-inkling2-reply-host", "Inkling 2 native reply split, tools and default-model isolation without devices").dependOn(&inkling.step);
    const gguf_serve = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"GGUF serve:"} }));
    all.dependOn(&gguf_serve.step);
    b.step("test-gguf-serve-host", "GGUF server admission, HfText BPE/SPM loading, Jinja templates and witness stamps without devices").dependOn(&gguf_serve.step);
    const fim = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"completions suffix:"} }));
    fim.has_side_effects = true; // reads TF_TOKENIZER_DIRS on every run
    b.step("test-completions-fim-host", "Completions' suffix: FIM prompts and end tokens through a real HfText, and TF_TOKENIZER_DIRS' tokenizers").dependOn(&fim.step);
    const quoted = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"quoted markers:"} }));
    quoted.has_side_effects = true; // reads TF_TOKENIZER_DIRS on every run
    b.step("test-quoted-markers-host", "Quoted added-token spellings through the chat route with TF_TOKENIZER_DIRS' tokenizers").dependOn(&quoted.step);
}

/// The server module rooted at `root` without native engines: the fake server or a test among its sources.
pub fn plain(b: *std.Build, root: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, lanes: *std.Build.Module) *std.Build.Module {
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize });
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = optimize });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "tokenizer", .module = tokenizer }} });
    const m = b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "engine_api", .module = api },
        .{ .name = "tokenizer", .module = tokenizer },
        .{ .name = "template", .module = template },
        .{ .name = "core", .module = core },
    } });
    _ = addTo(b, m, target, optimize);
    testImports(b, m, target, optimize);
    return m;
}

/// The CPU-only fake server and the engine-less CLI into zig-out/server/ (zig build server-cpu), for build.sh.
pub fn cpuArtefacts(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, all: *std.Build.Step) void {
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    // the fake server: the server module with no native engines, so addTo takes the plain drama prompt
    const server_mod = plain(b, "zig/src/server/root.zig", target, optimize, lanes);
    const api = server_mod.import_table.get("engine_api").?;
    const tokenizer = server_mod.import_table.get("tokenizer").?;
    const template = server_mod.import_table.get("template").?;
    const core = server_mod.import_table.get("core").?;
    const none = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "engine_api", .module = api }} });
    const fake = b.addExecutable(.{ .name = "fake_serve", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/server/fake_serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "server", .module = server_mod }, .{ .name = "engine_api", .module = api } },
    }) });
    const server_install = b.addInstallArtifact(fake, .{ .dest_dir = .{ .override = .{ .custom = "server" } } });

    // the engine-less CLI: main.zig over the none engines, the checkpoint subcommands' own module included
    const cli = @import("cuda.zig").checkpointCli(b, target, optimize, null, none, core);
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "engine_api", .module = api },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "template", .module = template },
            .{ .name = "native_engines", .module = none },
            .{ .name = "checkpoint_cli", .module = cli },
        },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    _ = addTo(b, exe.root_module, target, optimize);
    const cli_install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "server" } } });

    const step = b.step("server-cpu", "The CPU-only fake server and engine-less CLI into zig-out/server");
    step.dependOn(&server_install.step);
    step.dependOn(&cli_install.step);

    const python = if (target.result.os.tag == .windows) "python" else "python3";
    const prebind = b.addSystemCommand(&.{ python, "-B", "-S" });
    prebind.addFileArg(b.path("zig/tests/server/serve_prebind_check.py"));
    prebind.addArtifactArg(exe);
    prebind.has_side_effects = true;
    const prebind_step = b.step("test-serve-prebind-cli-host", "Occupied-port startup through the real serve CLI without a model");
    prebind_step.dependOn(&prebind.step);
    all.dependOn(prebind_step);
}
