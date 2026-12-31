const std = @import("std");
pub fn addImports(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    addImportsAt(b, m, target, .Debug);
}
pub fn addImportsAt(b: *std.Build, m: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const core = m.import_table.get("core").?;
    const tokenizer = core.import_table.get("tokenizer").?;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const json = b.createModule(.{ .root_source_file = b.path("zig/src/server/json.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const fixtures = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/fixtures/serve/fixtures.zig"), .target = target, .optimize = optimize });
    const serve = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/serve/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "json", .module = json }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "lanes", .module = lanes }, .{ .name = "dsv41_serve_fixtures", .module = fixtures } } });
    m.addImport("lanes", lanes);
    m.addImport("json", json);
    m.addImport("tokenizer", tokenizer);
    m.addImport("dsv41_serve", serve);
    m.addImport("sessions", if (m.import_table.get("kv")) |kv| kv.import_table.get("sessions").? else @import("sessions.zig").module(b, target, optimize));
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    m.addImport("engine_api", api);
    // The execution witness's backend-neutral stamps, shard bytes and hash thread.
    m.addImport("weights_witness", b.createModule(.{ .root_source_file = b.path("zig/src/native/weights_witness.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "core", .module = core } } }));
}
pub fn steps(b: *std.Build) void {
    const diagnostics = @import("dsv41_cuda.zig").module(b, b.graph.host, "layer_hash_test.zig", false);
    b.step("test-dsv41-layer-hash-host", "DeepSeek per-layer hash receipts and off-path checks without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = diagnostics })).step);
    const source = @import("dsv41_cuda.zig").module(b, b.graph.host, "serve_engine.zig", false);
    b.step("test-dsv41-serve-host", "Tokenizer, encoder goldens and serving contracts without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = source.import_table.get("dsv41_serve").? })).step);
    b.step("test-draft-dsv41-host", "DeepSeek draft source and host capability metadata without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = source, .filters = &.{ "draft sources:", "host info:" } })).step);
    const place = @import("dsv41_cuda.zig").module(b, b.graph.host, "rank_place.zig", false);
    b.step("test-dsv41-place-host", "DeepSeek's rank place from serve's flags without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = place })).step);
    const witness = @import("dsv41_cuda.zig").module(b, b.graph.host, "cuda_witness.zig", false);
    b.step("test-dsv41-witness-host", "DeepSeek's execution witness path and bound files without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = witness })).step);
    const verdicts = @import("dsv41_cuda.zig").module(b, b.graph.host, "sched_verdict_test.zig", false);
    b.step("test-dsv41-wait-reasons-host", "DeepSeek planner verdicts reach the load ledger as their wait reasons, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = verdicts })).step);
    inline for (.{ false, true }) |cross| {
        const target = if (cross) b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu }) else b.graph.host;
        const root = @import("dsv41_cuda.zig").moduleAt(b, target, if (cross) .Debug else .ReleaseSafe, "device_host_test.zig", cross);
        const tests = b.addTest(.{ .root_module = root });
        if (cross) {
            _ = tests.getEmittedBin();
            b.step("compile-dsv41-device-host", "Emit Linux model, drafting, rows and session adapters").dependOn(&tests.step);
            const cli = b.addExecutable(.{ .name = "tf-dsv41", .root_module = @import("dsv41_cuda.zig").module(b, target, "tool_main.zig", true) });
            _ = cli.getEmittedBin();
            b.step("compile-dsv41-tool", "Emit actual Linux DeepSeek host and GPU-check CLI, never execute").dependOn(&cli.step);
            b.step("compile-dsv41-server", "Emit actual Linux server with the DeepSeek lane engine, never execute").dependOn(&server(b, target).step);
            const sampler = b.addExecutable(.{ .name = "tf-dsv41-samp", .root_module = @import("dsv41_cuda.zig").module(b, target, "sampling_check.zig", true) });
            _ = sampler.getEmittedBin();
            b.step("compile-dsv41-sampler", "Emit the actual Linux sampler check, never execute").dependOn(&sampler.step);
        } else {
            b.step("test-dsv41-device-host", "Host checks of actual row and device plans, no device work").dependOn(&b.addRunArtifact(tests).step);
            const uploads = b.addTest(.{ .root_module = root, .filters = &.{ "sampling upload:", "sampling proposals: invalid temperature" } });
            b.step("test-dsv41-sampling-upload-host", "Sampler pinned upload ownership and launch refusals without a GPU").dependOn(&b.addRunArtifact(uploads).step);
            const selected = b.addTest(.{ .root_module = root, .filters = &.{ "layer hash:", "Draft state:", "row mode:", "session protocol:", "restore identity:" } });
            b.step("test-dsv41-diagnostic-integration-host", "DeepSeek trace, row and session integration without the full AOT enumeration").dependOn(&b.addRunArtifact(selected).step);
            const stall = b.addTest(.{ .root_module = root, .filters = &.{ "token recorder:", "round progress:", "snapshot stall:", "KV union stall:" } });
            b.step("test-dsv41-stall-host", "DeepSeek stall progress, recorder forwarding and refusal ownership without devices").dependOn(&b.addRunArtifact(stall).step);
            const snapshots = b.addTest(.{ .root_module = root, .filters = &.{ "Snapshot state: blob allocation", "Snapshot state: parking peak" } });
            b.step("test-rows-dsv41-snapshot-host", "Borrowed snapshot blobs preserve bytes and descriptors across allocation failures").dependOn(&b.addRunArtifact(snapshots).step);
            const startup = b.addTest(.{ .root_module = root, .filters = &.{"DeepSeek strict env:"} });
            b.step("test-dsv41-startup-env-host", "Actual DeepSeek startup environment checks before resources").dependOn(&b.addRunArtifact(startup).step);
        }
    }
    inline for (.{ false, true }) |cross| {
        const target = if (cross) b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu }) else b.graph.host;
        const m = @import("dsv41_cuda.zig").module(b, target, "draft_host_test.zig", cross);
        const test_bin = b.addTest(.{ .root_module = m });
        if (cross) {
            _ = test_bin.getEmittedBin();
            b.step("compile-dsv41-draft", "Emit Linux sampling and host drafting tests").dependOn(&test_bin.step);
        } else {
            b.step("test-dsv41-draft", "Keyed sampling, DSpark and shared lane core host tests").dependOn(&b.addRunArtifact(test_bin).step);
            const proposals = b.addTest(.{ .root_module = m, .filters = &.{ "sampling proposals:", "sampled rows on two ranks" } });
            b.step("test-dsv41-sampling-proposals-host", "Rank agreement, exceptional rows and exact reference proposal resolution").dependOn(&b.addRunArtifact(proposals).step);
        }
    }
    const headk4 = b.step("test-dsv41-headk4-host", "HeadK4 opt-in 4-bit Markov head: off builds nothing, calibration, bf16 parity, exact commits");
    const k4_unit = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/draft/headk4_test.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    headk4.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = k4_unit })).step);
    const k4_unit_safe = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/draft/headk4_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    headk4.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = k4_unit_safe })).step);
    const k4_lanes = @import("dsv41_cuda.zig").module(b, b.graph.host, "draft_host_test.zig", false);
    headk4.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = k4_lanes, .filters = &.{"HeadK4 lanes:"} })).step);
    const rows_safe = @import("dsv41_cuda.zig").moduleAt(b, b.graph.host, .ReleaseSafe, "draft_host_test.zig", false);
    b.step("test-dsv41-prompt-rows-safe", "DeepSeek-V4.1 logprob pieces and prompt rows under steps in ReleaseSafe").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rows_safe, .filters = &.{ "DeepSeek logprobs:", "DeepSeek prompt rows:" } })).step);
    const warm_turns_mod = @import("dsv41_cuda.zig").module(b, b.graph.host, "warm_turns_test.zig", false);
    b.step("test-dsv41-warm-turns-host", "DeepSeek-V4.1 idle-only warm_turns gating, zero post-yield GPU work, savePrompt reuse and accounting").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = warm_turns_mod })).step);
}

fn server(b: *std.Build, target: std.Build.ResolvedTarget) *std.Build.Step.Compile {
    return serverOn(b, target, .Debug, @import("dsv41_cuda.zig").module(b, target, "serve_engine.zig", true));
}

/// tensorfold-dsv41, the native server over the DeepSeek lane `engine`, its own modules at `optimize`.
pub fn serverOn(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: *std.Build.Module) *std.Build.Step.Compile {
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", @import("../../build.zig.zon").version);
    build_options.addOption(bool, "is_release", false);
    build_options.addOption(bool, "slide_test_hooks", false);
    return serverWith(b, target, optimize, engine, build_options, false);
}

/// Root module for tensorfold-dsv41 with caller `build_options` (`-Dversion`, `is_release`) and optional `strip`.
pub fn serverModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: *std.Build.Module, build_options: *std.Build.Step.Options, strip: bool) *std.Build.Module {
    const api = engine.import_table.get("engine_api").?;
    const tokenizer = engine.import_table.get("tokenizer").?;
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const cli = @import("cuda.zig").checkpointCli(b, target, optimize, null, engine, engine.import_table.get("core").?);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = if (strip) true else null,
        .imports = &.{ .{ .name = "core", .module = engine.import_table.get("core").? }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engine }, .{ .name = "checkpoint_cli", .module = cli } },
    });
    m.addImport("lanes", engine.import_table.get("lanes").?);
    m.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    m.addImport("qwen4_release", @import("server.zig").qwen4Release(b, m, target, optimize));
    m.addOptions("build_options", build_options);
    // the server's json and the family's text side share the engine's serving module (one `dsv41_serve`)
    m.addImport("json", engine.import_table.get("dsv41_serve").?.import_table.get("json").?);
    m.addImport("dsv41_serve", engine.import_table.get("dsv41_serve").?);
    m.addImport("dsv41_chat", engine.import_table.get("dsv41_serve").?);
    m.addImport("uocr_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/uocr/chat.zig"), .target = target, .optimize = optimize }));
    m.addImport("ernie5_5_chat", b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/chat.zig"), .target = target, .optimize = optimize }));
    // the server's Drama voice catalog reads the prompt builder; this engine set has no drama3 family to share
    m.addImport("drama_prompt", b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/prompt.zig"), .target = target, .optimize = optimize }));
    // likewise ZONOS3's request side, which tells its release folder by its files
    m.addImport("zonos_request", b.createModule(.{ .root_source_file = b.path("zig/src/families/zonos3/request.zig"), .target = target, .optimize = optimize }));
    return m;
}

/// Release-ready tensorfold-dsv41 executable using caller `build_options` and optional debug stripping.
pub fn serverWith(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, engine: *std.Build.Module, build_options: *std.Build.Step.Options, strip: bool) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{ .name = "tensorfold-dsv41", .root_module = serverModule(b, target, optimize, engine, build_options, strip) });
    _ = exe.getEmittedBin();
    return exe;
}
