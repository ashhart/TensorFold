//! Isolated Qwen4 Metal FITQ 1.0 contract, reader, planner and FP32/BF16 oracle host tests.
const std = @import("std");

/// Builds a shim re-exporting `fitq` from `core` so `fitq.zig` keeps one physical owner.
fn fitqShim(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    core: *std.Build.Module,
) *std.Build.Module {
    const wf = b.addWriteFiles();
    const src = wf.add("qwen4_fitq_shim.zig",
        \\const f = @import("core").checkpoint.fitq_model.format;
        \\pub const codes = f.codes;
        \\pub const decode = f.decode;
        \\pub const folder = f.folder;
        \\pub const fixture = f.fixture;
        \\pub const Code = f.Code;
        \\pub const Kind = f.Kind;
        \\pub const Record = f.Record;
        \\pub const Parts = f.Parts;
        \\pub const PartRef = f.PartRef;
        \\pub const Refusal = f.Refusal;
        \\pub const expectedParts = f.expectedParts;
        \\pub const bindParts = f.bindParts;
        \\pub const Why = f.Why;
        \\pub const Skipped = f.Skipped;
        \\pub const default_threads = f.default_threads;
        \\pub const format_magic = f.format_magic;
        \\pub const format_name = f.format_name;
        \\pub const file_extension = f.file_extension;
        \\pub const Options = f.Options;
        \\pub const Partial = f.Partial;
        \\pub const Head = f.Head;
        \\pub const Header = f.Header;
        \\pub const Index = f.Index;
        \\pub const File = f.File;
        \\
    );
    return b.createModule(.{
        .root_source_file = src,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = core }},
    });
}

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step(
        "test-qwen4-metal-fitq-host",
        "Qwen4 Metal FITQ 1.0/2.0 contract, reader, unified-memory budget, dispatch and oracle",
    );
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const core = b.createModule(.{
            .root_source_file = b.path("zig/qwen4_core_host.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
        });
        const lanes = b.createModule(.{
            .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        core.addImport("lanes", lanes);
        core.addImport("engine_api", b.createModule(.{
            .root_source_file = b.path("zig/src/core/engine_api.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "lanes", .module = lanes }},
        }));
        const ngram = b.createModule(.{
            .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const fitq_plan = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq_plan.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "fitq", .module = fitqShim(b, b.graph.host, mode, core) }},
        });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/qwen4_metal_fitq_host.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{
                .{ .name = "core", .module = core },
                .{ .name = "hybrid_ngram", .module = ngram },
            },
        });
        root.addImport("fitq_plan", fitq_plan);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen4 Metal FITQ"} }));
        step.dependOn(&run.step);
    }
}

/// Registers the macOS Qwen4 Metal evaluator (`tf-qwen4-eval`) for logits, bench, and FITQ 2.0 selftest.
pub fn qwen4EvalTarget(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    sources: *std.Build.Module,
) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen4/eval.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tensorfold", .module = engine },
            .{ .name = "kernel_sources", .module = sources },
        },
    });
    @import("qwen4.zig").metalNative(b, target, mod);
    const exe = b.addExecutable(.{ .name = "tf-qwen4-eval", .root_module = mod });
    b.step("tf-qwen4-eval", "Qwen4 / Qwen4-MoE Metal evaluator: logits, bench, and live FITQ 2.0 GPU selftest")
        .dependOn(&b.addInstallArtifact(exe, .{}).step);
}
