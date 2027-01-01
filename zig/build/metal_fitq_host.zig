//! Isolated Metal FITQ storage, arithmetic and source contracts on hosts without a GPU.
const std = @import("std");
pub fn steps(b: *std.Build, engine: *std.Build.Module, all: *std.Build.Step) *std.Build.Step {
    const step = b.step("test-metal-fitq-host", "Metal FITQ 1.0 file tiles, FP32 oracle, dispatch and residency contracts");
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
        const records = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/fitq_metal_records.zig"), .target = b.graph.host });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "fitq", .module = fitq }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "records", .module = records } },
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Metal FITQ"} }));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    const moe_step = b.step("test-metal-fitq2-moe-host", "FITQ 2.0 grouped MoE host ABI, MockEnc, and symbol tests");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
        const moe_records = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/fitq2_moe_records.zig"), .target = b.graph.host });
        const moe_root = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq2_moe_metal_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "fitq", .module = fitq }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "moe_records", .module = moe_records } },
        });
        const moe_run = b.addRunArtifact(b.addTest(.{ .root_module = moe_root, .filters = &.{"FITQ2 MOE"} }));
        moe_run.setCwd(b.path("."));
        moe_step.dependOn(&moe_run.step);
        step.dependOn(&moe_run.step);
    }
    const exact_step = b.step("test-metal-fitq2-exact-nax-host", "FITQ 2.0 exact NAX host ABI, MockEnc, and symbol tests");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe, .fast }) |mode| {
        const fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
        const exact_records = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/fitq2_exact_nax_records.zig"), .target = b.graph.host });
        const exact_root = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq2_exact_nax_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "fitq", .module = fitq }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "exact_records", .module = exact_records } },
        });
        const exact_run = b.addRunArtifact(b.addTest(.{ .root_module = exact_root, .filters = &.{"FITQ2 EXACT NAX"} }));
        exact_run.setCwd(b.path("."));
        exact_step.dependOn(&exact_run.step);
        step.dependOn(&exact_run.step);

        // Exact CPU reference tests run here as a host root, without Metal.
        const ref_root = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_fitq2_exact_nax_ref.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "tensorfold", .module = engine }},
        });
        const ref_run = b.addRunArtifact(b.addTest(.{ .root_module = ref_root, .filters = &.{"FITQ2 exact math"} }));
        ref_run.setCwd(b.path("."));
        exact_step.dependOn(&ref_run.step);
        step.dependOn(&ref_run.step);
    }
    return step;
}

/// Builds a shim module re-exporting `fitq` symbols from an existing `core` module so `fitq.zig` has one owner.
pub fn fitqShim(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    core: *std.Build.Module,
) *std.Build.Module {
    const wf = b.addWriteFiles();
    const src = wf.add("fitq_shim.zig",
        \\const f = @import("core").fitq;
        \\pub const codes = f.codes;
        \\pub const codes2 = f.codes2;
        \\pub const v2 = f.v2;
        \\pub const metal_v2 = @import("core").fitq2_metal;
        \\pub const metal_v2_moe = @import("core").fitq2_moe_metal;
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

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/metal/fitq_plan.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "fitq", .module = fitqShim(b, target, optimize, core) }} });
}

pub fn compile(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, sources: *std.Build.Module, step: *std.Build.Step) void {
    const target = metal.resolved_target orelse b.graph.host;
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_fitq_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{
        .{ .name = "metal", .module = metal },
        .{ .name = "tensorfold", .module = engine },
        .{ .name = "kernel_sources", .module = sources },
        .{ .name = "fitq_plan", .module = module(b, target, .debug, engine) },
    } });
    const object = b.addObject(.{ .name = "metal-fitq-contract", .root_module = root });
    _ = object.getEmittedBin();
    step.dependOn(&object.step);
}
