//! Isolated Metal FITQ 2.0 host ABI, oracle, refusal, and kernel source/record contract tests.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) *std.Build.Step {
    const step = b.step(
        "test-metal-fitq2-host",
        "Metal FITQ 2.0 ABI structs, FP32 oracle, code specs, dispatch refusals, and shader source contracts",
    );
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const sources = b.createModule(.{
            .root_source_file = b.path("zig/kernels/metal/sources.zig"),
            .target = b.graph.host,
        });
        const records = b.createModule(.{
            .root_source_file = b.path("zig/src/core/contract/fitq2_metal_records.zig"),
            .target = b.graph.host,
        });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq2_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{
                .{ .name = "kernel_sources", .module = sources },
                .{ .name = "records", .module = records },
            },
        });
        const run = b.addRunArtifact(b.addTest(.{
            .root_module = root,
            .filters = &.{"Metal FITQ2"},
        }));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    return step;
}

/// Builds a shim re-exporting `metal.fitq2_plan` so `fitq2_plan.zig` keeps `metal` as its single module owner.
pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
) *std.Build.Module {
    const wf = b.addWriteFiles();
    const src = wf.add("fitq2_plan_shim.zig",
        \\const p = @import("metal").fitq2_plan;
        \\pub const oracle = p.oracle;
        \\pub const alignment = p.alignment;
        \\pub const threads = p.threads;
        \\pub const m_tile = p.m_tile;
        \\pub const max_tg_bytes = p.max_tg_bytes;
        \\pub const code_count = p.code_count;
        \\pub const plain8_code = p.plain8_code;
        \\pub const flag_input_rotated = p.flag_input_rotated;
        \\pub const flag_slot_input = p.flag_slot_input;
        \\pub const flag_mask = p.flag_mask;
        \\pub const inactive_route = p.inactive_route;
        \\pub const Code = p.Code;
        \\pub const CodeSpec = p.CodeSpec;
        \\pub const code_specs = p.code_specs;
        \\pub const Desc = p.Desc;
        \\pub const Call = p.Call;
        \\pub const RotCall = p.RotCall;
        \\pub const MixCall = p.MixCall;
        \\pub const Entry = p.Entry;
        \\pub const entries = p.entries;
        \\pub const Error = p.Error;
        \\pub const DescExtents = p.DescExtents;
        \\pub const DequantExtents = p.DequantExtents;
        \\pub const RotDispatch = p.RotDispatch;
        \\pub const DenseDispatch = p.DenseDispatch;
        \\pub const MoeDispatch = p.MoeDispatch;
        \\pub const MixDispatch = p.MixDispatch;
        \\pub const rotationValid = p.rotationValid;
        \\pub const signBytes = p.signBytes;
        \\pub const payloadBytes = p.payloadBytes;
        \\pub const scaleBytes = p.scaleBytes;
        \\pub const validateDesc = p.validateDesc;
        \\pub const dequantBytes = p.dequantBytes;
        \\pub const validateDequantDispatch = p.validateDequantDispatch;
        \\pub const validateRotDispatch = p.validateRotDispatch;
        \\pub const validateDenseDispatch = p.validateDenseDispatch;
        \\pub const validateMoeDispatch = p.validateMoeDispatch;
        \\pub const validateMixDispatch = p.validateMixDispatch;
        \\
    );
    return b.createModule(.{
        .root_source_file = src,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "metal", .module = metal }},
    });
}

pub fn compile(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, step: *std.Build.Step) void {
    const target = metal.resolved_target orelse b.graph.host;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_fitq2_compile.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "fitq2_plan", .module = module(b, target, .debug, metal) },
        },
    });
    const object = b.addObject(.{ .name = "metal-fitq2-contract", .root_module = root });
    _ = object.getEmittedBin();
    step.dependOn(&object.step);
}

pub const Pair = struct { fitq: *std.Build.Step, fitq2: *std.Build.Step };

pub fn stepsPair(b: *std.Build, all: *std.Build.Step) Pair {
    return .{ .fitq = @import("metal_fitq_host.zig").steps(b, all), .fitq2 = steps(b, all) };
}

pub fn compilePair(b: *std.Build, mods: anytype, pair: Pair) void {
    @import("metal_fitq_host.zig").compile(b, mods.metal, mods.engine, mods.sources, pair.fitq);
    compile(b, mods.metal, mods.sources, pair.fitq2);
}
