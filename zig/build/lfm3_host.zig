//! LFM3 checkpoint admission checks without Metal compilation or model execution.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const st = b.createModule(.{
        .root_source_file = b.path("zig/src/core/safetensors.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    const checks = b.step("test-lfm3-host", "LFM3 text and VL checkpoint config and tensor admission without a GPU");
    const rope = b.createModule(.{ .root_source_file = b.path("zig/src/core/rope_freq.zig"), .target = b.graph.host });
    for ([_][]const u8{ "config_test", "weights", "range_order" }) |part| {
        const root = b.createModule(.{
            .root_source_file = b.path(b.fmt("zig/src/families/lfm3/{s}.zig", .{part})),
            .target = b.graph.host,
            .link_libc = true,
        });
        root.addImport("safetensors", st);
        root.addImport("rope_freq", rope);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
        checks.dependOn(&run.step);
    }
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const xpu_fake = b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/xpu_host_test.zig"), .target = b.graph.host });
    const image = b.createModule(.{
        .root_source_file = b.path("zig/src/lfm3_image_tests.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "xpu", .module = xpu_fake } },
    });
    const image_run = b.addRunArtifact(b.addTest(.{ .root_module = image }));
    const image_checks = b.step("test-lfm3-image-host", "LFM3 image geometry, processor, budget, pixel and vision tensor admission checks");
    image_checks.dependOn(&image_run.step);
    checks.dependOn(image_checks);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .link_libc = true });
    const residency = b.createModule(.{
        .root_source_file = b.path("zig/src/lfm3_vision_residency_tests.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "metal", .module = metal }},
    });
    const residency_run = b.addRunArtifact(b.addTest(.{ .root_module = residency }));
    b.step("test-lfm3-vision-residency-host", "LFM3 vision tower residency refusal without a GPU").dependOn(&residency_run.step);
    checks.dependOn(&residency_run.step);
    const memory = b.createModule(.{ .root_source_file = b.path("zig/src/gpu_memory.zig"), .target = b.graph.host });
    const contract = b.createModule(.{
        .root_source_file = b.path("zig/src/core/contract.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{ .{ .name = "gpu_memory", .module = memory }, .{ .name = "safetensors", .module = st }, .{ .name = "rope_freq", .module = rope } },
    });
    const arithmetic = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/lfm3_math.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "contract", .module = contract }},
    });
    checks.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = arithmetic })).step);
    const prefill = b.createModule(.{ .root_source_file = b.path("zig/src/lfm3_prefill_tests.zig"), .target = b.graph.host, .link_libc = true });
    const prefill_run = b.addRunArtifact(b.addTest(.{ .root_module = prefill, .filters = &.{"LFM3 prefill"} }));
    b.step("test-lfm3-prefill-host", "LFM3 prompt cancellation, yield and progress without a GPU").dependOn(&prefill_run.step);
    checks.dependOn(&prefill_run.step);
    const kernel_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const lfm3_greedy = b.createModule(.{
        .root_source_file = b.path("zig/src/families/lfm3/greedy.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const argmax_contract = b.createModule(.{
        .root_source_file = b.path("zig/src/core/contract.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "gpu_memory", .module = memory }, .{ .name = "safetensors", .module = st }, .{ .name = "rope_freq", .module = rope } },
    });
    const argmax_lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const argmax_host = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_lfm_argmax_host.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "contract", .module = argmax_contract },
            .{ .name = "kernel_sources", .module = kernel_sources },
            .{ .name = "lanes", .module = argmax_lanes },
            .{ .name = "lfm3_greedy", .module = lfm3_greedy },
        },
    });
    const argmax_host_run = b.addRunArtifact(b.addTest(.{ .root_module = argmax_host }));
    const greedy_run = b.addRunArtifact(b.addTest(.{ .root_module = lfm3_greedy }));
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const mac_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = mac });
    const mac_memory = b.createModule(.{ .root_source_file = b.path("zig/src/gpu_memory.zig"), .target = mac });
    const mac_st = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = mac, .link_libc = true });
    const mac_rope = b.createModule(.{ .root_source_file = b.path("zig/src/core/rope_freq.zig"), .target = mac });
    const mac_bf16 = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig"), .target = mac });
    const mac_contract = b.createModule(.{
        .root_source_file = b.path("zig/src/core/contract.zig"),
        .target = mac,
        .link_libc = true,
        .imports = &.{
            .{ .name = "gpu_memory", .module = mac_memory },
            .{ .name = "safetensors", .module = mac_st },
            .{ .name = "rope_freq", .module = mac_rope },
            .{ .name = "bf16_round", .module = mac_bf16 },
        },
    });
    const mac_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = mac });
    const mac_probe = b.addObject(.{
        .name = "metal-lfm-argmax-probe-macos",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/metal_lfm2_argmax.zig"),
            .target = mac,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = mac_metal },
                .{ .name = "contract", .module = mac_contract },
                .{ .name = "kernel_sources", .module = mac_sources },
            },
        }),
    });
    _ = mac_probe.getEmittedBin();
    const argmax_order = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_bf16_argmax_order.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "pick_sources", .module = @import("bf16_argmax_sources.zig").module(b) }},
    });
    const argmax_order_run = b.addRunArtifact(b.addTest(.{ .root_module = argmax_order }));
    const argmax_step = b.step("test-lfm-metal-argmax-host", "LFM2/LFM3 Metal integer BF16 argmax exactness, controls and aarch64-macos probe compile");
    argmax_step.dependOn(&argmax_order_run.step);
    argmax_step.dependOn(&argmax_host_run.step);
    argmax_step.dependOn(&greedy_run.step);
    argmax_step.dependOn(&mac_probe.step);
    checks.dependOn(argmax_step);
    all.dependOn(checks);
    const tool = b.addExecutable(.{ .name = "tf-lfm3-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/lfm3_check.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "safetensors", .module = st }},
    }) });
    b.installArtifact(tool);
    b.step("tf-lfm3-check", "Validate saved LFM3 tensor-header metadata without model data or a GPU")
        .dependOn(&b.addInstallArtifact(tool, .{}).step);
}
