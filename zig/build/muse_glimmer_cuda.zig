//! Muse-Glimmer-1.5-30B CUDA kernel units, family module, and host parity tests (Debug + ReleaseSafe, no GPU).
const std = @import("std");
const cuda_build = @import("cuda_kernels.zig");

/// Portable sm_80-sm_121 CUDA kernel units for Muse-Glimmer-1.5-30B (--fmad=false for exact FP32 accumulation).
pub const units = [_]cuda_build.Kernel{
    .{ .name = "muse_glimmer_ops", .src = "muse_glimmer/ops", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "muse_glimmer_attn", .src = "muse_glimmer/attn", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
};

pub fn moduleWithImages(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    images: []const ?std.Build.LazyPath,
) *std.Build.Module {
    var with = images.len == units.len;
    for (images) |img| with = with and img != null;
    const opts = b.addOptions();
    opts.addOption(bool, "with_kernels", with);
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
        },
    });
    m.addOptions("mg_kernel_options", opts);
    if (with) for (units, images) |u, img| {
        m.addAnonymousImport(b.fmt("mg_fatbin_{s}", .{u.name}), .{ .root_source_file = img.? });
    };
    return m;
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
) *std.Build.Module {
    return moduleWithImages(b, target, optimize, cuda, core, &.{});
}

pub fn host(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    all: *std.Build.Step,
) void {
    if (b.top_level_steps.contains("test-muse-glimmer-cuda-host")) return;
    const step = b.step(
        "test-muse-glimmer-cuda-host",
        "Muse-Glimmer-1.5-30B CUDA config, manifest, KV/VRAM layout, and BF16/FP16 parity (Debug + ReleaseSafe)",
    );
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, host_target, mode, cuda, core) }));
        step.dependOn(&run.step);
    }
    const unit_mod = b.createModule(.{
        .root_source_file = b.path("zig/build/muse_glimmer_cuda.zig"),
        .target = host_target,
        .optimize = .debug,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = unit_mod })).step);
    all.dependOn(step);
}

test "muse_glimmer cuda build units: sm_80-sm_121 portable, --fmad=false, no lineinfo" {
    const release = "80,86,110,120,121";
    try std.testing.expectEqual(@as(usize, 2), units.len);
    for (units) |u| {
        try std.testing.expectEqual(@as(u32, 80), u.min_sm);
        try std.testing.expect(!u.arch_specific);
        var has_no_fmad = false;
        for (u.flags) |f| {
            try std.testing.expect(!std.mem.eql(u8, f, "-lineinfo"));
            try std.testing.expect(!std.mem.eql(u8, f, "--generate-line-info"));
            if (std.mem.eql(u8, f, "--fmad=false")) has_no_fmad = true;
        }
        try std.testing.expect(has_no_fmad);
        const prof = (try cuda_build.requiredProfiles(std.testing.allocator, u, release)).?;
        defer std.testing.allocator.free(prof);
        try std.testing.expectEqualStrings(release, prof);
    }
}
