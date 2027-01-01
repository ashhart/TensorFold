//! Host or image-backed CUDA runtime module construction.
const std = @import("std");

pub fn stagger(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/core/stagger.zig"), .target = target, .optimize = optimize });
}

/// `zig/src/cuda/kernels.zig`'s options: whether images are embedded, and the one SM a -Dgpu server's images are for.
pub fn kernelOptions(b: *std.Build, with_kernels: bool, built_sm: ?u32) *std.Build.Step.Options {
    return targetOptions(b, with_kernels, built_sm, &.{});
}

fn targetOptions(b: *std.Build, with_kernels: bool, built_sm: ?u32, sms: []const u32) *std.Build.Step.Options {
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", with_kernels);
    options.addOption(bool, "flashnext_qwen4_moe", @import("options.zig").flashnextQwen4Moe(b));
    options.addOption(?u32, "built_sm", built_sm);
    options.addOption([]const u32, "sms", if (built_sm) |sm| &.{sm} else sms);
    return options;
}

/// The runtime module for `target`; `with_kernels` false builds it host-only (empty images).
pub fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const ?std.Build.LazyPath) *std.Build.Module {
    return runtimeFor(b, target, optimize, images, null);
}

/// `runtime` whose every image is for `built_sm` alone (-Dgpu): a context on a GPU of another SM is refused.
pub fn runtimeFor(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const ?std.Build.LazyPath, built_sm: ?u32) *std.Build.Module {
    return runtimeWithTargets(b, target, optimize, images, built_sm, "");
}

/// A known fatbin target list from the compiler invocation or the validated release bundle.
pub fn runtimeWithTargets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const ?std.Build.LazyPath, built_sm: ?u32, sms: []const u8) *std.Build.Module {
    // Shared consumers can import any kernel, so advertise all-or-nothing availability.
    const catalog = @import("cuda_kernels.zig");
    var present: [catalog.kernels.len]bool = @splat(false);
    if (images.len == present.len) {
        for (images, 0..) |image, i| {
            present[i] = image != null;
        }
    }
    const with = @import("cuda_runtime_contract.zig").complete(&present, catalog.kernels.len);
    var numbers: std.ArrayList(u32) = .empty;
    if (with and built_sm == null) {
        var it = std.mem.tokenizeScalar(u8, sms, ',');
        while (it.next()) |sm| numbers.append(b.allocator, @import("cuda_kernels.zig").Target.parse(sm).number) catch @panic("OOM");
    }
    const options = targetOptions(b, with, built_sm, numbers.items);
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cuda.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    cuda.addOptions("kernel_options", options);
    cuda.addImport("stagger", stagger(b, target, optimize));
    if (with) for (@import("cuda_kernels.zig").kernels, images) |k, image| if (image) |file|
        cuda.addAnonymousImport(b.fmt("fatbin_{s}", .{k.name}), .{ .root_source_file = file });
    return cuda;
}

/// Build a gate runtime from its required kernel images; every requested image is mandatory.
pub fn runtimeSelectedWithTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    images: []const ?std.Build.LazyPath,
    required: []const []const u8,
    requested: bool,
    built_sm: ?u32,
    sms: []const u8,
) *std.Build.Module {
    const catalog = @import("cuda_kernels.zig");
    if (images.len != catalog.kernels.len) @panic("selected CUDA runtime requires the complete catalog index");
    var present: [catalog.kernels.len]bool = undefined;
    var names: [catalog.kernels.len][]const u8 = undefined;
    for (catalog.kernels, images, 0..) |kernel, image, i| {
        present[i] = image != null;
        names[i] = kernel.name;
    }
    const with = @import("cuda_runtime_contract.zig").selected(&present, &names, required, requested) catch |err| switch (err) {
        error.BadCatalogIndex => @panic("selected CUDA runtime requires the complete catalog index"),
        error.MissingRequiredImage => @panic("selected CUDA runtime is missing a required kernel image"),
        error.UnknownKernel => @panic("selected CUDA runtime names an unknown kernel"),
    };
    var numbers: std.ArrayList(u32) = .empty;
    if (with and built_sm == null) {
        var it = std.mem.tokenizeScalar(u8, sms, ',');
        while (it.next()) |sm| numbers.append(b.allocator, catalog.Target.parse(sm).number) catch @panic("OOM");
    }
    const options = targetOptions(b, with, built_sm, numbers.items);
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cuda.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    cuda.addOptions("kernel_options", options);
    cuda.addImport("stagger", stagger(b, target, optimize));
    if (with) for (required) |name| for (catalog.kernels, images) |kernel, image| if (std.mem.eql(u8, kernel.name, name)) {
        cuda.addAnonymousImport(b.fmt("fatbin_{s}", .{name}), .{ .root_source_file = image.? });
        break;
    };
    return cuda;
}

pub fn catalogHostTests(b: *std.Build, step: *std.Build.Step) void {
    const contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/build/cuda_runtime_contract.zig"),
        .target = b.graph.host,
    }) }));
    b.step("test-cuda-runtime-catalog-host", "Shared and selected CUDA catalog availability without a device").dependOn(&contract.step);
    step.dependOn(&contract.step);
}

pub fn platformHostTests(b: *std.Build, step: *std.Build.Step) void {
    @import("release_version.zig").tests(b, step);
    @import("environment.zig").tests(b, step);
    @import("machine.zig").tests(b, step);
    catalogHostTests(b, step);
}
