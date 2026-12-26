//! Release archives use the production native modules, not the development CLI or test programs.
const std = @import("std");
const root = @import("../../build.zig");
const cuda = @import("cuda.zig");
const grammar = @import("grammar.zig");

pub fn validVersion(v: []const u8) bool {
    var it = std.mem.splitScalar(u8, v, '.');
    var count: usize = 0;
    while (it.next()) |part| {
        if (part.len == 0 or (part.len > 1 and part[0] == '0')) return false;
        for (part) |c| if (!std.ascii.isDigit(c)) return false;
        _ = std.fmt.parseInt(u32, part, 10) catch return false;
        count += 1;
    }
    return count == 3;
}

pub const Platform = struct { label: []const u8, query: std.Target.Query };
pub const platforms = [_]Platform{
    .{ .label = "macos-arm64", .query = .{
        .cpu_arch = .aarch64,
        .os_tag = .macos,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.apple_m1 },
        .os_version_min = .{ .semver = .{ .major = 13, .minor = 0, .patch = 0 } },
    } },
    .{ .label = "linux-x86_64", .query = .{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu, .glibc_version = .{ .major = 2, .minor = 28, .patch = 0 } } },
    .{ .label = "linux-aarch64", .query = .{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu, .glibc_version = .{ .major = 2, .minor = 28, .patch = 0 } } },
};

/// The server binary an archive ships: Metal over the macOS SDK, else CUDA with the given fatbins (null: host-only).
pub fn server(b: *std.Build, target: std.Build.ResolvedTarget, ids: *std.Build.Module, options: *std.Build.Step.Options, sdk: []const u8, fatbins: ?[]const u8, metal_std_override: ?[]const u8) *std.Build.Step.Compile {
    return if (target.result.os.tag == .macos) root.distMetalServer(b, target, ids, options, sdk, metal_std_override) else cuda.distServer(b, target, ids, options, fatbins);
}

/// DeepSeek-V4.1 server shipped beside tensorfold-native: Metal on macOS, or CUDA on Linux when fatbins are given.
pub fn dsv41Server(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    options: *std.Build.Step.Options,
    sdk: []const u8,
    cuda_fatbins: ?[]const u8,
    dsv41_images: ?*const @import("dsv41_images.zig").Images,
) ?*std.Build.Step.Compile {
    if (target.result.os.tag == .macos) return @import("dsv41_metal.zig").distServer(b, target, options, sdk);
    if (target.result.os.tag == .linux and cuda_fatbins != null and dsv41_images != null) {
        return @import("dsv41_serve.zig").distServer(b, target, options, cuda_fatbins.?, dsv41_images.?);
    }
    return null;
}

pub fn targets(b: *std.Build, ids: *std.Build.Module, options: *std.Build.Step.Options, version: ?[]const u8, xgrammar: ?[]const u8, metal_std_override: ?[]const u8) void {
    const privacy = @import("cuda_release_paths.zig").checker(b);
    const package_tests = b.addSystemCommand(&.{"python3"});
    package_tests.addFileArg(b.path("tools/release/check_package.py"));
    package_tests.addPrefixedFileArg("--path-checker=", privacy.getEmittedBin());
    package_tests.has_side_effects = true;
    b.step("test-dist-package", "CPU regression for repeated same-version archives and bundled notices").dependOn(&package_tests.step);
    const step = b.step("dist", "Package macOS arm64 (M1 CPU) and Linux x86_64/aarch64 CUDA servers");
    const smoke = b.step("dist-smoke", "Build archives and smoke the host-compatible archive without a checkout");
    smoke.dependOn(step);
    const fatbins = b.option([]const u8, "dist-fatbins", "Directory of qualified CUDA fatbins to embed for both Linux CPUs");
    const dsv41_fatbins = b.option([]const u8, "dist-dsv41-fatbins", "Optional DeepSeek-V4.1 CUDA fatbin directory to bundle tensorfold-dsv41 in Linux archives");
    const sdk_override = b.option([]const u8, "dist-macos-sdk", "macOS SDK path, default xcrun macosx SDK on a Mac");
    const qwen4_tokenizer = b.option([]const u8, "dist-qwen4-tokenizer", "Pinned Qwen4 Ultra release tokenizer asset directory");
    const aot = b.option([]const u8, "dist-cuda-aot", "Optional CUDA capture root with sm<capability>/aot.json and cubins/");
    const host_only = b.option(bool, "dist-host-only", "Verification only: build unusable CUDA archives labelled host-only") orelse false;
    @import("release_paths_step.zig").steps(b, privacy, ids, options, sdk_override, metal_std_override);
    if (version == null) {
        step.dependOn(&b.addFail("dist requires -Dversion=MAJOR.MINOR.PATCH; the release owner chooses the version").step);
        return;
    }
    if (fatbins == null and !host_only) {
        step.dependOn(&b.addFail("dist requires -Ddist-fatbins=DIR for CUDA inference; -Ddist-host-only=true is for CPU verification only").step);
        return;
    }
    if (fatbins != null and host_only) {
        step.dependOn(&b.addFail("dist-host-only and dist-fatbins cannot be combined").step);
        return;
    }
    if (host_only and aot != null) {
        step.dependOn(&b.addFail("dist-cuda-aot requires inference fatbins; it cannot be combined with dist-host-only").step);
        return;
    }
    if (host_only and dsv41_fatbins != null) {
        step.dependOn(&b.addFail("dist-dsv41-fatbins requires inference fatbins; it cannot be combined with dist-host-only").step);
        return;
    }
    if (xgrammar == null and !host_only) {
        step.dependOn(&b.addFail("dist requires -Dxgrammar=DIR (structured output's libtfgrammar): " ++ grammar.clone).step);
        return;
    }
    const fatbin_check = if (fatbins) |dir| cuda.checkDistFatbins(b, dir, privacy) else null;
    var missing_dsv41: ?[]const u8 = null;
    const dsv41_images = if (dsv41_fatbins) |dir| @import("dsv41_images.zig").loadPrebuilt(b, dir, &missing_dsv41) orelse {
        step.dependOn(&b.addFail(b.fmt("dist-dsv41-fatbins is missing required image: {s}", .{missing_dsv41.?})).step);
        return;
    } else null;
    const dsv41_fatbin_check = if (dsv41_fatbins) |dir| @import("cuda_release_paths.zig").directory(b, privacy, b.graph.cwdRelativePath(dir)) else null;
    const sdk = sdk_override orelse if (b.graph.host.result.os.tag == .macos)
        std.mem.trim(u8, b.run(&.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" }), "\r\n")
    else {
        step.dependOn(&b.addFail("the macOS archive requires a macOS SDK; use a Mac builder or -Ddist-macos-sdk=DIR").step);
        return;
    };
    for (platforms) |p| {
        const target = b.resolveTargetQuery(p.query);
        const exe = server(b, target, ids, options, sdk, fatbins, metal_std_override);
        if (p.query.os_tag == .linux) if (fatbin_check) |check| exe.step.dependOn(check);
        const base_label = if (host_only and p.query.os_tag == .linux) b.fmt("{s}-host-only", .{p.label}) else p.label;
        const label = if (@import("myelin_opt.zig").isEnabled()) b.fmt("{s}-myelin", .{base_label}) else base_label;
        const pack = b.addSystemCommand(&.{"sh"});
        pack.addFileArg(b.path("tools/release/package.sh"));
        pack.addArgs(&.{ version.?, label });
        pack.addArtifactArg(exe);
        pack.addFileArg(b.path("LICENSE"));
        pack.addFileArg(b.path("NOTICE"));
        pack.addFileArg(b.path("packaging/RUNTIME.md"));
        pack.addDirectoryArg(b.path("LICENSES"));
        pack.addFileArg(b.path("THIRD_PARTY_NOTICES.md"));
        const archives = pack.addOutputDirectoryArg("archives");
        pack.addPrefixedFileArg("--path-checker=", privacy.getEmittedBin());
        pack.addArg(b.fmt("--build-root={s}", .{@import("cuda_release_paths.zig").absoluteRoot(b)}));
        if (dsv41Server(b, target, options, sdk, fatbins, dsv41_images)) |dsv41| {
            if (p.query.os_tag == .linux) {
                if (fatbin_check) |check| dsv41.step.dependOn(check);
                if (dsv41_fatbin_check) |check| dsv41.step.dependOn(check);
            }
            pack.addPrefixedFileArg("--dsv41-binary=", dsv41.getEmittedBin());
        }
        if (aot != null and p.query.os_tag == .linux and !host_only) pack.addDirectoryArg(b.graph.cwdRelativePath(aot.?));
        if (qwen4_tokenizer) |dir| pack.addPrefixedDirectoryArg("--qwen4-tokenizer=", b.graph.cwdRelativePath(dir));
        if (xgrammar) |dir| pack.addPrefixedDirectoryArg("--overlay=", grammar.overlay(b, target, dir) orelse {
            step.dependOn(&b.addFail(b.fmt("-Dxgrammar={s} is not an xgrammar " ++ grammar.pinned ++ " checkout: " ++ grammar.clone, .{dir})).step);
            return;
        });
        step.dependOn(&b.addInstallDirectory(.{ .source_dir = archives, .install_dir = .prefix, .install_subdir = "dist" }).step);
        if (b.graph.host.result.os.tag == p.query.os_tag and b.graph.host.result.cpu.arch == p.query.cpu_arch) {
            const check = b.addSystemCommand(&.{"sh"});
            check.has_side_effects = true;
            check.addFileArg(b.path("tools/release/smoke.sh"));
            check.addFileArg(archives.path(b, b.fmt("tensorfold-{s}-{s}.tar.gz", .{ version.?, label })));
            check.addArg(version.?);
            smoke.dependOn(&check.step);
        }
    }
}

test "release versions have exactly three canonical numeric components" {
    for ([_][]const u8{ "0.0.0", "1.2.3", "123.456.789" }) |v| try std.testing.expect(validVersion(v));
    for ([_][]const u8{ "", "1.2", "1.2.3.4", "1..3", "01.2.3", "1.2.3-rc1", "1.2.3+build", "v1.2.3", "1.2.-3", "1.2.3/", "4294967296.0.0" }) |v| try std.testing.expect(!validVersion(v));
}
