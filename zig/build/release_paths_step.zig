//! zig build check-release-paths: the release's own path check on the host's dist server, without packaging it.
const std = @import("std");
const dist = @import("dist.zig");
const privacy = @import("cuda_release_paths.zig");

/// The check package.sh runs on its stage (the checker's tree mode over the build root), over a stage of one binary.
pub fn binary(b: *std.Build, tool: *std.Build.Step.Compile, bin: std.Build.LazyPath) *std.Build.Step.Run {
    return binaries(b, tool, bin, null);
}

/// Tree-mode path check over a staged bin/ holding tensorfold-native and optional companion tensorfold-dsv41.
pub fn binaries(b: *std.Build, tool: *std.Build.Step.Compile, native: std.Build.LazyPath, dsv41: ?std.Build.LazyPath) *std.Build.Step.Run {
    const stage = b.addWriteFiles();
    _ = stage.addCopyFile(native, "bin/tensorfold-native");
    if (dsv41) |extra| _ = stage.addCopyFile(extra, "bin/tensorfold-dsv41");
    return privacy.directory(b, tool, stage.getDirectory()).cast(std.Build.Step.Run).?;
}

pub fn steps(b: *std.Build, tool: *std.Build.Step.Compile, ids: *std.Build.Module, options: *std.Build.Step.Options, sdk_override: ?[]const u8, metal_std_override: ?[]const u8) void {
    const step = b.step("check-release-paths", "Build this host's release server as dist does and run the release path check on it");
    const host = b.graph.host.result;
    for (dist.platforms) |p| {
        if (p.query.os_tag != host.os.tag or p.query.cpu_arch != host.cpu.arch) continue;
        const sdk = if (host.os.tag != .macos) "" else sdk_override orelse macosSdk(b) orelse {
            step.dependOn(&b.addFail("check-release-paths needs the macOS SDK: install Xcode or pass -Ddist-macos-sdk=DIR").step);
            return;
        };
        const target = b.resolveTargetQuery(p.query);
        const dsv41 = if (dist.dsv41Server(b, target, options, sdk, null, null)) |exe| exe.getEmittedBin() else null;
        step.dependOn(&binaries(b, tool, dist.server(b, target, ids, options, sdk, null, metal_std_override).getEmittedBin(), dsv41).step);
        break;
    } else {
        step.dependOn(&b.addFail("check-release-paths: dist ships no server for this host (macOS arm64, Linux x86_64 or aarch64)").step);
    }
    const mac_target = b.resolveTargetQuery(dist.platforms[0].query);
    const dsv41_obj = b.addObject(.{ .name = "tensorfold-dsv41-macos-dist", .root_module = @import("dsv41_metal.zig").distModuleAt(b, mac_target, .Debug, .Debug, options, null) });
    const dsv41_check = binaries(b, tool, b.addWriteFiles().add("native-stub", head ++ clean ++ "\x01\x02"), dsv41_obj.getEmittedBin());
    b.step("compile-dsv41-metal-dist", "Emit stripped macOS arm64 tensorfold-dsv41 object and verify zero leaked paths").dependOn(&dsv41_check.step);
    const cuda_dsv41_step = b.step("compile-dsv41-cuda-dist", "Emit stripped Linux x86_64/aarch64 tensorfold-dsv41 objects and verify zero leaked paths");
    for (dist.platforms[1..]) |p| {
        const linux_target = b.resolveTargetQuery(p.query);
        const obj = b.addObject(.{ .name = b.fmt("tensorfold-dsv41-{s}-dist", .{p.label}), .root_module = @import("dsv41_serve.zig").distModuleAt(b, linux_target, .Debug, .Debug, options, null, null) });
        cuda_dsv41_step.dependOn(&binaries(b, tool, b.addWriteFiles().add(b.fmt("native-stub-{s}", .{p.label}), head ++ clean ++ "\x01\x02"), obj.getEmittedBin()).step);
    }
}

fn macosSdk(b: *std.Build) ?[]const u8 {
    var code: u8 = 0;
    const out = b.runAllowFail(&.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" }, &code, .ignore) catch return null;
    return std.mem.trim(u8, out, "\r\n");
}

const head = "\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00";
const comment = "// The build prefixes {s} under these Metal scalar and pointer definitions.\n#include <metal_stdlib>\n";
const planted = [_]struct { name: []const u8, text: []const u8 }{
    .{ .name = "zig-source", .text = "\x00/opt/tensorfold/server/main.zig\x00" },
    .{ .name = "home", .text = "\x00/home/example/models\x00" },
    .{ .name = "metal-header-1.1.7", .text = "\x00" ++ std.fmt.comptimePrint(comment, .{"weight_only.h"}) ++ "\x00" },
};
const clean = "\x00/dev/urandom\x00/v1/chat/completions\x00" ++ std.fmt.comptimePrint(comment, .{"the shared weight-only header"}) ++ "\x00";

pub fn tests(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-check-release-paths", "check-release-paths refuses planted source, home and 1.1.7 header paths; passes a clean binary");
    all.dependOn(step);
    @import("metal_std.zig").tests(b, all, optimize);
    const tool = privacy.checker(b);
    inline for (planted) |fixture| {
        const run = binary(b, tool, b.addWriteFiles().add(fixture.name, head ++ fixture.text ++ "\x01\x02"));
        run.setName(b.fmt("check-release-paths refuses {s}", .{fixture.name}));
        run.expectExitCode(1);
        run.expectStdErrEqual("release privacy: refused tensorfold-native (PrivateBuildPath)\n");
        step.dependOn(&run.step);
    }
    const pass = binary(b, tool, b.addWriteFiles().add("clean", head ++ clean ++ "\x01\x02"));
    pass.setName("check-release-paths passes a clean binary");
    pass.expectExitCode(0);
    pass.expectStdErrEqual("");
    step.dependOn(&pass.step);
    // The walk happens inside the tool, so a nested release tree is checked the same on every host.
    const planted_tree = b.addWriteFiles();
    _ = planted_tree.add("bin/tensorfold-native", head ++ clean ++ "\x01\x02");
    _ = planted_tree.add("share/tensorfold/cuda/sm121/cubins/keep.cubin", head ++ planted[0].text ++ "\x01\x02");
    const tree_refuse = privacy.directory(b, tool, planted_tree.getDirectory()).cast(std.Build.Step.Run).?;
    tree_refuse.setName("check-release-paths refuses a planted path in a nested release tree");
    tree_refuse.expectExitCode(1);
    tree_refuse.expectStdErrEqual("release privacy: refused keep.cubin (PrivateBuildPath)\n");
    step.dependOn(&tree_refuse.step);
    const clean_tree = b.addWriteFiles();
    _ = clean_tree.add("bin/tensorfold-native", head ++ clean ++ "\x01\x02");
    _ = clean_tree.add("share/tensorfold/cuda/sm121/cubins/keep.cubin", head ++ clean ++ "\x01\x02");
    const tree_pass = privacy.directory(b, tool, clean_tree.getDirectory()).cast(std.Build.Step.Run).?;
    tree_pass.setName("check-release-paths passes a clean nested release tree");
    tree_pass.expectExitCode(0);
    tree_pass.expectStdErrEqual("");
    step.dependOn(&tree_pass.step);
    const clean_native = b.addWriteFiles().add("clean-native", head ++ clean ++ "\x01\x02");
    const bad_dsv41 = binaries(b, tool, clean_native, b.addWriteFiles().add("bad-dsv41", head ++ planted[0].text ++ "\x01\x02"));
    bad_dsv41.setName("check-release-paths refuses planted path in macOS companion tensorfold-dsv41");
    bad_dsv41.expectExitCode(1);
    bad_dsv41.expectStdErrEqual("release privacy: refused tensorfold-dsv41 (PrivateBuildPath)\n");
    step.dependOn(&bad_dsv41.step);
    const good_dsv41 = binaries(b, tool, clean_native, b.addWriteFiles().add("clean-dsv41", head ++ clean ++ "\x01\x02"));
    good_dsv41.setName("check-release-paths passes clean native and tensorfold-dsv41 pair");
    good_dsv41.expectExitCode(0);
    good_dsv41.expectStdErrEqual("");
    step.dependOn(&good_dsv41.step);
}
