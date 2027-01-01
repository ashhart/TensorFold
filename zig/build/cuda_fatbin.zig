//! Emit only the SASS targets supported by this unit; no eligible targets produces an inert empty image.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const Kernel = catalog.Kernel;
const torch_flags = catalog.torch_flags;

/// The `-Dsm` entry and SASS profile rule, kept with the catalog so its host tests cover it.
pub const Target = catalog.Target;
pub const Profile = catalog.Profile;
pub const profile = catalog.profile;

/// A prebuilt release image of `k`, or an empty stand-in from `empty` when `sms` holds no target `k` builds for.
pub fn releaseImage(b: *std.Build, empty: *std.Build.Step.WriteFile, dir: []const u8, k: Kernel, sms: []const u8) std.Build.LazyPath {
    if (!catalog.anyImage(&.{k}, sms)) return empty.add(b.fmt("unsupported-{s}.fatbin", .{k.name}), "");
    return b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
}

pub fn fatbin(b: *std.Build, nvcc: []const u8, version: std.Build.LazyPath, k: Kernel, sms: []const u8) std.Build.LazyPath {
    return fatbinGuarded(b, nvcc, version, k, sms, null);
}

pub fn fatbinGuarded(b: *std.Build, nvcc: []const u8, version: std.Build.LazyPath, k: Kernel, sms: []const u8, guard: ?*std.Build.Step) std.Build.LazyPath {
    var choices = std.mem.tokenizeScalar(u8, sms, ',');
    var any = false;
    var has_volta = false;
    while (choices.next()) |sm| {
        const target = Target.parse(sm);
        if (profile(k, target) != null) {
            any = true;
            has_volta = has_volta or target.number == 70;
        }
    }
    if (!any) return b.addWriteFiles().add(b.fmt("unsupported-{s}.fatbin", .{k.name}), "");
    const run = b.addSystemCommand(&.{ nvcc, "-fatbin" });
    if (guard) |g| run.step.dependOn(g);
    if (has_volta) run.addArg("-Wno-deprecated-gpu-targets");
    run.addFileInput(version);
    run.addArgs(&torch_flags);
    // CUDA 13's headers with cl.exe need MSVC's conforming preprocessor and M_SQRT2's math define.
    if (b.graph.host.result.os.tag == .windows) run.addArgs(&.{ "-Xcompiler=/Zc:preprocessor", "-D_USE_MATH_DEFINES" });
    run.addArgs(k.flags);
    // Generated CUDA sources resolve the same maintained headers as checked-in units.
    run.addDirectoryArg2(b.path("zig/kernels/cuda"), .{ .prefix = "-I" });
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| {
        const target = Target.parse(sm);
        const p = profile(k, target) orelse continue;
        // arch-specific features (the block-scaled FP4 mma) from sm_120 on; older targets build the trapping fallback
        const a = if (p.arch_specific and target.suffix.len == 0) "a" else "";
        run.addArg(b.fmt("-gencode=arch=compute_{s}{s},code=sm_{s}{s}", .{ sm, a, sm, a }));
    }
    run.addArgs(&.{ "-MD", "-MF" });
    _ = run.addDepFileOutputArg2(b.fmt("{s}.d", .{k.name}), .{});
    run.addArg("-o");
    const out = run.addOutputFileArg(b.fmt("{s}.fatbin", .{k.name}));
    if (std.mem.eql(u8, k.name, "qwen4_prompt_state")) {
        const text = @import("../src/families/qwen4/cuda_prompt_state.zig").cuda(b.allocator) catch @panic("Qwen4 prompt GDN source changed");
        run.addFileArg(b.addWriteFiles().add("qwen4_prompt_state.cu", text));
    } else if (std.mem.eql(u8, k.name, "qwen4_gdn")) {
        const text = @import("../src/families/flashnext/hybrid_sources.zig").Gdn.cuda(b.allocator, @embedFile("../kernels/cuda/flashnext_gdn.cu")) catch @panic("Flash Next GDN source changed; a stale CRLF checkout can read as changed; regenerate Qwen4 specialization");
        const controlled = @import("../src/families/qwen4/gdn_control_source.zig").cuda(b.allocator, text) catch @panic("Qwen4 GDN control boundaries changed; a stale CRLF checkout can read as changed");
        const lanes = laneBody(b, text, true);
        const appended = b.fmt("{s}\n{s}\n#include \"qwen4_gdn_m1.cuh\"\n#include \"qwen4_gdn_wide.cuh\"\n", .{ controlled, lanes });
        run.addFileArg(b.addWriteFiles().add("qwen4_gdn.cu", appended));
    } else if (std.mem.eql(u8, k.name, "qwen4_ple")) {
        const text = @import("../src/families/flashnext/hybrid_ple_source.zig").cuda(b.allocator) catch @panic("Flash Next PLE source changed; a stale CRLF checkout can read as changed; update Qwen4 geometry adapter");
        const controlled = @import("../src/families/qwen4/ple_control_source.zig").cuda(b.allocator, text) catch @panic("Qwen4 PLE controls changed; a stale CRLF checkout can read as changed");
        run.addFileArg(b.addWriteFiles().add("qwen4_ple.cu", b.fmt("{s}\n{s}", .{ controlled, laneBody(b, text, false) })));
    } else run.addFileArg(b.path(b.fmt("zig/kernels/cuda/{s}.cu", .{k.src orelse k.name})));
    return out;
}

/// Validate the named dist fatbin set, including unused images, and each file's release profiles.
pub fn checkDistFatbins(b: *std.Build, dir: []const u8, privacy_tool: *std.Build.Step.Compile, release_sms: []const u8) *std.Build.Step {
    const tool = b.addExecutable(.{ .name = "check-fatbins", .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/check_fatbins.zig"), .target = b.graph.host }) });
    const check = b.addRunArtifact(tool);
    check.addArgs(&.{ "--profiles", release_sms });
    for (catalog.kernels) |k| if (catalog.requiredProfiles(b.allocator, k, release_sms) catch @panic("OOM")) |want| {
        check.addArg(want);
        check.addFileArg(b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) })));
    };
    const privacy = @import("cuda_release_paths.zig").directory(b, privacy_tool, b.graph.cwdRelativePath(dir));
    privacy.dependOn(&check.step);
    return privacy;
}

// Inline the serial arithmetic in a lane wrapper. Refuse a changed declaration or group-sum store.
fn laneBody(b: *std.Build, text: []const u8, gdn: bool) []const u8 {
    const edit = @import("../src/families/flashnext/geometry_source.zig");
    const name = if (gdn) "qwen4_gdn_chain(" else "qwen4_ple_conv(";
    const body = edit.function(text, name) catch @panic("Qwen4 serial entry changed");
    const decl = if (gdn) "extern \"C\" __global__ void __launch_bounds__(1024) qwen4_gdn_chain(" else "extern \"C\" __global__ void __launch_bounds__(512) qwen4_ple_conv(";
    const target = if (gdn) "qwen4_lane_chain(" else "qwen4_lane_conv(";
    var code = edit.once(b.allocator, body, decl, b.fmt("static __device__ __forceinline__ void {s}", .{target})) catch @panic("Qwen4 serial declaration changed");
    // Batched deltaAt consumes only the gated rows and snapshots.
    if (gdn) code = edit.once(b.allocator, code, "if (lane == 0) xs[", "if (xs && lane == 0) xs[") catch @panic("Qwen4 group sums changed");
    return b.fmt("{s}\n#include \"qwen4_{s}_lanes.cuh\"\n", .{ code, if (gdn) "gdn" else "ple" });
}
