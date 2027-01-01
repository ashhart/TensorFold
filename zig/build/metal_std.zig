//! Metal language standard and macOS deployment-target flags for dev and portable dist metallibs.
const std = @import("std");

pub const Spec = struct {
    std_ver: []const u8,
    min_os: ?[]const u8 = null,
};

/// Metal math profiles supported by portable build helpers: always safe IEEE math and precise FP32 functions.
pub const MathProfile = enum {
    precise,
    precise_no_fma,
};

/// True when `flags` enables any fast-math, relaxed-math, or approximate FP32 Metal compiler flag.
pub fn hasFastMathFlags(flags: []const []const u8) bool {
    for (flags) |f| {
        if (std.mem.eql(u8, f, "-fmetal-math-mode=fast") or
            std.mem.eql(u8, f, "-fmetal-math-mode=relaxed") or
            std.mem.eql(u8, f, "-fmetal-math-fp32-functions=fast") or
            std.mem.eql(u8, f, "-ffast-math") or
            std.mem.eql(u8, f, "-Ofast"))
            return true;
    }
    return false;
}

pub const Plan = struct {
    speech: Spec,
    baseline: Spec,
    nemochonk_baseline: Spec,
    metal4: Spec,
    dual: bool,

    pub fn single(spec: Spec) Plan {
        return .{ .speech = spec, .baseline = spec, .nemochonk_baseline = spec, .metal4 = spec, .dual = false };
    }
};

pub fn hostStd(os_major: usize, os_minor: usize) []const u8 {
    if (os_major >= 27) return "metal4.1";
    if (os_major > 26 or (os_major == 26 and os_minor >= 2)) return "metal4.0";
    if (os_major >= 15) return "metal3.2";
    return "metal3.1";
}

pub fn hostStdFor(b: *std.Build) []const u8 {
    const os = b.graph.host.result.os;
    if (os.tag != .macos) return hostStd(0, 0);
    return hostStd(os.version_range.semver.min.major, os.version_range.semver.min.minor);
}

pub fn minOsFor(std_ver: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, std_ver, "metal3.0")) return "13.0";
    if (std.mem.eql(u8, std_ver, "metal3.1")) return "14.0";
    if (std.mem.eql(u8, std_ver, "metal3.2")) return "15.0";
    if (std.mem.eql(u8, std_ver, "metal4.0")) return "26.2"; // MPP cooperative input tensors require deployment target >= 26.2.
    if (std.mem.eql(u8, std_ver, "metal4.1")) return "27.0";
    return null;
}

pub fn specFor(std_ver: []const u8) Spec {
    return .{ .std_ver = std_ver, .min_os = minOsFor(std_ver) };
}

pub fn distPlan(override: ?[]const u8) Plan {
    return .{
        .speech = specFor("metal3.0"),
        .baseline = specFor("metal3.1"),
        .nemochonk_baseline = specFor("metal3.2"),
        .metal4 = specFor(override orelse "metal4.0"),
        .dual = true,
    };
}

pub fn joinFlagsAlloc(a: std.mem.Allocator, spec: Spec, extra: []const []const u8) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (list.items) |item| if (std.mem.startsWith(u8, item, "-std=") or std.mem.startsWith(u8, item, "-mmacosx-version-min=")) a.free(item);
        list.deinit(a);
    }
    try list.append(a, try std.fmt.allocPrint(a, "-std={s}", .{spec.std_ver}));
    if (spec.min_os) |min_os| try list.append(a, try std.fmt.allocPrint(a, "-mmacosx-version-min={s}", .{min_os}));
    try list.appendSlice(a, extra);
    return list.toOwnedSlice(a);
}

pub fn joinFlags(b: *std.Build, spec: Spec, extra: []const []const u8) []const []const u8 {
    return joinFlagsAlloc(b.allocator, spec, extra) catch @panic("OOM");
}

pub fn targetFlags(b: *std.Build, spec: Spec) []const []const u8 {
    return joinFlags(b, spec, &.{});
}

pub fn withMinOsAlloc(a: std.mem.Allocator, base: []const []const u8, min_os: ?[]const u8) ![]const []const u8 {
    if (min_os == null) return a.dupe([]const u8, base);
    var out = try a.alloc([]const u8, base.len + 1);
    errdefer a.free(out);
    @memcpy(out[0..base.len], base);
    out[base.len] = try std.fmt.allocPrint(a, "-mmacosx-version-min={s}", .{min_os.?});
    return out;
}

pub fn withMinOs(b: *std.Build, base: []const []const u8, min_os: ?[]const u8) []const []const u8 {
    return withMinOsAlloc(b.allocator, base, min_os) catch @panic("OOM");
}

pub fn compileFlagsAlloc(a: std.mem.Allocator, spec: Spec, profile: MathProfile) ![]const []const u8 {
    return switch (profile) {
        .precise => joinFlagsAlloc(a, spec, &.{ "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise" }),
        .precise_no_fma => joinFlagsAlloc(a, spec, &.{ "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise", "-ffp-contract=off" }),
    };
}

pub fn embedded(b: *std.Build, lib: std.Build.LazyPath, file: []const u8) *std.Build.Module {
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(@import("boot_diet.zig").pack(b, lib), file);
    return b.createModule(.{ .root_source_file = wf.add("metallib.zig", b.fmt("pub const bytes = @embedFile(\"{s}\");\n", .{file})) });
}

pub fn embeddedDual(b: *std.Build, base_lib: std.Build.LazyPath, m4_lib: std.Build.LazyPath, base_file: []const u8, m4_file: []const u8) *std.Build.Module {
    const boot_diet = @import("boot_diet.zig");
    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(boot_diet.pack(b, base_lib), base_file);
    _ = wf.addCopyFile(boot_diet.pack(b, m4_lib), m4_file);
    const src = wf.add("metallib.zig", b.fmt("pub const bytes = @embedFile(\"{s}\");\npub const metal4_bytes = @embedFile(\"{s}\");\n", .{ base_file, m4_file }));
    return b.createModule(.{ .root_source_file = src });
}

pub fn tests(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-dist-metal-std-host", "Portable dist Metal std, min-OS flags, and dual metallib selection");
    const std_run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/metal_std.zig"), .target = b.graph.host, .optimize = optimize }),
    }));
    const sel_run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metallib_select.zig"), .target = b.graph.host, .optimize = optimize }),
    }));
    const gdp_run = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemochonk/gdp_chunk.zig"), .target = b.graph.host, .optimize = optimize }),
    }));
    step.dependOn(&gdp_run.step);
    step.dependOn(&std_run.step);
    step.dependOn(&sel_run.step);
    all.dependOn(step);
}

fn freeFlags(a: std.mem.Allocator, flags: []const []const u8) void {
    for (flags) |item| {
        if (std.mem.startsWith(u8, item, "-std=") or std.mem.startsWith(u8, item, "-mmacosx-version-min=")) a.free(item);
    }
    a.free(flags);
}

test "portable dist never stamps host macOS 27 metal4.1 or 27.x deployment target" {
    try std.testing.expectEqualStrings("metal4.1", hostStd(27, 0));
    try std.testing.expectEqualStrings("metal4.1", hostStd(28, 0));
    try std.testing.expectEqualStrings("metal4.0", hostStd(26, 2));
    try std.testing.expectEqualStrings("metal3.2", hostStd(26, 1));
    try std.testing.expectEqualStrings("metal3.2", hostStd(26, 0));
    try std.testing.expectEqualStrings("metal3.2", hostStd(15, 0));
    try std.testing.expectEqualStrings("metal3.1", hostStd(14, 0));

    const plan = distPlan(null);
    try std.testing.expect(plan.dual);
    try std.testing.expectEqualStrings("metal3.0", plan.speech.std_ver);
    try std.testing.expectEqualStrings("13.0", plan.speech.min_os.?);
    try std.testing.expectEqualStrings("metal3.1", plan.baseline.std_ver);
    try std.testing.expectEqualStrings("14.0", plan.baseline.min_os.?);
    try std.testing.expectEqualStrings("metal3.2", plan.nemochonk_baseline.std_ver);
    try std.testing.expectEqualStrings("15.0", plan.nemochonk_baseline.min_os.?);
    try std.testing.expectEqualStrings("metal4.0", plan.metal4.std_ver);
    try std.testing.expectEqualStrings("26.2", plan.metal4.min_os.?);

    const a = std.testing.allocator;
    const cases = [_]struct { spec: Spec, profile: MathProfile, min_flag: []const u8 }{
        .{ .spec = plan.speech, .profile = .precise, .min_flag = "-mmacosx-version-min=13.0" },
        .{ .spec = plan.speech, .profile = .precise_no_fma, .min_flag = "-mmacosx-version-min=13.0" },
        .{ .spec = plan.baseline, .profile = .precise, .min_flag = "-mmacosx-version-min=14.0" },
        .{ .spec = plan.nemochonk_baseline, .profile = .precise, .min_flag = "-mmacosx-version-min=15.0" },
        .{ .spec = plan.metal4, .profile = .precise, .min_flag = "-mmacosx-version-min=26.2" },
    };
    for (cases) |c| {
        const flags = try compileFlagsAlloc(a, c.spec, c.profile);
        defer freeFlags(a, flags);
        try std.testing.expect(!hasFastMathFlags(flags));
        var has_min = false;
        var has_safe = false;
        var has_precise = false;
        for (flags) |arg| {
            try std.testing.expect(std.mem.indexOf(u8, arg, "metal4.1") == null);
            try std.testing.expect(std.mem.indexOf(u8, arg, "version-min=27") == null);
            if (std.mem.eql(u8, arg, c.min_flag)) has_min = true;
            if (std.mem.eql(u8, arg, "-fmetal-math-mode=safe")) has_safe = true;
            if (std.mem.eql(u8, arg, "-fmetal-math-fp32-functions=precise")) has_precise = true;
        }
        try std.testing.expect(has_min);
        try std.testing.expect(has_safe);
        try std.testing.expect(has_precise);
    }
}

test "compileFlagsAlloc preserves math profiles and explicit dist override keeps baselines portable" {
    const a = std.testing.allocator;
    const drama = try compileFlagsAlloc(a, distPlan(null).speech, .precise);
    defer freeFlags(a, drama);
    try std.testing.expectEqual(@as(usize, 4), drama.len);
    try std.testing.expectEqualStrings("-std=metal3.0", drama[0]);
    try std.testing.expectEqualStrings("-mmacosx-version-min=13.0", drama[1]);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", drama[2]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", drama[3]);
    try std.testing.expect(!hasFastMathFlags(drama));

    const zonos = try compileFlagsAlloc(a, distPlan(null).speech, .precise_no_fma);
    defer freeFlags(a, zonos);
    try std.testing.expectEqual(@as(usize, 5), zonos.len);
    try std.testing.expectEqualStrings("-std=metal3.0", zonos[0]);
    try std.testing.expectEqualStrings("-mmacosx-version-min=13.0", zonos[1]);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", zonos[2]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", zonos[3]);
    try std.testing.expectEqualStrings("-ffp-contract=off", zonos[4]);
    try std.testing.expect(!hasFastMathFlags(zonos));

    const ov = distPlan("metal4.1");
    try std.testing.expectEqualStrings("metal4.1", ov.metal4.std_ver);
    try std.testing.expectEqualStrings("27.0", ov.metal4.min_os.?);
    try std.testing.expectEqualStrings("metal3.0", ov.speech.std_ver);
    try std.testing.expectEqualStrings("metal3.1", ov.baseline.std_ver);
    try std.testing.expectEqualStrings("metal3.2", ov.nemochonk_baseline.std_ver);

    const dev = Plan.single(specFor("metal4.1"));
    try std.testing.expect(!dev.dual);
    try std.testing.expectEqualStrings("metal4.1", dev.baseline.std_ver);

    const base_metal4 = [_][]const u8{ "-std=metal4.0", "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise" };
    const appended = try withMinOsAlloc(a, &base_metal4, minOsFor("metal4.0"));
    defer {
        a.free(appended[base_metal4.len]);
        a.free(appended);
    }
    try std.testing.expectEqual(@as(usize, 4), appended.len);
    try std.testing.expectEqualStrings("-mmacosx-version-min=26.2", appended[3]);
    try std.testing.expect(!hasFastMathFlags(appended));
}

test "hasFastMathFlags rejects every fast or relaxed Metal math flag" {
    const safe_flags = [_][]const u8{ "-std=metal4.0", "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise" };
    try std.testing.expect(!hasFastMathFlags(&safe_flags));
    for ([_][]const u8{
        "-fmetal-math-mode=fast",
        "-fmetal-math-mode=relaxed",
        "-fmetal-math-fp32-functions=fast",
        "-ffast-math",
        "-Ofast",
    }) |bad| {
        const planted = [_][]const u8{ "-std=metal4.0", bad };
        try std.testing.expect(hasFastMathFlags(&planted));
    }
}

test "NemoChonk Metal 4 GDP AOT deployment target supports cooperative tensors" {
    const floor: std.SemanticVersion = .{ .major = 26, .minor = 2, .patch = 0 };
    for ([_][]const u8{ "metal4.0", "metal4.1" }) |standard| {
        const target = minOsFor(standard) orelse return error.MissingDeploymentTarget;
        var buf: [32]u8 = undefined;
        const version = try std.SemanticVersion.parse(try std.fmt.bufPrint(&buf, "{s}.0", .{target}));
        try std.testing.expect(version.order(floor) != .lt);
    }
}
