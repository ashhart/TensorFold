//! Validate nvcc release and CUDA SM combinations before building kernel fatbins.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");

pub const Release = struct { major: u32, minor: u32 };

/// Parse `release M.m` from `nvcc --version` output, or null when missing or malformed.
pub fn parseVersion(text: []const u8) ?Release {
    const tag = "release ";
    const at = std.mem.indexOf(u8, text, tag) orelse return null;
    const rest = text[at + tag.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const major = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    var end: usize = dot + 1;
    while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
    if (end == dot + 1) return null;
    const minor = std.fmt.parseInt(u32, rest[dot + 1 .. end], 10) catch return null;
    return .{ .major = major, .minor = minor };
}

fn atLeast(rel: Release, major: u32, minor: u32) bool {
    return rel.major > major or (rel.major == major and rel.minor >= minor);
}

/// Null when `rel` can build every target in `sms` with `native_fp`, else the refusal text.
pub fn refusal(a: std.mem.Allocator, rel: Release, sms: []const u8, native_fp: bool) !?[]const u8 {
    var has_volta = false;
    var has_thor = false;
    var count: usize = 0;
    var it_mix = std.mem.tokenizeScalar(u8, sms, ',');
    while (it_mix.next()) |raw| {
        const t = catalog.Target.parse(raw);
        if (t.number == 70) has_volta = true;
        if (t.number == 110) has_thor = true;
    }
    if (has_volta and has_thor)
        return try a.dupe(u8, "sm_70 (CUDA 12.x) and sm_110 (CUDA 13.0+) cannot be built by one nvcc");
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |raw| {
        count += 1;
        const t = catalog.Target.parse(raw);
        if (t.number < 70)
            return try std.fmt.allocPrint(a, "sm_{s}: architectures below sm_70 are not supported", .{raw});
        if (t.number == 70) {
            has_volta = true;
            if (t.suffix.len != 0)
                return try std.fmt.allocPrint(a, "sm_{s}: Volta has no arch-specific suffix; use sm_70", .{raw});
            if (rel.major != 12)
                return try std.fmt.allocPrint(a, "sm_70 requires CUDA 12.x (for example CUDA 12.9), got nvcc {d}.{d}", .{ rel.major, rel.minor });
        }
        if (t.number == 110) {
            has_thor = true;
            if (!atLeast(rel, 13, 0))
                return try std.fmt.allocPrint(a, "sm_110 requires CUDA 13.0+, got nvcc {d}.{d}", .{ rel.major, rel.minor });
        }
        if (t.number >= 120 and !atLeast(rel, 12, 8))
            return try std.fmt.allocPrint(a, "sm_{s} requires CUDA 12.8+, got nvcc {d}.{d}", .{ raw, rel.major, rel.minor });
        if (t.number >= 80 and !atLeast(rel, 12, 0))
            return try std.fmt.allocPrint(a, "sm_{s} requires CUDA 12.0+, got nvcc {d}.{d}", .{ raw, rel.major, rel.minor });
    }
    if (count == 0) return try a.dupe(u8, "CUDA build requires at least one SM target");
    if (has_volta and has_thor)
        return try a.dupe(u8, "sm_70 (CUDA 12.x) and sm_110 (CUDA 13.0+) cannot be built by one nvcc");
    if (native_fp) {
        if (has_volta) return try a.dupe(u8, "-Dnative-fp-decode is not supported on sm_70 (requires nvcc 13.2+ and sm_120a+)");
        if (!atLeast(rel, 13, 2))
            return try std.fmt.allocPrint(a, "-Dnative-fp-decode requires CUDA 13.2+, got nvcc {d}.{d}", .{ rel.major, rel.minor });
    }
    return null;
}

/// Build step that verifies `version` (captured `nvcc --version` output) can compile `sms`.
pub fn checkStep(b: *std.Build, version: std.Build.LazyPath, sms: []const u8, native_fp: bool) *std.Build.Step {
    const exe = b.addExecutable(.{
        .name = "check-nvcc-sm",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/build/cuda_compiler.zig"),
            .target = b.graph.host,
        }),
    });
    const run = b.addRunArtifact(exe);
    run.addFileArg(version);
    run.addArg(sms);
    run.addArg(if (native_fp) "1" else "0");
    return &run.step;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.Usage;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[1], gpa, .limited(64 * 1024));
    defer gpa.free(bytes);
    const rel = parseVersion(bytes) orelse {
        std.debug.print("nvcc --version did not report a CUDA release version\n", .{});
        std.process.exit(1);
    };
    const native_fp = std.mem.eql(u8, args[3], "1");
    if (try refusal(gpa, rel, args[2], native_fp)) |why| {
        defer gpa.free(why);
        std.debug.print("CUDA compiler check failed: {s}\n", .{why});
        std.process.exit(1);
    }
}

test "parseVersion: reads nvcc --version release strings and rejects missing release" {
    const sample = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.9, V12.9.86\n";
    try std.testing.expectEqual(Release{ .major = 12, .minor = 9 }, parseVersion(sample).?);
    try std.testing.expectEqual(Release{ .major = 13, .minor = 2 }, parseVersion("release 13.2, V13.2.1").?);
    try std.testing.expectEqual(@as(?Release, null), parseVersion("no version here"));
}

test "refusal: sm_70 accepts CUDA 12.x and refuses CUDA 13.x, CUDA 11.x, sm_70a, sm_110 mix and native-fp" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, .{ .major = 12, .minor = 9 }, "70", false));
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, .{ .major = 12, .minor = 9 }, "70,86", false));
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, .{ .major = 13, .minor = 2 }, "80,86,110,120,121", false));
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, .{ .major = 13, .minor = 2 }, "121", true));
    const bad = [_]struct { rel: Release, sms: []const u8, nfp: bool }{
        .{ .rel = .{ .major = 13, .minor = 0 }, .sms = "70", .nfp = false },
        .{ .rel = .{ .major = 13, .minor = 2 }, .sms = "70,80", .nfp = false },
        .{ .rel = .{ .major = 11, .minor = 8 }, .sms = "70", .nfp = false },
        .{ .rel = .{ .major = 12, .minor = 9 }, .sms = "70a", .nfp = false },
        .{ .rel = .{ .major = 12, .minor = 9 }, .sms = "70,110", .nfp = false },
        .{ .rel = .{ .major = 12, .minor = 9 }, .sms = "70", .nfp = true },
        .{ .rel = .{ .major = 12, .minor = 6 }, .sms = "120", .nfp = false },
        .{ .rel = .{ .major = 12, .minor = 9 }, .sms = "61", .nfp = false },
    };
    for (bad) |c| {
        const why = (try refusal(a, c.rel, c.sms, c.nfp)).?;
        defer a.free(why);
        try std.testing.expect(why.len > 0);
    }
}
