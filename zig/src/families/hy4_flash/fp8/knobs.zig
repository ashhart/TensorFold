//! Hy4-flash FP8 open-time switches: the packed Engram directory, Engram mode and cache rows, and the layer limit.
const std = @import("std");
const ep = @import("../engram_fp8.zig");
const er = @import("engram_reader.zig");
const env = @import("sys").environment;

/// Resolves the directory containing packed Engram files (`TF_HY4_ENGRAM_DIR`, `<dir>`, or `<dir>/../hy4-engram`).
pub fn resolveEngramDir(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) ![]u8 {
    if (try env.path("TF_HY4_ENGRAM_DIR", @import("profile").lookup("TF_HY4_ENGRAM_DIR"))) |s| {
        if (s.len > 0) return gpa.dupe(u8, s);
    }
    var nbuf: [64]u8 = undefined;
    const probe = try ep.fileName(&nbuf, 1);
    const in_model = try std.fs.path.join(gpa, &.{ model_dir, probe });
    defer gpa.free(in_model);
    if (std.Io.Dir.cwd().statFile(io, in_model, .{})) |_| return gpa.dupe(u8, model_dir) else |_| {}
    const sibling = try std.fs.path.join(gpa, &.{ model_dir, "..", "hy4-engram" });
    errdefer gpa.free(sibling);
    const sib_probe = try std.fs.path.join(gpa, &.{ sibling, probe });
    defer gpa.free(sib_probe);
    if (std.Io.Dir.cwd().statFile(io, sib_probe, .{})) |_| return sibling else |_| {}
    gpa.free(sibling);
    return error.MissingEngramPackDir;
}

pub fn parseEngramMode() !er.Mode {
    const idx = try env.read(usize, "TF_HY4_ENGRAM_MODE", 0);
    return if (idx == 1) .resident else .nvme;
}

pub fn parseEngramCache() !u32 {
    return env.read(u32, "TF_HY4_ENGRAM_CACHE", er.default_cache_rows);
}

pub fn parseLayersLimit(total: usize) !usize {
    const n = (try env.read(?usize, "TF_HY4_LAYERS", null)) orelse return total;
    if (n == 0 or n > total) return error.BadLayersLimit;
    return n;
}

test "knobs declarations compile on host" {
    std.testing.refAllDecls(@This());
}
