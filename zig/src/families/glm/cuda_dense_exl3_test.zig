//! TF_GLM_DENSE_EXL3 host regressions: pack file ownership on a failed load, and the unset default opening nothing.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense_exl3.zig");
const glue = @import("cuda_glue.zig");
const projection = @import("cuda_proj.zig");
const weights = @import("cuda_weights.zig");
const t = std.testing;

/// A valid one-tensor safetensors file `name` in `dir`.
fn tiny(dir: std.Io.Dir, io: std.Io, name: []const u8) !void {
    const header = "{\"w.trellis\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var bytes: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memcpy(bytes[8 + header.len ..], &[_]u8{ 1, 2, 3, 4 });
    try dir.writeFile(io, .{ .sub_path = name, .data = &bytes });
}

/// The descriptor the next open gets: it rises when an earlier open was never closed.
fn nextHandle(dir: std.Io.Dir, io: std.Io) !std.posix.fd_t {
    const f = try dir.openFile(io, "a.safetensors", .{});
    defer f.close(io);
    return f.handle;
}

fn openAndClose(gpa: std.mem.Allocator, io: std.Io, paths: []const u8) !void {
    var pack = (try dense.Pack.openPaths(gpa, io, paths)).?;
    try t.expect(pack.has("w"));
    pack.deinit(io);
}

test "GLM dense EXL3: an allocation failure at any point of a two-file load leaves no file, map or header behind" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "a.safetensors", "b.safetensors" }) |name| try tiny(tmp.dir, io, name);
    const a = try tmp.dir.realPathFileAlloc(io, "a.safetensors", t.allocator);
    defer t.allocator.free(a);
    const b = try tmp.dir.realPathFileAlloc(io, "b.safetensors", t.allocator);
    defer t.allocator.free(b);
    const paths = try std.fmt.allocPrint(t.allocator, "{s}: :{s}", .{ a, b });
    defer t.allocator.free(paths);
    const before = try nextHandle(tmp.dir, io);
    try t.checkAllAllocationFailures(t.allocator, openAndClose, .{ io, paths });
    try t.expectEqual(before, try nextHandle(tmp.dir, io));
}

test "GLM dense EXL3: a blank pack list opens no file and allocates nothing" {
    var none = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    for ([_][]const u8{ "", " ", ":", " : \t:" }) |blank| try t.expect(try dense.Pack.openPaths(none.allocator(), t.io, blank) == null);
    for ([_][]const u8{ "", " " }) |blank| try t.expectEqual(@as(u32, 0), dense.fingerprintOf(blank));
    try t.expectEqual(@as(usize, 0), none.allocations);
    try t.expectEqual(@as(u32, 0), dense.fingerprintOf(null));
}

test "GLM dense EXL3: without the runner an EXL3 projection is refused before any launch" {
    var set: glue.Set = undefined;
    set.exl3_dense = null;
    const stream: cuda.Stream = undefined;
    var w: cuda.exl3.Weight = undefined;
    w.n = 32;
    w.k = 128;
    try t.expectError(error.FormatNotLoaded, projection.matmul(set, stream, .{ .exl3 = w }, 0, 128, 0, 0, 1, 32, 128, false));
    try t.expectError(error.FormatNotLoaded, projection.matmul(set, stream, .{ .exl3_pair = .{ w, w } }, 0, 128, 0, 0, 1, 64, 128, false));
}

test "GLM dense EXL3: with no pack the loader's cut is not intercepted" {
    var L: weights.Loader = undefined;
    L.dense_pack = null;
    const parts: []const @import("cuda_formats.zig").Part = &.{.{ .rel = "x" }};
    const mods: []const []const u8 = &.{"m"};
    try t.expect(try dense.tryCut(&L, mods, parts, "t", .{}) == null);
}

test "GLM dense EXL3: each pfdense launch has one contract record at the threads and shared bytes it launches with" {
    const registry = @import("core").contract.registry;
    const Pfd = @import("cuda_dense_exl3_ops.zig").Pfd;
    inline for (Pfd.k2s) |k2| {
        inline for (0..Pfd.cfg_specs.len) |ci| {
            var found: usize = 0;
            for (registry.all_cuda) |r| if (std.mem.eql(u8, r.launch.image, Pfd.image(k2)) and
                std.mem.eql(u8, r.launch.symbol, Pfd.symbol(k2, ci)))
            {
                found += 1;
                try t.expectEqual(Pfd.threads(ci), r.launch.threads);
                try t.expectEqual(Pfd.smem(ci, k2), r.launch.dynamic);
                try t.expect(r.launch.opt_in);
            };
            try t.expectEqual(@as(usize, 1), found);
        }
    }
}
