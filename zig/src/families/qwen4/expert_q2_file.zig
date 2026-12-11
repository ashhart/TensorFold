//! TF_QWEN4_EXPERT_Q2_FILE (with TF_QWEN4_EXPERT_Q2=1).
const std = @import("std");
const sys = @import("sys");
const builtin = @import("builtin");
const fsr = @import("core").fsr;
const source = @import("expert_source.zig");
const q2 = @import("expert_q2.zig");

pub const magic = "TFQ4Q2E1".*;
pub const version: u32 = 1;
/// 16 KiB: an iOS page, so every key's codes start page aligned for the uncached reads.
pub const header_len: u64 = 16384;

const Header = extern struct {
    magic: [8]u8,
    version: u32,
    reserved: u32 = 0,
    keys: u64,
    stride: u64,
    fingerprint: u64,
};

pub fn pathFromEnv() ?[]const u8 {
    return sys.environment.path("TF_QWEN4_EXPERT_Q2_FILE", sys.environment.rawText("TF_QWEN4_EXPERT_Q2_FILE")) catch null;
}

pub fn writeFromEnv() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_Q2_WRITE", false) catch false);
}

/// `name` as is when it holds a slash, else in the folder of `beside` (a checkpoint file's path).
pub fn resolve(buf: []u8, name: []const u8, beside: []const u8) ![:0]const u8 {
    if (std.mem.indexOfScalar(u8, name, '/') != null) return std.fmt.bufPrintSentinel(buf, "{s}", .{name}, 0);
    const dir = std.fs.path.dirname(beside) orelse ".";
    return std.fmt.bufPrintSentinel(buf, "{s}/{s}", .{ dir, name }, 0);
}

/// What the file's keys were made from.
pub fn fingerprint(files: []const fsr.file.File, own: usize, runs: []const fsr.reader.Span, splits: []const source.Split, stride: usize) u64 {
    var h = std.hash.Wyhash.init(0x7146_3471_3271);
    const put = struct {
        fn f(x: *std.hash.Wyhash, v: u64) void {
            x.update(std.mem.asBytes(&v));
        }
    }.f;
    put(&h, version);
    put(&h, stride);
    put(&h, runs.len);
    for (files[0..own]) |f| put(&h, f.size);
    for (runs) |r| {
        put(&h, if (r.file == files.len) own else r.file);
        put(&h, r.offset);
        put(&h, r.length);
    }
    // the checkpoint's own splits (the catalog cuts them before an attached file's, which are left out)
    for (splits) |sp| for (sp.pieces[0..sp.count]) |p| {
        if (p.file >= own) continue;
        put(&h, p.file);
        put(&h, p.offset);
        put(&h, p.length);
        put(&h, p.slot_offset);
    };
    return h.final();
}

fn pwriteAll(fd: c_int, bytes: []const u8, offset: u64) !void {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = std.c.pwrite(fd, bytes.ptr + at, bytes.len - at, @intCast(offset + at));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.Qwen4ExpertQ2FileWrite;
        }
        at += @intCast(n);
    }
}

/// Writes every key's slot codes through `src` (its 2-bit virtual spans, read and converted as a miss would be).
pub fn write(a: std.mem.Allocator, path: [:0]const u8, src: source.Source, keys: usize, stride: usize, print_fp: u64) !void {
    var part_buf: [std.fs.max_path_bytes + 8]u8 = undefined;
    const part = try std.fmt.bufPrintSentinel(&part_buf, "{s}.part", .{path}, 0);
    const fd = std.c.open(part, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.Qwen4ExpertQ2FileWrite;
    defer _ = std.c.close(fd);
    const batch = 16;
    const buf = try a.alloc(u8, batch * stride);
    defer a.free(buf);
    var requests: [batch]fsr.reader.Request = undefined;
    const t0 = nowNs();
    var stats: fsr.reader.Stats = .{};
    var key: usize = 0;
    while (key < keys) {
        const n: usize = @min(batch, keys - key);
        for (requests[0..n], 0..) |*r, i| r.* = .{
            .span = .{ .file = source.q2File(src.files.len), .offset = @as(u64, key + i) << source.split_shift, .length = stride },
            .destination = buf[i * stride ..][0..stride],
        };
        try src.readMany(requests[0..n], &stats);
        try pwriteAll(fd, buf[0 .. n * stride], header_len + @as(u64, key) * stride);
        key += n;
    }
    var page: [header_len]u8 = @splat(0);
    const h: Header = .{ .magic = magic, .version = version, .keys = keys, .stride = stride, .fingerprint = print_fp };
    @memcpy(page[0..@sizeOf(Header)], std.mem.asBytes(&h));
    try pwriteAll(fd, &page, 0);
    if (std.c.fsync(fd) != 0) return error.Qwen4ExpertQ2FileWrite;
    if (std.c.rename(part, path) != 0) return error.Qwen4ExpertQ2FileWrite;
    const s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
    const total = header_len + @as(u64, keys) * stride;
    if (!builtin.is_test) std.debug.print("QWEN4_EXPERT_Q2_FILE wrote {s} keys={d} stride={d} bytes={d} ({d:.2} GiB) fp4_read_mb={d:.1} in {d:.1} s\n", .{ path, keys, stride, total, @as(f64, @floatFromInt(total)) / 1073741824.0, @as(f64, @floatFromInt(stats.bytes)) / 1048576.0, s });
}

/// The cache's keys and how they were cataloged, to check a file against (see `fingerprint`).
pub const Layout = struct { files: []const fsr.file.File, own: usize, runs: []const fsr.reader.Span, splits: []const source.Split, stride: usize };

/// Opens `path` for the cache's reads (uncached unless `cached`) after checking its header and size.
pub fn open(path: [:0]const u8, l: Layout, cached: bool) !struct { file: fsr.file.File, keys: usize } {
    const f = (if (cached) fsr.file.File.openCached(path) else fsr.file.File.open(path)) catch return error.Qwen4ExpertQ2FileMissing;
    errdefer f.close();
    var h: Header = undefined;
    if (try f.readAt(0, std.mem.asBytes(&h), 0) != @sizeOf(Header)) return error.Qwen4ExpertQ2FileMismatch;
    if (!std.mem.eql(u8, &h.magic, &magic) or h.version != version or h.stride != l.stride or h.keys == 0 or h.keys > l.runs.len) return error.Qwen4ExpertQ2FileMismatch;
    const keys: usize = @intCast(h.keys);
    if (h.fingerprint != fingerprint(l.files, l.own, l.runs[0..keys], l.splits, l.stride)) return error.Qwen4ExpertQ2FileMismatch;
    if (f.size != header_len + @as(u64, keys) * l.stride) return error.Qwen4ExpertQ2FileMismatch;
    return .{ .file = f, .keys = keys };
}

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

test "expert q2 file: written once, read back as the on-the-fly 2-bit reads, refused for another layout" {
    const t = std.testing;
    const read_pool = @import("read_pool.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const name = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/experts.bin", .{tmp.sub_path}, 0);
    defer t.allocator.free(name);
    const out = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/experts.q2", .{tmp.sub_path}, 0);
    defer t.allocator.free(out);
    var bytes: [4096]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x52);
    prng.random().bytes(&bytes);
    {
        const f = std.c.fopen(name, "wb") orelse return error.OpenFailed;
        defer _ = std.c.fclose(f);
        try t.expectEqual(bytes.len, std.c.fwrite(&bytes, 1, bytes.len, f));
    }
    var files = [_]fsr.file.File{try fsr.file.File.openCached(name)};
    defer files[0].close();
    // key 0: one FP4 run; key 1: a run in two pieces stored out of slot order; key 2: another whole run
    const splits = [_]source.Split{.{ .pieces = .{ .{ .file = 0, .offset = 2000, .length = 200, .slot_offset = 400 }, .{ .file = 0, .offset = 3000, .length = 400, .slot_offset = 0 }, undefined }, .count = 2 }};
    const runs = [_]fsr.reader.Span{ .{ .file = 0, .offset = 100, .length = 600 }, .{ .file = files.len, .offset = 0, .length = 600 }, .{ .file = 0, .offset = 1200, .length = 600 } };
    const stride = 300;
    const pool = try read_pool.Pool.create(t.allocator, 2, 600);
    defer pool.destroy();
    const fly: source.Source = .{ .files = &files, .splits = &splits, .q2_runs = &runs, .pool = pool };
    const fp = fingerprint(&files, files.len, &runs, &splits, stride);
    try write(t.allocator, out, fly, runs.len, stride, fp);
    const layout: Layout = .{ .files = &files, .own = files.len, .runs = &runs, .splits = &splits, .stride = stride };
    const opened = try open(out, layout, true);
    const pre = opened.file;
    try t.expectEqual(runs.len, opened.keys);
    var all = [_]fsr.file.File{ files[0], pre };
    defer pre.close();
    try t.expectEqual(header_len + runs.len * stride, pre.size);
    const from_file: source.Source = .{ .files = &files, .splits = &splits, .q2_runs = &runs, .pre_files = &all, .pre_keys = runs.len, .pool = pool };
    var stats: fsr.reader.Stats = .{};
    for (0..runs.len) |key| {
        var want: [stride]u8 = undefined;
        var got: [stride]u8 = undefined;
        const span: fsr.reader.Span = .{ .file = source.q2File(files.len), .offset = @as(u64, key) << source.split_shift, .length = stride };
        try fly.readMany(&.{.{ .span = span, .destination = &want }}, &stats);
        const before = stats.bytes;
        try from_file.readMany(&.{.{ .span = span, .destination = &got }}, &stats);
        try t.expectEqualSlices(u8, &want, &got);
        // read as stored: the 2-bit bytes, no FP4 run
        try t.expectEqual(before + stride, stats.bytes);
    }
    var want_b: [stride]u8 = undefined;
    q2.transcodeTable(want_b[0..200], bytes[3000..3400]);
    q2.transcodeTable(want_b[200..300], bytes[2000..2200]);
    var got_b: [stride]u8 = undefined;
    try from_file.readMany(&.{.{ .span = .{ .file = source.q2File(files.len), .offset = 1 << source.split_shift, .length = stride }, .destination = &got_b }}, &stats);
    try t.expectEqualSlices(u8, &want_b, &got_b);
    // another layout (a run moved), another key count or stride: refused
    const moved = [_]fsr.reader.Span{ runs[0], runs[1], .{ .file = 0, .offset = 1300, .length = 600 } };
    var l2 = layout;
    l2.runs = &moved;
    try t.expectError(error.Qwen4ExpertQ2FileMismatch, open(out, l2, true));
    l2 = layout;
    l2.runs = runs[0..2];
    try t.expectError(error.Qwen4ExpertQ2FileMismatch, open(out, l2, true));
    l2 = layout;
    l2.stride = stride + 2;
    try t.expectError(error.Qwen4ExpertQ2FileMismatch, open(out, l2, true));
    try t.expectError(error.Qwen4ExpertQ2FileMissing, open(".zig-cache/tmp/tf-no-such-file.q2", layout, true));
    // a cache with one more key after the file's (an extra layer).
    const more = [_]fsr.reader.Span{ runs[0], runs[1], runs[2], .{ .file = 0, .offset = 2400, .length = 600 } };
    var l3 = layout;
    l3.runs = &more;
    const prefix = try open(out, l3, true);
    defer prefix.file.close();
    try t.expectEqual(runs.len, prefix.keys);
    var all3 = [_]fsr.file.File{ files[0], prefix.file };
    const mixed: source.Source = .{ .files = &files, .splits = &splits, .q2_runs = &more, .pre_files = &all3, .pre_keys = prefix.keys, .pool = pool };
    var want3: [stride]u8 = undefined;
    q2.transcodeTable(&want3, bytes[2400..3000]);
    var got3: [stride]u8 = undefined;
    var got0: [stride]u8 = undefined;
    var want0: [stride]u8 = undefined;
    q2.transcodeTable(&want0, bytes[100..700]);
    try mixed.readMany(&.{
        .{ .span = .{ .file = source.q2File(files.len), .offset = 3 << source.split_shift, .length = stride }, .destination = &got3 },
        .{ .span = .{ .file = source.q2File(files.len), .offset = 0, .length = stride }, .destination = &got0 },
    }, &stats);
    try t.expectEqualSlices(u8, &want3, &got3);
    try t.expectEqualSlices(u8, &want0, &got0);
}
