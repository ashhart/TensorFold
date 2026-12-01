//! Flash Next's learned prompt states (--learn): a kept state's file on disk, and the probe keying this build's bits.
const std = @import("std");
const platform = @import("sys");
const checked = @import("../../core/snapshot_file.zig");
const ks = @import("kernel_sources");
const snapshot = @import("snapshot.zig");
const roles_gen = @import("roles_gen.zig");
const engine = @import("engine.zig");
const Engine = engine.Engine;
const State = snapshot.State;

const FILE_MAGIC: u32 = 0x46584e43; // "FXNC": checksummed (core/snapshot_file.zig)
const UNCHECKED_MAGIC: u32 = 0x46584e53; // "FXNS": written before checksums, read so a --learn store survives upgrading

/// A learned state's file header: its layout and position, its bytes, and the n-gram history at it.
const Head = extern struct { magic: u32, layout: u32, at: u64, bytes: u64, hist: [2]i64 };

/// A learned state's file: <dir>/<key>.bin.
pub fn path(buf: []u8, dir: []const u8, key: u64) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}/{x:0>16}.bin", .{ dir, key }, 0);
}

/// `st` to `file` (its header, then its bytes), through a temporary file renamed into place.
pub fn writeFile(st: *const State, file: [:0]const u8) !void {
    var tmp_buf: [1100]u8 = undefined;
    const tmp = try std.fmt.bufPrintSentinel(&tmp_buf, "{s}.part", .{file}, 0);
    const fd = platform.c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.SnapshotWrite;
    errdefer _ = platform.c.unlink(tmp);
    {
        defer _ = platform.c.close(fd);
        const head: Head = .{ .magic = FILE_MAGIC, .layout = @backingInt(st.layout), .at = st.at, .bytes = st.bytes, .hist = st.hist };
        try checked.write(fd, std.mem.asBytes(&head), st.buf.contents()[0..st.bytes]);
        if (platform.c.fsync(fd) != 0) return error.SnapshotWrite;
    }
    if (platform.c.rename(tmp, file) != 0) return error.SnapshotWrite;
}

/// `file`'s state after `at` tokens, in a buffer from the engine's pool; another position, layout or size is refused.
pub fn readFile(e: *Engine, gpa: std.mem.Allocator, at: usize, file: [:0]const u8) !*State {
    const fd = platform.c.open(file, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.SnapshotRead;
    defer _ = platform.c.close(fd);
    var head: Head = undefined;
    try get(fd, std.mem.asBytes(&head), 0);
    const layout: u32 = @backingInt(snapshot.layoutOf(e));
    const known = head.magic == FILE_MAGIC or head.magic == UNCHECKED_MAGIC;
    if (!known or head.at != at or head.layout != layout or head.bytes != snapshot.bytes(at)) return error.SnapshotRead;
    const st = try snapshot.blank(e, gpa, at);
    errdefer snapshot.drop(gpa, st);
    try readPayload(fd, &head, st.buf.contents()[0..st.bytes]);
    st.hist = head.hist;
    return st;
}

/// The payload after `head`: checked against its SHA-256, or, in a file written before checksums, at its exact length.
fn readPayload(fd: c_int, head: *const Head, payload: []u8) !void {
    if (head.magic == FILE_MAGIC) return checked.read(fd, std.mem.asBytes(head), payload);
    return checked.readUnchecked(fd, @sizeOf(Head), payload);
}

test "a learned state written before checksums still reads; a checksummed one must match its sum" {
    var path_buf: [128]u8 = undefined;
    const name = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/tf-flashnext-learned-test-{d}", .{platform.c.getpid()}, 0);
    defer _ = platform.c.unlink(name);
    const fd = platform.c.open(name, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    var payload: [4]u8 = undefined;
    const old: Head = .{ .magic = UNCHECKED_MAGIC, .layout = 1, .at = 2, .bytes = 4, .hist = .{ 0, 0 } };
    try std.testing.expectEqual(@sizeOf(Head), @as(usize, @intCast(platform.c.write(fd, std.mem.asBytes(&old), @sizeOf(Head)))));
    try std.testing.expectEqual(@as(isize, 4), platform.c.write(fd, "body", 4));
    try readPayload(fd, &old, &payload);
    try std.testing.expectEqualStrings("body", &payload);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.ftruncate(fd, 0));
    _ = platform.c.lseek(fd, 0, platform.c.SEEK.SET);
    const new: Head = .{ .magic = FILE_MAGIC, .layout = 1, .at = 2, .bytes = 4, .hist = .{ 0, 0 } };
    try checked.write(fd, std.mem.asBytes(&new), "body");
    try readPayload(fd, &new, &payload);
    try std.testing.expectEqualStrings("body", &payload);
    try std.testing.expectError(error.SnapshotRead, readPayload(fd, &old, &payload)); // a checksummed file is not an old one
}

fn get(fd: c_int, b: []u8, at: u64) !void {
    var done: usize = 0;
    while (done < b.len) {
        const n = platform.c.pread(fd, b.ptr + done, @min(b.len - done, 1 << 30), @intCast(at + done));
        if (n <= 0) return error.SnapshotRead;
        done += @intCast(n);
    }
}

/// The checked-in kernel sources and the roles that run them, hashed: a change compiles other kernels.
pub fn sourceHash() u64 {
    var h = std.hash.Wyhash.init(0x6b73);
    for (ks.flashnext_gen.sources) |s| {
        h.update(s.name);
        h.update(s.text);
    }
    for (&roles_gen.entries) |*r| {
        h.update(r.site);
        h.update(r.file);
        h.update(r.function);
    }
    return h.final();
}

/// This build's prompt-pass bits: fixed tokens over a full call, a middle and a short one, two marks' states hashed.
pub fn probe(e: *Engine, gpa: std.mem.Allocator) !u64 {
    var toks: [4096 + 40 + 7]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(1000 + i * 7919 % 50000);
    const Probe = struct {
        e: *Engine,
        gpa: std.mem.Allocator,
        h: std.hash.Wyhash = .init(0x6678),
        marks: usize = 0,
        err: ?anyerror = null,
        fn prefilled(_: *anyopaque) void {}
        fn tokens(_: *anyopaque, _: []const u32) bool {
            return true; // the first token ends it
        }
        fn cancelled(_: *anyopaque) bool {
            return false;
        }
        fn marked(ctx: *anyopaque, at: usize) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            const st = snapshot.save(p.e, p.gpa, at) catch |err| {
                p.err = err;
                return;
            };
            defer snapshot.drop(p.gpa, st);
            p.h.update(st.buf.contents()[0..st.bytes]);
            p.h.update(std.mem.asBytes(&st.hist));
            p.marks += 1;
        }
    };
    var p: Probe = .{ .e = e, .gpa = gpa };
    const marks = [_]u32{ 4096, toks.len - 8 };
    const out: engine.Out = .{ .ctx = &p, .prefilled = Probe.prefilled, .tokens = Probe.tokens, .cancelled = Probe.cancelled, .marked = Probe.marked };
    _ = try e.generateFrom(&toks, 0, &marks, 1, &.{}, 0, .{}, out);
    if (p.err) |err| return err;
    if (p.marks != marks.len) return error.ProbeUnmarked;
    return p.h.final();
}
