//! Positional pack reads through bounded aligned scratch, or the original buffered descriptor.
const std = @import("std");
const core = @import("core");
const direct = core.direct_io;
const exl3 = core.exl3_layout;
const Io = std.Io;

pub const limit = direct.chunk;

/// Per-worker reusable scratch for both strided column-split gathers and O_DIRECT aligned reads.
pub const Scratch = struct {
    strided: []u8 = &.{},
    direct: direct.Buffer = &.{},

    pub fn deinit(s: *Scratch, gpa: std.mem.Allocator) void {
        if (s.strided.len > 0) gpa.free(s.strided);
        if (s.direct.len > 0) gpa.free(s.direct);
        s.* = .{};
    }
};

/// Keep an aligned reader for O_DIRECT or a successful macOS F_NOCACHE request.
pub fn openDirect(path: [:0]const u8) !?direct.File {
    var f = try direct.File.open(path);
    if (f.direct or f.nocache) return f;
    f.close();
    return null;
}

/// Reads `out.len` bytes from `offset` via a persistent O_DIRECT file, growing `scratch` up to `limit`.
pub fn readDirect(gpa: std.mem.Allocator, f: direct.File, scratch: *direct.Buffer, out: []u8, offset: u64) !void {
    if (out.len == 0) return;
    const want = direct.span(offset, @min(out.len, direct.fits(limit)));
    if (scratch.*.len < want) {
        if (scratch.*.len > 0) {
            gpa.free(scratch.*);
            scratch.* = &.{};
        }
        scratch.* = try gpa.alignedAlloc(u8, .fromByteUnits(direct.alignment), want);
    }
    var done: usize = 0;
    while (done < out.len) {
        const at = offset + done;
        const n = @min(out.len - done, scratch.*.len - @as(usize, @intCast(at % direct.alignment)));
        const bytes = f.read(scratch.*, at, n) catch |err| return switch (err) {
            error.EndOfFile => error.ShortRead,
            else => err,
        };
        @memcpy(out[done..][0..n], bytes);
        done += n;
    }
}

// Darwin rejects positional reads larger than INT_MAX before transferring even the first byte.
fn readBuffered(io: Io, file: Io.File, out: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < out.len) {
        const n = @min(out.len - done, limit);
        if (try file.readPositionalAll(io, out[done..][0..n], offset + done) != n) return error.ShortRead;
        done += n;
    }
}

fn readRaw(gpa: std.mem.Allocator, io: Io, df: ?direct.File, bf: Io.File, scratch: *direct.Buffer, out: []u8, offset: u64) !void {
    if (df) |f| return readDirect(gpa, f, scratch, out, offset);
    try readBuffered(io, bf, out, offset);
    if (@import("builtin").os.tag == .linux) core.checkpoint.cache.range(bf, offset, out.len);
}

/// Reads contiguous or strided `span` from a persistent direct or buffered shard handle using reusable `scratch`.
pub fn readSpan(
    gpa: std.mem.Allocator,
    io: Io,
    df: ?direct.File,
    bf: Io.File,
    base: u64,
    span: exl3.Span,
    out: []u8,
    scratch: *Scratch,
) !void {
    if (span.count <= 1) return readRaw(gpa, io, df, bf, &scratch.direct, out, base + span.offset);
    const first = span.at(0);
    const cover: usize = @intCast(span.at(span.count - 1) + span.len - first);
    const tmp = try ensureStrided(gpa, scratch, cover);
    try readRaw(gpa, io, df, bf, &scratch.direct, tmp, base + first);
    gatherStrided(tmp, span, out);
}

/// Fallback path when shard handles were not opened in `Pack`: opens `path` once and gathers `span`.
pub fn readSpanPath(
    gpa: std.mem.Allocator,
    io: Io,
    path: [:0]const u8,
    want_direct: bool,
    base: u64,
    span: exl3.Span,
    out: []u8,
    scratch: *Scratch,
) !void {
    var file = try Reader.open(std.heap.page_allocator, io, path, want_direct);
    defer file.close();
    if (span.count <= 1) {
        try file.read(out, base + span.offset);
        file.dropCache(base + span.offset, out.len);
        return;
    }
    const first = span.at(0);
    const cover: usize = @intCast(span.at(span.count - 1) + span.len - first);
    const tmp = try ensureStrided(gpa, scratch, cover);
    try file.read(tmp, base + first);
    file.dropCache(base + first, cover);
    gatherStrided(tmp, span, out);
}

fn ensureStrided(gpa: std.mem.Allocator, scratch: *Scratch, cover: usize) ![]u8 {
    if (scratch.strided.len < cover) {
        if (scratch.strided.len > 0) {
            gpa.free(scratch.strided);
            scratch.strided = &.{};
        }
        scratch.strided = try gpa.alloc(u8, cover);
    }
    return scratch.strided[0..cover];
}

fn gatherStrided(tmp: []const u8, span: exl3.Span, out: []u8) void {
    const len: usize = @intCast(span.len);
    const stride: usize = @intCast(span.stride);
    for (0..@intCast(span.count)) |i| @memcpy(out[i * len ..][0..len], tmp[i * stride ..][0..len]);
}

pub const Reader = struct {
    gpa: std.mem.Allocator,
    io: Io,
    file: union(enum) { direct: direct.File, buffered: Io.File },
    scratch: direct.Buffer = &.{},
    owns_file: bool = true,

    /// Direct only when `enabled` and the file system took O_DIRECT; otherwise one buffered read per call, as before.
    pub fn open(gpa: std.mem.Allocator, io: Io, path: [:0]const u8, enabled: bool) !Reader {
        if (enabled) {
            if (try openDirect(path)) |f| return .{ .gpa = gpa, .io = io, .file = .{ .direct = f } };
        }
        return .{ .gpa = gpa, .io = io, .file = .{ .buffered = try Io.Dir.cwd().openFile(io, path, .{}) } };
    }

    pub fn fromHandle(gpa: std.mem.Allocator, io: Io, handle: Io.File) Reader {
        return .{ .gpa = gpa, .io = io, .file = .{ .buffered = handle }, .owns_file = false };
    }

    pub fn close(r: *Reader) void {
        if (r.owns_file) switch (r.file) {
            .direct => |*f| f.close(),
            .buffered => |f| {
                core.checkpoint_file_cache.release(f.handle);
                f.close(r.io);
            },
        };
        if (r.scratch.len > 0) r.gpa.free(r.scratch);
        r.* = undefined;
    }

    pub fn read(r: *Reader, out: []u8, offset: u64) !void {
        if (out.len == 0) return;
        switch (r.file) {
            .buffered => |f| try readBuffered(r.io, f, out, offset),
            .direct => |f| try readDirect(r.gpa, f, &r.scratch, out, offset),
        }
    }

    /// The existing pack policy, restricted to this completed range; never a release of all mapped shards.
    pub fn dropCache(r: *const Reader, offset: u64, len: usize) void {
        if (@import("builtin").os.tag != .linux) return;
        const file: Io.File = switch (r.file) {
            .direct => |f| .{ .handle = f.fd, .flags = .{ .nonblocking = false } },
            .buffered => |f| f,
        };
        core.checkpoint.cache.range(file, offset, len);
    }
};
