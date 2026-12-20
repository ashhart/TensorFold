//! Whole canonical images and compatibility metadata use the maintained checked atomic file format.
const std = @import("std");
const platform = @import("sys");
const file = @import("rows_file.zig");
const chain = @import("rows_chain.zig");
pub const a = std.heap.page_allocator;
pub const Name = chain.Name;
pub const Span = @import("cache_modes.zig").Span;
pub const tag: u32 = 0x45564943;
pub const Meta = struct {
    name: Name,
    at: u32,
    salt: ?u64,
    shared: bool,
    evicted_s: i64,
    tokens: []const u32,
    spans: []const Span,
    starts: []const u32,
    pub fn bytes(m: Meta) usize {
        return 32 + m.tokens.len * 4 + m.spans.len * 8 + m.starts.len * 4;
    }
    pub fn clone(m: Meta, allocator: std.mem.Allocator) !Meta {
        var out = m;
        out.tokens = try allocator.dupe(u32, m.tokens);
        out.spans = try allocator.dupe(Span, m.spans);
        out.starts = try allocator.dupe(u32, m.starts);
        return out;
    }
};
pub const Blob = struct {
    arena: std.heap.ArenaAllocator,
    meta: Meta,
    payload: file.Stage,
    length: usize = 0,
    charge: u64 = 0,
    generation: u64 = 0,
    pub fn make(m: Meta, len: usize) !*Blob {
        const b = try a.create(Blob);
        errdefer a.destroy(b);
        var arena: std.heap.ArenaAllocator = .init(a);
        errdefer arena.deinit();
        const meta = try m.clone(arena.allocator());
        b.* = .{ .arena = arena, .meta = meta, .payload = try file.stage(a, len), .length = len };
        return b;
    }
    pub fn destroy(b: *Blob) void {
        a.free(b.payload);
        b.arena.deinit();
        a.destroy(b);
    }
};

pub fn encode(m: Meta, allocator: std.mem.Allocator) ![]u8 {
    const bytes = try allocator.alloc(u8, m.bytes());
    std.mem.writeInt(u64, bytes[0..8], m.salt orelse 0, .little);
    std.mem.writeInt(i64, bytes[8..16], m.evicted_s, .little);
    std.mem.writeInt(u32, bytes[16..20], @intCast(m.tokens.len), .little);
    std.mem.writeInt(u32, bytes[20..24], @intCast(m.spans.len), .little);
    std.mem.writeInt(u32, bytes[24..28], @intCast(m.starts.len), .little);
    std.mem.writeInt(u32, bytes[28..32], @as(u32, @intFromBool(m.salt != null)) | (@as(u32, @intFromBool(m.shared)) << 1), .little);
    var at: usize = 32;
    for (m.tokens) |token| {
        std.mem.writeInt(u32, bytes[at..][0..4], token, .little);
        at += 4;
    }
    for (m.spans) |span| for (span) |word| {
        std.mem.writeInt(u32, bytes[at..][0..4], word, .little);
        at += 4;
    };
    for (m.starts) |start| {
        std.mem.writeInt(u32, bytes[at..][0..4], start, .little);
        at += 4;
    }
    return bytes;
}
pub fn decode(o: *const file.Opened, allocator: std.mem.Allocator) !Meta {
    if (o.trailer.flags != tag or o.trailer.meta < 32) return error.SpillMetadata;
    const raw = try file.meta(o, a);
    defer a.free(raw);
    if (raw.len < 32) return error.SpillMetadata;
    const nt: usize = std.mem.readInt(u32, raw[16..20], .little);
    const ns: usize = std.mem.readInt(u32, raw[20..24], .little);
    const nc: usize = std.mem.readInt(u32, raw[24..28], .little);
    const flags = std.mem.readInt(u32, raw[28..32], .little);
    if (flags > 3 or nt == 0 or nt < o.trailer.at or 32 + @as(u64, nt) * 4 + @as(u64, ns) * 8 + @as(u64, nc) * 4 != raw.len) return error.SpillMetadata;
    const tokens = try allocator.alloc(u32, nt);
    const spans = try allocator.alloc(Span, ns);
    const starts = try allocator.alloc(u32, nc);
    var at: usize = 32;
    for (tokens) |*token| {
        token.* = std.mem.readInt(u32, raw[at..][0..4], .little);
        at += 4;
    }
    for (spans) |*span| for (span) |*word| {
        word.* = std.mem.readInt(u32, raw[at..][0..4], .little);
        at += 4;
    };
    for (starts) |*start| {
        start.* = std.mem.readInt(u32, raw[at..][0..4], .little);
        at += 4;
    }
    return .{ .name = o.trailer.name, .at = o.trailer.at, .salt = if (flags & 1 != 0) std.mem.readInt(u64, raw[0..8], .little) else null, .shared = flags & 2 != 0, .evicted_s = std.mem.readInt(i64, raw[8..16], .little), .tokens = tokens, .spans = spans, .starts = starts };
}

pub fn path(buf: []u8, dir: []const u8, name: Name) ![:0]const u8 {
    return file.path(buf, dir, &std.fmt.bytesToHex(name, .lower), ".ev", false);
}
pub fn open(dir: []const u8, name: Name, limit: u64) !file.Opened {
    var buf: [1200]u8 = undefined;
    var o = try file.open(try path(&buf, dir, name), .state, name);
    errdefer o.close();
    if (o.trailer.flags != tag or o.trailer.payload > limit or o.trailer.meta > limit - o.trailer.payload or @sizeOf(file.Trailer) > limit - o.trailer.payload - o.trailer.meta) return error.SpillTooLarge;
    return o;
}
pub fn load(dir: []const u8, name: Name, limit: u64) !*Blob {
    var o = try open(dir, name, limit);
    defer o.close();
    const b = try a.create(Blob);
    errdefer a.destroy(b);
    var arena: std.heap.ArenaAllocator = .init(a);
    errdefer arena.deinit();
    const meta = try decode(&o, arena.allocator());
    const payload = try file.stage(a, o.trailer.payload);
    errdefer a.free(payload);
    _ = try file.payload(&o, payload);
    b.* = .{ .arena = arena, .meta = meta, .payload = payload, .length = @intCast(o.trailer.payload) };
    return b;
}
pub fn write(dir: []const u8, b: *const Blob, io: file.IO, nonce: u64) !u64 {
    var writer = try file.Writer.openUnique(dir, &std.fmt.bytesToHex(b.meta.name, .lower), ".ev", nonce);
    writer.io = io;
    defer writer.abort();
    try writer.append(b.payload[0..b.length]);
    const metadata = try encode(b.meta, a);
    defer a.free(metadata);
    return writer.finish(.{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = b.meta.name, .at = b.meta.at, .flags = tag }, &.{metadata}, true);
}
const Timeval = extern struct { sec: isize, usec: isize };
extern "c" fn futimes(fd: c_int, times: *const [2]Timeval) c_int;
pub fn touch(dir: []const u8, name: Name, now: i64) !void {
    var buf: [1200]u8 = undefined;
    const p = try path(&buf, dir, name);
    if (comptime @import("builtin").os.tag == .windows) return error.SpillPlatform;
    const ts: [2]Timeval = @splat(.{ .sec = @intCast(now), .usec = 0 });
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.SpillTouch;
    defer _ = platform.c.close(fd);
    if (futimes(fd, &ts) != 0 or platform.c.fsync(fd) != 0) return error.SpillTouch;
}
pub fn syncDir(dir: [:0]const u8) !void {
    const fd = platform.c.open(dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.SpillDirectory;
    defer _ = platform.c.close(fd);
    if (platform.c.fsync(fd) != 0) return error.SpillDirectory;
}

pub fn unlink(dir: []const u8, name: Name, io: file.IO) !void {
    var buf: [1200]u8 = undefined;
    io.unlink(io.ctx, try path(&buf, dir, name)) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}
