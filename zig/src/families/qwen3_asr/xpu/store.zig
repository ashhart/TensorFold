//! Device memory for the shared schedules on Level Zero: `put` and `taps` place tensors, `alloc` gives scratch.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const rt = xpu.rt;

/// A span another value owns (a device address from the schedules), for one launch argument or copy.
pub fn view(r: *rt.Runtime, ptr: u64, len: usize) rt.Buffer {
    return .{ .rt = r, .ptr = @ptrFromInt(ptr), .len = len };
}

/// The bf16 bytes of a checkpoint's tensors by name and shape, for tower.Weights.load and lm.Weights.load.
pub const Source = struct {
    ck: *core.Checkpoint,

    pub fn expect(s: Source, name: []const u8, shape: []const usize) ![]const u8 {
        return (try s.ck.expect(name, .bf16, shape)).bytes;
    }
};

/// Every allocation the model holds, freed together.
pub const Store = struct {
    gpa: std.mem.Allocator,
    r: *rt.Runtime,
    list: std.ArrayList(rt.Buffer) = .empty,
    bytes: u64 = 0,

    pub fn deinit(st: *Store) void {
        for (st.list.items) |*b| b.free();
        st.list.deinit(st.gpa);
    }

    pub fn alloc(st: *Store, n: usize) !u64 {
        var b = try st.r.alloc(@max(n, 256));
        errdefer b.free();
        try st.list.append(st.gpa, b);
        st.bytes += b.len;
        return @intFromPtr(b.ptr.?);
    }

    /// The bytes copied before returning: the caller may free them (tower.joined does).
    pub fn put(st: *Store, bytes: []const u8) !u64 {
        const p = try st.alloc(bytes.len);
        try st.r.upload(view(st.r, p, bytes.len), bytes);
        try st.r.sync();
        return p;
    }

    /// A conv's [co, k] taps as stored: asr_conv reads rows k values apart.
    pub fn taps(st: *Store, bytes: []const u8, co: usize, k: usize) !u64 {
        if (bytes.len != co * k * 2) return error.TapsShape;
        return st.put(bytes);
    }
};

/// `S`'s put and taps, then a lazy checkpoint's maps dropped: the shared loaders hold no tensor across a put.
pub fn Unmapping(comptime S: type) type {
    return struct {
        st: *S,
        ck: *core.Checkpoint,

        pub fn put(u: *@This(), bytes: []const u8) !u64 {
            defer u.ck.unmapLazy(0);
            return u.st.put(bytes);
        }

        pub fn taps(u: *@This(), bytes: []const u8, co: usize, k: usize) !u64 {
            defer u.ck.unmapLazy(0);
            return u.st.taps(bytes, co, k);
        }
    };
}

const cfg = @import("../config.zig");
const names = @import("../names.zig");
const tower = @import("../tower.zig");
const lm = @import("../lm.zig");

/// A host store: each put's bytes kept in order, with the most tensors mapped while any put ran.
const Kept = struct {
    gpa: std.mem.Allocator,
    ck: ?*core.Checkpoint = null,
    list: std.ArrayList([]u8) = .empty,
    most_mapped: usize = 0,

    fn deinit(k: *Kept) void {
        for (k.list.items) |b| k.gpa.free(b);
        k.list.deinit(k.gpa);
    }

    pub fn put(k: *Kept, bytes: []const u8) !u64 {
        if (k.ck) |ck| for (ck.files.items) |*f| {
            k.most_mapped = @max(k.most_mapped, f.lazy.?.views.count());
        };
        try k.list.append(k.gpa, try k.gpa.dupe(u8, bytes));
        return k.list.items.len;
    }

    pub fn taps(k: *Kept, bytes: []const u8, co: usize, kk: usize) !u64 {
        if (bytes.len != co * kk * 2) return error.TapsShape;
        return k.put(bytes);
    }
};

/// Both loaders over `dir` into `kept`, lazily through Unmapping or from whole-file maps.
fn loadAll(gpa: std.mem.Allocator, dir: []const u8, c: cfg.Config, kept: *Kept, lazy: bool) !void {
    const io = std.testing.io;
    var ck = if (lazy) try core.Checkpoint.openModelLazy(gpa, io, dir) else try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const src: Source = .{ .ck = &ck };
    var tw: tower.Weights = undefined;
    var lw: lm.Weights = undefined;
    if (lazy) {
        kept.ck = &ck;
        var up: Unmapping(Kept) = .{ .st = kept, .ck = &ck };
        tw = try tower.Weights.load(gpa, c.audio, src, &up, 2);
        lw = try lm.Weights.load(gpa, c.text, src, &up);
        for (ck.files.items) |*f| try std.testing.expectEqual(@as(usize, 0), f.lazy.?.views.count());
    } else {
        tw = try tower.Weights.load(gpa, c.audio, src, kept, 2);
        lw = try lm.Weights.load(gpa, c.text, src, kept);
    }
    tw.deinit(gpa);
    lw.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
}

test "qwen3-asr xpu lazy load: the same bytes put as from whole maps, at most three tensors mapped at once" {
    if (comptime !core.safetensors.File.Lazy.supported) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const c: cfg.Config = .{
        .audio = .{ .d = 4, .layers = 2, .heads = 1, .ffn = 8, .mels = 8, .conv = 2, .out = 6, .window = 2, .window_infer = 8, .positions = 4, .conv_chunks = 2 },
        .text = .{ .hidden = 4, .layers = 2, .heads = 2, .kv_heads = 1, .head_dim = 2, .intermediate = 6, .vocab = 5, .eps = 1e-6, .theta = 1e6, .context = 64 },
        .audio_token = 1,
        .audio_start = 2,
        .audio_end = 3,
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const want = try names.all(arena.allocator(), c);
    // a bf16 checkpoint of every tensor, each byte a function of its offset; the stored head equals the embedding
    var header: std.ArrayList(u8) = .empty;
    var at: usize = 0;
    var embed_at: [2]usize = undefined;
    try header.append(arena.allocator(), '{');
    for (want, 0..) |w, i| {
        var n: usize = 2;
        for (w.shape[0..w.rank]) |d| n *= d;
        if (std.mem.eql(u8, w.name, names.lm ++ "embed_tokens.weight")) embed_at = .{ at, n };
        try header.print(arena.allocator(), "{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{ if (i == 0) "" else ",", w.name });
        for (w.shape[0..w.rank], 0..) |d, j| try header.print(arena.allocator(), "{s}{d}", .{ if (j == 0) "" else ",", d });
        try header.print(arena.allocator(), "],\"data_offsets\":[{d},{d}]}}", .{ at, at + n });
        at += n;
    }
    try header.append(arena.allocator(), '}');
    const file = try arena.allocator().alloc(u8, 8 + header.items.len + at);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    const body = file[8 + header.items.len ..];
    for (body, 0..) |*v, i| v.* = @truncate(i *% 37 +% 11);
    const head_at = embed_at[0] + embed_at[1]; // names.all puts the head right after the embedding
    @memcpy(body[head_at..][0..embed_at[1]], body[embed_at[0]..][0..embed_at[1]]);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = file });
    var buf: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var whole: Kept = .{ .gpa = gpa };
    defer whole.deinit();
    try loadAll(gpa, dir, c, &whole, false);
    var lazy: Kept = .{ .gpa = gpa };
    defer lazy.deinit();
    try loadAll(gpa, dir, c, &lazy, true);
    try std.testing.expectEqual(whole.list.items.len, lazy.list.items.len);
    for (whole.list.items, lazy.list.items) |a, b| try std.testing.expectEqualSlices(u8, a, b);
    // q, k and v (tower.joined's parts) are the most mapped at once; whole maps would be every tensor
    try std.testing.expectEqual(@as(usize, 3), lazy.most_mapped);
}
