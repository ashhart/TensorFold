//! Prompt images and the Nano-specific portion of native/disk_identity.zig's verified namespace.
const std = @import("std");
const c = @import("config.zig");
const st = @import("state.zig");
const shards = @import("shards.zig");
const image = @import("engine_api").prompt_cache.rows.image;
const A = std.mem.Allocator;
const Io = std.Io;
pub const Part = image.Part;
pub const Range = image.Range;

const revision: u32 = 2;
const hidden_bytes = c.hidden * 2;
const logits_bytes = c.vocab * @sizeOf(f32);
const s_bytes = c.gdp_count * st.recurrent_bytes;
const conv_bytes = c.gdp_count * st.conv_bytes;
pub const recurrent_bytes = s_bytes + conv_bytes;

/// Four little-endian words. The image is independent of page size, slot count, weight backing and context limit.
pub const Words = extern struct { version: u32, at: u32, use_mtp: u32, last_argmax: u32 };
pub const words = @sizeOf(Words);

pub fn facts(use_mtp: bool) [12]u64 {
    return .{
        revision,    words,       c.gdp_count,  st.recurrent_bytes, st.conv_bytes, c.dsa_count,
        st.kv_bytes, st.ix_bytes, hidden_bytes, logits_bytes,       c.index_topk,  @intFromBool(use_mtp),
    };
}

/// verified is native disk_identity.scopedVerified over the machine and applicable profile. Never use a path hash.
pub const Identity = struct {
    verified: u64,
    use_mtp: bool,
    params: []const u8,
    tekken: []const u8,
    index_name: []const u8,
    index: []const u8,
};

fn word(h: *std.hash.Wyhash, n: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, n, .little);
    h.update(&b);
}

/// Native identity covers the shards but does not include Mistral's params, Tekken or consolidated index.
pub fn key(id: Identity) u64 {
    var h = std.hash.Wyhash.init(0x70657273);
    h.update("nemochonk-hip-mxfp4-bf16-kv-bf16-ix-v2");
    word(&h, id.verified);
    for (facts(id.use_mtp)) |v| word(&h, v);
    for ([_][]const u8{ "params.json", id.params, "tekken.json", id.tekken, id.index_name, id.index }) |value| {
        word(&h, value.len);
        h.update(value);
    }
    return h.final();
}

pub fn keyFromDir(a: A, io: Io, dir: []const u8, verified: u64, use_mtp: bool) !u64 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const params = try std.fs.path.join(tmp, &.{ dir, "params.json" });
    const tekken = try std.fs.path.join(tmp, &.{ dir, "tekken.json" });
    const idx = try shards.readIndex(tmp, io, dir);
    return key(.{
        .verified = verified,
        .use_mtp = use_mtp,
        .params = try Io.Dir.cwd().readFileAlloc(io, params, tmp, .limited(c.max_params_bytes)),
        .tekken = try Io.Dir.cwd().readFileAlloc(io, tekken, tmp, .limited(64 << 20)),
        .index_name = idx.name,
        .index = idx.bytes,
    });
}

pub fn bytes(at: u32, use_mtp: bool) !u64 {
    if (at == 0 or at > c.max_context) return error.BadSnapshot;
    const target = @as(u64, at) * c.dsa_count * st.token_bytes;
    const mtp = if (use_mtp) @as(u64, at - 1) * st.token_bytes else 0;
    return words + s_bytes + conv_bytes + target + mtp + hidden_bytes + logits_bytes;
}

/// The MTP cache lags by one token. It is not a full shared row part at the target's position.
pub fn parts(at: u32, use_mtp: bool, out: *std.ArrayList(Part), a: A) !void {
    _ = try bytes(at, use_mtp);
    try out.ensureUnusedCapacity(a, 7 + 2 * c.dsa_count);
    out.appendAssumeCapacity(.{ .bytes = words });
    out.appendAssumeCapacity(.{ .bytes = s_bytes });
    out.appendAssumeCapacity(.{ .bytes = conv_bytes });
    for ([_]u32{ st.kv_bytes, st.ix_bytes }) |row| {
        for (0..c.dsa_count) |_| out.appendAssumeCapacity(.{ .bytes = @as(u64, at) * row, .row = row });
    }
    if (use_mtp and at > 1) {
        for ([_]u32{ st.kv_bytes, st.ix_bytes }) |row|
            out.appendAssumeCapacity(.{ .bytes = @as(u64, at - 1) * row });
    }
    out.appendAssumeCapacity(.{ .bytes = hidden_bytes });
    out.appendAssumeCapacity(.{ .bytes = logits_bytes });
}

pub const Saved = struct {
    at: u32,
    use_mtp: bool,
    data: []u8,

    /// The rows store fills every range before restore. An unfilled header is never a valid image.
    pub fn blank(a: A, at: u32, use_mtp: bool) !Saved {
        const n = std.math.cast(usize, try bytes(at, use_mtp)) orelse return error.BadSnapshot;
        const data = try a.alloc(u8, n);
        @memset(data[0..words], 0);
        return .{ .at = at, .use_mtp = use_mtp, .data = data };
    }

    pub fn deinit(s: *Saved, a: A) void {
        a.free(s.data);
        s.* = undefined;
    }

    fn checkRanges(s: Saved, ranges: []const Range, len: usize) !void {
        var left = len;
        for (ranges) |g| {
            if (g.off > s.data.len or g.len > s.data.len - g.off or g.len > left) return error.BadKeptRange;
            left -= g.len;
        }
        if (left != 0) return error.BadKeptRange;
    }

    pub fn gather(s: Saved, ranges: []const Range, out: []u8) !void {
        try s.checkRanges(ranges, out.len);
        var at: usize = 0;
        for (ranges) |g| {
            @memcpy(out[at..][0..g.len], s.data[g.off..][0..g.len]);
            at += g.len;
        }
    }

    pub fn scatter(s: Saved, ranges: []const Range, in: []const u8) !void {
        try s.checkRanges(ranges, in.len);
        var at: usize = 0;
        for (ranges) |g| {
            @memcpy(s.data[g.off..][0..g.len], in[at..][0..g.len]);
            at += g.len;
        }
    }

    /// The caller must complete all work using this slot first. Reject an incompatible image before any upload.
    pub fn restore(s: Saved, dst: *st.State, slot: u32, h: []u8, logits: []f32) !u32 {
        if (slot >= dst.layout.streams or s.at > dst.layout.max_context or s.use_mtp != (dst.layout.mtp_dsa != null) or
            h.len != hidden_bytes or logits.len != c.vocab or s.data.len != try bytes(s.at, s.use_mtp))
            return error.BadSnapshot;
        const argmax = std.mem.readInt(u32, s.data[12..16], .little);
        if (std.mem.readInt(u32, s.data[0..4], .little) != revision or
            std.mem.readInt(u32, s.data[4..8], .little) != s.at or
            std.mem.readInt(u32, s.data[8..12], .little) != @intFromBool(s.use_mtp) or
            argmax >= c.vocab) return error.KeptWordsDiffer;
        dst.streams[slot] = .{};
        errdefer dst.reset(slot) catch {};
        const tail = try s.transfer(dst, slot, false);
        @memcpy(h, tail[0..hidden_bytes]);
        @memcpy(std.mem.sliceAsBytes(logits), tail[hidden_bytes..]);
        dst.streams[slot] = .{ .pos = s.at, .mtp_pos = if (s.use_mtp) s.at - 1 else 0 };
        return argmax;
    }

    fn transfer(s: Saved, state: *const st.State, slot: u32, comptime saving: bool) ![]u8 {
        const l = &state.layout;
        var rest = s.data[words..];
        try recurrent(state, slot, rest[0..recurrent_bytes], saving);
        rest = rest[recurrent_bytes..];
        inline for (.{ "kv", "ix" }) |field| {
            for (0..c.dsa_count) |i| {
                const d = try l.rows(i, slot, 0, s.at);
                rest = try plane(state.storage, @field(d, field), rest, saving);
            }
        }
        if (s.use_mtp and s.at > 1) {
            const d = try l.rows(c.dsa_count, slot, 0, s.at - 1);
            rest = try plane(state.storage, d.kv, rest, saving);
            rest = try plane(state.storage, d.ix, rest, saving);
        }
        std.debug.assert(rest.len == hidden_bytes + logits_bytes);
        return rest;
    }
};

fn plane(storage: st.Storage, span: st.Span, rest: []u8, comptime saving: bool) ![]u8 {
    const data = rest[0..span.len];
    switch (storage) {
        .mapped => |m| {
            const ptr = m.bytes[span.off..][0..span.len];
            if (saving) @memcpy(data, ptr) else @memcpy(ptr, data);
        },
        .device => |d| if (saving) try d.download(span.off, data) else try d.upload(span.off, data),
    }
    return rest[span.len..];
}

/// Only these planes change in place during a prefill. The KV and index rows are append-only.
pub fn recurrent(state: *const st.State, slot: u32, data: []u8, comptime saving: bool) !void {
    const l = &state.layout;
    if (slot >= l.streams or data.len != recurrent_bytes) return error.BadSnapshot;
    var rest = data;
    inline for (.{ "S", "conv" }) |field| {
        for (l.gdp) |g| {
            const span = @field(g, field);
            const n = span.len / l.streams;
            const src: st.Span = .{ .off = span.off + @as(u64, slot) * n, .len = n };
            rest = try plane(state.storage, src, rest, saving);
        }
    }
    std.debug.assert(rest.len == 0);
}

/// Synchronous capture. Commit all replay and synchronize the producing stream before saving a slot.
pub fn save(a: A, src: *const st.State, slot: u32, h: []const u8, logits: []const f32, argmax: u32) !Saved {
    if (slot >= src.layout.streams or h.len != hidden_bytes or logits.len != c.vocab or argmax >= c.vocab)
        return error.BadSnapshot;
    const state = src.streams[slot];
    const mtp = src.layout.mtp_dsa != null;
    if (state.pos == 0 or state.pos > src.layout.max_context) return error.BadSnapshot;
    if (state.kept != 0) return error.UncommittedSnapshot;
    if (mtp) {
        if (state.mtp_pos < state.pos - 1 or state.mtp_pos > state.pos) return error.UncommittedSnapshot;
    } else if (state.mtp_pos != 0) return error.UncommittedSnapshot;
    var s = try Saved.blank(a, state.pos, mtp);
    errdefer s.deinit(a);
    std.mem.writeInt(u32, s.data[0..4], revision, .little);
    std.mem.writeInt(u32, s.data[4..8], state.pos, .little);
    std.mem.writeInt(u32, s.data[8..12], @intFromBool(mtp), .little);
    std.mem.writeInt(u32, s.data[12..16], argmax, .little);
    const tail = try s.transfer(src, slot, true);
    @memcpy(tail[0..hidden_bytes], h);
    @memcpy(tail[hidden_bytes..], std.mem.sliceAsBytes(logits));
    return s;
}

test "Nano key separates checkpoint, precision profile, MTP, params, tokenizer and index boundaries" {
    const id: Identity = .{
        .verified = 7,
        .use_mtp = false,
        .params = "params",
        .tekken = "tekken",
        .index_name = shards.index_files[0],
        .index = "index",
    };
    try std.testing.expect(key(id) != 0x5ac26cdc5a7e6aa1); // v1 with 132-byte packed keys
    try std.testing.expectEqual(@as(u64, 0x9b7e6e84b21bbb7d), key(id));
    var other = id;
    other.verified += 1;
    try std.testing.expect(key(id) != key(other));
    other = id;
    other.use_mtp = true;
    try std.testing.expect(key(id) != key(other));
    other = id;
    other.params = "paramst";
    other.tekken = "ekken";
    try std.testing.expect(key(id) != key(other));
    other = id;
    other.index_name = shards.index_files[1];
    try std.testing.expect(key(id) != key(other));
    other = id;
    other.index = "index2";
    try std.testing.expect(key(id) != key(other));
    try std.testing.expect(!std.mem.eql(u64, &facts(true), &facts(false)));
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const a = std.testing.allocator;
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = id.params });
    try tmp.dir.writeFile(io, .{ .sub_path = id.index_name, .data = id.index });
    try std.testing.expectError(error.FileNotFound, keyFromDir(a, io, dir, id.verified, false));
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = id.tekken });
    try std.testing.expectEqual(key(id), try keyFromDir(a, io, dir, id.verified, false));
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "changed" });
    try std.testing.expect(key(id) != try keyFromDir(a, io, dir, id.verified, false));
}

test "snapshot parts exclude replay, share target rows and store only at-1 MTP rows" {
    const a = std.testing.allocator;
    var list: std.ArrayList(Part) = .empty;
    defer list.deinit(a);
    try std.testing.expectError(error.BadSnapshot, parts(0, true, &list, a));
    try std.testing.expectError(error.BadSnapshot, parts(c.max_context + 1, false, &list, a));
    for ([_]u32{ 1, 255, 256, 257, 8192, 32768, 131072, 262144, 1048576 }) |at| {
        for ([_]bool{ false, true }) |mtp| {
            list.clearRetainingCapacity();
            try parts(at, mtp, &list, a);
            try std.testing.expect(image.valid(list.items, at, 256));
            const target = @as(u64, at) * 8 * 1280;
            const extra = if (mtp) @as(u64, at - 1) * 1280 else 0;
            const total = words + 32 * (786432 + 101376) + target + extra + 6144 + 1048576;
            try std.testing.expectEqual(total, image.imageBytes(list.items));
            try std.testing.expectEqual(total, try bytes(at, mtp));
            try std.testing.expectEqual(256 * 8 * 1280, image.blockBytes(list.items, 256, 0));
        }
    }
}

test "single-token snapshots restore the header and reject malformed images before modifying a slot" {
    const a = std.testing.allocator;
    const r = @import("mock.zig").runtime();
    var src = try st.State.init(&r, try st.Layout.init(1, false, 1), .device);
    defer src.deinit();
    src.streams[0].pos = 1;
    var h: [hidden_bytes]u8 = @splat(21);
    const logits = try a.alloc(f32, c.vocab);
    defer a.free(logits);
    @memset(logits, 0.125);
    var snap = try save(a, &src, 0, &h, logits, c.vocab - 1);
    defer snap.deinit(a);
    var target = try st.State.init(&r, try st.Layout.paged(3, false, 1, 4), .mapped);
    defer target.deinit();
    var restored = try Saved.blank(a, 1, false);
    defer restored.deinit(a);
    try std.testing.expectError(error.KeptWordsDiffer, restored.restore(&target, 0, &h, logits));
    try restored.scatter(&.{.{ .off = 0, .len = snap.data.len }}, snap.data);
    try std.testing.expectError(error.BadSnapshot, restored.restore(&target, 1, &h, logits));
    try std.testing.expectError(error.BadSnapshot, restored.restore(&target, 0, h[0..32], logits));
    const valid = restored.data[0..words].*;
    for ([_]usize{ 0, 4, 8, 12 }) |off| {
        std.mem.writeInt(u32, restored.data[off..][0..4], c.vocab, .little);
        try std.testing.expectError(error.KeptWordsDiffer, restored.restore(&target, 0, &h, logits));
        try std.testing.expectEqual(0, target.streams[0].pos);
        @memcpy(restored.data[0..words], &valid);
    }
    h[0] = 0;
    logits[1] = -1;
    try std.testing.expectEqual(c.vocab - 1, try restored.restore(&target, 0, &h, logits));
    try std.testing.expectEqual(1, target.streams[0].pos);
    try std.testing.expectEqual(0, target.streams[0].mtp_pos);
    try std.testing.expectEqual(21, h[0]);
    try std.testing.expectEqual(0.125, logits[1]);
}

test "save and restore a committed slot across page strides without copying replay or the last MTP row" {
    const r = @import("mock.zig").runtime();
    const a = std.testing.allocator;
    var src = try st.State.init(&r, try st.Layout.paged(6, true, 2, 4), .mapped);
    defer src.deinit();
    var dst = try st.State.init(&r, try st.Layout.init(5, true, 1), .device);
    defer dst.deinit();
    const at = 5;
    var h: [6144]u8 = @splat(1);
    const logits = try a.alloc(f32, c.vocab);
    defer a.free(logits);
    @memset(logits, 0);
    logits[42] = 4;
    src.streams[1] = .{ .pos = at, .kept = 1, .mtp_pos = at - 1 };
    try std.testing.expectError(error.UncommittedSnapshot, save(a, &src, 1, &h, logits, 42));
    src.streams[1].kept = 0;
    src.streams[1].mtp_pos = 0;
    try std.testing.expectError(error.UncommittedSnapshot, save(a, &src, 1, &h, logits, 42));
    // At an intermediate keep the drafter has seen one lookahead token. That row must not enter this image.
    src.streams[1].mtp_pos = at;
    const from = src.storage.mapped.bytes;
    from[src.layout.gdp[31].S.off + st.recurrent_bytes] = 53;
    from[src.layout.gdp[1].conv.off + st.conv_bytes] = 17;
    const target = try src.layout.rows(7, 1, at - 1, 1);
    from[target.kv.off + 1023] = 113;
    from[target.ix.off + 255] = 51;
    const tail = try src.layout.rows(8, 1, at - 2, 2);
    from[tail.ix.off] = 7;
    from[tail.ix.off + 256] = 9;
    var snap = try save(a, &src, 1, &h, logits, 42);
    defer snap.deinit(a);
    const to: [*]u8 = @ptrFromInt(dst.base);
    const out = try dst.layout.rows(8, 0, at - 2, 2);
    to[out.ix.off + 256] = 99;
    to[dst.layout.gdp[31].log_k.off] = 43;
    h[6143] = 0;
    logits[42] = 0;
    try std.testing.expectEqual(42, try snap.restore(&dst, 0, &h, logits));
    try std.testing.expectEqual(at, dst.streams[0].pos);
    try std.testing.expectEqual(at - 1, dst.streams[0].mtp_pos);
    try std.testing.expectEqual(53, to[dst.layout.gdp[31].S.off]);
    try std.testing.expectEqual(17, to[dst.layout.gdp[1].conv.off]);
    try std.testing.expectEqual(43, to[dst.layout.gdp[31].log_k.off]);
    const d = try dst.layout.rows(7, 0, at - 1, 1);
    try std.testing.expectEqual(113, to[d.kv.off + 1023]);
    try std.testing.expectEqual(51, to[d.ix.off + 255]);
    try std.testing.expectEqual(7, to[out.ix.off]);
    try std.testing.expectEqual(99, to[out.ix.off + 256]);
    try std.testing.expectEqual(1, h[6143]);
    try std.testing.expectEqual(4, logits[42]);
    var buf: [8]u8 = undefined;
    const ranges = [_]Range{ .{ .off = words - 1, .len = 5 }, .{ .off = snap.data.len - 3, .len = 3 } };
    try snap.gather(&ranges, &buf);
    const original = buf;
    buf[2] ^= 0xff;
    try snap.scatter(&ranges, &buf);
    try std.testing.expectEqual(buf[2], snap.data[words + 1]);
    try snap.scatter(&ranges, &original);
    try std.testing.expectError(error.BadKeptRange, snap.gather(&ranges, buf[0..7]));
    try std.testing.expectError(error.BadKeptRange, snap.scatter(&.{.{ .off = 1, .len = std.math.maxInt(u64) }}, &buf));
    snap.data[0] ^= 1;
    dst.streams[0].pos = 3;
    try std.testing.expectError(error.KeptWordsDiffer, snap.restore(&dst, 0, &h, logits));
    try std.testing.expectEqual(3, dst.streams[0].pos);
}
