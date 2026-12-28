//! Follower-owned GLM page files. Only a checked reference crosses the control link.
const std = @import("std");
const files = @import("engine_api").prompt_radix.PageDisk.files;
const follow = @import("cuda_follow.zig");
const Engine = @import("cuda_engine.zig").Engine;
const Sha = std.crypto.hash.sha2.Sha256;
const Key = [32]u8;
const save = 106;
const load = 107;
const reply_bytes = 33;
const rows = @import("cuda_state.zig").page_rows;

pub const Config = struct { root: []const u8, limits: files.Limits };

pub const Store = struct {
    root: [1100]u8 = undefined,
    dir: [1120]u8 = undefined,
    limits: files.Limits,
    nonce: u64 = 0,

    pub fn init(cfg: Config, rank: usize) !Store {
        if (cfg.root.len == 0 or std.mem.indexOfScalar(u8, cfg.root, 0) != null) return error.PageDiskDirectory;
        var s: Store = .{ .limits = cfg.limits };
        const root = try std.fmt.bufPrintSentinel(&s.root, "{s}", .{cfg.root}, 0);
        const dir = try std.fmt.bufPrintSentinel(&s.dir, "{s}/{x:0>16}", .{ root, @as(u64, 0x474c4d0000000000) + rank }, 0);
        if (rank != 0) try files.mkdir(dir);
        return s;
    }

    fn key(rank: usize, payload: []const u8) Key {
        var h = Sha.init(.{});
        h.update("glm-page-shard-v1");
        h.update(std.mem.asBytes(&rank));
        h.update(payload);
        return h.finalResult();
    }

    fn path(buf: []const u8) [:0]const u8 {
        return buf[0..std.mem.indexOfScalar(u8, buf, 0).? :0];
    }

    pub fn put(s: *Store, rank: usize, payload: []const u8) !Key {
        const name = key(rank, payload);
        s.nonce +%= 1;
        try files.write(path(&s.root), path(&s.dir), s.limits, name, .block, rows, 0, payload, &.{}, s.nonce);
        return name;
    }

    pub fn get(s: *Store, rank: usize, name: Key, dst: []u8) !void {
        var data = try files.read(std.mem.sliceTo(&s.dir, 0), name, .block, rows, dst.len);
        defer data.deinit();
        if (data.len != dst.len or data.meta.len != 0 or data.at != 0 or !std.mem.eql(u8, &key(rank, data.bytes[0..data.len]), &name)) return error.Corrupt;
        @memcpy(dst, data.bytes[0..data.len]);
    }
};

pub fn handles(op: u32) bool {
    return op == save or op == load;
}

pub fn exchange(e: *Engine, rank: u32, id: u32, wanted: ?Key) !Key {
    if (e.share.rank != 0 or rank == 0 or rank >= e.share.world) return error.PageDiskRank;
    const link = @import("cuda_disk_ranks.zig").link orelse return error.NoRank;
    if (link.buf.len < 64 + reply_bytes) return error.PageDiskLink;
    const leader: follow.Leader = .{ .e = e, .link = link };
    var words: [8]u32 = undefined;
    if (wanted) |name| @memcpy(std.mem.asBytes(&words), &name);
    try leader.disk(.{ .kind = @backingInt(follow.Kind.disk), .flags = if (wanted != null) load else save, .a = id, .top_k = rank }, if (wanted != null) &words else &.{});
    try link.from(rank, reply_bytes);
    var reply: [reply_bytes]u8 = undefined;
    try link.buf.download(64, &reply);
    if (reply[0] != 1) return error.NoPage;
    if (wanted) |expected| if (!std.mem.eql(u8, &expected, reply[1..])) return error.KeyMismatch;
    return reply[1..].*;
}

fn perform(e: *Engine, id: u64, ids: []const u32) !Key {
    const p = e.pages orelse return error.NoPages;
    const s = if (e.rank_disk) |*s| s else return error.NoPage;
    const buf = try e.gpa.alloc(u8, p.page);
    defer e.gpa.free(buf);
    const copy = @import("cuda_page_disk.zig").pageCopy;
    if (ids.len == 0) {
        try copy(e, id, 0, buf, true);
        return s.put(e.share.rank, buf);
    }
    const name = std.mem.bytesToValue(Key, std.mem.sliceAsBytes(ids));
    try s.get(e.share.rank, name, buf);
    try copy(e, id, 0, buf, false);
    return name;
}

/// A local file failure still completes the collective. Rank zero abandons the cut on a negative reply.
pub fn step(e: *Engine, link: *follow.Link, h: follow.Header, ids: []const u32) !void {
    if (h.top_k == 0 or h.top_k >= e.share.world or ids.len != @as(usize, if (h.flags == load) 8 else 0)) return error.BadStep;
    var reply: [reply_bytes]u8 = @splat(0);
    if (h.top_k == e.share.rank) {
        if (perform(e, h.a, ids)) |name| {
            reply[0] = 1;
            @memcpy(reply[1..], &name);
        } else |_| {}
        try link.buf.upload(64, &reply);
    }
    try link.from(h.top_k, reply_bytes);
}
