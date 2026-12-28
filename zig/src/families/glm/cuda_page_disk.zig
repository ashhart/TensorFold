//! Byte copies for the paged disk tier, issued only between linked backend operations, never inside a forward.
const std = @import("std");
const cuda = @import("cuda");
const Engine = @import("cuda_engine.zig").Engine;
const ranks = @import("cuda_disk_ranks.zig");
const follow = @import("cuda_follow.zig");
const snaps = @import("cuda_snapshots.zig");
pub const identity = @import("cuda_page_identity.zig");
const page_rows = @import("cuda_state.zig").page_rows;
pub const first_op = 100;
pub const last_op = 105;
pub const Op = enum(u32) { page_take = first_op, page_put, state_take, state_put, profile, checkpoint };
pub const every: u32 = std.math.maxInt(u32);
pub const Header = extern struct { len: u64, at: u64, mtp: u64, base: u64, mtp_base: u64, cur: u64, shared: u64, world: u64 };
pub fn header(e: *const Engine, id: u64) !Header {
    const s = e.snaps.get(id) orelse return error.NoKeptState;
    if (s.len == 0 or s.cur.len > 64) return error.PageDiskState;
    var cur: u64 = 0;
    for (s.cur, 0..) |bit, i| cur |= @as(u64, bit) << @intCast(i);
    return .{ .len = s.len, .at = s.pos, .mtp = s.mtp_len, .base = s.bases[0], .mtp_base = s.bases[1], .cur = cur, .shared = s.shared, .world = e.share.world };
}
pub const shards = @import("cuda_rank_disk.zig");
pub fn pageCopy(e: *Engine, id: u64, off: u64, host: []u8, out: bool) !void {
    const p = e.pages orelse return error.NoPages;
    const arena = p.arena orelse return error.PageDiskHostPages;
    if (id >= p.pool.total() or off > p.page or host.len > p.page - off) return error.PageDiskRange;
    const view: cuda.DeviceBuffer = .{ .d = e.d, .ptr = arena.ptr + id * p.page + off, .len = host.len, .borrowed = true };
    if (out) try view.download(0, host) else try view.upload(0, host);
}
fn stateCopy(e: *Engine, id: u64, off_: u64, host_: []u8, out: bool) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    var off = off_;
    var host = host_;
    if (off < @sizeOf(Header)) {
        if (off != 0 or host.len < @sizeOf(Header)) return error.PageDiskRange;
        if (out) {
            const h = try header(e, id);
            @memcpy(host[0..@sizeOf(Header)], std.mem.asBytes(&h));
        } else {
            const h = std.mem.bytesToValue(Header, host[0..@sizeOf(Header)]);
            if (h.at != s.pos or h.world != e.share.world or h.shared != s.shared or h.shared != h.at / page_rows or h.len == 0 or h.len > s.lease.ids.items.len * snaps.pages.page) return error.PageDiskState;
            // no cuts digest: request starts with --learn-conversations refuse TF_KV_SHARE (requestStartsAlone)
            try snaps.seal(e, id, h.mtp, .{ h.base, h.mtp_base }, h.cur, 0);
            if (s.len != h.len) return error.PageDiskState;
        }
        host = host[@sizeOf(Header)..];
        off = @sizeOf(Header);
    }
    if (off < @sizeOf(Header) or s.len == 0) return error.PageDiskState;
    off -= @sizeOf(Header);
    if (off > s.len or host.len > s.len - off) return error.PageDiskRange;
    const pool = e.snap_pages orelse return error.NoSnapshotCache;
    const arena = pool.arena orelse return error.NoSnapshotCache;
    var done: usize = 0;
    while (done < host.len) {
        const pos = off + done;
        const skip = pos % snaps.pages.page;
        const n = @min(host.len - done, snaps.pages.page - skip);
        const view: cuda.DeviceBuffer = .{ .d = e.d, .ptr = arena.ptr() + s.lease.ids.items[@intCast(pos / snaps.pages.page)] * @as(u64, snaps.pages.page) + skip, .len = n, .borrowed = true };
        if (out) try view.download(0, host[done..][0..n]) else try view.upload(0, host[done..][0..n]);
        done += n;
    }
}
/// Captured files are fingerprinted on each rank before its follower starts, only when page disk is enabled.
pub fn capture(e: *Engine, kernels: ?[]const u8) !void {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("glm-page-captured-v1");
    if (kernels) |dir| try cuda.aot.identity.write(&h, e.gpa, e.io, dir);
    e.page_kernel_digest = h.finalResult();
}
/// Every rank contributes its kernels, driver, device, settings and resolved arithmetic paths.
pub fn runtime(e: *Engine) ![32]u8 {
    var device: cuda.abi.Device = 0;
    try e.d.check(e.d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
    const ctx: cuda.Context = .{ .d = e.d, .device = device, .handle = null };
    var name: [256]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("glm-page-runtime-v2");
    h.update(&e.page_kernel_digest);
    h.update(try ctx.name(&name));
    const facts = [_]u64{ try ctx.capability(), @intCast(try e.d.version()), e.share.world, e.share.rank, e.pages.?.page, @intFromBool(e.m.tiled), @intFromBool(e.m.mm.prompt_fixed_k), @intFromBool(e.m.index != null), @intFromBool(e.m.dsel), @intFromBool(e.m.dscore != null), @intFromBool(e.m.moe_direct), e.m.experts.fact, @intFromBool(e.m.experts.wide_tile), @backingInt(e.m.tfq5_prefill) };
    h.update(std.mem.sliceAsBytes(&facts));
    const settings = try std.json.Stringify.valueAlloc(e.gpa, e.settings, .{});
    defer e.gpa.free(settings);
    h.update(settings);
    const profile = @import("core").profile;
    for (profile.entries) |entry| {
        if (entry.class == .identical or !(entry.applies("glm5_next", "cuda") or entry.applies("glm_moe_dsa", "cuda"))) continue;
        h.update(entry.name());
        const value = profile.value(.stable, entry.id);
        const len: u64 = if (value) |v| v.len + 1 else 0;
        h.update(std.mem.asBytes(&len));
        if (value) |v| h.update(v);
    }
    return h.finalResult();
}
fn local(e: *Engine, op: Op, id: u64, off: u64, host: []u8) !void {
    switch (op) {
        .page_take, .page_put => try pageCopy(e, id, off, host, op == .page_take),
        .state_take, .state_put => try stateCopy(e, id, off, host, op == .state_take),
        .checkpoint => {
            if (off != 0 or host.len != 32) return error.PageDiskRange;
            const store = e.w.tfq3;
            const extras = if (store) |s| try identity.checked(e.gpa, e.io, s.root, s.page_stamp orelse return error.PageDiskTfqSourcesChanged) else try identity.files(e.gpa, e.io, "", false);
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update("glm-page-checkpoint-v1");
            h.update(&e.checkpoint_digest);
            h.update(&extras);
            @memcpy(host, &h.finalResult());
        },
        .profile => {
            if (off != 0 or host.len != 32) return error.PageDiskRange;
            @memcpy(host, &(try runtime(e)));
        },
    }
}
pub fn transfer(e: *Engine, rank: u32, op: Op, id: u64, off: u64, host: []u8) !void {
    const out = op == .page_take or op == .state_take or op == .profile or op == .checkpoint;
    if (e.share.rank != 0 or (rank >= e.share.world and rank != every) or (out and rank == every)) return error.PageDiskRank;
    if (off > std.math.maxInt(u64) - host.len) return error.PageDiskRange;
    if (rank == 0 or e.share.world == 1) return local(e, op, id, off, host);
    const link = ranks.link orelse return error.NoRank;
    if (link.ids.len * 4 < @sizeOf(Header)) return error.PageDiskLink;
    const leader: follow.Leader = .{ .e = e, .link = link };
    var done: usize = 0;
    while (done < host.len) {
        const n = @min(link.ids.len * 4, host.len - done);
        try leader.disk(.{ .kind = @backingInt(follow.Kind.disk), .flags = @backingInt(op), .a = id, .seed = off + done, .depth = @intCast(n), .top_k = rank }, &.{});
        if (out) {
            try link.from(rank, n);
            try link.buf.download(64, host[done..][0..n]);
        } else {
            try link.stream.synchronize();
            try link.buf.upload(64, host[done..][0..n]);
            try link.from(0, n);
            if (rank == every) try local(e, op, id, off + done, host[done..][0..n]);
        }
        done += n;
    }
}
pub fn step(e: *Engine, link: *follow.Link, h: follow.Header) !void {
    if (h.flags < first_op or h.flags > last_op or h.depth > link.ids.len * 4 or (h.top_k != every and h.top_k >= e.share.world)) return error.BadStep;
    const op: Op = @fromBackingInt(h.flags);
    const out = op == .page_take or op == .state_take or op == .profile or op == .checkpoint;
    if (out and h.top_k == every) return error.BadStep;
    const host = std.mem.sliceAsBytes(link.ids)[0..h.depth];
    if (out) {
        if (h.top_k == e.share.rank) {
            try local(e, op, h.a, h.seed, host);
            try link.buf.uploadAsync(64, host, link.stream.handle);
        }
        try link.from(h.top_k, h.depth);
    } else {
        try link.from(0, h.depth);
        if (h.top_k == every or h.top_k == e.share.rank) {
            try link.buf.download(64, host);
            try local(e, op, h.a, h.seed, host);
        }
    }
}
