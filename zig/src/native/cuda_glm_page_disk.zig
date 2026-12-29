//! GLM paged-cache disk codec: all ranks' physical page and snapshot bytes, with no live-state substitution.
const std = @import("std");
const api = @import("engine_api");
const glm = @import("glm_cuda");
const cuda = @import("cuda");
const disk = api.prompt_radix.PageDisk;
const shared = @import("cuda_glm_page_shared.zig");
const raw = glm.page_disk;
const Engine = glm.engine.Engine;
const Kept = glm.engine.Kept;
const H = raw.Header;
const front_max = 8 + 8 * @sizeOf(H);
pub const Bridge = struct {
    e: *Engine,
    headers: [8]H = undefined,
    read_id: u64 = 0,
    write_id: u64 = 0,
    writing: u64 = 0,
    total: u64 = 0,
    fn of(p: *anyopaque) *Bridge {
        return @ptrCast(@alignCast(p));
    }
    fn kept(p: api.prompt_cache.Saved) *Kept {
        return @ptrCast(@alignCast(p));
    }
    fn rest(e: *Engine, was: bool) void {
        if (was) glm.disk_ranks.rest(e) catch {};
    }
    fn readPage(p: *anyopaque, id: u32, out: []u8) !void {
        const e = of(p).e;
        const pg = e.pages orelse return error.NoPages;
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        if (out.len != pg.page * e.share.world) return error.PageDiskRange;
        for (0..e.share.world) |rank| try raw.transfer(e, @intCast(rank), .page_take, id, 0, out[rank * pg.page ..][0..pg.page]);
    }
    fn writePage(p: *anyopaque, id: u32, in: []const u8) !void {
        const e = of(p).e;
        const pg = e.pages orelse return error.NoPages;
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        if (in.len != pg.page * e.share.world) return error.PageDiskRange;
        for (0..e.share.world) |rank| try raw.transfer(e, @intCast(rank), .page_put, id, 0, @constCast(in[rank * pg.page ..][0..pg.page]));
    }
    fn stateSize(p: *anyopaque, saved: api.prompt_cache.Saved) !u64 {
        const b = of(p);
        const e = b.e;
        const k = kept(saved);
        if (b.read_id == k.id) return b.readTotal();
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        for (b.headers[0..e.share.world], 0..) |*h, rank| try raw.transfer(e, @intCast(rank), .state_take, k.id, 0, std.mem.asBytes(h));
        b.read_id = k.id;
        return b.readTotal();
    }
    fn readTotal(b: *Bridge) !u64 {
        var n: u64 = 8 + b.e.share.world * @sizeOf(H);
        for (b.headers[0..b.e.share.world]) |h| n = try std.math.add(u64, n, h.len);
        return n;
    }
    fn copy(out: []u8, off: u64, at: u64, bytes: []const u8) void {
        const lo = @max(off, at);
        const hi = @min(off + out.len, at + bytes.len);
        if (lo < hi) @memcpy(out[@intCast(lo - off)..][0..@intCast(hi - lo)], bytes[@intCast(lo - at)..][0..@intCast(hi - lo)]);
    }
    fn readState(p: *anyopaque, saved: api.prompt_cache.Saved, off: u64, out: []u8) !void {
        const b = of(p);
        const e = b.e;
        const n = try stateSize(p, saved);
        if (off > n or out.len > n - off) return error.PageDiskRange;
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        const world: u64 = e.share.world;
        copy(out, off, 0, std.mem.asBytes(&world));
        copy(out, off, 8, std.mem.sliceAsBytes(b.headers[0..e.share.world]));
        var at: u64 = 8 + e.share.world * @sizeOf(H);
        for (b.headers[0..e.share.world], 0..) |h, rank| {
            const lo = @max(off, at);
            const hi = @min(off + out.len, at + h.len);
            if (lo < hi) try raw.transfer(e, @intCast(rank), .state_take, kept(saved).id, @sizeOf(H) + lo - at, out[@intCast(lo - off)..][0..@intCast(hi - lo)]);
            at += h.len;
        }
    }
    fn blank(p: *anyopaque, at: u32, bytes: u64) !api.prompt_cache.Saved {
        const b = of(p);
        const e = b.e;
        if (bytes < 8 + e.share.world * @sizeOf(H)) return error.PageDiskState;
        const k = try e.gpa.create(Kept);
        errdefer e.gpa.destroy(k);
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        k.* = .{ .id = try glm.disk_ranks.blank(e, at), .at = at };
        b.write_id = k.id;
        b.writing = 0;
        b.total = bytes;
        b.read_id = 0;
        return k;
    }
    fn writeState(p: *anyopaque, saved: api.prompt_cache.Saved, off: u64, in: []const u8) !void {
        const b = of(p);
        const e = b.e;
        const k = kept(saved);
        if (k.id != b.write_id or off != b.writing or off > b.total or in.len > b.total - off) return error.PageDiskOrder;
        const asleep = glm.disk_ranks.asleep(e);
        defer rest(e, asleep);
        const front = 8 + e.share.world * @sizeOf(H);
        if (off == 0) {
            if (in.len < front or std.mem.bytesToValue(u64, in[0..8]) != e.share.world) return error.PageDiskState;
            @memcpy(std.mem.sliceAsBytes(b.headers[0..e.share.world]), in[8..front]);
            var total: u64 = front;
            for (b.headers[0..e.share.world]) |h| {
                if (h.at != k.at or h.world != e.share.world or h.shared != k.at / e.pages.?.layout.page_tokens or h.len == 0) return error.PageDiskState;
                total = try std.math.add(u64, total, h.len);
            }
            if (total != b.total) return error.PageDiskState;
            for (b.headers[0..e.share.world], 0..) |*h, rank| try raw.transfer(e, @intCast(rank), .state_put, k.id, 0, std.mem.asBytes(h));
        }
        var at: u64 = front;
        for (b.headers[0..e.share.world], 0..) |h, rank| {
            const lo = @max(off, at);
            const hi = @min(off + in.len, at + h.len);
            if (lo < hi) try raw.transfer(e, @intCast(rank), .state_put, k.id, @sizeOf(H) + lo - at, @constCast(in[@intCast(lo - off)..][0..@intCast(hi - lo)]));
            at += h.len;
        }
        b.writing += in.len;
    }
    fn finish(p: *anyopaque, saved: api.prompt_cache.Saved) !void {
        const b = of(p);
        if (kept(saved).id != b.write_id or b.writing != b.total) return error.PageDiskOrder;
        b.write_id = 0;
    }
    pub fn codec(b: *Bridge) disk.Codec {
        return .{ .ctx = b, .page_bytes = b.e.pages.?.page * b.e.share.world, .read_page = readPage, .write_page = writePage, .state_size = stateSize, .read_state = readState, .state_blank = blank, .write_state = writeState, .state_finish = finish };
    }
};
/// Worker buffers consume the free startup reserve, leaving at least 2 GiB outside this tier.
pub fn memoryLimits(available: u64) struct { staging: u64, reads: u64 } {
    const room = available -| (2 << 30);
    const staging = @min(@as(u64, 1 << 30), room / 8);
    return .{ .staging = staging, .reads = @min(@as(u64, 16 << 30), room - staging) };
}
/// The codec both tiers use, one at a time on the serving thread.
fn bridgeOf(a: std.mem.Allocator, e: *Engine) !*Bridge {
    if (!e.share_pages or e.pages == null or e.pages.?.arena == null or e.share.world > 8 or e.pages.?.page < front_max) return error.PageDiskLayout;
    const b = try a.create(Bridge);
    b.* = .{ .e = e };
    return b;
}
/// The checkpoint's digest, with everything else that decides a page's bits added to `hash`.
fn identify(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, e: *Engine, kernels: ?[]const u8, o: api.Open, hash: *std.crypto.hash.sha2.Sha256) ![32]u8 {
    hash.update("glm-paged-disk-arithmetic-v1");
    const cd = @import("cuda_disk.zig");
    var name_buf: [256]u8 = undefined;
    try cd.components(hash, a, io, .{ .binary = try @import("sys").file_identity.running(a, io), .checkpoint = null, .kernels = kernels, .device = try cd.deviceOf(ctx, &name_buf), .facts = &.{}, .probed = null, .profile = .{ .family = o.model_type, .backend = "cuda" } });
    hash.update(&e.checkpoint_digest);
    const facts = [_]u64{ e.share.world, e.capacity, @intFromBool(e.mtp), e.c.hidden, e.pages.?.page, @intFromBool(e.drafter != null), @intFromBool(e.m.mm.pdl), @intFromBool(e.m.tiled) };
    hash.update(std.mem.sliceAsBytes(&facts));
    const asleep = glm.disk_ranks.asleep(e);
    defer Bridge.rest(e, asleep);
    return rankIdentity(e, hash);
}
pub fn attach(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, e: *Engine, store: *api.prompt_radix.Store, root: []const u8, kernels: ?[]const u8, o: api.Open) !*Bridge {
    const b = try bridgeOf(a, e);
    errdefer a.destroy(b);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const checkpoint = try identify(a, io, ctx, e, kernels, o, &hash);
    var problem: []const u8 = "";
    const memory = try @import("cuda_family_memory.zig").pool(a, io, ctx, &problem) orelse return error.PageDiskMemory;
    const buffers = memoryLimits(memory.free);
    const tier = try disk.Tier.open(store, root, .{ .checkpoint = checkpoint, .profile = hash.finalResult() }, b.codec(), .{ .cap = @intFromFloat(o.learn_gib * (1 << 30)), .daily = @intFromFloat(o.learn_daily_gib * (1 << 30)), .floor = @intFromFloat(o.learn_min_free_gib * (1 << 30)), .staging = buffers.staging, .reads = buffers.reads });
    tier.external_restore = true;
    return b;
}

pub fn attachHorizonKv(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, e: *Engine, store: *api.prompt_radix.Store, root: []const u8, kernels: ?[]const u8, o: api.Open) !*Bridge {
    const b = try bridgeOf(a, e);
    errdefer a.destroy(b);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const checkpoint = try identify(a, io, ctx, e, kernels, o, &hash);
    const max_bytes: u64 = @intFromFloat(o.learn_gib * (1 << 30));
    const tier = try disk.Tier.openHorizonKv(store, io, root, .{ .checkpoint = checkpoint, .profile = hash.finalResult() }, b.codec(), max_bytes);
    tier.external_restore = true;
    return b;
}

pub fn free(a: std.mem.Allocator, p: *anyopaque) void {
    a.destroy(@as(*Bridge, @ptrCast(@alignCast(p))));
}

fn onDisk(o: api.Open) bool {
    return o.learn_conversations and o.learn != null and std.mem.eql(u8, api.profile.get(.TF_KV_PAGE_DISK) orelse "", "1");
}
/// Whether the paged store gets a tier: files (TF_KV_PAGE_DISK), HorizonKV (--horizon-kv), shared memory, or both.
pub fn wanted(comptime F: type, share: bool, o: api.Open) bool {
    return (share and @import("cuda_glm_disk.zig").serves(F) and (onDisk(o) or o.horizon_kv != null)) or shared.wanted(F, share, o);
}
pub fn install(h: anytype, io: std.Io, ctx: *const cuda.Context, e: *Engine, kernels: ?[]const u8, o: api.Open) !void {
    const adapter = h.prompts orelse return error.PageDiskStoreUnavailable;
    const bridge = if (o.horizon_kv) |hkv_root|
        try attachHorizonKv(h.gpa, io, ctx, e, &adapter.store, hkv_root, kernels, o)
    else if (onDisk(o))
        try attach(h.gpa, io, ctx, e, &adapter.store, o.learn.?, kernels, o)
    else
        try bridgeOf(h.gpa, e);
    adapter.disk_owner = bridge;
    adapter.disk_free = free;
    if (o.confidential or (shared.gib() orelse 0) == 0) return;
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    const checkpoint = try identify(h.gpa, io, ctx, e, kernels, o, &hash);
    try shared.attach(&adapter.store, .{ .checkpoint = checkpoint, .profile = hash.finalResult() }, bridge.codec());
}

pub fn accepts(comptime F: type, share: bool, o: api.Open, problem: *[]const u8) bool {
    if (o.horizon_kv != null) {
        if (o.learn != null or o.learn_conversations) {
            problem.* = "--horizon-kv cannot be combined with --prompt-cache-disk, --learn-dir, or --learn-conversations";
            return false;
        }
        if (!share or !@import("cuda_glm_disk.zig").serves(F)) {
            problem.* = "--horizon-kv requires TF_KV_SHARE with GLM CUDA paged radix serving";
            return false;
        }
        return true;
    }
    if (shared.refusal(F, share, o)) |why| {
        problem.* = why;
        return false;
    }
    if (!o.learn_conversations or !share or (onDisk(o) and @import("cuda_glm_disk.zig").serves(F))) return true;
    problem.* = "--prompt-cache-disk with TF_KV_SHARE needs GLM CUDA and TF_KV_PAGE_DISK=1";
    return false;
}

/// The checkpoint and profile from every rank, in rank order, through the production disk wire.
pub fn rankIdentity(e: *Engine, h: *std.crypto.hash.sha2.Sha256) ![32]u8 {
    var checkpoint = std.crypto.hash.sha2.Sha256.init(.{});
    checkpoint.update("glm-page-checkpoint-ranks-v1");
    for (0..e.share.world) |rank| {
        var content: [32]u8 = undefined;
        try raw.transfer(e, @intCast(rank), .checkpoint, 0, 0, &content);
        checkpoint.update(&content);
        var runtime: [32]u8 = undefined;
        try raw.transfer(e, @intCast(rank), .profile, 0, 0, &runtime);
        h.update(&runtime);
    }
    return checkpoint.finalResult();
}
