const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const g = @import("tensorfold").gemma4;
const Host = @import("gemma4.zig").Host;
const rows = api.prompt_cache.rows;
const layout = @import("gemma4_disk_layout.zig");
const Allocator = std.mem.Allocator;
const identity = @import("disk_identity.zig");
const file_id = @import("sys").file_identity;
const owner = @import("gemma4_disk_owner.zig");

pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };

fn host(ptr: *anyopaque) *Host {
    return @ptrCast(@alignCast(ptr));
}

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    const h = host(ptr);
    if (at > h.host.info_.context_window) return error.GemmaSnapshotTooLong;
    const geo = h.model.config.geo;
    const size = try layout.append(g.config, geo, at, out, a);
    if (size != g.snapshot.bytes(geo, at)) return error.SnapshotSize;
}

fn blank(ptr: *anyopaque, at: u32) !api.prompt_cache.Saved {
    const h = host(ptr);
    if (at == 0 or at >= h.host.info_.context_window) return error.GemmaSnapshotTooLong;
    const n = g.snapshot.bytes(h.model.config.geo, at);
    const state = try h.gpa.create(g.snapshot.Snap);
    errdefer h.gpa.destroy(state);
    const buf = try h.model.device.buffer(@intCast(n), mtl.ResourceOptions.private);
    state.* = .{ .at = at, .bytes = n, .buf = buf, .follow = h.metal.follow };
    if (state.follow) |f| f.join(f.ctx, buf);
    return state;
}

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) !void {
    try transfer(host(ptr), @ptrCast(@alignCast(saved)), ranges, out, true);
}

fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) !void {
    try transfer(host(ptr), @ptrCast(@alignCast(saved)), ranges, in, false);
}

fn transfer(h: *Host, s: *const g.snapshot.Snap, ranges: []const rows.image.Range, payload: anytype, comptime reading: bool) !void {
    if (s.draft != null or s.bytes != g.snapshot.bytes(h.model.config.geo, s.at)) return error.SnapshotSize;
    try layout.check(s.bytes, ranges, payload.len);
    if (payload.len == 0) return;
    const cap: usize = @min(payload.len, rows.image.copyChunk);
    const stage = try h.model.device.buffer(cap, mtl.ResourceOptions.shared);
    defer stage.deinit();
    var cursor: rows.image.Cursor = .{};
    var pieces: std.ArrayList(rows.image.Range) = .empty;
    defer pieces.deinit(h.gpa);
    var at: usize = 0;
    while (at < payload.len) {
        const n: usize = @intCast(try rows.image.nextChunk(ranges, &cursor, cap, &pieces, h.gpa));
        if (n == 0) return error.SnapshotSize;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (!reading) @memcpy(stage.contents()[0..n], payload[at..][0..n]);
        const cmd = h.model.queue.commandBuffer();
        const blit = cmd.blit();
        var off: usize = 0;
        for (pieces.items) |piece| {
            const start: usize = @intCast(piece.off);
            const length: usize = @intCast(piece.len);
            if (reading) blit.copy(s.buf, start, stage, off, length) else blit.copy(stage, off, s.buf, start, length);
            off += length;
        }
        blit.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure() != null) return error.GpuFailed;
        if (reading) @memcpy(payload[at..][0..n], stage.contents()[0..n]);
        at += n;
    }
}

fn key(h: *Host, o: api.Open, a: Allocator) !u64 {
    var hash = std.hash.Wyhash.init(0x67656d6d6134);
    hash.update("gemma4-metal-snapshot-v1");
    try file_id.current(&hash, a, h.io);
    try identity.checkpoint(&hash, a, h.io, o.dir);
    if (h.model.exlr8 != null) {
        const variant = o.variant orelse return error.MissingGemmaVariant;
        const dense = try std.fs.path.join(a, &.{ o.dir, "dense" });
        defer a.free(dense);
        const manifests = try std.fs.path.join(a, &.{ o.dir, "manifests" });
        defer a.free(manifests);
        try identity.checkpoint(&hash, a, h.io, dense);
        try identity.checkpoint(&hash, a, h.io, manifests);
        const path = try std.fmt.allocPrint(a, "{s}/exlr8-manifest-{s}.json", .{ manifests, variant });
        defer a.free(path);
        hash.update(variant);
        hash.update(&try file_id.hash(h.io, path, 64 << 20));
    }
    identity.machine(&hash, std.mem.span(h.model.device.name()));
    identity.profile(&hash, .{ .family = o.model_type, .backend = "metal" });
    const shape = [_]u64{ g.state.chunk_rows, g.config.window, h.host.info_.context_window, h.model.config.geo.layers };
    hash.update(std.mem.sliceAsBytes(&shape));
    return hash.final();
}

pub fn attach(h: *Host, o: api.Open, a: Allocator, problem: *[]const u8) !void {
    if (!o.learn_conversations) return;
    const store = if (h.cache) |*s| s else {
        problem.* = "Gemma conversation recovery requires a positive prompt cache budget";
        return error.Refused;
    };
    if (o.learn == null or h.draft != null or h.assist != null or o.vision != null) {
        problem.* = "Gemma conversation recovery requires a cache directory and a text-only engine without a drafter";
        return error.Refused;
    }
    if (h.model.exlr8 != null and o.variant == null) {
        problem.* = "Gemma EXLR8 conversation recovery requires an explicit --variant";
        return error.Refused;
    }
    const gib = @import("metal_shared.zig").gibBytes;
    const disk = try owner.attach(rows, h, store, .{
        .root = o.learn.?,
        .identity = try key(h, o, a),
        .cap = gib(o.learn_gib),
        .floor = gib(o.learn_min_free_gib),
        .daily = gib(o.learn_daily_gib),
        .max_age_s = o.learn_max_age_s,
        .reclaim_others = o.learn_reclaim_others,
        .lookahead = store.rules.lookahead,
        .planned = store.rules.planned,
        .grid = store.rules.grid,
        .spill = o.spill,
        .slots = @import("metal_spill.zig").slots(o),
        .longest = h.host.info_.context_window,
    });
    std.log.info("gemma4: conversation cache reopened with {d} states, {d} MiB", .{ disk.states.items.len, disk.held() >> 20 });
}

pub fn close(h: *Host, store: *api.prompt_cache.Store) void {
    owner.close(h, store);
}
