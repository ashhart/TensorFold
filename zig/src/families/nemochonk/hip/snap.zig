//! RAM prompt snapshots and the disk image callbacks use the same validated, slot-independent byte representation.
const std = @import("std");
const serve = @import("hip_serve");
const lanes = @import("lanes");
const pc = @import("engine_api").prompt_cache;
const disk = @import("disk.zig");
const plan = @import("plan.zig");
const backend = @import("lanes.zig");
const Hip = backend.Hip;
const Engine = @import("engine.zig").Engine;
const A = std.mem.Allocator;

pub fn init(h: *Hip, e: *Engine) pc.Store {
    const rules: pc.Rules = .{
        .min_prompt = 0,
        .chunk = e.chunk,
        .chunk_starts = false,
        .repeat_min = plan.repeat_min,
        .allow_decoded_reply = false,
    };
    var store = pc.Store.init(e.gpa, .{ .ptr = h, .vtable = &snapshots }, rules, e.cache_bytes);
    if (e.cache_slots > 0) store.most = e.cache_slots;
    return store;
}

pub fn offer(h: *Hip) serve.Offer {
    const e = h.e;
    const min = disk.bytes(1, e.cache.layout.mtp_dsa != null) catch unreachable;
    if (e.cache_slots == 0 or e.cache_bytes < min) return .{};
    var ret: serve.Offer = .{
        .cache = &h.store,
        .cache_capacity = .{ .budget_bytes = e.cache_bytes, .minimum_state_bytes = min },
    };
    if (e.identity) |key| {
        h.disk_facts = disk.facts(e.cache.layout.mtp_dsa != null) ++ [_]u64{ key, @intFromBool(e.matrix), e.chunk };
        ret.kept = .{ .ctx = h, .image = &image, .facts = &h.disk_facts, .longest = e.context(), .save = keptSave, .drop = drop };
    }
    return ret;
}

fn state(saved: pc.Saved) *disk.Saved {
    return @ptrCast(@alignCast(saved));
}

pub fn restore(e: *Engine, slot: *backend.Slot, saved: pc.Saved, stream: *const lanes.Stream) !void {
    const s = state(saved);
    const at = stream.reuse.at;
    if (at == 0 or at > stream.prompt_len or at != s.at) return error.BadSnapshot;
    if (!plan.snapshotBoundary(at, @intCast(stream.prompt_len), e.chunk)) return error.IncompatiblePromptChunk;
    for (stream.chunks) |cut| {
        if (cut < at and cut % e.chunk != 0) return error.IncompatiblePromptChunk;
    }
    _ = try s.restore(&e.cache, slot.id, &slot.last, slot.logits);
}

fn size(ptr: *anyopaque, at: u32) u64 {
    return disk.bytes(at, Hip.of(ptr).e.cache.layout.mtp_dsa != null) catch 0;
}

fn keptSave(ptr: *anyopaque, s: *lanes.Stream, at: u32) !pc.Saved {
    const h = Hip.of(ptr);
    const e = h.e;
    const slot = try h.find(s);
    if (slot.verify.pending or e.cache.streams[slot.id].pos != at) return error.NotAtMark;
    if (!slot.canonical_prefix or at > s.prompt_len) return error.IncompatiblePromptChunk;
    try e.ctx.makeCurrent();
    try e.materialize(slot.id);
    const saved = try e.gpa.create(disk.Saved);
    errdefer e.gpa.destroy(saved);
    saved.* = try disk.save(e.gpa, &e.cache, slot.id, &slot.last, slot.logits, lanes.gpu_full.greedy(slot.logits));
    return @ptrCast(saved);
}

fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
    return keptSave(ptr, @ptrCast(@alignCast(owner orelse return error.UnknownStream)), at);
}

fn backendRestores(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
    return error.BackendRestores;
}

fn drop(ptr: *anyopaque, saved: pc.Saved) void {
    const a = Hip.of(ptr).e.gpa;
    const s = state(saved);
    s.deinit(a);
    a.destroy(s);
}

const snapshots: pc.Snapshots.VTable = .{
    .bytes = size,
    .save = save,
    .restore = backendRestores,
    .drop = drop,
    .rows = &image,
};
const image: pc.rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(disk.Part), a: A) !void {
    try disk.parts(at, Hip.of(ptr).e.cache.layout.mtp_dsa != null, out, a);
}

fn blank(ptr: *anyopaque, at: u32) !pc.Saved {
    const e = Hip.of(ptr).e;
    if (at > e.context()) return error.BadSnapshot;
    const saved = try e.gpa.create(disk.Saved);
    errdefer e.gpa.destroy(saved);
    saved.* = try disk.Saved.blank(e.gpa, at, e.cache.layout.mtp_dsa != null);
    return @ptrCast(saved);
}

fn gather(_: *anyopaque, saved: pc.Saved, ranges: []const disk.Range, out: []u8) !void {
    try state(saved).gather(ranges, out);
}

fn scatter(_: *anyopaque, saved: pc.Saved, ranges: []const disk.Range, in: []const u8) !void {
    try state(saved).scatter(ranges, in);
}
