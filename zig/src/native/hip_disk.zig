//! --prompt-cache-disk on HIP: a family's kept states (its offer's `kept`) as images in the shared disk store.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const core = @import("core");
const probe_hash = @import("probe_hash.zig");
const rows = api.prompt_cache.rows;
const Allocator = std.mem.Allocator;

/// The store the host serves: `offer.cache`, its disk tier attached when the flags ask for one and the family has it.
pub fn attached(a: Allocator, io: std.Io, o: api.Open, offer: serve.Offer, backend: lanes.backend.Backend) !?*api.prompt_cache.Store {
    const store = offer.cache orelse return null;
    if (!o.learn_conversations) return store;
    const root = o.learn orelse return store;
    const k = offer.kept orelse {
        std.log.warn("{s} on HIP keeps no prompt states on disk; --prompt-cache-disk is ignored", .{o.model_type});
        return store;
    };
    const p = try probe(a, io, backend, k);
    const id = try identity(a, io, o, k, p.hash);
    const gib = struct {
        fn bytes(g: f64) u64 {
            return @intFromFloat(g * (1 << 30));
        }
    }.bytes;
    const r = try rows.attach(store.gpa, store, .{
        .root = root,
        .identity = id,
        .cap = gib(o.learn_gib),
        .floor = gib(o.learn_min_free_gib),
        .daily = gib(o.learn_daily_gib),
        .max_age_s = o.learn_max_age_s,
        .reclaim_others = o.learn_reclaim_others,
        .lookahead = store.rules.lookahead,
        .planned = store.rules.planned,
        .grid = store.rules.grid,
        .spill = o.spill,
        .slots = @import("disk_spill.zig").slots(o),
        .longest = k.longest,
    });
    r.prefill_rate = p.rate;
    std.log.info("{s}: conversation states on disk in {s} ({d} states, {d} MiB of {d} MiB)", .{ o.model_type, r.dir, r.states.items.len, r.held() >> 20, r.cap >> 20 });
    return store;
}

/// What a state read back is valid under: this binary, the checkpoint, prompt files, drafter, chip and KV form.
pub fn identity(a: Allocator, io: std.Io, o: api.Open, k: serve.Kept, probed: u64) !u64 {
    var h = std.hash.Wyhash.init(0x6869);
    @import("sys").file_identity.bind(&h, try @import("sys").file_identity.running(a, io));
    try core.disk_checkpoint_identity.checkpoint(&h, a, io, o.dir);
    try core.disk_checkpoint_identity.promptFiles(&h, a, io, o.dir);
    if (o.drafter) |d| try core.disk_checkpoint_identity.checkpoint(&h, a, io, d);
    h.update(hip.kernels.arch);
    h.update(o.model_type);
    h.update(std.mem.sliceAsBytes(k.facts));
    h.update(std.mem.asBytes(&probed));
    return h.final();
}

/// A fixed prompt's state at a mark in its last chunk, hashed (kernels or arithmetic move it), and its rate.
fn probe(a: Allocator, io: std.Io, backend: lanes.backend.Backend, k: serve.Kept) !struct { hash: u64, rate: f64 } {
    var toks: [4096 + 40 + 7]u32 = undefined;
    for (&toks, 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
    const count = @min(toks.len, k.longest / 2);
    if (count < 8) return .{ .hash = 0x6d67, .rate = 0 };
    const Hook = struct {
        k: serve.Kept,
        saved: ?api.prompt_cache.Saved = null,
        failed: ?anyerror = null,
        fn at(p: *anyopaque, s: *lanes.Stream, mark: u32) void {
            const hk: *@This() = @ptrCast(@alignCast(p));
            hk.saved = hk.k.save(hk.k.ctx, s, mark) catch |e| {
                hk.failed = e;
                return;
            };
        }
    };
    var hook: Hook = .{ .k = k };
    defer if (hook.saved) |saved| k.drop(k.ctx, saved);
    const marks = [_]u32{@intCast(count - 7)};
    var s = try lanes.Stream.init(a, .{
        .id = "probe",
        .prompt = toks[0..count],
        .max_new = 1,
        .drafts = false,
        .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } },
    });
    defer s.deinit(a);
    const ns = pass: {
        defer backend.vtable.release(backend.ptr, &s);
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        try backend.vtable.prefill(backend.ptr, &s);
        break :pass std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    };
    const saved = hook.saved orelse return hook.failed orelse error.ProbeUnmarked;
    var list: std.ArrayList(rows.image.Part) = .empty;
    defer list.deinit(a);
    try k.image.parts(k.ctx, marks[0], &list, a);
    const sizes = try a.alloc(usize, list.items.len);
    defer a.free(sizes);
    for (list.items, sizes) |part, *n| n.* = @intCast(part.bytes);
    const digest = try probe_hash.hash(a, 0x6d67, k.image, k.ctx, saved, sizes, null);
    return .{ .hash = digest, .rate = @as(f64, @floatFromInt(count)) / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9) };
}

test "HIP disk tier: a family without kept states serves its RAM store alone" {
    var store: api.prompt_cache.Store = undefined;
    const backend: lanes.backend.Backend = undefined;
    const o: api.Open = .{ .dir = "d", .model_type = "m", .learn = "/nonexistent", .learn_conversations = true };
    try std.testing.expectEqual(@as(?*api.prompt_cache.Store, &store), try attached(std.testing.allocator, std.testing.io, o, .{ .cache = &store }, backend));
    try std.testing.expectEqual(@as(?*api.prompt_cache.Store, null), try attached(std.testing.allocator, std.testing.io, o, .{}, backend));
    const off: api.Open = .{ .dir = "d", .model_type = "m" };
    try std.testing.expectEqual(@as(?*api.prompt_cache.Store, &store), try attached(std.testing.allocator, std.testing.io, off, .{ .cache = &store }, backend));
}
