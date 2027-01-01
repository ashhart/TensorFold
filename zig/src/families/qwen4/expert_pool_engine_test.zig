//! The engine's open with `expert_cache_bytes` on an NVFP4 checkpoint: the pool's charge, limit and refusals.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const pool_ops = @import("metal_gpu_pool.zig");
const host = @import("expert_pool.zig");
const fixture = @import("expert_pool_fixture.zig");
const Reader = @import("reader.zig").Reader;
const B = @import("engine_test.zig").B;
const t = std.testing;
const auto = std.math.maxInt(u64);

/// Metal's admission of the pool over recording storage; loading only notes what it was asked for.
const Gpu = struct {
    pub const Storage = B;
    pub const kind: admission.Backend = .metal;
    pub const expertPoolLimit = pool_ops.expertPoolLimit;
    pub const expertPoolBytes = pool_ops.expertPoolBytes;
    asked: ?[2]u64 = null,

    pub fn loadExpertPool(g: *Gpu, _: std.mem.Allocator, _: *Reader, rows: usize, limit: u64, _: *cfg.Problem) !void {
        g.asked = .{ rows, limit };
    }
    pub fn loadHcCascade(_: *Gpu, _: std.mem.Allocator) !void {}
    pub fn deinitDrained(_: *Gpu) void {}
};
const Loader = struct {
    pub fn load(_: Loader, _: std.mem.Allocator, _: *B, _: *const cfg.Config, _: *cfg.Problem) !Gpu {
        return .{};
    }
};
const E = @import("engine.zig").Engine(Gpu);

const Folder = struct {
    arena: std.heap.ArenaAllocator,
    tmp: t.TmpDir,
    path: []const u8,
    b: B = .{},
    p: cfg.Problem = .{},

    fn init(f: *Folder, extra: []const u8) !void {
        f.* = .{ .arena = .init(t.allocator), .tmp = t.tmpDir(.{}), .path = undefined };
        f.path = try std.fmt.allocPrint(f.arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
        try fixture.write(f.tmp.dir, t.io, f.arena.allocator(), extra, .hole);
    }
    fn deinit(f: *Folder) void {
        f.tmp.cleanup();
        f.arena.deinit();
    }
    fn open(f: *Folder, o: admission.Options) !*E {
        f.p = .{};
        return E.open(t.allocator, t.io, f.path, &f.b, o, &f.p, Loader{});
    }
    /// The open fails with `want` and leaves nothing allocated.
    fn refused(f: *Folder, want: anyerror, name: []const u8, o: admission.Options) !void {
        try t.expectError(want, f.open(o));
        try t.expectEqualStrings(name, f.p.name());
        try t.expectEqual(0, f.b.held);
        try t.expectEqual(0, f.b.allocs);
    }
};

/// Slabs, bookkeeping, both `weight_scale_2` tables, and the gate and up outputs of `rows` rows.
fn charge(shape: host.Shape, limit: u64) !u64 {
    const plan = try host.Plan.of(shape, limit);
    const keys = shape.layers * shape.experts;
    try t.expect(plan.pool.metadata > keys * (2 * @sizeOf(@import("core").fsr.reader.Span) + @sizeOf(i32)));
    return plan.pool.slabs + plan.pool.metadata + (keys + plan.pool.slots) * 3 * 4 + 2 * shape.rows * shape.top * shape.intermediate * 2;
}

/// The 35B checkpoint's shape on a parsed small config.
fn serving(c: *cfg.Config) void {
    c.context = 32768;
    c.layers = 40;
    c.hidden = 2048;
    c.vocab = 248320;
    c.intermediate = 512;
    c.streams = 4;
    c.lowrank = 256;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_budget = 512;
    c.index_ratio = 4;
    c.key_heads = 16;
    c.value_heads = 32;
    for (c.kinds[0..c.layers], 0..) |*kind, layer| kind.* = if (layer % 4 == 3) .indexed_attention else .linear_attention;
}

test "Qwen4 NVFP4 pool admission: the 35B charge is its slabs, bookkeeping, scales and gate and up outputs" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, fixture.config, &p);
    defer c.deinit();
    serving(&c);
    const expert = 1_769_472;
    for ([_]usize{ 16, 128 }, [_]u64{ 128, 256 }) |rows, least| {
        const shape: host.Shape = .{ .layers = 40, .experts = 256, .hidden = 2048, .intermediate = 512, .top = 8, .rows = rows };
        for ([_]u64{ least * expert, 4 << 30, 10240 * expert }) |limit|
            try t.expectEqual(try charge(shape, limit), try pool_ops.expertPoolBytes(&c, rows, limit, &p));
        try t.expectError(error.ExpertPoolTooSmall, pool_ops.expertPoolBytes(&c, rows, least * expert - 1, &p));
        try t.expectEqualStrings("expert_cache_bytes: below the experts one pass can route to", p.name());
    }
}

test "Qwen4 NVFP4 pool admission: maxInt(u64) fills the budget, and a budget short of one pass is what refuses" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, fixture.config, &p);
    defer c.deinit();
    serving(&c);
    const base = 5 << 30;
    const margin = 160 << 20;
    for ([_]usize{ 1, 2, 3, 8 }, [_]u64{ 128, 256, 256, 256 }) |streams, picks| {
        var o: admission.Options = .{ .capacity = 1024, .streams = streams, .budget = auto, .expert_cache_bytes = auto };
        const rows = try admission.maxBatchRows(o);
        const least = picks * 1_769_472;
        const rest = (try admission.Plan.make(&c, .metal, base, o, &p)).device;
        try t.expect(try pool_ops.resolveLimit(&c, base, auto, o, .{}, &p) > 10240 * 1_769_472);
        for ([_]u64{ 4 << 30, least + 1, least, least - 1 }) |left| {
            o.budget = rest + margin + left;
            const limit = try pool_ops.resolveLimit(&c, base, auto, o, .{}, &p);
            try t.expectEqual(@max(left, least), limit);
            _ = try admission.Plan.make(&c, .metal, base + try pool_ops.expertPoolBytes(&c, rows, limit, &p), o, &p);
        }
        // The margin is spent too: the least pool no longer fits, and the budget is named, not the option.
        o.budget = rest + try pool_ops.expertPoolBytes(&c, rows, least, &p);
        _ = try admission.Plan.make(&c, .metal, base + try pool_ops.expertPoolBytes(&c, rows, try pool_ops.resolveLimit(&c, base, auto, o, .{}, &p), &p), o, &p);
        o.budget -= 1;
        const bytes = try pool_ops.expertPoolBytes(&c, rows, try pool_ops.resolveLimit(&c, base, auto, o, .{}, &p), &p);
        try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, base + bytes, o, &p));
        // A limit the caller set is taken as it is.
        o.expert_cache_bytes = 12345;
        try t.expectEqual(12345, try pool_ops.resolveLimit(&c, base, auto, o, .{}, &p));
    }
}

test "Qwen4 NVFP4 pool admission: maxInt(u64) stops at the slab the longest buffer holds, never below one pass" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, fixture.config, &p);
    defer c.deinit();
    serving(&c);
    const base = 5 << 30;
    const codes = 1_572_864;
    const shape: host.Shape = .{ .layers = 40, .experts = 256, .hidden = 2048, .intermediate = 512, .top = 8, .rows = 128 };
    var o: admission.Options = .{ .capacity = 1024, .streams = 8, .budget = auto, .expert_cache_bytes = auto };
    try t.expectEqual(128, try admission.maxBatchRows(o));
    const cases = [_][2]u64{ .{ 4 << 30, 2730 }, .{ 10240 * codes, 10240 }, .{ 10240 * codes - 1, 10239 }, .{ 256 * codes, 256 }, .{ 256 * codes - 1, 256 } };
    for (cases) |case| {
        const limit = try pool_ops.resolveLimit(&c, base, case[0], o, .{}, &p);
        try t.expectEqual(case[1] * 1_769_472, limit);
        const slab = try (try host.Plan.of(shape, limit)).slab(shape, 0);
        try t.expectEqual(case[1] * codes, slab);
        try t.expectEqual(case[0] >= 256 * codes, slab <= case[0]);
    }
    // A budget that leaves less than the buffer holds still decides.
    o.budget = (try admission.Plan.make(&c, .metal, base, o, &p)).device + (160 << 20) + (2 << 30);
    try t.expectEqual(2 << 30, try pool_ops.resolveLimit(&c, base, 4 << 30, o, .{}, &p));
}

test "Qwen4 NVFP4 pool admission: a short buffer sizes the pool down, and one pass over it is refused unloaded" {
    var f: Folder = undefined;
    try f.init("");
    defer f.deinit();
    const codes = 3 * fixture.hidden * fixture.inter / 2;
    var o: admission.Options = .{ .capacity = 64, .budget = auto, .expert_cache_bytes = auto };
    for ([_][2]u64{ .{ auto, 512 }, .{ 300 * codes, 300 }, .{ 300 * codes - 1, 299 }, .{ 128 * codes, 128 } }) |case| {
        f.b = .{ .longest = case[0] };
        const e = try f.open(o);
        const asked = e.gpu.asked.?[1];
        try e.close();
        try t.expectEqual(case[1], @min(asked / fixture.expert_bytes, fixture.layers * fixture.experts));
    }
    const named = "expert_cache_bytes: above this device's longest buffer";
    f.b = .{ .longest = 128 * codes - 1 };
    try f.refused(error.UnsupportedQwen4, named, o);
    // A limit the caller set is not made smaller: over the buffer it is refused before any weight loads.
    o.expert_cache_bytes = 300 * fixture.expert_bytes;
    f.b = .{ .longest = 300 * codes };
    const e = try f.open(o);
    const asked = e.gpu.asked;
    try e.close();
    try t.expectEqual([2]u64{ 16, o.expert_cache_bytes }, asked);
    f.b = .{ .longest = 300 * codes - 1 };
    try f.refused(error.UnsupportedQwen4, named, o);
}

test "Qwen4 NVFP4 pool admission: the engine charges the pool to the budget, to the byte, before it allocates" {
    var f: Folder = undefined;
    try f.init("");
    defer f.deinit();
    const mem = f.arena.allocator();
    var c = try cfg.parse(t.allocator, fixture.config, &f.p);
    defer c.deinit();
    var reader = try Reader.open(t.allocator, t.io, f.path, &c, &f.p);
    const dense = (try @import("device_weights.zig").Placed(B).measureFor(mem, &reader, &c, .auto, &f.p)).device;
    reader.close();
    for ([_]usize{ 1, 3 }, [_]usize{ 16, 48 }, [_]u64{ 128, 256 }) |streams, rows, least| {
        for ([_]u64{ least, 300, 512 }) |held| {
            const limit = held * fixture.expert_bytes;
            var o: admission.Options = .{ .capacity = 64, .streams = streams, .budget = auto, .expert_cache_bytes = limit };
            const wide = try f.open(o);
            const plan = wide.plan;
            try t.expectEqual([2]u64{ rows, limit }, wide.gpu.asked);
            try wide.close();
            const shape: host.Shape = .{ .layers = fixture.layers, .experts = fixture.experts, .hidden = fixture.hidden, .intermediate = fixture.inter, .top = 8, .rows = rows };
            try t.expectEqual(dense + try charge(shape, limit), plan.weights);
            o.budget = plan.device;
            const exact = try f.open(o);
            try t.expectEqual(plan, exact.plan);
            try exact.close();
            o.budget -= 1;
            f.b = .{};
            try t.expectError(error.Qwen4PathDoesNotFit, f.open(o));
            try t.expectEqual(0, f.b.allocs);
            if (held != least) continue;
            // The same budget through maxInt(u64), which has no more to give than one pass's experts.
            o.budget = plan.device;
            o.expert_cache_bytes = auto;
            const filled = try f.open(o);
            try t.expectEqual([2]u64{ rows, limit }, filled.gpu.asked);
            try filled.close();
            o.expert_cache_bytes = limit - 1;
            f.b = .{};
            try f.refused(error.ExpertPoolTooSmall, "expert_cache_bytes: below the experts one pass can route to", o);
        }
    }
}

test "Qwen4 NVFP4 pool admission: with the option at 0 the pool stays out, and packed experts and HC-Cascade are refused" {
    const cascade =
        \\"hc_cascade":{"version":"hc-cascade-v4.0","num_hidden_layers":2,"hidden_size":256,"hc_count":2,"num_experts":256,"top_k":8,
        \\"router_refine_start":0,"router_refine_end":2,"hop2_start":0,"hop2_end":1,"router_refine_rank":4,"hop2_query_rank":4,
        \\"hop2_router_rank":4,"hop2_out_rank":4,"hop2_target_lanes":[0,1],"sidecar":"cascade.safetensors"},
    ;
    const limited: admission.Options = .{ .capacity = 64, .budget = auto, .expert_cache_bytes = 512 * fixture.expert_bytes };
    var unset = limited;
    unset.expert_cache_bytes = 0;
    var f: Folder = undefined;
    try f.init("");
    defer f.deinit();
    try f.refused(error.Qwen4MoeShardMissing, "moe_L00.tffp5: FileNotFound", unset);
    try f.tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "pack" });
    try f.refused(error.Qwen4MoeShardMissing, "moe_L01.tffp5: FileNotFound", unset);
    try f.refused(error.UnsupportedQwen4, "expert_cache_bytes: this folder serves packed experts, which have no byte limit", limited);
    try t.expectError(error.UnsupportedQwen4, pool_ops.expertPoolAlone(t.io, "", true, false, &f.p));
    var h: Folder = undefined;
    try h.init(cascade);
    defer h.deinit();
    try h.tmp.dir.writeFile(t.io, .{ .sub_path = "cascade.safetensors", .data = "sidecar" });
    try h.refused(error.UnsupportedQwen4, "expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool", limited);
    try h.refused(error.Qwen4MoeShardMissing, "moe_L00.tffp5: FileNotFound", unset);
}
