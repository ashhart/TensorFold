//! CPU launch traces run through the production HIP argument packer. They do not measure numerical parity.
const std = @import("std");
const hip = @import("hip");
const host = @import("host.zig");
const c = host.config;
const inv = host.inventory;
const abi = host.abi;
const kernels = @import("ops.zig");
const Kernel = kernels.Kernel;
const Pass = @import("forward.zig").Pass;
const expect = std.testing.expect;
const eq = std.testing.expectEqual;

const Source = struct {
    pub fn tensor(_: Source, _: []const u8, _: host.shards.DType, _: []const u32, _: inv.Role) !u64 {
        return 0x10000;
    }

    pub fn factors(_: Source, _: []const u8, _: inv.Factor) ![3]f32 {
        return .{ 1, 2, 3 };
    }

    pub fn table(_: Source, i: u32, _: *const [c.experts]abi.ExpertPtrs) !u64 {
        return 0x20000 + i * c.experts * @sizeOf(abi.ExpertPtrs);
    }
};

const Trace = struct {
    calls: [std.enums.values(Kernel).len]usize = @splat(0),
    lm_input: u64 = 0,
    lm_rows: u32 = 0,
    shortcut: usize = 0,
    mtp_add: usize = 0,
    logits_id: u32 = 7,
    token_rules: bool = false,
    input_ids: []const u32 = &.{},
    active_device: c_int = -1,

    var trace: Trace = .{};

    fn count(k: Kernel) usize {
        return trace.calls[@backingInt(k)];
    }

    fn set(d: c_int) callconv(.c) c_int {
        trace.active_device = d;
        return 0;
    }

    fn arg(comptime T: type, ptr: ?*anyopaque) T {
        return @as(*align(1) const T, @ptrCast(ptr.?)).*;
    }

    fn launch(
        f: hip.abi.Function,
        gx: c_uint,
        gy: c_uint,
        _: c_uint,
        bx: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: hip.abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) c_int {
        const a = params.?;
        const k: Kernel = @fromBackingInt(@intCast(@intFromPtr(f) - 1));
        if (k.threads() != bx or gx == 0 or gy == 0) return 1;
        trace.calls[@backingInt(k)] += 1;
        switch (k) {
            .nc_embed_wide => {
                const ids: [*]const u32 = @ptrFromInt(arg(u64, a[0]));
                trace.input_ids = ids[0..gx];
            },
            .nc_lm_head => {
                const dims = arg(abi.DenseArgs, a[4]);
                const n = c.vocab;
                if (dims.N != n or dims.y_stride != n or dims.K != c.hidden or arg(u64, a[2]) != 0) return 1;
                trace.lm_input = arg(u64, a[0]);
                trace.lm_rows = dims.rows;
                const logits: [*]f32 = @ptrFromInt(arg(u64, a[3]));
                for (0..dims.rows) |i| {
                    const row = logits[i * n ..][0..n];
                    @memset(row, -100);
                    if (trace.token_rules) {
                        const id = trace.input_ids[trace.input_ids.len - dims.rows + i];
                        row[(id + 1) % c.vocab] = 2;
                        row[(id + 2) % c.vocab] = 1.875;
                        row[(id + 3) % c.vocab] = 1.75;
                    } else row[trace.logits_id + i] = 100;
                }
            },
            .nc_wide_read_norm => {
                const w = arg(abi.WideFastArgs, a[5]);
                if (w.flags & 2 != 0) {
                    if (arg(u64, a[3]) == 0 or arg(u64, a[4]) == 0) return 1;
                    trace.shortcut += 1;
                }
            },
            .nc_wide_write_read => {
                const w = arg(abi.WideFastArgs, a[7]);
                if (w.flags & 4 != 0) {
                    trace.mtp_add += 1;
                }
            },
            else => {},
        }
        return 0;
    }

    fn install(r: *hip.Runtime, o: *kernels.Ops) void {
        r.* = host.testing.runtime();
        r.api.hipSetDevice = set;
        r.api.hipModuleLaunchKernel = launch;
        for (&o.functions, 1..) |*f, i| f.* = .{ .r = r, .handle = @ptrFromInt(i) };
        trace = .{};
    }
};

test "full target decode and sparse prompt use the bound blocks and exact head range" {
    var runtime: hip.Runtime = undefined;
    var ops: kernels.Ops = undefined;
    Trace.install(&runtime, &ops);
    var cfg = try c.testConfig();
    cfg.mtp = null;
    const model = try inv.bind(&cfg, Source{});
    var cache = try host.state.State.init(&runtime, try host.state.Layout.init(4096, false, 1), .device);
    defer cache.deinit();
    var work = try host.scratch.Scratch.init(&runtime, try host.scratch.Layout.init(4096, 48, false), .device);
    defer work.deinit();
    const p: Pass = .{
        .ops = &ops,
        .stream = .{ .r = &runtime, .handle = null },
        .cache = &cache,
        .work = &work,
        .model = &model,
        .matrix = true,
    };
    var gs: [1]abi.GdpSeg = undefined;
    var mr: [48]abi.DsaRow = undefined;
    const one = try host.plan.round(cache.streams[0..1], 4096, &.{.{ .slot = 0, .rows = 1 }}, &gs, &mr);
    try p.target(one, 1);
    try eq(32, Trace.count(.tf_nc_gdp_dec));
    try eq(8, Trace.count(.tf_nc_dsa_mqa_merge));
    try eq(0, Trace.count(.tf_nc_dsa_ix_scores));
    try eq(28, Trace.count(.nc_router_topk));
    try eq(28, Trace.count(.nc_xp_w2));
    try eq(28, Trace.trace.shortcut);
    try eq(32, Trace.count(.nc_wide_write_read));
    try eq(40, Trace.count(.nc_wide_write));
    try eq(1, Trace.trace.lm_rows);
    try eq(try work.ref(.h_final), Trace.trace.lm_input);
    Trace.trace = .{};
    cache.streams[0].pos = 2048;
    const many = try host.plan.round(cache.streams[0..1], 4096, &.{.{ .slot = 0, .rows = 48 }}, &gs, &mr);
    try std.testing.expectError(error.InvalidRound, p.target(many, 17));
    try eq(0, Trace.count(.nc_embed_wide));
    try p.target(many, 1);
    try eq(32, Trace.count(.tf_nc_gdp_chunk_recur));
    try eq(0, Trace.count(.tf_nc_gdp_dec));
    try eq(8, Trace.count(.tf_nc_dsa_mqa_prefill));
    try eq(8, Trace.count(.tf_nc_dsa_ix_scores));
    try eq(8, Trace.count(.tf_layer_norm_bf16));
    try eq(28, Trace.count(.nc_xp_w2_wmma));
    try eq(28, Trace.count(.nc_route_plan));
    try eq(try work.ref(.h_final) + 47 * c.hidden * 2, Trace.trace.lm_input);

    // Every router projection has two whole WMMA fragments and a 15-row GEMV tail.
    Trace.trace = .{};
    const edge = try host.plan.round(cache.streams[0..1], 4096, &.{.{ .slot = 0, .rows = 47 }}, &gs, &mr);
    try p.target(edge, 1);
    try eq(28, Trace.count(.nc_dense_f32_wmma));
    try eq(28, Trace.count(.nc_dense_f32));
}

const lanes = @import("lanes");
const be = lanes.backend;
const Engine = @import("engine.zig").Engine;
const Hip = @import("lanes.zig").Hip;
const alloc = std.testing.allocator;

fn fixture(e: *Engine) !*Hip {
    e.* = undefined;
    e.gpa = alloc;
    Trace.install(&e.driver, &e.ops);
    e.ctx = .{ .r = &e.driver, .device = 3, .handle = null };
    e.stream = .{ .r = &e.driver, .handle = null };
    var cfg = try c.testConfig();
    cfg.mtp = null;
    e.weights.model = try inv.bind(&cfg, Source{});
    e.cache = try host.state.State.init(&e.driver, try host.state.Layout.init(64, false, 2), .device);
    errdefer e.cache.deinit();
    e.work = try host.scratch.Scratch.init(&e.driver, try host.scratch.Layout.init(64, 16, false), .device);
    errdefer e.work.deinit();
    e.matrix = false;
    e.chunk = 4;
    e.cache_bytes = 128 << 20;
    e.cache_slots = 3;
    e.identity = 123;
    return Hip.init(e);
}

fn finish(h: *Hip) void {
    const e = h.e;
    h.deinit();
    e.work.deinit();
    e.cache.deinit();
}

test "plain lanes validate draws, cap chunk progress, cancel and release without MTP allocations" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    const b = h.backend();
    try expect(!h.facts().mtp and !b.chunk_invariant and b.keep_full_lone);
    var s = try lanes.Stream.init(alloc, .{ .id = "test", .prompt = &.{ 100, 2, 3, 5 }, .max_new = 4, .chunks = &.{2} });
    defer s.deinit(alloc);
    try expect(!try b.vtable.prefill_step.?(b.ptr, &s, 1));
    try eq(1, s.fill_at.load(.acquire));
    try expect(!try b.vtable.prefill_step.?(b.ptr, &s, 0));
    try eq(2, s.fill_at.load(.acquire));
    try b.prefill(&s);
    try eq(3, Trace.trace.active_device);
    try eq(4, e.cache.streams[0].pos);
    try eq(0, e.cache.streams[0].mtp_pos);
    try eq(0, Trace.trace.mtp_add);
    try std.testing.expectError(error.NemochonkPosition, b.first(&s, 3));
    const first = try b.first(&s, 4);
    try eq(7, try b.read(first));
    var mask: [c.vocab / 32]u32 = @splat(0);
    mask[0] = 1 << 11;
    const masked = try b.vtable.first_masked.?(b.ptr, &s, 4, &mask);
    try eq(11, try b.read(masked));
    try std.testing.expectError(error.InvalidMask, b.vtable.first_masked.?(b.ptr, &s, 4, mask[0..1]));
    try std.testing.expectError(error.NemochonkTokenOutOfRange, b.queue(&s, .{ .value = c.vocab }, 5));
    s.sampling = .{ .seed = 1, .top_k = 1 };
    try eq(7, try b.read(try b.queue(&s, .{ .handle = first }, 5)));
    try eq(5, e.cache.streams[0].pos);
    try std.testing.expectError(error.NemochonkNoDraftHead, b.draft(&.{.{
        .stream = &s,
        .follow = &.{7},
        .rows = null,
        .start = 5,
        .position = 6,
        .depth = 1,
    }}));
    b.release(&s);
    try std.testing.expectError(error.UnknownStream, b.first(&s, 5));
    const stop = struct {
        fn check(_: *anyopaque) bool {
            return true;
        }
    };
    s.cancel_check = .{ .ptr = h, .check = stop.check };
    try std.testing.expectError(error.Cancelled, b.prefill(&s));
    b.release(&s);
}

const prefix_test = @import("prefix_test.zig");

test "a repeat snapshot can serve a sibling but cannot split a longer cold batch" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    try prefix_test.extension(h);
}

test "optional cache marks do not change prompt batch sizes" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    try prefix_test.marks(h);
}

test "off-grid snapshot hooks see the marked state without changing the live pass" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    try prefix_test.interior(h);
}

test "cache callbacks restore full hits and reject a damaged image" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    const b = h.backend();
    const offer = h.offer();
    try expect(offer.cache == &h.store and offer.text_generation and offer.vision == null);
    const k = offer.kept.?;
    var s = try lanes.Stream.init(alloc, .{ .id = "original", .prompt = &.{ 100, 2, 3, 5, 6 }, .max_new = 4 });
    defer s.deinit(alloc);
    try expect(!try b.vtable.prefill_step.?(b.ptr, &s, 0));
    const saved = try k.save(k.ctx, &s, 4);
    defer k.drop(k.ctx, saved);
    try std.testing.expectError(error.NotAtMark, k.save(k.ctx, &s, 5));
    b.release(&s);
    const n = try host.disk.bytes(4, false);
    const buf = try alloc.alloc(u8, n);
    defer alloc.free(buf);
    const ranges = [_]host.disk.Range{.{ .off = 0, .len = n }};
    try k.image.gather(k.ctx, saved, &ranges, buf);
    const restored = try k.image.blank(k.ctx, 4);
    defer k.drop(k.ctx, restored);
    try k.image.scatter(k.ctx, restored, &ranges, buf);
    var hit = try lanes.Stream.init(alloc, .{
        .id = "full",
        .prompt = &.{ 100, 2, 3, 5 },
        .max_new = 2,
        .reuse = .{ .saved = restored, .at = 4 },
    });
    defer hit.deinit(alloc);
    const calls = Trace.count(.nc_embed_wide);
    try b.prefill(&hit);
    try eq(4, hit.cached);
    try eq(0, e.cache.streams[0].mtp_pos);
    try eq(7, try b.read(try b.first(&hit, 4)));
    try eq(calls, Trace.count(.nc_embed_wide));
    b.release(&hit);
    s.reuse = .{ .saved = restored, .at = 4 };
    try b.prefill(&s);
    try eq(4, s.cached);
    try eq(0, e.cache.streams[0].mtp_pos);
    try eq(calls + 1, Trace.count(.nc_embed_wide));
    b.release(&s);
    try k.image.scatter(k.ctx, restored, &.{.{ .off = 0, .len = 4 }}, &.{ 0, 0, 0, 0 });
    try b.prefill(&hit);
    try expect(hit.reuse_failed and hit.cached == 0);
    try eq(4, e.cache.streams[0].pos);
    b.release(&hit);
    e.cache_slots = 0;
    try expect(h.offer().cache == null and h.offer().kept == null);
}

test "the lane scheduler completes two live streams under target-only facts" {
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    var cfg = try lanes.Config.init(alloc, h.facts(), e.rows(), e.rows() - 1);
    defer cfg.deinit(alloc);
    try cfg.checkSharedPrices();
    var clock: be.WallClock = .{ .io = std.testing.io };
    var scheduler = lanes.Engine.init(alloc, &cfg, h.backend(), clock.clock());
    defer scheduler.deinit();
    scheduler.admitted = 2;
    var one = try lanes.Stream.init(alloc, .{ .id = "one", .prompt = &.{ 1, 2, 3 }, .max_new = 12 });
    defer one.deinit(alloc);
    var two = try lanes.Stream.init(alloc, .{
        .id = "two",
        .prompt = &.{ 5, 9 },
        .max_new = 8,
        .sampling = .{ .seed = 76, .top_k = 1 },
    });
    defer two.deinit(alloc);
    try scheduler.addStream(&one);
    defer scheduler.release(&one);
    try scheduler.addStream(&two);
    defer scheduler.release(&two);
    for (0..24) |_| {
        if (scheduler.activeCount() == 0) break;
        try scheduler.step();
    }
    try eq(0, scheduler.activeCount());
    try eq(12, one.emitted().len);
    try eq(8, two.emitted().len);
    try eq(7, one.emitted()[0]);
    try eq(7, two.emitted()[0]);
}

test "the launch catalog agrees with every measured Nano record and its served architectures" {
    const records = @import("core").contract.hip_records.records;
    var matched: usize = 0;
    for (records) |record| {
        const l = record.launch;
        if (!std.mem.startsWith(u8, l.image, "nemochonk_")) continue;
        const k = std.meta.stringToEnum(Kernel, l.symbol) orelse return error.UnknownNemochonkKernel;
        try std.testing.expectEqualStrings(@tagName(k.group()), l.image);
        try eq(k.threads(), l.threads);
        try eq(0, l.dynamic);
        for (record.usage, 0..) |u, i| {
            try eq(i == 2, u.served);
            try eq(u.served, u.vgprs > 0);
            try eq(32, u.wave);
            try eq(0, u.private);
            try eq(l.threads, u.bound);
        }
        matched += 1;
    }
    try eq(37, matched);
    try eq(std.enums.values(Kernel).len - 1, matched);
}

// Compare complete replies with input-dependent target scores.
const prompt = [_]u32{ 31, 25, 18, 12, 5 };
const Reply = [12]u32;
const Saved = @import("engine_api").prompt_cache.Saved;

fn trajectory(h: *Hip, shared: bool, sampled: bool, saved: ?Saved) !Reply {
    var cfg = try lanes.Config.init(alloc, h.facts(), h.e.rows(), h.e.rows() - 1);
    defer cfg.deinit(alloc);
    var clock: be.WallClock = .{ .io = std.testing.io };
    var scheduler = lanes.Engine.init(alloc, &cfg, h.backend(), clock.clock());
    defer scheduler.deinit();
    scheduler.admitted = if (shared) 2 else 1;
    var one = try lanes.Stream.init(alloc, .{
        .id = "trajectory",
        .prompt = &prompt,
        .max_new = 12,
        .drafts = false,
        .sampling = if (sampled) .{ .seed = 76, .top_k = 3 } else null,
        .reuse = if (saved) |snapshot| .{ .saved = snapshot, .at = 4 } else .{},
    });
    defer one.deinit(alloc);
    var other = try lanes.Stream.init(alloc, .{ .id = "other", .prompt = &.{ 100, 91 }, .max_new = 7 });
    defer other.deinit(alloc);
    try scheduler.addStream(&one);
    defer scheduler.release(&one);
    if (shared) try scheduler.addStream(&other);
    defer if (shared) scheduler.release(&other);
    for (0..32) |_| {
        if (scheduler.activeCount() == 0) break;
        try scheduler.step();
    }
    try eq(0, scheduler.activeCount());
    try eq(12, one.emitted().len);
    try eq(@as(usize, if (saved != null) 4 else 0), one.cached);
    if (shared) {
        try eq(7, other.emitted().len);
        for (other.emitted(), 92..) |got, want| try eq(want, got);
    }
    return one.emitted()[0..12].*;
}

test "all greedy and sampled ids survive prefix reuse and lane sharing" {
    var reference: [2]Reply = undefined;
    var e: Engine = undefined;
    const h = try fixture(&e);
    defer finish(h);
    Trace.trace.token_rules = true;
    const k = h.offer().kept.?;
    var prefix = try lanes.Stream.init(alloc, .{ .id = "cached", .prompt = &prompt, .max_new = 1 });
    defer prefix.deinit(alloc);
    const b = h.backend();
    try expect(!try b.vtable.prefill_step.?(b.ptr, &prefix, 0));
    const saved = try k.save(k.ctx, &prefix, 4);
    defer k.drop(k.ctx, saved);
    b.release(&prefix);
    for ([_]bool{ false, true }, &reference) |sampled, *want| {
        const solo = try trajectory(h, false, sampled, null);
        want.* = solo;
        if (!sampled) for (solo, 6..) |got, id| try eq(id, got);
        try eq(want.*, try trajectory(h, true, sampled, saved));
    }
    try expect(!std.mem.eql(u32, &reference[0], &reference[1]));
}
