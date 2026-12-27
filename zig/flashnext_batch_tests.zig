test {
    _ = @import("src/families/flashnext/gx.zig");
    _ = @import("src/families/flashnext/backend.zig");
    _ = @import("src/families/flashnext/session_binding.zig");
    _ = @import("src/families/flashnext/single_session_test.zig");
    _ = @import("src/families/flashnext/horizon_rounds_test.zig");
    _ = @import("src/families/flashnext/horizon_host_test.zig");
    _ = @import("tests/flashnext_horizon_compare.zig");
    _ = @import("src/families/flashnext/precog_splice.zig");
    _ = @import("src/families/flashnext/precog_splice_test.zig");
}

test {
    _ = @import("src/families/flashnext/grammar_host_test.zig");
    _ = @import("src/families/flashnext/penalties.zig");
}

test {
    _ = @import("src/families/flashnext/vision_contract.zig");
}

test {
    _ = @import("src/families/flashnext/window_config_test.zig");
}

test {
    _ = @import("flashnext_rotary_bounds_tests.zig");
    _ = @import("contract_bounds_host_test.zig");
}

test {
    _ = @import("flashnext_precise_rotary_test.zig");
    _ = @import("rotary_sweep_tests.zig");
    _ = @import("rotary_receipt_host_test.zig");
    _ = @import("src/families/flashnext/rotary_cache_test.zig");
}

test "Flash Next memory: construction and preflight consume the same prompt sizes" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const memory = @import("flashnext_memory");
    const Counter = struct {
        shape: memory.shape.Shape = memory.shape.flashnext_125b,
        total: u64 = 0,
        pub fn buffer(c: *@This(), n: usize) error{}!mtl.Buffer {
            c.total += @max(n, 64);
            return undefined;
        }
    };
    var counter: Counter = .{};
    _ = try fz.Prompt.buffers(&counter);
    try std.testing.expectEqual(memory.prompt.bytes(), counter.total);
    try std.testing.expectEqual(@as(u64, 4_400_765_252), counter.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * fz.WIDE * 2), memory.prompt.sizes.cin);

    var counter35: Counter = .{ .shape = memory.shape.qwen4_35b };
    _ = try fz.Prompt.buffers(&counter35);
    try std.testing.expectEqual(memory.prompt.bytesFor(memory.shape.qwen4_35b), counter35.total);
    try std.testing.expectEqual(@as(u64, 3_186_527_556), counter35.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * memory.shape.qwen4_35b.wide() * 2), memory.prompt.sizesFor(memory.shape.qwen4_35b).cin);
}

test "Flash Next memory: 35B text-only session allocations stay within Session.bytesFor" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const Engine = @import("src/families/flashnext/engine.zig").Engine;
    const Session = @import("src/families/flashnext/session.zig").Session;
    const shape = @import("flashnext_memory").shape;
    const s35 = shape.qwen4_35b;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    mtl.allocator = arena.allocator();
    var run: fz.Run = undefined;
    run.shape = s35;
    run.has_mtp = false;
    run.arena = arena.allocator();
    run.device = .{};
    run.load_limit = 0;
    run.held = .empty;
    run.follow = null;
    run.window = .{ .capacity = 8192 };
    run.sel = .{
        .pool = undefined,
        .scores = undefined,
        .select = undefined,
        .start = .{ .b = try run.device.buffer(64, fz.opts) },
        .starts = .{ .b = try run.device.buffer(64, fz.opts) },
        .sc = .{ .b = try run.device.buffer(64, fz.opts) },
        .keys = .{ .b = try run.device.buffer(64, fz.opts) },
        .complete = .{ .b = try run.device.buffer(64, fz.opts) },
        .ends = .{ .b = try run.device.buffer(64, fz.opts) },
        .counts = .{ .b = try run.device.buffer(64, fz.opts) },
        .sparse = .{ .b = try run.device.buffer(64, fz.opts) },
        .pooled_shape = try run.device.buffer(64, fz.opts),
        .q_shape = try run.device.buffer(64, fz.opts),
        .sc_shape = try run.device.buffer(64, fz.opts),
        .ids_shape = try run.device.buffer(64, fz.opts),
    };
    var model: fz.Model = undefined;
    model.r = &run;
    model.has_mtp = false;
    for (0..s35.layers) |i| model.layers[i].linear = s35.isLinearLayer(i);
    run.horizon = null;
    var eng: Engine = undefined;
    eng.r = &run;
    eng.m = &model;
    var sess = try Session.init(std.testing.allocator, &eng, 8192, false);
    defer sess.deinit(std.testing.allocator);
    var actual: u64 = 0;
    for (sess.owned.items) |buf| actual += buf.length();
    const budgeted = Session.bytesFor(s35, false, 8192);
    try std.testing.expect(actual <= budgeted);
    try std.testing.expect(budgeted - actual < (4 << 20));
    try std.testing.expect(sess.select[9] != null and sess.select[10] == null);

    // --horizon-kv's byte count is arithmetic, so every platform checks it; the files below need APFS.
    const horizon = @import("src/families/flashnext/horizon.zig");
    const all = Session.bytesFor(s35, false, 65600);
    try std.testing.expectEqual(all, horizon.sessionBytes(s35, false, .{ .capacity = 65600 }, 65600));
    const wide: fz.WindowSettings = .{ .capacity = 65600, .horizon = .{ .dir = "unused", .window = 65600 } };
    try std.testing.expectEqual(all, horizon.sessionBytes(s35, false, wide, 65600));
    const short: fz.WindowSettings = .{ .capacity = 65600, .horizon = .{ .dir = "unused", .window = 16384 } };
    // 10 attention layers keep 16,384 of 65,600 rows of 2,048 bytes; one stage of 65,600 rows is added back.
    try std.testing.expectEqual(all - 1_007_943_680 + 134_348_864, horizon.sessionBytes(s35, false, short, 65600));

    if (@import("builtin").os.tag != .macos) return;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(std.testing.io, &path)];
    var stream: @import("src/families/flashnext/fsr_runtime.zig").Runtime = undefined; // asked for, never run
    run.fsr = &stream;
    run.window = .{ .capacity = 65600, .horizon = .{ .dir = dir, .window = 16384 } };
    run.horizon = try horizon.Home.open(std.testing.allocator, std.testing.io, dir);
    defer run.horizon.?.deinit();
    try std.testing.expectError(error.HorizonUnsupported, Session.init(std.testing.allocator, &eng, 8192, false));
    run.fsr = null; // nothing to wait on between the selection and the attention
    try std.testing.expectError(error.HorizonUnsupported, Session.init(std.testing.allocator, &eng, 65600, false));
    run.fsr = &stream;
    const selector = run.sel;
    run.sel = null; // nothing that names the rows to read back
    try std.testing.expectError(error.HorizonUnsupported, Session.init(std.testing.allocator, &eng, 65600, false));
    run.sel = selector;
    model.has_mtp = true; // a draft head reads its own cache
    try std.testing.expectError(error.HorizonUnsupported, Session.init(std.testing.allocator, &eng, 65600, false));
    model.has_mtp = false;
    var paged = try Session.init(std.testing.allocator, &eng, 65600, false);
    defer paged.deinit(std.testing.allocator);
    actual = 0;
    for (paged.owned.items) |buf| actual += buf.length();
    const less = horizon.sessionBytes(s35, false, run.window, 65600);
    try std.testing.expect(actual <= less and less - actual < (4 << 20));
    try std.testing.expect(less < Session.bytesFor(s35, false, 65600) / 2);
    try std.testing.expectEqual(@as(usize, 65600), paged.m.cap);
    try std.testing.expectEqual(@as(usize, 16384), paged.m.kvCap());
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 16384, 256 }, paged.shape.slice(i32, 4));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 65600, 256 }, paged.m.horizon.?.shape.slice(i32, 4));
    try std.testing.expectEqual(@as(i32, 16384), paged.m.t.kvmeta.b.slice(i32, 2)[1]);
}

test {
    _ = @import("flashnext_memory_checkpoint_test.zig");
}

test {
    _ = @import("src/families/flashnext/load_weights_test.zig");
}

test {
    _ = @import("src/families/flashnext/variants_test.zig");
}

test {
    _ = @import("src/families/flashnext/shape_sources_test.zig");
}

test {
    _ = @import("src/families/flashnext/mtp_widths_test.zig");
}

test {
    _ = @import("src/families/flashnext/vis_prompt.zig");
}

test {
    _ = @import("flashnext_fsr_tests.zig");
}

test {
    _ = @import("flashnext_ane_contract_test.zig");
}

test "Flash Next ANE default-off: unset and zero TF_ANE_COLUMNS keep the exact stock GPU prompt path" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const ane_policy = @import("src/families/flashnext/ane_policy.zig");
    const shape = @import("flashnext_memory").shape;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    mtl.allocator = arena.allocator();

    for (shape.all) |s| {
        const default_cols = try ane_policy.columns(null, s.shared_width);
        const zero_cols = try ane_policy.columns("0", s.shared_width);
        try std.testing.expectEqual(@as(u32, 0), default_cols);
        try std.testing.expectEqual(@as(u32, 0), zero_cols);
        try std.testing.expect(!ane_policy.shouldLoad(default_cols, false, false, true));
        try std.testing.expect(!ane_policy.exact_output_qualified);

        mtl.ane_pipelines = 0;
        mtl.ane_dispatches = 0;
        mtl.qmm6_dispatches = 0;
        mtl.qmm6_out_offsets = @splat(0);
        mtl.pf_act_dispatches = 0;
        mtl.event_signals = 0;
        mtl.fsr_fence_updates = 0;
        mtl.fsr_fence_waits = 0;

        var run: fz.Run = undefined;
        run.shape = s;
        run.arena = arena.allocator();
        run.device = .{};
        run.serial = false;
        run.fsr = null;
        run.tfq3 = null;
        run.enc = .{};

        var pr: fz.Prompt = undefined;
        pr.r = &run;
        pr.ane = null;
        pr.lane = null;
        pr.ane_pack = null;
        pr.ane_merge = null;
        pr.wide = null;
        pr.tall_tiles = false;
        pr.fused_gu = false;
        // Skip routing, gather and scatter to isolate the shared-expert GPU phase directly.
        pr.skip = 1 | 64 | 128 | 256;
        pr.qmm6 = .{ .name = "tf_qmm6_t_nax" };
        pr.qmm6_128 = .{ .name = "tf_qmm6_t_nax_128" };
        for (&pr.pl) |*pl| pl.* = .{ .name = "noop" };
        pr.pl[8] = .{ .name = "pf_act" };
        const buf = try run.device.buffer(4096, fz.opts);
        const zero_buf: fz.Buf = .{ .b = buf, .off = 0 };
        pr.b.mixed = zero_buf;
        pr.b.lg = zero_buf;
        pr.b.sg = zero_buf;
        pr.b.su = zero_buf;
        pr.b.sa = zero_buf;
        pr.b.ydown = zero_buf;
        pr.b.g = zero_buf;
        pr.b.u = zero_buf;
        pr.b.a = zero_buf;
        pr.b.xs = zero_buf;
        pr.b.ds = zero_buf;

        var layer: fz.Layer = undefined;
        layer.xw = null;
        layer.tfq3 = null;
        layer.router = zero_buf;
        for (&layer.ex) |*ex| ex.* = zero_buf;

        try pr.sharedExpert(&layer, 16, 0);
        try std.testing.expect(pr.ane == null);
        try std.testing.expect(pr.ane_pack == null);
        try std.testing.expect(pr.ane_merge == null);
        try std.testing.expectEqual(@as(usize, 0), mtl.ane_pipelines);
        try std.testing.expectEqual(@as(usize, 0), mtl.ane_dispatches);
        try std.testing.expectEqual(@as(usize, 0), mtl.event_signals);
        try std.testing.expectEqual(@as(usize, 0), mtl.fsr_fence_updates);
        try std.testing.expectEqual(@as(usize, 0), mtl.fsr_fence_waits);
        // Exact stock shared-expert sequence: gate qmm (off 0), up qmm (off 0), pf_act, down qmm (slot topk).
        try std.testing.expectEqual(@as(usize, 3), mtl.qmm6_dispatches);
        try std.testing.expectEqual(@as(usize, 0), mtl.qmm6_out_offsets[0]);
        try std.testing.expectEqual(@as(usize, 0), mtl.qmm6_out_offsets[1]);
        try std.testing.expectEqual(s.topk * s.hidden * 2, mtl.qmm6_out_offsets[2]);
        try std.testing.expectEqual(@as(usize, 1), mtl.pf_act_dispatches);
    }
}

test "Flash Next ANE handoff: the share keeps the committed buffer's own handle and a failed append commits nothing" {
    const std = @import("std");
    const share = @import("metal").ane_share;
    const Fake = struct {
        var retains: usize = 0;
        var releases: usize = 0;
        var commits: usize = 0;
        var ends: usize = 0;
        var signalled: u64 = 0;
        var made: usize = 1;
        // `slot` stands for a Metal 4 slot's use: a bare id rebuilt from the object would drop it.
        pub const Cb = struct {
            id: usize,
            slot: u32,
            pub fn retain(cb: Cb) Cb {
                retains += 1;
                return cb;
            }
            pub fn release(_: Cb) void {
                releases += 1;
            }
            pub fn commit(_: Cb) void {
                commits += 1;
            }
            pub fn signal(_: Cb, _: void, value: u64) void {
                signalled = value;
            }
            pub fn compute(cb: Cb, _: void) Enc {
                return .{ .cb = cb.id };
            }
        };
        pub const Enc = struct {
            cb: usize,
            pub fn end(_: Enc) void {
                ends += 1;
            }
        };
        pub const Fence = struct {
            pub fn update(_: Fence, _: Enc) void {}
            pub fn wait(_: Fence, _: Enc) void {}
        };
        pub const Queue = struct {
            pub fn commandBuffer(_: Queue) Cb {
                made += 1;
                return .{ .id = made, .slot = @intCast(100 + made) };
            }
        };
    };
    const Lane = struct { cb: Fake.Cb, enc: Fake.Enc, fence: Fake.Fence };
    const a = std.testing.allocator;
    var lane: Lane = .{ .cb = .{ .id = 1, .slot = 7 }, .enc = .{ .cb = 1 }, .fence = .{} };
    var committed: std.ArrayList(Fake.Cb) = .empty;
    defer committed.deinit(a);
    try share.handoff(&committed, a, Fake.Queue{}, {}, &lane, 3, {});
    try std.testing.expectEqual(@as(usize, 1), committed.items.len);
    try std.testing.expectEqual(Fake.Cb{ .id = 1, .slot = 7 }, committed.items[0]);
    try std.testing.expectEqual(@as(u64, 3), Fake.signalled);
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(@as(usize, 1), Fake.commits);
    try std.testing.expectEqual(@as(usize, 1), Fake.ends);
    try std.testing.expectEqual(@as(usize, 2), lane.cb.id);
    try std.testing.expectEqual(@as(usize, 2), lane.enc.cb);
    // No room for the handle: the lane keeps its open, uncommitted buffer and encoder for the caller's abort.
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var none: std.ArrayList(Fake.Cb) = .empty;
    defer none.deinit(failing.allocator());
    try std.testing.expectError(error.OutOfMemory, share.handoff(&none, failing.allocator(), Fake.Queue{}, {}, &lane, 5, {}));
    try std.testing.expectEqual(@as(usize, 2), lane.cb.id);
    try std.testing.expectEqual(@as(usize, 1), Fake.commits);
    try std.testing.expectEqual(@as(usize, 1), Fake.ends);
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(@as(u64, 3), Fake.signalled);
    share.releaseAll(&committed);
    try std.testing.expectEqual(@as(usize, 0), committed.items.len);
    try std.testing.expectEqual(Fake.retains, Fake.releases);
}

test "Flash Next ANE maker: concurrent build threads allocate only from their own scratch" {
    const std = @import("std");
    const mtl = @import("metal");
    const ane_share = @import("src/families/flashnext/ane_share.zig");
    const threads = mtl.ane_share.build_threads;
    var ctx = ane_share.Ctx.init(undefined, 128);
    defer ctx.deinit();
    for (0..threads) |i| for (i + 1..threads) |j| {
        try std.testing.expect(ctx.scratchFor(i).ptr != ctx.scratchFor(j).ptr);
    };
    const Worker = struct {
        // The maker's allocations for several layers, each checked after the other threads had a chance to interleave.
        fn run(c: *ane_share.Ctx, thread: usize, ok: *std.atomic.Value(bool)) void {
            const h = 256;
            const cols = c.columns;
            for (0..16) |layer| {
                const a = c.scratchFor(thread);
                const weights = mtl.ane.Blob.init(a, &.{2 * cols * h}) catch return ok.store(false, .release);
                defer weights.deinit(a);
                const mil = mtl.ane.gateUpSlice(a, h, cols, ane_share.width, weights.offsets[0]) catch return ok.store(false, .release);
                defer a.free(mil);
                const w = weights.values(0, 2 * cols * h);
                const tag: f16 = @floatFromInt(thread * 32 + layer);
                @memset(w, tag);
                std.Thread.yield() catch {};
                for (w) |v| if (v != tag) return ok.store(false, .release);
                if (std.mem.indexOf(u8, mil, "func main") == null) return ok.store(false, .release);
            }
        }
    };
    var ok: std.atomic.Value(bool) = .init(true);
    var spawned: [threads]std.Thread = undefined;
    for (&spawned, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Worker.run, .{ &ctx, i, &ok });
    for (spawned) |t| t.join();
    try std.testing.expect(ok.load(.acquire));
}
