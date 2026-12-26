//! TF_DSV41_EXL3_EXACT off, and on with no launch taken: decode's call sites against main's launches, bytewise.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;
const lane = pkg.exl3_lane;
const xd = pkg.exl3_exact_dense;
const ex = pkg.pipelines.experts;
const cv = pkg.ctx.cv;
const plus = pkg.ctx.plus;
const Ref = pkg.ctx.Ref;
const Matrix = pkg.weights.X3Matrix;
const Layer = pkg.weights.Layer;
const Pipelines = pkg.pipelines.Pipelines;

const p0: u32 = 1101;
const row_counts = [_]u32{ 1, 2, 4, 8, 16 };

/// The FP8 fixture's geometry as an EXL3 pack: every attention kind, a head, widths cycled over five codebooks.
fn config() pkg.host.config.Config {
    var c = fixture.config();
    c.format = .exl3;
    return c;
}

fn xv(r: Ref) @FieldType(lane.HcPost, "res") {
    return .{ .buffer = r.buf, .offset = r.off };
}

/// One projection of a layer: its matrix, the scratch rows it read and the scratch rows decode wrote.
const Stage = struct { name: []const u8, m: Matrix, in: Ref, out: Ref, f32_out: bool = false };

/// How main issues a wave: one `lane.projWaveBatch`, or a `lane.projWave` or a `lane.proj` an item.
const How = enum { batch, wave, proj };

/// One row count on one load: decode's own call sites, then each launch again as main encodes it, into `alt`.
const Sweep = struct {
    r: *fixture.Rig,
    p: *const Pipelines,
    alt: mtl.Buffer,
    rows: u32,
    used: usize = 0,
    stages: usize = 0,
    differ: usize = 0,
    /// batches the exact lane issued as one wave (`lane.walkWave`)
    waves: usize = 0,
    /// the routed lane main took in the last layer
    path: []const u8 = "",

    fn take(sw: *Sweep, bytes: usize) !Ref {
        const off = sw.used;
        if (off + bytes > sw.alt.length()) return error.AltTooSmall;
        sw.used = (off + bytes + 15) & ~@as(usize, 15);
        return .{ .buf = sw.alt, .off = off };
    }

    fn same(sw: *Sweep, layer: usize, name: []const u8, got: Ref, want: Ref, bytes: usize) void {
        sw.stages += 1;
        const g = (got.buf.contents() + got.off)[0..bytes];
        const w = (want.buf.contents() + want.off)[0..bytes];
        const at = std.mem.indexOfDiff(u8, g, w) orelse return;
        sw.differ += 1;
        std.debug.print("FAIL dsv41 exl3 exact sites: {d} rows, layer {d}, {s}: byte {d} of {d} differs from main's launch\n", .{ sw.rows, layer, name, at, bytes });
    }

    /// `items` again as main launches them, each output in `alt`, against the bytes decode left in scratch.
    fn wave(sw: *Sweep, layer: usize, items: []const Stage, how: How) !void {
        const x3p = &sw.p.x3.?;
        const scratch = sw.r.s.x3;
        var ws: [8]lane.Wave = undefined;
        var size: [8]usize = undefined;
        for (items, 0..) |it, i| {
            size[i] = @as(usize, sw.rows) * it.m.n * @as(usize, if (it.f32_out) 4 else 2);
            ws[i] = .{ .m = it.m, .in = it.in, .out = try sw.take(size[i]), .f32_out = it.f32_out };
        }
        if (how == .batch) {
            const pass = fixture.Pass.begin(sw.r.queue);
            // the exact lane's wave when it takes the batch (counted), else as `lane.projWaveBatch` issues it
            if (try lane.walkWave(x3p, pass.e, ws[0..items.len], sw.rows, scratch, false)) {
                sw.waves += 1;
            } else try lane.projWaveBatch(x3p, pass.e, ws[0..items.len], sw.rows, scratch, false);
            try pass.finish();
            for (items, 0..) |it, i| sw.same(layer, it.name, it.out, ws[i].out, size[i]);
            // and with no wave at all: one projection, its barrier, the next
            for (ws[0..items.len], 0..) |*w, i| {
                w.out = try sw.take(size[i]);
                const one = fixture.Pass.begin(sw.r.queue);
                try lane.proj(x3p, one.e, w.m, w.in, w.out, sw.rows, w.f32_out, scratch);
                try one.finish();
            }
        } else for (ws[0..items.len]) |w| {
            const pass = fixture.Pass.begin(sw.r.queue);
            if (how == .proj) {
                try lane.proj(x3p, pass.e, w.m, w.in, w.out, sw.rows, w.f32_out, scratch);
            } else try lane.projWave(x3p, pass.e, w.m, w.in, w.out, sw.rows, w.f32_out, scratch);
            try pass.finish();
        }
        for (items, 0..) |it, i| sw.same(layer, it.name, it.out, ws[i].out, size[i]);
    }

    /// attn.zig's projections in main's grouping: the readers of hq and hn, wq_b, the indexer's, wo_a, wo_b.
    fn attention(sw: *Sweep, w: *const Layer) !void {
        const c = &sw.r.c;
        const s = &sw.r.s;
        const m = &w.x3.?.m;
        const l = w.layer;
        const R: usize = sw.rows;
        const ratio = c.compressRatio(l);
        const kv_src = ratio > 0 and c.isKvSource(l);
        const ix_src = ratio > 0 and c.isIndexSource(l);
        // main's `batchable`: a wave is one batch only when the fast decode is loaded
        const batch = sw.p.x3.?.fast_decode != null;
        var first: [4]Stage = undefined;
        var n: usize = 2;
        first[0] = .{ .name = "wq_a", .m = m.wq_a, .in = s.hq, .out = s.qa };
        first[1] = .{ .name = "wkv", .m = m.wkv, .in = s.hq, .out = s.kv };
        if (kv_src) {
            if (ratio == 1) {
                first[2] = .{ .name = "compressor wkv", .m = m.comp_wkv.?, .in = s.hn, .out = s.lat };
                n = 3;
            } else {
                first[2] = .{ .name = "compressor wkv (fp32)", .m = m.comp_wkv.?, .in = s.hn, .out = s.cf, .f32_out = true };
                first[3] = .{ .name = "compressor wgate (fp32)", .m = m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true };
                n = 4;
            }
        }
        try sw.wave(l, first[0..n], if (batch) .batch else .wave);
        try sw.wave(l, &.{.{ .name = "wq_b", .m = m.wq_b, .in = s.qrq, .out = s.q }}, .wave);
        if (ix_src) try sw.wave(l, &.{.{ .name = "indexer wq_b", .m = m.ix_wq_b.?, .in = s.qrq, .out = s.ixq }}, .wave);
        if (kv_src) if (m.ix_wk) |wk| try sw.wave(l, &.{.{ .name = "indexer wk", .m = wk, .in = s.latn, .out = s.ik }}, .proj);
        const G: usize = c.o_groups;
        const kg: usize = c.heads / c.o_groups * c.head_dim;
        var groups: [8]Stage = undefined;
        if (G > groups.len) return error.TooManyGroups;
        for (groups[0..G], 0..) |*o, gi|
            o.* = .{ .name = "wo_a group", .m = m.wo_a[gi].?, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * c.o_lora * 2) };
        try sw.wave(l, groups[0..G], if (batch) .batch else .wave);
        try sw.wave(l, &.{.{ .name = "wo_b", .m = m.wo_b, .in = s.ob, .out = s.aout }}, .wave);
    }

    /// moe_exl3.zig's shared and routed experts as main encodes them for this load and row count.
    fn moe(sw: *Sweep, w: *const Layer, x_out: Ref) !void {
        const c = &sw.r.c;
        const s = &sw.r.s;
        const x3p = &sw.p.x3.?;
        const sh = w.x3.?.m.shared;
        const t = w.x3.?.experts;
        const l = w.layer;
        const R = sw.rows;
        const H = c.hidden;
        const W = c.expert_width;
        const K = c.topk;
        const scratch = s.x3;
        const wide = @as(usize, R) * W * 2;
        const deep = @as(usize, R) * H * 2;
        const y = try sw.take(wide);
        const yq = try sw.take(wide);
        const so = try sw.take(deep);
        if (x3p.fast) |*fp| if (lane.canFastExperts(t, H, W, K, R)) {
            const mo = try sw.take(deep);
            const st = try sw.take(4 * deep);
            // the layer's join: the routed combine also writes the hyper-connection post, here into `st`
            const hc: lane.HcPost = .{ .res = xv(s.x1), .post = xv(s.mix_f[1]), .comb = xv(s.mix_f[2]), .out = xv(st) };
            const pass = fixture.Pass.begin(sw.r.queue);
            if (lane.fastDecodeEligible(x3p, sh[0], sh[2], sh[1], scratch, R, H, W, K)) {
                sw.path = "overlapped fast decode";
                const sv = try lane.fastDecodeSharedViews(sh[0], sh[1], scratch, R, H, W, K);
                ex.use(pass.e, w.backing());
                try lane.fastDecodeSums(x3p, pass.e, sh[0], s.hq2, sv.sg, R);
                pass.e.barrier();
                try lane.fastDecodeSums(x3p, pass.e, sh[2], s.hq2, sv.su, R);
                pass.e.barrier();
                try lane.moeFastDecodeRestPost(x3p, pass.e, sh[0], sh[2], sh[1], t, s.hq2, s.picks, s.wts, y, yq, so, mo, scratch, R, H, W, K, c.swiglu_limit, hc);
            } else {
                sw.path = "fast routed";
                try lane.gateUp(x3p, pass.e, sh[0], sh[2], s.hq2, y, yq, R, c.swiglu_limit, scratch);
                pass.e.barrier();
                try lane.proj(x3p, pass.e, sh[1], yq, so, R, false, scratch);
                ex.use(pass.e, w.backing());
                try lane.expertsFastPost(fp, pass.e, s.hq2, t, s.picks, s.wts, so, mo, scratch, R, H, W, K, c.swiglu_limit, true, hc);
            }
            try pass.finish();
            sw.same(l, "shared gate/up", s.sact, y, wide);
            sw.same(l, "shared gate/up act_quant", s.sactq, yq, wide);
            sw.same(l, "shared w2", s.sout, so, deep);
            sw.same(l, "routed experts joined", s.mout, mo, deep);
            sw.same(l, "the layer's output streams", x_out, st, 4 * deep);
            return;
        };
        sw.path = "exact routed";
        const pairs = @as(usize, R) * K;
        const act = try sw.take(pairs * W * 2);
        const eo = try sw.take(pairs * H * 2);
        const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        // decode's own plan of the picks it routed: the reference reads it, the launches are main's
        const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        const pass = fixture.Pass.begin(sw.r.queue);
        try lane.gateUp(x3p, pass.e, sh[0], sh[2], s.hq2, y, yq, R, c.swiglu_limit, scratch);
        pass.e.barrier();
        ex.use(pass.e, w.backing());
        try lane.experts(x3p, pass.e, s.hq2, t, route, act, eo, scratch, call, c.swiglu_limit);
        pass.e.barrier();
        try lane.proj(x3p, pass.e, sh[1], yq, so, R, false, scratch);
        try pass.finish();
        sw.same(l, "shared gate/up", s.sact, y, wide);
        sw.same(l, "shared gate/up act_quant", s.sactq, yq, wide);
        sw.same(l, "shared w2", s.sout, so, deep);
        sw.same(l, "routed experts", s.eout, eo, pairs * H * 2);
    }

    /// The head as forward.zig launches it (`Ctx.x3Proj`, fp32 out) against main's `lane.proj`.
    fn head(sw: *Sweep, x: *const pkg.ctx.Ctx) !void {
        const h = (if (sw.r.top) |*t| t.head_x3 else null) orelse return error.FixtureWithoutHead;
        const in = sw.r.streams()[0];
        const bytes = @as(usize, sw.rows) * h.n * 4;
        const got = try sw.take(bytes);
        const want = try sw.take(bytes);
        const one = fixture.Pass.begin(sw.r.queue);
        try x.x3Proj(one.e, h, in, got, true);
        try one.finish();
        const two = fixture.Pass.begin(sw.r.queue);
        try lane.proj(&sw.p.x3.?, two.e, h, in, want, sw.rows, true, sw.r.s.x3);
        try two.finish();
        sw.same(sw.r.layers.len, "the head after the last layer (fp32)", got, want, bytes);
    }

    /// Every layer in turn, each fed the one before, then the head on the last streams.
    fn run(sw: *Sweep) !void {
        const r = sw.r;
        const rows = sw.rows;
        const H = r.c.hidden;
        fixture.fillPast(&r.c, &r.slot, p0, 7);
        fixture.fillInput(r, rows, 11 + rows);
        var x = r.ctx(&r.slot, p0, rows);
        x.p = sw.p;
        const st = r.streams();
        const pr = r.pres();
        for (r.layers) |*w| {
            try r.s.writeRows(&r.c, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&x, pass.e, w, .{ .x = st[0], .pre = pr[0], .x_out = st[1], .pre_out = pr[1] });
            try pass.finish();
            // a launch that wrote nothing leaves this fill, which no stage's bytes equal
            @memset(sw.alt.contents()[0..sw.alt.length()], 0xa5);
            sw.used = 0;
            try sw.attention(w);
            try sw.moe(w, st[1]);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), r.io[1].slice(u16, rows * 4 * H));
            @memcpy(r.io[2].slice(f32, rows * 4), r.io[3].slice(f32, rows * 4));
        }
        sw.used = 0;
        try sw.head(&x);
    }
};

/// The head, or null: what boot hands load's pass beside the layers.
fn headOf(r: *const fixture.Rig) ?Matrix {
    return if (r.top) |*t| t.head_x3 else null;
}

test "dsv41 exl3 exact host: no load asks for the lane by default, and without it load's pass makes nothing" {
    try testing.expect(!(lane.LoadOptions{}).exact);
    try testing.expect(!(Pipelines.LoadOptions{}).exl3_exact);
    // only the lane's slot is read: no device, no library, no copy
    var p: lane.Pipes = undefined;
    p.exact = null;
    const m: Matrix = undefined;
    try testing.expect(!xd.has(&p, m));
    try xd.repackModel(testing.allocator, undefined, &p, &.{}, null, null, "host");
    try testing.expect(p.exact == null);
}

test "dsv41 exl3 exact device: with the switch off, a layer's launches and the head give main's bytes at 1, 2, 4, 8 and 16 rows" {
    const a = testing.allocator;
    const r = try fixture.Rig.initWith(a, testing.io, config(), 2048, 43);
    defer r.deinit();
    const alt = try r.device.buffer(4 << 20, mtl.ResourceOptions.shared);
    defer alt.deinit();
    // the fixture's own load (exact routed experts), then the served default (TF_EXL3_FAST on): neither has a lane
    var fast = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer fast.deinit();
    // TF_EXL3_FAST_DECODE=0: main issues each projection of a wave alone
    var slow = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .fast_decode = false });
    defer slow.deinit();
    var mats: std.ArrayList(Matrix) = .empty;
    defer mats.deinit(a);
    try xd.collect(a, &mats, r.layers, headOf(r));
    try testing.expect(mats.items.len > 0);
    var bad: usize = 0;
    for ([_]*Pipelines{ &r.p, &fast, &slow }, [_][]const u8{ "the fixture's load", "TF_EXL3_FAST on", "TF_EXL3_FAST_DECODE=0" }) |p, name| {
        const x3p = &p.x3.?;
        // load's pass as boot runs it: with the switch off it makes no lane, no library and no copy
        try xd.repackModel(a, r.device, x3p, r.layers, headOf(r), null, "fixture");
        try testing.expect(x3p.exact == null);
        for (mats.items) |m| try testing.expect(!xd.has(x3p, m));
        for (row_counts) |rows| {
            var sw: Sweep = .{ .r = r, .p = p, .alt = alt, .rows = rows };
            try sw.run();
            bad += sw.differ;
            std.debug.print("{s} dsv41 exl3 exact off ({s}, {s}): {d} rows, {d} of {d} stages differ from main's launches\n", .{ if (sw.differ == 0) "PASS" else "FAIL", name, sw.path, rows, sw.differ, sw.stages });
            try testing.expect(sw.stages > 0);
        }
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 exl3 walk waves device: a batch on the exact lane gives the bytes of one projection at a time at 1 to 16 rows" {
    const a = testing.allocator;
    const r = try fixture.Rig.initWith(a, testing.io, config(), 2048, 43);
    defer r.deinit();
    const alt = try r.device.buffer(8 << 20, mtl.ResourceOptions.shared);
    defer alt.deinit();
    // the served default (the walk at 16 slices), then the row kernels with no walk; both issue batches
    for ([_]u32{ 16, 0 }) |split_k| {
        var p = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .split_k = split_k });
        defer p.deinit();
        var waves: usize = 0;
        for ([_]u32{ 1, 2, 3, 4, 5, 8, 9, 16 }) |rows| {
            var sw: Sweep = .{ .r = r, .p = &p, .alt = alt, .rows = rows };
            try sw.run();
            waves += sw.waves;
            std.debug.print("{s} dsv41 exl3 walk waves (split K {d}): {d} rows, {d} waves, {d} of {d} stages differ from one projection at a time\n", .{ if (sw.differ == 0) "PASS" else "FAIL", split_k, rows, sw.waves, sw.differ, sw.stages });
            try testing.expectEqual(@as(usize, 0), sw.differ);
            // from 9 rows no launch is the fast decode's: every batch of the layers is a wave
            if (rows > 8) try testing.expect(sw.waves > 0);
        }
        try testing.expect(waves > 0);
    }
    if (!r.device.tensorUnits()) return;
    // with TensorOps prefill loaded, walkWave takes 1..15 rows and yields to TensorOps from min_rows
    for ([_]lane.Mode{ .twosum, .turbo }) |mode| {
        var p = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .split_k = 16, .prefill_tensorops = mode });
        defer p.deinit();
        try testing.expect(p.x3.?.tensorops != null);
        for (1..lane.wave_max_rows + 1) |raw| {
            const rows: u32 = @intCast(raw);
            var sw: Sweep = .{ .r = r, .p = &p, .alt = alt, .rows = rows };
            try sw.run();
            std.debug.print("{s} dsv41 exl3 walk waves (tensorops {s}): {d} rows, {d} waves, {d} of {d} stages differ from one projection at a time\n", .{ if (sw.differ == 0) "PASS" else "FAIL", @tagName(mode), rows, sw.waves, sw.differ, sw.stages });
            try testing.expectEqual(@as(usize, 0), sw.differ);
            if (rows < lane.x3_to.min_rows) {
                try testing.expect(sw.waves > 0);
            } else try testing.expectEqual(@as(usize, 0), sw.waves);
        }
    }
}

test "dsv41 exl3 exact device: with TF_DSV41_EXL3_EXACT on, the launches its lane does not take give main's bytes" {
    const a = testing.allocator;
    const r = try fixture.Rig.initWith(a, testing.io, config(), 2048, 43);
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    const alt = try r.device.buffer(4 << 20, mtl.ResourceOptions.shared);
    defer alt.deinit();
    // boot's load with the switch on (the walk at its default 16 slices), with and without the fast decode
    for ([_]bool{ true, false }) |fast_decode| {
        var on = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .split_k = 16, .fast_decode = fast_decode, .exl3_exact = true });
        defer on.deinit();
        const x3p = &on.x3.?;
        // the fixture's 2 to 4 bit widths give load's pass no 6 or 8 bpw mcg group: nothing is taken
        try xd.repackModel(a, r.device, x3p, r.layers, headOf(r), null, "fixture");
        try testing.expectEqual(@as(u32, 0), x3p.exact.?.norms.count());
        for (row_counts) |rows| {
            var sw: Sweep = .{ .r = r, .p = &on, .alt = alt, .rows = rows };
            try sw.run();
            std.debug.print("{s} dsv41 exl3 exact on, nothing taken (fast decode {}): {d} rows, {d} of {d} stages differ from main's launches\n", .{ if (sw.differ == 0) "PASS" else "FAIL", fast_decode, rows, sw.differ, sw.stages });
            try testing.expect(sw.stages > 0);
            try testing.expectEqual(@as(usize, 0), sw.differ);
        }
    }
}
