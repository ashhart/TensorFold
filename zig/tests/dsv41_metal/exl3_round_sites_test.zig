//! TF_DSV41_EXL3_ROUND at decode's and the prompt's call sites, on a tiny pack of 6 and 8 bpw mcg dense groups.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const ex = @import("exl3_proj").exl3_projection;
const nax = @import("exl3_proj").exl3_nax;
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");

const testing = std.testing;
const lane = pkg.exl3_lane;
const xr = lane.round_dense;
const x3fx = pkg.exl3_fixture;
const plus = pkg.ctx.plus;
const Ref = pkg.ctx.Ref;
const Matrix = pkg.weights.X3Matrix;
const Layer = pkg.weights.Layer;
const Pipelines = pkg.pipelines.Pipelines;

const p0: u32 = 1101;
const row_counts = [_]u32{ 1, 2, 3, 4, 5, 8, 9, 16 };
/// Every dense group and the head at the lane's two widths; the routed experts keep the fixture's own.
const lane_widths = [_]x3fx.Width{ .{ 12, .mcg }, .{ 16, .mcg } };
/// A sums kernel that negates every sum: each launch the lane runs then differs from the reference.
const negated = [2][]const u8{ "const float y = tf_dsv41_x3x_round(v, 0.0f, near);", "const float y = tf_dsv41_x3x_round(-v, 0.0f, near);" };
/// The same for the one-row kernel's int64 sums.
const negated_row = [2][]const u8{ "tf_dsv41_x3r_finish(0, v, 0u);", "tf_dsv41_x3r_finish(0, -v, 0u);" };

/// The FP8 fixture's geometry as an EXL3 pack with every dense K a multiple of 256: the lane takes them all.
fn config(base: pkg.host.config.Config) pkg.host.config.Config {
    var c = base;
    c.format = .exl3;
    c.q_lora = 256;
    return c;
}

fn view(r: Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn headOf(r: *const fixture.Rig) ?Matrix {
    return if (r.top) |*t| t.head_x3 else null;
}

/// The one-row kernel's launches of the lanes `loadOn` made.
var row_count: u64 = 0;

/// Boot's load with the switch on and its pass over the model; `planted` swaps in the negating sums kernels.
fn loadOn(a: std.mem.Allocator, r: *fixture.Rig, fast_decode: bool, planted: bool) !Pipelines {
    var on = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .fast_decode = fast_decode, .exl3_round = true });
    errdefer on.deinit();
    const x3p = &on.x3.?;
    x3p.round.?.row_seen = &row_count;
    try xr.repackModel(a, r.device, x3p, r.layers, headOf(r), null, .backbone);
    if (planted) {
        if (std.mem.count(u8, xr.units_text, negated[0]) != 1) return error.ControlNotPlanted;
        const text = try std.mem.replaceOwned(u8, a, xr.units_text, negated[0], negated[1]);
        defer a.free(text);
        if (std.mem.count(u8, xr.wide_text, negated_row[0]) != 1) return error.ControlNotPlanted;
        const row_text = try std.mem.replaceOwned(u8, a, xr.wide_text, negated_row[0], negated_row[1]);
        defer a.free(row_text);
        const pipes = try xr.Pipes.loadSource(r.device, text, row_text);
        x3p.round.?.pipes.deinit();
        x3p.round.?.pipes = pipes;
    }
    return on;
}

/// One projection of a layer: its matrix, the scratch rows it read and the scratch rows decode wrote.
const Stage = struct { name: []const u8, m: Matrix, in: Ref, out: Ref, f32_out: bool = false };

/// One row count on one load: decode's own call sites, then each launch's exact reference from the same inputs.
const Sweep = struct {
    a: std.mem.Allocator,
    r: *fixture.Rig,
    p: *const Pipelines,
    alt: mtl.Buffer,
    rows: u32,
    used: usize = 0,
    stages: usize = 0,
    differ: usize = 0,
    fp32_words: usize = 0,
    /// comparisons with the lane's own gate/up launch, which a planted kernel changes on both sides
    own: usize = 0,
    /// one-row kernel launches decode's own encodes issued, and its launches of one row of a 6 bpw matrix
    row_kernel: u64 = 0,
    row_sites: u64 = 0,
    say: bool = true,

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
        if (sw.say) std.debug.print("FAIL dsv41 exl3 round sites: {d} rows, layer {d}, {s}: byte {d} of {d} differs from the reference\n", .{ sw.rows, layer, name, at, bytes });
    }

    /// The weights * 2^13 of `m`, [k][n], from its trellis as the pack stores it.
    fn integers(sw: *Sweep, m: Matrix) ![]i16 {
        const a = sw.a;
        const tw = m.width.tileWords();
        const words = try a.alloc(i16, (m.k / 16) * (m.n / 16) * tw);
        defer a.free(words);
        const base = m.trellis.buffer.contents() + m.trellis.offset;
        for (0..m.k / 16) |kb| for (0..m.n / 16) |nb| {
            const at = kb * try m.kStride() + nb * m.nStride();
            @memcpy(std.mem.sliceAsBytes(words[(kb * (m.n / 16) + nb) * tw ..][0..tw]), base[at..][0 .. tw * 2]);
        };
        const wf = try a.alloc(f16, m.k * m.n);
        defer a.free(wf);
        const w = try a.alloc(i16, m.k * m.n);
        xr.check.integers(m.width, words, m.k, m.n, wf, w);
        return w;
    }

    /// `m` on `in` as the proof states it: main's rotate_in, the host's sums rounded once, main's rotate_out.
    fn exact(sw: *Sweep, m: Matrix, in: Ref, f32_out: bool) !Ref {
        const rows: usize = sw.rows;
        const base = &sw.p.x3.?.proj;
        const rs: ex.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        const rot = try sw.take(try ex.rotatedBytes(m.k, rows));
        const plane = try sw.take(rows * m.n * 4);
        const out = try sw.take(rows * m.n * @as(usize, if (f32_out) 4 else 2));
        const one = fixture.Pass.begin(sw.r.queue);
        try nax.encodeRotateIn(base, one.e, m, view(in), view(rot), rs);
        try one.finish();
        const w = try sw.integers(m);
        defer sw.a.free(w);
        const x = @as([*]const u16, @ptrCast(@alignCast(rot.buf.contents() + rot.off)))[0 .. rows * m.k];
        const sums = @as([*]u32, @ptrCast(@alignCast(plane.buf.contents() + plane.off)))[0 .. rows * m.n];
        for (0..rows) |row| for (0..m.n) |col| {
            sums[row * m.n + col] = xr.check.rounded(x[row * m.k ..][0..m.k], w, m.n, col);
        };
        const two = fixture.Pass.begin(sw.r.queue);
        try nax.encodeRotateOut(base, two.e, m, view(plane), view(out), rs);
        try two.finish();
        return out;
    }

    /// Decode's bytes of each stage against the reference; then the same launch with fp32 outputs, word for word.
    fn check(sw: *Sweep, layer: usize, items: []const Stage) !void {
        const x3p = &sw.p.x3.?;
        for (items) |it| {
            if (xr.entry(x3p, it.m) == null) return error.StageNotOnTheLane;
            sw.row_sites += @intFromBool(xr.rowTakes(it.m, sw.rows));
            const bytes = @as(usize, sw.rows) * it.m.n;
            sw.same(layer, it.name, it.out, try sw.exact(it.m, it.in, it.f32_out), bytes * @as(usize, if (it.f32_out) 4 else 2));
            const got = try sw.take(bytes * 4);
            const pass = fixture.Pass.begin(sw.r.queue);
            try lane.proj(x3p, pass.e, it.m, it.in, got, sw.rows, true, sw.r.s.x3);
            try pass.finish();
            sw.same(layer, it.name, got, try sw.exact(it.m, it.in, true), bytes * 4);
            sw.fp32_words += bytes;
        }
    }

    /// attn.zig's projections: the readers of hq and hn, wq_b, the indexer's, wo_a's groups, wo_b.
    fn attention(sw: *Sweep, w: *const Layer) !void {
        const c = &sw.r.c;
        const s = &sw.r.s;
        const m = &w.x3.?.m;
        const l = w.layer;
        const R: usize = sw.rows;
        const ratio = c.compressRatio(l);
        const kv_src = ratio > 0 and c.isKvSource(l);
        const ix_src = ratio > 0 and c.isIndexSource(l);
        try sw.check(l, &.{ .{ .name = "wq_a", .m = m.wq_a, .in = s.hq, .out = s.qa }, .{ .name = "wkv", .m = m.wkv, .in = s.hq, .out = s.kv } });
        if (kv_src and ratio == 1) try sw.check(l, &.{.{ .name = "compressor wkv", .m = m.comp_wkv.?, .in = s.hn, .out = s.lat }});
        if (kv_src and ratio != 1) try sw.check(l, &.{
            .{ .name = "compressor wkv (fp32)", .m = m.comp_wkv.?, .in = s.hn, .out = s.cf, .f32_out = true },
            .{ .name = "compressor wgate (fp32)", .m = m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true },
        });
        try sw.check(l, &.{.{ .name = "wq_b", .m = m.wq_b, .in = s.qrq, .out = s.q }});
        if (ix_src) try sw.check(l, &.{.{ .name = "indexer wq_b", .m = m.ix_wq_b.?, .in = s.qrq, .out = s.ixq }});
        if (kv_src) if (m.ix_wk) |wk| try sw.check(l, &.{.{ .name = "indexer wk", .m = wk, .in = s.latn, .out = s.ik }});
        const kg: usize = c.heads / c.o_groups * c.head_dim;
        for (0..c.o_groups) |gi|
            try sw.check(l, &.{.{ .name = "wo_a group", .m = m.wo_a[gi].?, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * c.o_lora * 2) }});
        try sw.check(l, &.{.{ .name = "wo_b", .m = m.wo_b, .in = s.ob, .out = s.aout }});
    }

    /// moe_exl3.zig's shared expert: w1 and w3 each exactly, their SwiGLU pair as the lane's own launch, then w2.
    fn shared(sw: *Sweep, w: *const Layer) !void {
        const c = &sw.r.c;
        const s = &sw.r.s;
        const x3p = &sw.p.x3.?;
        const sh = w.x3.?.m.shared;
        const wide = @as(usize, sw.rows) * c.expert_width * 2;
        for ([_]usize{ 0, 2 }) |i| {
            const got = try sw.take(wide * 2);
            const pass = fixture.Pass.begin(sw.r.queue);
            try lane.proj(x3p, pass.e, sh[i], s.hq2, got, sw.rows, true, s.x3);
            try pass.finish();
            sw.same(w.layer, "shared w1 or w3 (fp32)", got, try sw.exact(sh[i], s.hq2, true), wide * 2);
            sw.fp32_words += wide / 2;
        }
        const y = try sw.take(wide);
        const yq = try sw.take(wide);
        const pass = fixture.Pass.begin(sw.r.queue);
        if (!try xr.gateUp(x3p, pass.e, sh[0], sh[2], s.hq2, y, yq, sw.rows, c.swiglu_limit, s.x3)) return error.StageNotOnTheLane;
        try pass.finish();
        sw.same(w.layer, "shared gate/up", s.sact, y, wide);
        sw.same(w.layer, "shared gate/up act_quant", s.sactq, yq, wide);
        sw.own += 2;
        sw.row_sites += @as(u64, @intFromBool(xr.rowTakes(sh[0], sw.rows))) + @intFromBool(xr.rowTakes(sh[2], sw.rows));
        try sw.check(w.layer, &.{.{ .name = "shared w2", .m = sh[1], .in = s.sactq, .out = s.sout }});
    }

    /// Every layer in turn, each fed the one before, then the head (fp32) on the last streams.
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
            const before = row_count;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&x, pass.e, w, .{ .x = st[0], .pre = pr[0], .x_out = st[1], .pre_out = pr[1] });
            try pass.finish();
            sw.row_kernel += row_count - before;
            @memset(sw.alt.contents()[0..sw.alt.length()], 0xa5);
            sw.used = 0;
            try sw.attention(w);
            try sw.shared(w);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), r.io[1].slice(u16, rows * 4 * H));
            @memcpy(r.io[2].slice(f32, rows * 4), r.io[3].slice(f32, rows * 4));
        }
        sw.used = 0;
        const h = headOf(r) orelse return error.FixtureWithoutHead;
        const got = try sw.take(@as(usize, rows) * h.n * 4);
        const one = fixture.Pass.begin(r.queue);
        try x.x3Proj(one.e, h, st[0], got, true);
        try one.finish();
        sw.same(r.layers.len, "the head after the last layer (fp32)", got, try sw.exact(h, st[0], true), @as(usize, rows) * h.n * 4);
        sw.fp32_words += @as(usize, rows) * h.n;
    }
};

fn rig(a: std.mem.Allocator, c: pkg.host.config.Config) !*fixture.Rig {
    x3fx.dense_widths = &lane_widths;
    defer x3fx.dense_widths = &x3fx.widths;
    return fixture.Rig.initWith(a, testing.io, c, 2048, 43);
}

test "dsv41 exl3 round host: no load asks for the lane by default, and without it load's pass makes nothing" {
    try testing.expect(!(lane.LoadOptions{}).round);
    try testing.expect(!(Pipelines.LoadOptions{}).exl3_round);
    // only the lane's slot is read: no device, no library, no copy
    var p: lane.Pipes = undefined;
    p.round = null;
    const m: Matrix = undefined;
    try testing.expect(xr.entry(&p, m) == null);
    try testing.expect(!xr.takesRows(&p, &.{.{ .m = m, .in = undefined, .out = undefined }}, 16));
    try xr.repackModel(testing.allocator, undefined, &p, &.{}, null, null, .backbone);
    try testing.expect(p.round == null);
}

test "dsv41 exl3 round device: both switches refuse to load, and the load check refuses kernels that negate a sum" {
    const a = testing.allocator;
    const r = try rig(a, config(fixture.config()));
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    try testing.expectError(error.Exl3ExactWithRound, Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_exact = true, .exl3_round = true }));
    var base = try Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer base.deinit();
    const text = try std.mem.replaceOwned(u8, a, xr.units_text, negated[0], negated[1]);
    defer a.free(text);
    var bad = try xr.Pipes.loadSource(r.device, text, xr.wide_text);
    defer bad.deinit();
    const wrong = try xr.check.run(r.device, &bad, &base.x3.?.proj);
    std.debug.print("PASS dsv41 exl3 round load check: {d} test sums of the negating kernels are refused\n", .{wrong});
    // the rows the digits take (plain, subnormal, 127.4375) in launches of 4 to 16 rows: 14, by 128 sums, by 3 matrices
    try testing.expectEqual(@as(u64, 14 * 128 * 3), wrong);
    const row_text = try std.mem.replaceOwned(u8, a, xr.wide_text, negated_row[0], negated_row[1]);
    defer a.free(row_text);
    var bad_row = try xr.Pipes.loadSource(r.device, xr.units_text, row_text);
    defer bad_row.deinit();
    const wrong_row = try xr.check.run(r.device, &bad_row, &base.x3.?.proj);
    std.debug.print("PASS dsv41 exl3 round load check: {d} test sums of the negating one-row kernel are refused\n", .{wrong_row});
    // its int64 arm's rows: 7 of 16 rotated (plain, subnormal, 127.4375, 127.5), 12 of 16 raw, both scale formats
    try testing.expectEqual(@as(u64, (7 + 2 * 12) * 128 * 2), wrong_row);
    // edits of the kernel's own rotate_in alone: only raw rows' sums change; the packed signs' launches run
    const fused = [_]struct { []const u8, []const u8, u64 }{
        .{ "const half h = half(v[j] * 0.08838834764831845f)", "const half h = half(v[j] * -0.08838834764831845f)", 2 * 16 * 128 * 2 },
        .{ "tf_exl3_scale(su, k, a.su_signs)", "tf_exl3_scale(su, k, 0u)", 16 * 128 * 2 },
    };
    for (fused) |c| {
        if (std.mem.count(u8, xr.wide_text, c[0]) != 1) return error.ControlNotPlanted;
        const edit = try std.mem.replaceOwned(u8, a, xr.wide_text, c[0], c[1]);
        defer a.free(edit);
        var pipes = try xr.Pipes.loadSource(r.device, xr.units_text, edit);
        defer pipes.deinit();
        const n = try xr.check.run(r.device, &pipes, &base.x3.?.proj);
        std.debug.print("{s} dsv41 exl3 round load check: {d} of at most {d} raw-row sums refused with `{s}`\n", .{ if (n > 0 and n <= c[2]) "PASS" else "FAIL", n, c[2], c[1] });
        try testing.expect(n > 0 and n <= c[2]);
    }
}

test "dsv41 exl3 round device: decode's launches of every dense group and the head equal the exact reference in fp32" {
    const a = testing.allocator;
    const r = try rig(a, config(fixture.config()));
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    const alt = try r.device.buffer(8 << 20, mtl.ResourceOptions.shared);
    defer alt.deinit();
    for ([_]bool{ true, false }) |fast_decode| {
        var on = try loadOn(a, r, fast_decode, false);
        defer on.deinit();
        var mats: std.ArrayList(Matrix) = .empty;
        defer mats.deinit(a);
        try pkg.exl3_exact_dense.collect(a, &mats, r.layers, headOf(r));
        for (mats.items) |m| try testing.expect(xr.entry(&on.x3.?, m) != null);
        for (row_counts) |rows| {
            var sw: Sweep = .{ .a = a, .r = r, .p = &on, .alt = alt, .rows = rows };
            try sw.run();
            std.debug.print("{s} dsv41 exl3 round sites (fast decode {}): {d} rows, {d} of {d} launches differ from the reference; {d} fp32 words compared\n", .{ if (sw.differ == 0) "PASS" else "FAIL", fast_decode, rows, sw.differ, sw.stages, sw.fp32_words });
            try testing.expect(sw.stages > 0 and sw.fp32_words > 0);
            try testing.expectEqual(@as(usize, 0), sw.differ);
            // every launch decode issues of one row of a 6 bpw matrix is the one-row kernel's, and no other is
            std.debug.print("PASS dsv41 exl3 round sites: {d} rows, {d} of decode's {d} launches of a 6 bpw matrix went to the one-row kernel\n", .{ rows, sw.row_kernel, sw.row_sites });
            try testing.expectEqual(sw.row_sites, sw.row_kernel);
            try testing.expect((rows == 1) == (sw.row_kernel > 0));
        }
    }
}

test "dsv41 exl3 round device: control - with negating sums kernels every launch decode issues differs from the reference" {
    const a = testing.allocator;
    const r = try rig(a, config(fixture.config()));
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    const alt = try r.device.buffer(8 << 20, mtl.ResourceOptions.shared);
    defer alt.deinit();
    var bad = try loadOn(a, r, true, true);
    defer bad.deinit();
    // four rows are the tensor kernels', one row is the one-row kernel's wherever the matrix is 6 bpw
    for ([_]u32{ 4, 1 }) |rows| {
        var sw: Sweep = .{ .a = a, .r = r, .p = &bad, .alt = alt, .rows = rows, .say = false };
        try sw.run();
        std.debug.print("PASS dsv41 exl3 round sites control: {d} rows, {d} of {d} launches compared with the host's sums differ\n", .{ rows, sw.differ, sw.stages - sw.own });
        try testing.expectEqual(sw.stages - sw.own, sw.differ);
    }
}

const prompt_rows: u32 = 80;
const limit: u32 = 1280;

/// The prompt's last logits under `p` at chunks of `chunk` rows, copied into `out`.
fn promptLogits(f: *ff.Fwd, p: *const Pipelines, chunk: u32, hist: []const u32, out: []f32) !void {
    const c = &f.r.c;
    const opts: pkg.prompt.Opts = .{ .chunk = chunk, .head_rows = 128, .taps_rows = 128, .seg_min = 2 };
    var slot = try pkg.kv.Slot.init(f.a, f.r.device, c, limit);
    defer slot.deinit();
    var tail = try pkg.prompt.Tail.init(f.r.device, c, try pkg.prompt.tailRows(c, opts));
    defer tail.deinit();
    var run = try pkg.prompt.Prompt.init(f.r.device, c, opts, limit);
    defer run.deinit();
    try run.run(.{ .c = c, .p = p, .tables = &f.r.tables, .model = f.model(), .lookup = f.lookup(), .queue = f.r.queue }, &slot, &tail, hist);
    @memcpy(out, run.logits(c)[(run.head - 1) * c.vocab ..][0..c.vocab]);
}

fn differing(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |u, v| n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    return n;
}

test "dsv41 exl3 round device: a prompt runs on the lane, near the default's logits, the same at every chunk size" {
    const a = testing.allocator;
    x3fx.dense_widths = &lane_widths;
    const f = ff.Fwd.initWith(a, testing.io, config(fixture.promptConfig()), limit, 0x51) catch |err| {
        x3fx.dense_widths = &x3fx.widths;
        return err;
    };
    x3fx.dense_widths = &x3fx.widths;
    defer f.deinit();
    if (!f.r.device.tensorUnits()) return error.SkipZigTest;
    // the served default (TF_EXL3_FAST on), the same with the switch, and the switch with the negating kernels
    var off = try Pipelines.loadWith(a, f.r.device, &f.r.c, .{ .exl3_fast = true });
    defer off.deinit();
    var on = try loadOn(a, f.r, true, false);
    defer on.deinit();
    var bad = try loadOn(a, f.r, true, true);
    defer bad.deinit();
    const hist = try ff.ids(a, &f.r.c, prompt_rows, 0x52);
    defer a.free(hist);
    const v = f.r.c.vocab;
    var logits: [6][]f32 = undefined;
    for (&logits) |*l| l.* = try a.alloc(f32, v);
    defer for (logits) |l| a.free(l);
    // the default lane; the switch at chunks of 80, 16 and 5 rows; the negating kernels
    try promptLogits(f, &off, 80, hist, logits[0]);
    try promptLogits(f, &on, 80, hist, logits[1]);
    try promptLogits(f, &on, 16, hist, logits[2]);
    try promptLogits(f, &on, 5, hist, logits[3]);
    try promptLogits(f, &bad, 80, hist, logits[4]);
    // chunks of 79 rows leave a last chunk of one row, which the one-row kernel takes
    const before = row_count;
    try promptLogits(f, &on, 79, hist, logits[5]);
    const one_row = row_count - before;
    var far: f32 = 0;
    for (logits[0], logits[1]) |x, y| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        far = @max(far, @abs(x - y));
    }
    const by_chunk = [3]usize{ differing(logits[1], logits[2]), differing(logits[1], logits[3]), differing(logits[1], logits[5]) };
    const control = differing(logits[1], logits[4]);
    std.debug.print("PASS dsv41 exl3 round prompt: {d} rows, logits within {e:.3} of the default lane's ({d} of {d} differ); chunks of 16, 5 and 79 rows differ from 80's in {d}, {d} and {d} ({d} one-row kernel launches in the last); the negating kernels in {d}\n", .{ prompt_rows, far, differing(logits[0], logits[1]), v, by_chunk[0], by_chunk[1], by_chunk[2], one_row, control });
    // the default's compensated sums are nearly always the exact sum rounded once, so the logits stay close
    try testing.expect(far <= 1e-3);
    // the lane's sums do not depend on how many rows a launch holds
    try testing.expectEqual([3]usize{ 0, 0, 0 }, by_chunk);
    try testing.expect(one_row > 0);
    try testing.expect(control > 0);
}
