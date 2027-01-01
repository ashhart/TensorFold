//! TFQ routed experts on CUDA, A16, A8 and FP16 inputs: every row's outputs bit-equal to its own one-row launch.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;
const group = cuda.tfq6.moe_group;
const plan = cuda.tfq6.moe_plan;

const dims = 1024;
const experts = 16;
const rate_x2 = 8;
const max_slots = 32;
const plan_slots = 512; // 64 rows of 8 picks, the most a plan lists

/// Gated experts in random codes, gate and up `inter` x `dims`, down `dims` x `inter`; up takes `up_x2` half bits.
fn shard(a: std.mem.Allocator, seed: u64, inter: u32, up_x2: u32) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const total = experts * 3;
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, total);
    defer a.free(metas);
    const wc: usize = @intCast(try tfq6.tensorU32Words(dims, inter, @max(rate_x2, up_x2)));
    const sc_n: usize = @intCast(tfq6.matScales(dims, inter));
    const words = try a.alloc(u32, total * wc);
    defer a.free(words);
    const scales = try a.alloc(u16, total * sc_n);
    defer a.free(scales);
    const susv = try a.alloc(u16, total * (dims + inter));
    defer a.free(susv);
    for (words) |*v| v.* = rng.int(u32);
    for (scales) |*v| v.* = @bitCast(@as(f16, @floatCast(0.002 + rng.float(f32) * 0.004)));
    for (susv) |*v| v.* = @bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5)));
    for (0..experts) |e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |suffix, j| {
        const i = e * 3 + j;
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, suffix }) catch unreachable;
        m.r = if (j == 2) dims else inter;
        m.c = if (j == 2) inter else dims;
        m.orig_r = m.r;
        m.orig_c = m.c;
        m.rate_x2 = if (j == 1) up_x2 else rate_x2;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
        m.sc_off = @intCast(i * sc_n);
        m.su_off = @intCast(i * (dims + inter));
        m.sv_off = m.su_off + m.c;
        m.word_off = i * wc;
        m.word_count = try tfq6.tensorU32Words(dims, inter, m.rate_x2);
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words[i * wc ..][0..@intCast(m.word_count)]));
        metas[i] = m;
    };
    const off_meta: u64 = 64;
    const off_scales = tfq6.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv = tfq6.alignUp16k(off_scales + @as(u64, scales.len) * 2);
    const off_weights = tfq6.alignUp16k(off_su_sv + @as(u64, susv.len) * 2);
    const buf = try a.alloc(u8, @intCast(tfq6.alignUp16k(off_weights + @as(u64, words.len) * 4)));
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = @intCast(total),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.len,
        .total_weight_words = words.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.len * 2], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.len * 2], std.mem.sliceAsBytes(susv));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.len * 4], std.mem.sliceAsBytes(words));
    return buf;
}

fn upload(a: std.mem.Allocator, d: *const cuda.Driver, bytes: []const u8, inter: u32) !cuda.tfq6.OwnedMoeLayer {
    var comp = try moe.compactMoeSlice(a, try tfq6.validateTfp6Shard(bytes), experts, dims, inter, 0, experts);
    defer comp.deinit(a);
    var w = try cuda.DeviceBuffer.fromHost(d, comp.words);
    errdefer w.free();
    var sc = try cuda.DeviceBuffer.fromHost(d, comp.scales);
    errdefer sc.free();
    var susv = try cuda.DeviceBuffer.fromHost(d, comp.su_sv);
    errdefer susv.free();
    const m = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
    return .{
        .layer = .{ .words = w.ptr, .scales = sc.ptr, .su_sv = susv.ptr, .metas = m.ptr, .dims = dims, .inter = inter, .experts = experts, .total_experts = experts, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 },
        .words = w,
        .scales = sc,
        .su_sv = susv,
        .metas = m,
        .bytes = w.len + sc.len + susv.len + m.len,
    };
}

/// How a window runs; the `shifted` ones are controls that read the next slot's picks.
const Kind = enum { group, solo, split, shifted, plan, plan_shifted, a8, a8_shifted, fp16, fp16_shifted };

const Fix = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    k: *const cuda.tfq6.Kernels,
    s: cuda.Stream,
    l: cuda.tfq6.MoeLayer,
    x: cuda.DeviceBuffer,
    picks: cuda.DeviceBuffer,
    ey: cuda.DeviceBuffer,
    act: cuda.DeviceBuffer,
    t: struct { cases: usize = 0, passed: usize = 0, controls: usize = 0, red: usize = 0 } = .{},
    planned: bool = false, // bf16 outputs and fp32 activations, as a plan runs them

    fn size(f: *const Fix) usize {
        return if (f.planned) 2 else 4;
    }

    fn planWs(f: *Fix) moe.ActivationWorkspace {
        return .{ .ptr = f.act.ptr, .elements = f.act.len / 4, .fp32 = true };
    }

    fn ws(f: *Fix, rows: usize, top_k: u32, wide: bool) moe.ActivationWorkspace {
        const n = if (wide) max_slots * f.l.inter * 6 else rows * top_k * f.l.inter;
        return .{ .ptr = f.act.ptr, .elements = n, .fp32 = false };
    }

    /// Row r alone through main's fused one-row kernels (a workspace too small for the split).
    fn one(f: *Fix, r: usize, top_k: u32, wide: bool) !void {
        const xo = f.x.ptr + r * dims * 2;
        const po = f.picks.ptr + r * top_k * 4;
        const eo = f.ey.ptr + r * top_k * dims * f.size();
        const own = f.l.prefers_a8 or f.l.fp16;
        var w = if (own) f.planWs() else f.ws(1, top_k, wide);
        w.fp32 = f.planned or own;
        try moe.launchMoe(f.k, f.s, f.l, xo, dims, po, top_k, eo, top_k, 1, top_k, .swiglu_plain, 0, 0, false, !f.planned, w);
    }

    fn window(f: *Fix, kind: Kind, rows: usize, top_k: u32) !void {
        const w = f.ws(rows, top_k, true);
        switch (kind) {
            .group => try group.launch(f.k, f.s, f.l, f.x.ptr, dims, f.picks.ptr, top_k, f.ey.ptr, top_k, rows, top_k, .swiglu_plain, 0, 0, false, true, w),
            .shifted => try group.launch(f.k, f.s, f.l, f.x.ptr, dims, f.picks.ptr + 4, top_k, f.ey.ptr, top_k, rows, top_k, .swiglu_plain, 0, 0, false, true, w),
            .solo => {
                var l = f.l;
                l.solo = true;
                l.split_gu = true;
                try moe.launchMoe(f.k, f.s, l, f.x.ptr, dims, f.picks.ptr, top_k, f.ey.ptr, top_k, rows, top_k, .swiglu_plain, 0, 0, false, true, w);
            },
            .split => for (0..rows) |r| try f.one(r, top_k, true),
            .plan, .plan_shifted => {
                const picks = f.picks.ptr + @as(u64, @intFromBool(kind == .plan_shifted)) * 4;
                try plan.launch(f.k, f.s, f.l, f.x.ptr, dims, picks, top_k, f.ey.ptr, top_k, rows, top_k, .swiglu_plain, 0, 0, f.planWs());
            },
            .a8, .a8_shifted, .fp16, .fp16_shifted => {
                const picks = f.picks.ptr + @as(u64, @intFromBool(kind == .a8_shifted or kind == .fp16_shifted)) * 4;
                try moe.launchMoe(f.k, f.s, f.l, f.x.ptr, dims, picks, top_k, f.ey.ptr, top_k, rows, top_k, .swiglu_plain, 0, 0, false, true, f.planWs());
            },
        }
    }

    fn outputs(f: *Fix, rows: usize, top_k: u32) ![]u8 {
        try f.s.synchronize();
        const out = try f.a.alloc(u8, rows * top_k * dims * f.size());
        try f.ey.download(0, out);
        return out;
    }

    /// The window five times against each row's one-row launch, byte for byte; a control must differ.
    fn case(f: *Fix, kind: Kind, rows: usize, top_k: u32, planted: bool) !void {
        try f.ey.fill8(0, f.s.handle);
        for (0..rows) |r| try f.one(r, top_k, false);
        const want = try f.outputs(rows, top_k);
        defer f.a.free(want);
        var same = true;
        var odd: usize = 0;
        for (0..5) |_| {
            try f.ey.fill8(0x7f, f.s.handle);
            try f.window(kind, rows, top_k);
            const got = try f.outputs(rows, top_k);
            defer f.a.free(got);
            same = same and std.mem.eql(u8, got, want);
            odd = 0;
            if (f.planned) {
                for (std.mem.bytesAsSlice(u16, got)) |v| odd += @intFromBool(v & 0x7f80 == 0x7f80);
            } else for (std.mem.bytesAsSlice(f32, got)) |v| odd += @intFromBool(!std.math.isFinite(v));
        }
        const what = .{ @tagName(kind), f.l.inter, rows, top_k };
        if (planted) {
            f.t.controls += 1;
            if (!same) f.t.red += 1;
            if (same) check.expect(false, "tfq6-expert-rows: control {s} at inter {d}, {d} rows of {d} picks equals the one-row launches", what) catch {} else check.pass("tfq6-expert-rows: control {s} at inter {d}, {d} rows of {d} picks red as planted", what);
            return;
        }
        f.t.cases += 1;
        if (same) f.t.passed += 1;
        if (same) check.pass("tfq6-expert-rows: {s} at inter {d}, {d} rows of {d} picks: five runs equal the one-row launches ({d} outputs non-finite)", what ++ .{odd}) else check.expect(false, "tfq6-expert-rows: {s} at inter {d}, {d} rows of {d} picks differs from the one-row launches", what) catch {};
    }
};

/// The kernels a8Layer's windows take in this file's own workspace: both smem ones, by rows and width.
fn a8Kinds(f: *const Fix) !void {
    var l = f.l;
    for ([_]struct { u32, usize, plan.MoeDispatchKind }{ .{ 256, 1, .smem_solo }, .{ 256, 2, .smem_solo }, .{ 256, 8, .smem_solo }, .{ 256, 9, .smem_dedup }, .{ 256, 16, .smem_dedup }, .{ 1536, 1, .smem_solo }, .{ 1536, 2, .smem_dedup }, .{ 1536, 16, .smem_dedup } }) |c| {
        l.inter = c[0];
        const kind = plan.planMoeDispatch(l, c[1], 8, f.act.len, true, true).kind;
        try check.expect(kind == c[2], "tfq6-expert-rows: {d} A8 rows at inter {d} take {t}, not {t}", .{ c[1], c[0], kind, c[2] });
    }
}

fn fill(f: *Fix, seed: u64, nonfinite: bool) ![]u16 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const x = try f.a.alloc(u16, plan_slots * dims);
    for (x) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) * 2 - 1)) >> 16);
    if (nonfinite) {
        x[dims + 3] = 0x7fc0;
        x[2 * dims + 5] = 0x7f80;
        x[2 * dims + 9] = 0xff80;
        @memset(x[3 * dims ..][0..128], 0x46ea); // 29,952 each: finite, and past FP16 once turned
    }
    try f.x.upload(0, std.mem.sliceAsBytes(x));
    var picks: [plan_slots * 2]i32 = undefined;
    for (&picks) |*p| p.* = rng.intRangeLessThan(i32, 0, experts);
    try f.picks.upload(0, std.mem.sliceAsBytes(&picks));
    return x;
}

/// Windows of 1-32 slots on a narrow layer (gate and up split) and a wide one, with NaN and infinities in x.
fn layer(f: *Fix, inter: u32) !void {
    const own = try shard(f.a, 0x7166 + inter, inter, rate_x2);
    defer f.a.free(own);
    var owned = try upload(f.a, f.d, own, inter);
    defer owned.deinit();
    f.l = owned.layer;
    for ([_]bool{ false, true }) |nonfinite| {
        const x = try fill(f, inter, nonfinite);
        defer f.a.free(x);
        const shapes = [_]struct { usize, u32 }{ .{ 1, 8 }, .{ 2, 8 }, .{ 3, 8 }, .{ 4, 8 }, .{ 3, 10 }, .{ 5, 6 }, .{ 32, 1 } };
        for (shapes) |sh| try f.case(.group, sh[0], sh[1], false);
        for (shapes[0..5]) |sh| try f.case(.solo, sh[0], sh[1], false);
        try f.case(.split, 1, 8, false);
        try f.case(.split, 3, 8, false);
        f.planned = true;
        const planned = [_]struct { usize, u32 }{ .{ 1, 8 }, .{ 4, 8 }, .{ 16, 8 }, .{ 64, 8 }, .{ 3, 10 }, .{ 100, 5 } };
        for (planned) |sh| try f.case(.plan, sh[0], sh[1], false);
        f.planned = false;
        const back = try f.a.alloc(u16, x.len);
        defer f.a.free(back);
        try f.x.download(0, std.mem.sliceAsBytes(back));
        try check.expect(std.mem.eql(u16, x, back), "tfq6-expert-rows: the inputs changed", .{});
    }
    try f.case(.shifted, 4, 8, true);
    f.planned = true;
    try f.case(.plan_shifted, 16, 8, true);
    f.planned = false;
    const too_many = plan.launch(f.k, f.s, f.l, f.x.ptr, dims, f.picks.ptr, 8, f.ey.ptr, 8, 65, 8, .swiglu_plain, 0, 0, f.planWs());
    const said = if (too_many) |_| false else |e| e == error.InvalidTfq6Geometry;
    try check.expect(said, "tfq6-expert-rows: a plan of 520 slots was not refused", .{});
    const refused = group.launch(f.k, f.s, f.l, f.x.ptr, dims, f.picks.ptr, 11, f.ey.ptr, 11, 3, 11, .swiglu_plain, 0, 0, false, true, f.ws(3, 11, true));
    const ok = if (refused) |_| false else |e| e == error.InvalidTfq6Geometry;
    try check.expect(ok, "tfq6-expert-rows: 33 slots were not refused", .{});
}

/// A8 windows of 2-16 rows on a narrow layer or a wide one, gate and up at unlike rates.
fn a8Layer(f: *Fix, inter: u32, up_x2: u32) !void {
    const own = try shard(f.a, 0xa8 + inter, inter, up_x2);
    defer f.a.free(own);
    var owned = try upload(f.a, f.d, own, inter);
    defer owned.deinit();
    f.l = owned.layer;
    f.l.prefers_a8 = true;
    f.a.free(try fill(f, 0xa8 + inter, false));
    for ([_]struct { usize, u32 }{ .{ 2, 8 }, .{ 4, 8 }, .{ 3, 10 }, .{ 8, 8 }, .{ 9, 8 }, .{ 16, 8 } }) |sh| try f.case(.a8, sh[0], sh[1], false);
    try f.case(.a8_shifted, 1, 8, true);
    try f.case(.a8_shifted, 4, 8, true);
}

/// The layer's outputs in float64 from FP16 inputs as the kernels round them, for the picks of `rows` rows.
fn reference(f: *Fix, bytes: []const u8, x: []const u16, picks: []const i32, rows: usize, top_k: usize, out: []f64) !void {
    const sh = try tfq6.validateTfp6Shard(bytes);
    const inter = f.l.inter;
    const a = f.a;
    const in = try a.alloc(f32, @max(dims, inter));
    defer a.free(in);
    const y = try a.alloc(f64, 2 * @as(usize, inter));
    defer a.free(y);
    for (0..rows * top_k) |i| {
        const e: usize = @intCast(picks[i]);
        for (in[0..dims], x[i / top_k * dims ..][0..dims]) |*v, b| v.* = @bitCast(@as(u32, b) << 16);
        for (0..2) |j| try turned(a, sh, &sh.metas[e * 3 + j], in[0..dims], y[j * inter ..][0..inter]);
        for (in[0..inter], y[0..inter], y[inter..]) |*v, g, u| v.* = @floatCast(g / (1 + @exp(-g)) * u);
        try turned(a, sh, &sh.metas[e * 3 + 2], in[0..inter], out[i * dims ..][0..dims]);
    }
}

/// One projection in float64, its turned input rounded to FP16.
fn turned(a: std.mem.Allocator, sh: tfq6.Tfp6Shard, m: *align(1) const tfq6.Tfp6TensorMeta, x: []const f32, y: []f64) !void {
    const v = try a.alloc(f32, x.len);
    defer a.free(v);
    for (0..x.len / 128) |b| {
        var t: [128]f64 = undefined;
        for (&t, x[b * 128 ..][0..128], sh.su_sv[m.su_off + b * 128 ..][0..128]) |*o, e, s| o.* = @as(f64, e) * @as(f64, @floatCast(@as(f16, @bitCast(s))));
        tfq6.fwht128(&t);
        for (&t) |*o| o.* = @as(f16, @floatCast(o.*));
        tfq6.fwht128(&t); // its own inverse: matvecRef turns it back to these halves
        for (v[b * 128 ..][0..128], t) |*o, e| o.* = @floatCast(e);
    }
    try tfq6.matvecRef(sh.tensorWords(m), sh.tensorScales(m), m.r, m.c, m.rate_x2, null, sh.su_sv[m.sv_off..][0..m.r], v, false, y);
}

/// FP16 inputs on tensor cores: windows on both tile sizes, rates with and without fine bits, then against float64.
fn fp16Layer(f: *Fix, inter: u32, up_x2: u32) !void {
    const own = try shard(f.a, 0xf16 + inter, inter, up_x2);
    defer f.a.free(own);
    var owned = try upload(f.a, f.d, own, inter);
    defer owned.deinit();
    f.l = owned.layer;
    f.l.fp16 = true;
    for ([_]bool{ false, true }) |nonfinite| {
        f.a.free(try fill(f, 0xf16 + inter, nonfinite));
        for ([_]struct { usize, u32 }{ .{ 1, 8 }, .{ 3, 10 }, .{ 16, 8 }, .{ 17, 8 }, .{ 64, 8 }, .{ 100, 5 } }) |sh| try f.case(.fp16, sh[0], sh[1], false);
    }
    try f.case(.fp16_shifted, 4, 8, true);
    var crowd: [500]i32 = undefined; // one expert over several of a prompt's tiles
    for (&crowd, 0..) |*p, i| p.* = if (i % 2 == 0) 3 else @intCast(i % experts);
    try f.picks.upload(0, std.mem.sliceAsBytes(&crowd));
    try f.case(.fp16, 100, 5, false);
    const x = try fill(f, inter, false);
    defer f.a.free(x);
    var picks: [3 * 8]i32 = undefined;
    try f.picks.download(0, std.mem.sliceAsBytes(&picks));
    const want = try f.a.alloc(f64, picks.len * dims);
    defer f.a.free(want);
    try reference(f, own, x, &picks, 3, 8, want);
    const near = try apart(f, want);
    f.l.fp16 = false; // the control: A16, whose turned inputs stay fp32
    const far = try apart(f, want);
    try check.expect(near < 1e-4 and far > 1e-4, "tfq6-expert-rows: at inter {d}, up at {d} half bits, fp16 stands {e:.2} from float64 on its rounded inputs, and A16 {e:.2}", .{ inter, up_x2, near, far });
    check.pass("tfq6-expert-rows: at inter {d}, up at {d} half bits, fp16 stands {e:.2} from float64 on its rounded inputs, and A16 {e:.2}", .{ inter, up_x2, near, far });
}

/// The distance of three rows of eight picks from `want`, over its size.
fn apart(f: *Fix, want: []const f64) !f64 {
    try f.window(.fp16, 3, 8);
    const got = try f.outputs(3, 8);
    defer f.a.free(got);
    var err: f64 = 0;
    var size: f64 = 0;
    for (std.mem.bytesAsSlice(f32, got), want) |g, w| {
        err += (g - w) * (g - w);
        size += w * w;
    }
    return @sqrt(err / size);
}

/// `tf-cuda-test tfq6-expert-rows`: grouped, planned, one-launch windows and split vs one-row launches.
pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    try k.reserveMoeBatch(plan_slots);
    var x = try cuda.DeviceBuffer.alloc(gpu.d, plan_slots * dims * 2);
    defer x.free();
    var picks = try cuda.DeviceBuffer.alloc(gpu.d, plan_slots * 2 * 4);
    defer picks.free();
    var ey = try cuda.DeviceBuffer.alloc(gpu.d, plan_slots * dims * 4);
    defer ey.free();
    var act = try cuda.DeviceBuffer.alloc(gpu.d, plan.floats(plan_slots, 1536) * 4);
    defer act.free();
    var f: Fix = .{ .a = gpu.gpa, .d = gpu.d, .k = &k, .s = s, .l = undefined, .x = x, .picks = picks, .ey = ey, .act = act };
    try layer(&f, 256);
    try layer(&f, 1536);
    try fp16Layer(&f, 256, 11);
    try fp16Layer(&f, 768, 5);
    try fp16Layer(&f, 1536, 3);
    try a8Layer(&f, 256, 11);
    try a8Layer(&f, 256, 3); // no fine bits
    try a8Layer(&f, 1536, 11);
    const t = f.t;
    std.debug.print("SUMMARY tfq6 expert rows {d} cases: {d} equal the one-row launches, {d} differ; {d} controls: {d} red as planted, {d} missed\n", .{ t.cases, t.passed, t.cases - t.passed, t.controls, t.red, t.controls - t.red });
    try a8Kinds(&f);
    if (t.passed != t.cases or t.red != t.controls) return error.TestFailed;
}
