//! `tfq6-a8-staged`: match the former A8 MoE loop byte for byte with X quantized in the loop and, where it fits, ahead.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

const tfq6 = cuda.tfq6_format;
const moe = cuda.tfq6.moe_rt;

const experts = 6;
const ids = experts + 2; // the two past `experts` are picked as -1, a skipped rank's slots
const topk = 3;
const rows_set = [_]usize{ 1, 7, 40 };
pub const Shape = struct { dims: u32, inter: u32 };
// gate+up at 16 blocks and down at 3; gate+up at 2 and down at 16; both at 17 (the former loop with or without the bit)
const shapes = [_]Shape{ .{ .dims = 2048, .inter = 384 }, .{ .dims = 256, .inter = 2048 }, .{ .dims = 2176, .inter = 2176 } };
const former: u32 = 1 << 3;
// Quantize X in the loop at every width, ahead up to xq_max_width, or leave its regions unwritten as a control.
const Xq = enum { in_loop, ahead, unwritten };

/// A shard of `n` gated experts in random codes at `rate`, each matrix its own su (or none) and sv, A8.
pub fn shard(comptime n: usize, a: std.mem.Allocator, rng: std.Random, sh: Shape, rate: u32, su: bool) ![]u8 {
    const total = n * 3;
    var metas: [total]tfq6.Tfp6TensorMeta = undefined;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(a);
    var susv: std.ArrayList(u16) = .empty;
    defer susv.deinit(a);
    for (0..n) |e| for ([3][]const u8{ "gate", "up", "down" }, 0..) |suffix, j| {
        const r: u32 = if (j == 2) sh.dims else sh.inter;
        const c: u32 = if (j == 2) sh.inter else sh.dims;
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, suffix }) catch unreachable;
        m.r = r;
        m.c = c;
        m.orig_r = r;
        m.orig_c = c;
        m.rate_x2 = rate;
        m.flags = tfq6.flag_has_sv | tfq6.flag_a8_hadamard | (if (su) tfq6.flag_has_su else 0);
        const wc: usize = @intCast(try tfq6.tensorU32Words(r, c, rate));
        m.word_off = words.items.len;
        m.word_count = wc;
        const w = try words.addManyAsSlice(a, wc);
        rng.bytes(std.mem.sliceAsBytes(w));
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(w));
        m.sc_off = @intCast(scales.items.len);
        for (try scales.addManyAsSlice(a, @intCast(tfq6.matScales(r, c)))) |*v| v.* = @bitCast(@as(f16, @floatCast(0.002 + rng.float(f32) * 0.004)));
        m.su_off = @intCast(susv.items.len);
        if (su) for (try susv.addManyAsSlice(a, c)) |*v| {
            v.* = @bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5)));
        };
        m.sv_off = @intCast(susv.items.len);
        for (try susv.addManyAsSlice(a, r)) |*v| v.* = @bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5)));
        metas[e * 3 + j] = m;
    };
    const off_meta: u64 = 64;
    const off_scales = tfq6.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv = tfq6.alignUp16k(off_scales + @as(u64, scales.items.len) * 2);
    const off_weights = tfq6.alignUp16k(off_su_sv + @as(u64, susv.items.len) * 2);
    const buf = try a.alloc(u8, @intCast(tfq6.alignUp16k(off_weights + @as(u64, words.items.len) * 4)));
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = total,
        .flags = tfq6.flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.items.len,
        .total_weight_words = words.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(&metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.items.len * 2], std.mem.sliceAsBytes(scales.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.items.len * 2], std.mem.sliceAsBytes(susv.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.items.len * 4], std.mem.sliceAsBytes(words.items));
    return buf;
}

/// The shard's experts on the device, as uploadMoePathSlice puts a file's.
fn upload(gpa: std.mem.Allocator, d: *const cuda.Driver, bytes: []const u8, sh: Shape) !cuda.tfq6.OwnedMoeLayer {
    const parsed = try tfq6.validateTfp6Shard(bytes);
    var comp = try moe.compactMoeSlice(gpa, parsed, experts, sh.dims, sh.inter, 0, experts);
    defer comp.deinit(gpa);
    var w = try cuda.DeviceBuffer.fromHost(d, comp.words);
    errdefer w.free();
    var sc = try cuda.DeviceBuffer.fromHost(d, comp.scales);
    errdefer sc.free();
    var susv = try cuda.DeviceBuffer.fromHost(d, comp.su_sv);
    errdefer susv.free();
    const m = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
    return .{
        .layer = .{ .words = w.ptr, .scales = sc.ptr, .su_sv = susv.ptr, .metas = m.ptr, .dims = sh.dims, .inter = sh.inter, .experts = experts, .total_experts = experts, .has_gate = comp.has_gate, .prefers_a8 = comp.prefers_a8 },
        .words = w,
        .scales = sc,
        .su_sv = susv,
        .metas = m,
        .bytes = w.len + sc.len + susv.len + m.len,
    };
}

const Bufs = struct { x: cuda.DeviceBuffer, picks: cuda.DeviceBuffer, batch: cuda.DeviceBuffer, act: cuda.DeviceBuffer, ey: cuda.DeviceBuffer };

/// One bucketed call's gate+up then down with `flags` (bit 0 fp32 x, 1 fp32 ey, 2 fp32 act, 3 the former loop).
fn call(k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, rows: usize, flags: u32, xq: Xq) !void {
    const mt = try moe.maxTiles(@intCast(rows), topk, experts, moe.tile_bm_prefill);
    const slots = b.batch.ptr + try moe.tilesRegionBytes(rows_set[rows_set.len - 1] * topk);
    try moe.launchBucketTokens(k, s, b.picks.ptr, b.batch.ptr, slots, @intCast(rows), topk, topk, experts, moe.tile_bm_prefill, mt);
    const q: [4]u64 = if (xq == .in_loop) .{ 0, 0, 0, 0 } else moe.xqRegions(k);
    const pairs: u32 = @intCast(rows * topk);
    if (xq == .ahead) try moe.launchPrepXA8Pf(k, s, l, b.x.ptr, b.picks.ptr, q[0], q[1], q[2], q[3], rows, topk, topk, l.dims, flags & 1 != 0);
    var a: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, b.x.ptr, b.batch.ptr, slots, b.act.ptr }) |v| a.add(v);
    inline for (.{ l.dims, l.inter, l.experts, @as(u32, topk), l.dims, @as(u32, @backingInt(tfq6.MoeActMode.swiglu_softcap)) }) |v| a.add(@as(u32, v));
    a.add(@as(f32, 4.0));
    a.add(@as(f32, 25.0));
    a.add(flags);
    for (q) |v| a.add(v);
    try cuda.launch.launch(k.moe_gu_a8_batched, .{ .grid = .{ .x = mt, .y = l.inter >> 7 }, .block = .{ .x = 256 } }, s, &a);
    if (xq == .ahead) try moe.launchA8Xq(k, s, l, b.act.ptr, flags & 4 != 0, b.picks.ptr, topk, topk, q[0], q[1], pairs);
    var d: cuda.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, b.act.ptr, b.batch.ptr, slots, b.ey.ptr }) |v| d.add(v);
    inline for (.{ l.dims, l.inter, l.experts, @as(u32, topk), @as(u32, topk), flags }) |v| d.add(@as(u32, v));
    d.add(q[0]);
    d.add(q[1]);
    try cuda.launch.launch(k.moe_down_a8_batched, .{ .grid = .{ .x = mt, .y = l.dims >> 7 }, .block = .{ .x = 256 } }, s, &d);
}

/// act and ey after 0xff fills (and xq's regions zeroed) and one call.
fn outputs(gpu: Gpu, k: *const cuda.tfq6.Kernels, s: cuda.Stream, l: cuda.tfq6.MoeLayer, b: Bufs, rows: usize, flags: u32, xq: Xq) ![2][]u8 {
    try b.act.fill8(0xff, s.handle);
    try b.ey.fill8(0xff, s.handle);
    try k.moe_xq.?.fill8(0, s.handle);
    try call(k, s, l, b, rows, flags, xq);
    try s.synchronize();
    const act = try check.download(gpu, b.act);
    errdefer gpu.gpa.free(act);
    return .{ act, try check.download(gpu, b.ey) };
}

pub fn run(gpu: Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    var prng = std.Random.DefaultPrng.init(0x7f6_a8);
    const rng = prng.random();
    const top = rows_set[rows_set.len - 1];
    const wide: usize = 2176;
    try k.reserveMoeXq(top * topk, wide);
    try check.expect(k.moe_xq == null, "tfq6-a8-staged: X ahead's room reserved {d} wide, past the staged loop", .{wide});
    try k.reserveMoeXq(top * topk, moe.xq_max_width);
    var b: Bufs = .{
        .x = try cuda.DeviceBuffer.alloc(gpu.d, top * wide * 4),
        .picks = try cuda.DeviceBuffer.alloc(gpu.d, top * topk * 4),
        .batch = try cuda.DeviceBuffer.alloc(gpu.d, try moe.batchScratchBytes(top * topk)),
        .act = try cuda.DeviceBuffer.alloc(gpu.d, top * topk * wide * 4),
        .ey = try cuda.DeviceBuffer.alloc(gpu.d, top * topk * wide * 4),
    };
    defer {
        b.x.free();
        b.picks.free();
        b.batch.free();
        b.act.free();
        b.ey.free();
    }
    const host_x = try a.alloc(f32, top * wide);
    defer a.free(host_x);
    for (host_x) |*v| v.* = rng.float(f32) * 2 - 1;
    const picks = try a.alloc(i32, top * topk);
    defer a.free(picks);
    for (0..top) |r| {
        var n: usize = 0;
        while (n < topk) {
            const e: i32 = @intCast(rng.uintLessThan(u32, ids));
            if (std.mem.indexOfScalar(i32, picks[r * topk ..][0..n], e) == null) {
                picks[r * topk + n] = e;
                n += 1;
            }
        }
    }
    for (picks) |*e| if (e.* >= experts) {
        e.* = -1;
    };
    try b.picks.upload(0, std.mem.sliceAsBytes(picks));
    var cells: usize = 0;
    for (shapes) |sh| for (1..13) |rate| for ([_]bool{ true, false }) |su| {
        const bytes = try shard(experts, a, rng, sh, @intCast(rate), su);
        var owned = blk: {
            defer a.free(bytes);
            break :blk try upload(a, gpu.d, bytes, sh);
        };
        defer owned.deinit();
        try check.expect(owned.layer.prefers_a8, "tfq6-a8-staged: the shard is not on the A8 route", .{});
        for (0..8) |io| {
            const in_f32 = io & 1 != 0;
            const xs = top * sh.dims;
            if (in_f32) try b.x.upload(0, std.mem.sliceAsBytes(host_x[0..xs])) else {
                const h = try a.alloc(u16, xs);
                defer a.free(h);
                for (h, host_x[0..xs]) |*o, v| o.* = @truncate(@as(u32, @bitCast(v)) >> 16);
                try b.x.upload(0, std.mem.sliceAsBytes(h));
            }
            for (rows_set) |rows| {
                const flags: u32 = @intCast(io);
                const want = try outputs(gpu, &k, s, owned.layer, b, rows, flags | former, .in_loop);
                defer for (want) |o| a.free(o);
                for ([_]Xq{ .in_loop, .ahead }) |xq| {
                    if (xq == .ahead and @max(sh.dims, sh.inter) > moe.xq_max_width) continue;
                    const got = try outputs(gpu, &k, s, owned.layer, b, rows, flags, xq);
                    defer for (got) |o| a.free(o);
                    const same = std.mem.eql(u8, want[0], got[0]) and std.mem.eql(u8, want[1], got[1]);
                    try check.expect(same, "tfq6-a8-staged: dims {d} inter {d} rate {d} su {} flags {d} rows {d} X {s}: the staged loop's act or ey differs from the former's", .{ sh.dims, sh.inter, rate, su, flags, rows, @tagName(xq) });
                    // the slots this call writes are not all left as filled
                    try check.expect(!std.mem.allEqual(u8, got[1][0 .. rows * topk * sh.dims * 2], 0xff), "tfq6-a8-staged: dims {d} rate {d} flags {d} rows {d}: ey unwritten", .{ sh.dims, rate, flags, rows });
                }
                cells += 1;
            }
        }
    };
    // control: one element of x changed shows in the staged loop's ey
    {
        const sh = shapes[0];
        const bytes = try shard(experts, a, rng, sh, 8, true);
        var owned = blk: {
            defer a.free(bytes);
            break :blk try upload(a, gpu.d, bytes, sh);
        };
        defer owned.deinit();
        try b.x.upload(0, std.mem.sliceAsBytes(host_x[0 .. top * sh.dims]));
        const want = try outputs(gpu, &k, s, owned.layer, b, top, 1 | former, .in_loop);
        defer for (want) |o| a.free(o);
        // control: the kernels read xq's regions when given them (left unwritten, ey is off)
        const blank = try outputs(gpu, &k, s, owned.layer, b, top, 1, .unwritten);
        defer for (blank) |o| a.free(o);
        try check.expect(!std.mem.eql(u8, want[1], blank[1]), "tfq6-a8-staged: control: ey the same with xq's regions unwritten", .{});
        const one = [1]f32{host_x[5] + 0.25};
        try b.x.upload(5 * 4, std.mem.sliceAsBytes(&one));
        for ([_]Xq{ .in_loop, .ahead }) |xq| {
            const got = try outputs(gpu, &k, s, owned.layer, b, top, 1, xq);
            defer for (got) |o| a.free(o);
            try check.expect(!std.mem.eql(u8, want[1], got[1]), "tfq6-a8-staged: control: a changed x left ey the same (X {s})", .{@tagName(xq)});
        }
    }
    check.pass("tfq6-a8-staged: {d} cells (3 shapes, rates 1 to 12, own su and none, 8 in/out/act forms, 1, 7 and 40 rows), X quantized in the loop at all widths and ahead up to width {d}, matching the former loop's act and ey byte for byte. A changed x and unwritten xq regions both change ey (controls red)", .{ cells, moe.xq_max_width });
}
