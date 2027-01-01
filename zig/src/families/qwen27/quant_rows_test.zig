//! Prompt passes through mixed-width and byte-code projections equal their rows decoded one at a time.
const std = @import("std");
const mtl = @import("metal");
const checkpoint = @import("core").checkpoint_metal;
const projection = @import("projection.zig");
const quant = @import("quant_gpu.zig");
const quant_runs = @import("quant_runs.zig");
const quant_stack = @import("quant_stack.zig");

const opts = mtl.ResourceOptions.shared;
const group = 64;
const k = 1024;
const rows = 300; // two full 128-row dispatches and a partial one

fn toBf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn tensor(buffer: mtl.Buffer, dtype: checkpoint.DType, r: usize, c: usize, size: usize) checkpoint.Tensor {
    return .{ .buffer = buffer, .offset = 0, .bytes = r * c * size, .dtype = dtype, .shape = .{ r, c, 1, 1, 1 }, .rank = 2 };
}

/// Random affine codes [n, k] at `bits` with bf16 scales and biases, as the checkpoint stores them.
fn synth(device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), n: usize, bits: u8, seed: u64) !projection.Triple {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const code_bits: usize = bits;
    const g = n * (k / group);
    const w = try device.buffer(n * k * code_bits / 8, opts);
    try owned.append(std.testing.allocator, w);
    const s = try device.buffer(g * 2, opts);
    try owned.append(std.testing.allocator, s);
    const b = try device.buffer(g * 2, opts);
    try owned.append(std.testing.allocator, b);
    r.bytes(w.slice(u8, n * k * code_bits / 8));
    for (s.slice(u16, g), b.slice(u16, g)) |*sv, *bv| {
        sv.* = toBf((r.float(f32) + 0.5) / 64 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(bits - 2))));
        bv.* = toBf(-(r.float(f32) + 0.5) * 0.15);
    }
    return .{ .weight = tensor(w, .u32, n, k * code_bits / 32, 4), .scales = tensor(s, .bf16, n, k / group, 2), .biases = tensor(b, .bf16, n, k / group, 2), .bits = bits, .group = group };
}

/// One call over every row, then one call a row; both outputs' bytes must match.
fn expectRowsEqual(device: mtl.Device, kern: *quant.Kernels, lin: projection.Linear) !void {
    return expectPassesEqual(device, kern, lin, lin);
}

/// `whole_lin` over every row as a prompt pass, `lin` one decoded row a call; both outputs' bytes must match.
fn expectPassesEqual(device: mtl.Device, kern: *quant.Kernels, whole_lin: projection.Linear, lin: projection.Linear) !void {
    return expectCallEqual(device, kern, whole_lin, lin, rows, true);
}

/// `whole_lin` over `count` rows in one prompt or decode call, `lin` one decoded row a call: the same bytes.
fn expectCallEqual(device: mtl.Device, kern: *quant.Kernels, whole_lin: projection.Linear, lin: projection.Linear, count: u32, prompt: bool) !void {
    const queue = try device.queue();
    defer queue.deinit();
    const n: usize = lin.n;
    const x = try device.buffer(count * k * 2, opts);
    defer x.deinit();
    var prng = std.Random.DefaultPrng.init(0x128);
    for (x.slice(u16, count * k)) |*v| v.* = toBf(prng.random().float(f32) * 2 - 1);
    const whole = try device.buffer(count * n * 2, opts);
    defer whole.deinit();
    const single = try device.buffer(count * n * 2, opts);
    defer single.deinit();
    @memset(whole.slice(u8, count * n * 2), 0xff);
    @memset(single.slice(u8, count * n * 2), 0xff);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    var open = true;
    errdefer if (open) e.end(); // a refused call still ends its encoder
    kern.prompt = prompt;
    try kern.quant(e, whole_lin, .{ .buffer = x }, null, .{ .buffer = x }, .{ .buffer = whole }, count);
    kern.prompt = false;
    for (0..count) |r| try kern.quant(e, lin, .{ .buffer = x, .offset = r * k * 2 }, null, .{ .buffer = x }, .{ .buffer = single, .offset = r * n * 2 }, 1);
    e.end();
    open = false;
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("GPU failed: {s}\n", .{why});
        return error.GpuFailed;
    }
    try std.testing.expectEqualSlices(u16, single.slice(u16, count * n), whole.slice(u16, count * n));
}

/// The device's buffers and the kernels as the 27B's model sets them up on this chip.
const Rig = struct {
    device: mtl.Device,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    kern: quant.Kernels,

    fn init() !Rig {
        const device = mtl.Device.init() catch return error.SkipZigTest;
        return .{ .device = device, .kern = .{ .allocator = std.testing.allocator, .device = device, .raw_tiles = !device.tensorUnits() } };
    }

    fn deinit(r: *Rig) void {
        r.kern.deinit();
        for (r.owned.items) |b| b.deinit();
        r.owned.deinit(std.testing.allocator);
        r.device.deinit();
    }

    fn matrix(r: *Rig, n: usize, bits: u8, seed: u64) !projection.Linear {
        return projection.prepare(r.device, std.testing.allocator, &r.owned, &.{try synth(r.device, &r.owned, n, bits, seed)}, 32);
    }
};

test "a 300-row prompt pass through a 4/5-bit stack equals its rows one at a time" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    // One product a member, each into its columns; the 16-row member stays a raw row matrix on every chip.
    var runs = [_]projection.Run{ .{ .linear = try r.matrix(64, 4, 2), .first = 0 }, .{ .linear = try r.matrix(16, 5, 3), .first = 64 } };
    var stack = runs[0].linear;
    stack.n = 80;
    stack.gn = runs[0].linear.gn + runs[1].linear.gn;
    stack.raw = null;
    stack.runs = &runs;
    for ([_]bool{ false, true }) |on| {
        r.kern.stack_rows = on;
        try expectRowsEqual(r.device, &r.kern, stack);
    }
}

test "decoded and prompt rows of a 4/5-bit stack take one product a lane member and equal their rows one at a time" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    // Lane members around a raw one; the wider one comes last, so the stage grows inside the first pass.
    var runs = [_]projection.Run{
        .{ .linear = try r.matrix(32, 5, 4), .first = 0 },
        .{ .linear = try r.matrix(16, 5, 3), .first = 32 },
        .{ .linear = try r.matrix(64, 4, 2), .first = 48 },
    };
    var stack = runs[0].linear;
    stack.n = 112;
    stack.gn = runs[0].linear.gn + runs[1].linear.gn + runs[2].linear.gn;
    stack.raw = null;
    stack.runs = &runs;
    var widest: usize = 0;
    for (runs) |run| if (run.linear.raw == null) {
        widest = @max(widest, run.linear.n);
    };
    r.kern.stack_rows = false;
    try expectCallEqual(r.device, &r.kern, stack, stack, 17, true);
    try std.testing.expect(r.kern.stage == null); // a launch a prompt row
    r.kern.stack_rows = true;
    for ([_]u32{ 1, 2, 3, 16, 17, 48, 49, 128, 300 }) |count| {
        for ([_]bool{ false, true }) |prompt| try expectCallEqual(r.device, &r.kern, stack, stack, count, prompt);
        const staged = if (count > 2) quant_runs.staged_rows * widest * 2 else 0;
        try std.testing.expectEqual(staged, r.kern.stage_bytes); // 0 where a chip keeps every member raw
    }
}

test "paired row blocks keep each row's bits at every width and K split, prompt rows and decoded rows" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    const lane = @import("core").lane_projection;
    for ([_]bool{ false, true }) |ultra| {
        r.kern.long_prompt = ultra;
        for ([_]u8{ 5, 6, 8 }) |bits| {
            var p = try r.matrix(64, bits, bits);
            if (bits != 8) try lane.regOrder(r.device, &.{.{ .w = .{ .buf = p.words.buffer, .off = p.words.offset }, .n = p.n, .k = p.k, .bits = bits }});
            for ([_]u32{ 1, 2, 4, 8 }) |sk| for ([_]u32{ 16, 17, 32, 33, 48, 49, 113, 128, 145, 241, 300 }) |count| for ([_]bool{ false, true }) |prompt| {
                p.slices = sk;
                try expectCallEqual(r.device, &r.kern, p, p, count, prompt);
            };
        }
    }
    var pairs: [2][2]usize = @splat(@splat(0));
    var it = r.kern.lanes.keyIterator();
    while (it.next()) |key| if (key.blocks == 2) {
        pairs[@intFromBool(key.tile_y)][@intFromBool(key.lone_block)] += 1;
    };
    // 12 matrices: whole prompt dispatches; an Ultra's pairs, again past 128 prompt rows; rows ending in half a pair
    try std.testing.expectEqual([2][2]usize{ .{ 12, 0 }, .{ 24, 12 } }, pairs);
}

/// `lin` without the first tile of each half, or over groups 1 and 2 alone into fp32 sums, as the ANE share asks.
fn partial(r: *Rig, lin: projection.Linear, count: u32, prompt: bool, cut: bool) ![]u8 {
    const queue = try r.device.queue();
    defer queue.deinit();
    const x = try r.device.buffer(count * k * 2, opts);
    defer x.deinit();
    var prng = std.Random.DefaultPrng.init(0x3c);
    for (x.slice(u16, count * k)) |*v| v.* = toBf(prng.random().float(f32) * 2 - 1);
    const sums = try r.device.buffer(count * (k / group) * 4, opts);
    defer sums.deinit();
    for (sums.slice(f32, count * (k / group)), 0..) |*sum, i| {
        sum.* = 0;
        for (x.slice(u16, count * k)[(i % count) * k + i / count * group ..][0..group]) |v| sum.* += @bitCast(@as(u32, v) << 16);
    }
    const bytes = count * lin.n * 4;
    const out = try r.device.buffer(bytes, opts);
    defer out.deinit();
    @memset(out.slice(u8, bytes), 0xff);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    r.kern.prompt = prompt;
    defer r.kern.prompt = false;
    {
        defer e.end();
        const xs: quant.Sums = .{ .ref = .{ .buffer = sums }, .stride = count };
        if (cut) try r.kern.quantCut(e, lin, .{ .buffer = x }, xs, .{ .buffer = x }, .{ .buffer = out }, count, .{ 1, 2 }) else try r.kern.quantSkip(e, lin, .{ .buffer = x }, xs, .{ .buffer = x }, .{ .buffer = out }, count, 1);
    }
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return std.testing.allocator.dupe(u8, out.slice(u8, bytes));
}

test "paired row blocks keep the bits of tile ranges and of group cuts in fp32" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    for ([_]u8{ 5, 6 }) |bits| {
        var p = try r.matrix(128, bits, bits);
        try @import("core").lane_projection.regOrder(r.device, &.{.{ .w = .{ .buf = p.words.buffer, .off = p.words.offset }, .n = p.n, .k = p.k, .bits = bits }});
        for ([_]u32{ 1, 2 }) |sk| for ([_]u32{ 17, 48, 128, 300 }) |count| for ([_]bool{ false, true }) |cut| {
            p.slices = sk;
            r.kern.long_prompt = false;
            const want = try partial(&r, p, count, false, cut); // a smaller M5's decoded rows: a block at a time
            defer a.free(want);
            for ([_]bool{ false, true }) |ultra| {
                r.kern.long_prompt = ultra;
                const got = try partial(&r, p, count, true, cut);
                defer a.free(got);
                try std.testing.expectEqualSlices(u8, want, got);
            }
        };
    }
}

test "a 300-row prompt pass through a 5-bit matrix on simd_qmm_bits tiles equals its rows one at a time" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    // Tensor units take a non-4-bit matrix of whole tiles on lane kernels, not this raw path.
    if (r.device.tensorUnits()) return error.SkipZigTest;
    try expectRowsEqual(r.device, &r.kern, try r.matrix(64, 5, 1));
}

test "half operands keep simd_qmm's fp32 bits; planted inputs past half's range take the fp32 path, or the bits turn" {
    const a = std.testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (device.tensorUnits()) return error.SkipZigTest; // tensor units take lane kernels, never these tiles
    const sq = @import("core").row_projection.simd;
    var p = try sq.Pipelines.load(device);
    defer p.deinit();
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    const n = 6240; // z | b | a: 8 chunks
    const t = try synth(device, &owned, n, 4, 0x2089);
    const m = sq.Matrix{ .w = t.weight.buffer, .scales = t.scales.buffer, .biases = t.biases.buffer, .n = n, .k = k };
    try std.testing.expect(try sq.halfExact(&p, device, m));
    const r = 32;
    const x = try device.buffer(r * k * 2, opts);
    try owned.append(a, x);
    var prng = std.Random.DefaultPrng.init(7);
    for (x.slice(u16, r * k)) |*v| v.* = toBf(std.math.copysign(0.01 + prng.random().float(f32) * 2, prng.random().float(f32) - 0.5));
    x.slice(u16, r * k)[20 * k + 64 + 3] = toBf(0x1p20); // tile 1, group 1: past half's range
    const flags = try device.buffer(sq.fitsBytes(k, r), opts);
    try owned.append(a, flags);
    const discard = try device.buffer(sq.fitsBytes(k, r), opts);
    try owned.append(a, discard);
    const prep = try device.buffer(sq.prepBytes(k, r, true), opts);
    try owned.append(a, prep);
    var outs: [3]mtl.Buffer = undefined;
    for (&outs) |*o| {
        o.* = try device.buffer(r * n * 2, opts);
        try owned.append(a, o.*);
    }
    const queue = try device.queue();
    defer queue.deinit();
    for (0..2) |pass| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        if (pass == 0) {
            sq.encodePrepHalf(e, &p, k, r, x, 0, flags, 0, prep, 0);
        } else {
            @memset(flags.slice(u32, 2 * (k / 64)), sq.unscaled_scale_word);
            sq.encodePrepHalf(e, &p, k, r, x, 0, discard, 0, prep, 0);
        }
        e.barrier();
        if (pass == 0) sq.encode(e, try sq.call(&p, n, k, r, false, false, 0), m, x, 0, outs[0], 0);
        sq.encodeHalf(e, (try sq.callHalf(&p, n, k, r, 0)).?, m, x, 0, outs[1 + pass], 0, flags, 0, prep, 0);
        e.end();
        cb.commit();
        cb.wait();
        if (pass == 0) for (flags.slice(u32, 8), 0..) |w, idx| {
            try std.testing.expect((idx == 5) == (w == 0));
        };
    }
    try std.testing.expectEqualSlices(u16, outs[0].slice(u16, r * n), outs[1].slice(u16, r * n));
    // the control: every tile marked as fitting, so the planted row's group runs in half and its outputs move
    try std.testing.expect(!std.mem.eql(u16, outs[0].slice(u16, r * n)[20 * n ..][0..n], outs[2].slice(u16, r * n)[20 * n ..][0..n]));
}

test "chunk pairs on the prepass's sums keep simd_qmm's bits at an odd row count; without the prepass the bits turn" {
    const a = std.testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (device.tensorUnits()) return error.SkipZigTest; // tensor units take lane kernels, never these tiles
    const sq = @import("core").row_projection.simd;
    var p = try sq.Pipelines.load(device);
    defer p.deinit();
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    const n = 512; // 16 chunks at four column tiles: chunk pairs
    const t = try synth(device, &owned, n, 4, 0x2089);
    const m = sq.Matrix{ .w = t.weight.buffer, .scales = t.scales.buffer, .biases = t.biases.buffer, .n = n, .k = k };
    try std.testing.expect(try sq.summedExact(&p, device, m));
    const r = 65; // odd: the prepass pads a zero row
    const x = try device.buffer(r * k * 2, opts);
    try owned.append(a, x);
    var prng = std.Random.DefaultPrng.init(9);
    for (x.slice(u16, r * k)) |*v| v.* = toBf(prng.random().float(f32) * 2 - 1);
    const sums = try device.buffer(sq.prepBytes(k, r, false), opts);
    try owned.append(a, sums);
    var outs: [3]mtl.Buffer = undefined;
    for (&outs) |*o| {
        o.* = try device.buffer(r * n * 2, opts);
        try owned.append(a, o.*);
    }
    const c = try sq.call(&p, n, k, r, false, true, 0);
    const summed = sq.callSums(&p, c) orelse return error.SkipZigTest; // M1 and M2 keep the plain tiles
    const queue = try device.queue();
    defer queue.deinit();
    for (0..2) |pass| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        if (pass == 0) {
            sq.encode(e, try sq.call(&p, n, k, r, false, false, 0), m, x, 0, outs[0], 0);
            sq.encodePrep(e, &p, k, r, x, 0, sums, 0);
        } else @memset(sums.slice(u8, sq.prepBytes(k, r, false)), 0);
        e.barrier();
        sq.encodeSums(e, summed, m, x, 0, outs[1 + pass], 0, sums, 0);
        e.end();
        cb.commit();
        cb.wait();
    }
    try std.testing.expectEqualSlices(u16, outs[0].slice(u16, r * n), outs[1].slice(u16, r * n));
    // the control: the sums left at zero, so every output loses its bias term
    try std.testing.expect(!std.mem.eql(u16, outs[0].slice(u16, r * n), outs[2].slice(u16, r * n)));
}

test "chunk pairs through half operands keep simd_qmm's bits at an odd row count; planted inputs take fp32, or the bits turn" {
    const a = std.testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (device.tensorUnits()) return error.SkipZigTest; // tensor units take lane kernels, never these tiles
    const sq = @import("core").row_projection.simd;
    var p = try sq.Pipelines.load(device);
    defer p.deinit();
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    const n = 512; // 16 chunks at four column tiles: chunk pairs
    const t = try synth(device, &owned, n, 4, 0x2089);
    const m = sq.Matrix{ .w = t.weight.buffer, .scales = t.scales.buffer, .biases = t.biases.buffer, .n = n, .k = k };
    const r = 65; // odd row count exercises the pad row alongside a planted input past half's range
    const ph = (try sq.callPairedHalfAt(&p, n, k, r)) orelse return error.SkipZigTest;
    try std.testing.expect(try sq.pairedHalfExact(&p, device, m));
    const x = try device.buffer(r * k * 2, opts);
    try owned.append(a, x);
    var prng = std.Random.DefaultPrng.init(9);
    for (x.slice(u16, r * k)) |*v| v.* = toBf(std.math.copysign(0.01 + prng.random().float(f32) * 2, prng.random().float(f32) - 0.5));
    x.slice(u16, r * k)[20 * k + 64 + 3] = toBf(0x1p20); // tile 1, group 1: past half's range
    const flags = try device.buffer(sq.fitsBytes(k, r), opts);
    try owned.append(a, flags);
    const discard = try device.buffer(sq.fitsBytes(k, r), opts);
    try owned.append(a, discard);
    const prep = try device.buffer(sq.prepBytes(k, r, true), opts);
    try owned.append(a, prep);
    var outs: [3]mtl.Buffer = undefined;
    for (&outs) |*o| {
        o.* = try device.buffer(r * n * 2, opts);
        try owned.append(a, o.*);
    }
    const queue = try device.queue();
    defer queue.deinit();
    for (0..2) |pass| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        if (pass == 0) {
            sq.encode(e, try sq.call(&p, n, k, r, false, false, 0), m, x, 0, outs[0], 0);
            sq.encodePrepHalf(e, &p, k, r, x, 0, flags, 0, prep, 0);
        } else {
            @memset(flags.slice(u32, ((r + 15) / 16) * (k / 64)), sq.unscaled_scale_word);
            sq.encodePrepHalf(e, &p, k, r, x, 0, discard, 0, prep, 0);
        }
        e.barrier();
        sq.encodeHalf(e, ph, m, x, 0, outs[1 + pass], 0, flags, 0, prep, 0);
        e.end();
        cb.commit();
        cb.wait();
        if (pass == 0) {
            const words = flags.slice(u32, ((r + 15) / 16) * (k / 64));
            for (words, 0..) |w, idx| try std.testing.expect((idx == 1 * (k / 64) + 1) == (w == 0));
        }
    }
    try std.testing.expectEqualSlices(u16, outs[0].slice(u16, r * n), outs[1].slice(u16, r * n));
    try std.testing.expect(!std.mem.eql(u16, outs[0].slice(u16, r * n)[20 * n ..][0..n], outs[2].slice(u16, r * n)[20 * n ..][0..n]));
}

test "paired half prepass distinguishes tiny normals from zero on full and partial tiles" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (device.tensorUnits()) return error.SkipZigTest;
    const sq = @import("core").row_projection.simd;
    var p = try sq.Pipelines.load(device);
    defer p.deinit();
    const width = 64;
    const n = 512;
    const r = 65;
    const w = try device.buffer(n * width / 8 * 4, opts);
    defer w.deinit();
    @memset(w.slice(u32, n * width / 8), 1);
    const scales = try device.buffer(n * 2, opts);
    defer scales.deinit();
    @memset(scales.slice(u16, n), toBf(1));
    const biases = try device.buffer(n * 2, opts);
    defer biases.deinit();
    @memset(biases.slice(u16, n), 0);
    const matrix = sq.Matrix{ .w = w, .scales = scales, .biases = biases, .n = n, .k = width };
    const x = try device.buffer(r * width * 2, opts);
    defer x.deinit();
    const flags = try device.buffer(sq.fitsBytes(width, r), opts);
    defer flags.deinit();
    const prep = try device.buffer(sq.prepBytes(width, r, true), opts);
    defer prep.deinit();
    const base = try device.buffer(r * n * 2, opts);
    defer base.deinit();
    const half = try device.buffer(r * n * 2, opts);
    defer half.deinit();
    const call = (try sq.callPairedHalfAt(&p, n, width, r)) orelse return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    for ([_]u16{ 0x0880, 0x8880, 0 }) |bits| {
        for ([_]bool{ false, true }) |tail_only| {
            @memset(x.slice(u16, r * width), if (tail_only) 0 else bits);
            @memset(x.slice(u16, r * width)[64 * width ..], bits);
            @memset(flags.slice(u32, (r + 15) / 16), 0xffffffff);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            sq.encode(e, try sq.call(&p, n, width, r, false, false, 0), matrix, x, 0, base, 0);
            sq.encodePrepHalf(e, &p, width, r, x, 0, flags, 0, prep, 0);
            e.barrier();
            sq.encodeHalf(e, call, matrix, x, 0, half, 0, flags, 0, prep, 0);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailed;
            for (flags.slice(u32, (r + 15) / 16), 0..) |flag, tile| {
                const zero = bits == 0 or (tail_only and tile < 4);
                try std.testing.expectEqual(if (zero) sq.unscaled_scale_word else @as(u32, 0), flag);
            }
            try std.testing.expectEqualSlices(u16, base.slice(u16, r * n), half.slice(u16, r * n));
            for (half.slice(u16, r * n), 0..) |out, i| {
                const want: u16 = if (bits == 0 or (tail_only and i / n < 64)) 0 else if (bits == 0x0880) 0x0a00 else 0x8a00;
                try std.testing.expectEqual(want, out);
            }
        }
    }
}

test "5-bit byte codes give the lane kernel's bits, prompt rows and decoded rows" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    // The byte product runs the tensor op on uint8 codes: chips with tensor units only.
    if (!r.device.tensorUnits()) return error.SkipZigTest;
    const env = @import("sys").env;
    const flag = "TF_Q27_FIVE_BYTES";
    const saved = if ((@import("sys").environment.Process{}).get(flag)) |v| try std.testing.allocator.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = env.setenv(flag, v, 1);
            std.testing.allocator.free(v);
        } else _ = env.unsetenv(flag);
    }
    const t = try synth(r.device, &r.owned, 64, 5, 4);
    // Lane-versus-byte parity needs the flag unset while the lane comparison is prepared.
    _ = env.unsetenv(flag);
    const lanes = try projection.prepare(r.device, std.testing.allocator, &r.owned, &.{t}, 32);
    _ = env.setenv(flag, "1", 1);
    const bytes = try projection.prepare(r.device, std.testing.allocator, &r.owned, &.{t}, 32);
    try std.testing.expect(bytes.bytes and !lanes.bytes); // separately, the enabled flag really selects dispatch
    // Only the lane reference is reordered; production loading must leave byte codes row-major.
    const lane = @import("core").lane_projection;
    const jobs = [_]lane.Order{.{ .w = .{ .buf = lanes.words.buffer, .off = lanes.words.offset }, .n = lanes.n, .k = lanes.k, .bits = lanes.bits }};
    try lane.regOrder(r.device, &jobs);
    try expectPassesEqual(r.device, &r.kern, bytes, lanes);
    try expectPassesEqual(r.device, &r.kern, lanes, bytes);
}

test "q27_stack copies raw bits into an offset strided slice without touching surrounding sentinels" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var r = try Rig.init();
    defer r.deinit();
    const queue = try r.device.queue();
    defer queue.deinit();

    const copy_rows: usize = 19;
    const width: usize = 97;
    const stride: usize = 211;
    const col_off: usize = 37;
    const lead_words: usize = 53;
    const tail_words: usize = 71;
    const dst_words = lead_words + copy_rows * stride + tail_words;

    const src = try r.device.buffer(copy_rows * width * 2, opts);
    defer src.deinit();
    const dst = try r.device.buffer(dst_words * 2, opts);
    defer dst.deinit();

    const special = [_]u16{ 0x0000, 0x8000, 0x0001, 0x7f80, 0xff80, 0x7f81, 0x7fc1, 0x3f80 };
    const src_s = src.slice(u16, copy_rows * width);
    for (src_s, 0..) |*v, i| {
        v.* = if (i < special.len) special[i] else @truncate(0x1357 +% i *% 0x9e37);
    }
    const dst_s = dst.slice(u16, dst_words);
    for (0..lead_words) |i| dst_s[i] = 0xcafe;
    for (0..copy_rows) |row| {
        const base = lead_words + row * stride;
        for (0..col_off) |c| dst_s[base + c] = 0xbeef;
        for (col_off..col_off + width) |c| dst_s[base + c] = 0xdead;
        for (col_off + width..stride) |c| dst_s[base + c] = 0x5a5a;
    }
    for (lead_words + copy_rows * stride..dst_words) |i| dst_s[i] = 0xa5a5;

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    var open = true;
    errdefer if (open) e.end();
    try quant_stack.place(&r.kern, e, .{ .buffer = src, .offset = 0 }, .{ .buffer = dst, .offset = lead_words * 2 }, .{
        .rows = @intCast(copy_rows),
        .width = @intCast(width),
        .stride = @intCast(stride),
        .offset = @intCast(col_off),
    });
    e.end();
    open = false;
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("GPU failed: {s}\n", .{why});
        return error.GpuFailed;
    }

    for (0..lead_words) |i| try std.testing.expectEqual(@as(u16, 0xcafe), dst_s[i]);
    for (0..copy_rows) |row| {
        const base = lead_words + row * stride;
        for (0..col_off) |c| try std.testing.expectEqual(@as(u16, 0xbeef), dst_s[base + c]);
        for (0..width) |c| try std.testing.expectEqual(src_s[row * width + c], dst_s[base + col_off + c]);
        for (col_off + width..stride) |c| try std.testing.expectEqual(@as(u16, 0x5a5a), dst_s[base + c]);
    }
    for (lead_words + copy_rows * stride..dst_words) |i| try std.testing.expectEqual(@as(u16, 0xa5a5), dst_s[i]);
}
