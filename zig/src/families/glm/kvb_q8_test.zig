//! GPU exactness tests for GLM 8/64 kv_b absorb, absorb_nax_8b, unabsorb, and pre-M5 prompt tile height.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const fwd = @import("forward.zig");
const wide = @import("wide.zig");
const prompt = @import("prompt.zig");
const kernels = @import("kernels.zig");

const bf16_round = @import("bf16_round");
const bf16 = bf16_round.bits;
fn f32of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}
fn ref(b: mtl.Buffer) wts.Ref {
    return .{ .buf = b };
}

fn pipeFromSource(device: mtl.Device, raw: []const u8, sym: [:0]const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, raw, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, sym, false);
}

fn compileMm8(device: mtl.Device, a: std.mem.Allocator, force_m3: bool) !affine_mm.Pipes {
    const src = if (!force_m3)
        try affine_mm.source(device, a, .{ .bits = 8, .group = 64, .glm_m3_fast = !device.tensorUnits() })
    else blk: {
        const with_nf = try std.mem.replaceOwned(
            u8,
            a,
            sources.core_affine_mm,
            "#include \"affine_mm_nonfinite.h\"",
            sources.core_affine_nonfinite,
        );
        defer a.free(with_nf);
        const body = try frags.precision.source(a, false, with_nf, sources.nax, false);
        defer a.free(body);
        break :blk try std.fmt.allocPrint(
            a,
            "#define TF_BITS 8\n#define TF_GROUP 64\n#define TF_OUT_T bfloat\n#define TF_GLM_M3_FAST 1\n{s}",
            .{body},
        );
    };
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var pipes: affine_mm.Pipes = undefined;
    var made: usize = 0;
    errdefer for (pipes[0..made]) |p| p.deinit();
    for (affine_mm.names) |n| {
        pipes[made] = try mtl.Pipeline.init(device, lib, n, false);
        made += 1;
    }
    return pipes;
}

fn deinitMm(pipes: *const affine_mm.Pipes) void {
    for (pipes) |p| p.deinit();
}

fn checkAbsorbCase(
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    nax_pipe: mtl.Pipeline,
    H: usize,
) !void {
    const NOPE: usize = 256;
    const LATENT: usize = 512;
    const PER_HEAD: usize = 512;
    const M: usize = 70;
    const QS: usize = H * NOPE + 64;
    const WR = H * PER_HEAD;
    const opts = mtl.ResourceOptions.shared;
    const bufs = [_]mtl.Buffer{
        try device.buffer(WR * LATENT, opts),
        try device.buffer(WR * (LATENT / 64) * 2, opts),
        try device.buffer(WR * (LATENT / 64) * 2, opts),
        try device.buffer(M * QS * 2, opts),
        try device.buffer(M * H * LATENT * 2, opts),
        try device.buffer(M * H * LATENT * 2, opts),
        try device.buffer(3 * H * LATENT * 2, opts),
        try device.buffer(3 * H * NOPE * 2, opts),
    };
    defer for (bufs) |b| b.deinit();
    var prng = std.Random.DefaultPrng.init(0xab08 ^ @as(u64, H));
    const rnd = prng.random();
    const wb = bufs[0].slice(u8, WR * LATENT);
    rnd.bytes(wb);
    const sc = bufs[1].slice(u16, WR * (LATENT / 64));
    const bi = bufs[2].slice(u16, WR * (LATENT / 64));
    for (sc, bi) |*s, *b| {
        s.* = bf16((rnd.float(f32) + 0.5) / 512.0);
        b.* = bf16(-(rnd.float(f32) + 0.5) * 0.25);
    }
    const qp = bufs[3].slice(u16, M * QS);
    for (qp) |*v| v.* = bf16(rnd.float(f32) * 4 - 2);
    const att = bufs[6].slice(u16, 3 * H * LATENT);
    for (att) |*v| v.* = bf16(rnd.float(f32) * 4 - 2);
    const q: wts.Affine = .{
        .w = ref(bufs[0]),
        .s = ref(bufs[1]),
        .b = ref(bufs[2]),
        .n = @intCast(WR),
        .k = LATENT,
        .bits = 8,
        .group = 64,
    };
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    var at_row: u32 = 0;
    while (at_row < M) : (at_row += 16) {
        const chunk = @min(@as(u32, 16), @as(u32, @intCast(M)) - at_row);
        kernels.absorb8(
            k,
            enc,
            q,
            .{ .buf = bufs[3], .off = at_row * QS * 2 },
            .{ .buf = bufs[4], .off = at_row * H * LATENT * 2 },
            @intCast(QS),
            @intCast(H),
            chunk,
            NOPE,
            LATENT,
            PER_HEAD,
        );
    }
    enc.setPipeline(nax_pipe);
    for (bufs[0..4], 0..) |b, i| enc.setBuffer(b, 0, i);
    enc.setBuffer(bufs[5], 0, 4);
    enc.setValue([2]i32{ M, @intCast(QS) }, 5);
    enc.dispatchGroups(mtl.Size.of(LATENT / 64, (M + 63) / 64, H), mtl.Size.of(128, 1, 1));
    if (H == 64) kernels.unabsorb8(k, enc, q, ref(bufs[6]), ref(bufs[7]), @intCast(H), 3, LATENT, NOPE, PER_HEAD, NOPE);
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    const dec_out = bufs[4].slice(u16, M * H * LATENT);
    const nax_out = bufs[5].slice(u16, M * H * LATENT);
    var same: usize = 0;
    var worst: f64 = 0;
    for (dec_out, nax_out) |dv, nv| {
        if (dv == nv) same += 1 else {
            const top = @max(@abs(@as(f64, f32of(dv))), @abs(@as(f64, f32of(nv))));
            worst = @max(worst, @abs(@as(f64, f32of(nv)) - @as(f64, f32of(dv))) / @max(top / 128.0, 1e-4));
        }
    }
    try std.testing.expect(@as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(dec_out.len)) > 0.99);
    try std.testing.expect(worst <= 2.0);
    const rows_chk = [_]usize{ 0, 15, 16, 63, 64, 69 };
    const heads_chk: []const usize = if (H == 64) &.{ 0, 1, 31, 63 } else &.{ 0, 15, 31 };
    for (rows_chk) |r| for (heads_chk) |h| for (0..LATENT) |j| {
        var o: f64 = 0;
        for (0..NOPE) |i| {
            const wrow = h * PER_HEAD + i;
            const g = wrow * (LATENT / 64) + j / 64;
            const w: f64 = @as(f32, f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]));
            o += w * f32of(qp[r * QS + h * NOPE + i]);
        }
        const idx = (r * H + h) * LATENT + j;
        const allow = @max(@abs(o) / 128.0, 1e-4);
        try std.testing.expect(@abs(@as(f64, f32of(dec_out[idx])) - o) <= allow);
        try std.testing.expect(@abs(@as(f64, f32of(nax_out[idx])) - o) <= allow);
    };
    if (H == 64) {
        const vals_out = bufs[7].slice(u16, 3 * H * NOPE);
        for (0..3) |r| for (heads_chk) |h| for (0..NOPE) |i| {
            var o: f64 = 0;
            const wrow = h * PER_HEAD + NOPE + i;
            for (0..LATENT) |j| {
                const g = wrow * (LATENT / 64) + j / 64;
                const w: f64 = @as(f32, f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]));
                o += w * f32of(att[(r * H + h) * LATENT + j]);
            }
            try std.testing.expect(@abs(@as(f64, f32of(vals_out[(r * H + h) * NOPE + i])) - o) <= @max(@abs(o) / 128.0, 1e-4));
        };
    }
}

fn checkExactPromptAndDecode(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    nax_pipe: mtl.Pipeline,
    H: usize,
    M_abs: usize,
    M_unabs: usize,
) !void {
    const NOPE: usize = 256;
    const LATENT: usize = 512;
    const VDIM: usize = 256;
    const PER_HEAD: usize = NOPE + VDIM;
    const QS: usize = H * NOPE + 64;
    const WR = H * PER_HEAD;
    const opts = mtl.ResourceOptions.shared;
    const bufs = [_]mtl.Buffer{
        try device.buffer(WR * LATENT, opts),
        try device.buffer(WR * (LATENT / 64) * 2, opts),
        try device.buffer(WR * (LATENT / 64) * 2, opts),
        try device.buffer(M_abs * QS * 2, opts),
        try device.buffer(M_abs * H * LATENT * 2, opts),
        try device.buffer(M_abs * H * LATENT * 2, opts),
        try device.buffer(M_unabs * H * LATENT * 2, opts),
        try device.buffer((M_unabs + 1) * H * VDIM * 2, opts),
        try device.buffer((M_unabs + 1) * H * VDIM * 2, opts),
        try device.buffer(M_unabs * H * (LATENT / 64) * 4, opts),
    };
    defer for (bufs) |b| b.deinit();
    const wb = bufs[0].slice(u8, WR * LATENT);
    const sc = bufs[1].slice(u16, WR * (LATENT / 64));
    const bi = bufs[2].slice(u16, WR * (LATENT / 64));
    // Exact dyadic BF16 operands with full 0..255 codes so every accumulation order gives unique bits.
    for (wb, 0..) |*q, idx| q.* = @intCast((idx * 17 + idx / LATENT * 31) & 0xff);
    for (sc, bi, 0..) |*s, *b, idx| {
        s.* = bf16(@as(f32, @floatFromInt(1 + (idx % 5))) * 0x1p-10);
        b.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 3 + 1) % 9)) - 4)) * 0x1p-4);
    }
    const qp = bufs[3].slice(u16, M_abs * QS);
    for (qp, 0..) |*v, idx| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 5 + 2) % 7)) - 3)) * 0x1p-3);
    const att = bufs[6].slice(u16, M_unabs * H * LATENT);
    for (att, 0..) |*v, idx| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 1) % 7)) - 3)) * 0x1p-3);
    @memset(bufs[7].slice(u16, (M_unabs + 1) * H * VDIM), 0x7fc0);
    @memset(bufs[8].slice(u16, (M_unabs + 1) * H * VDIM), 0x7fc0);

    var c_cfg: cfg.Config = .{};
    c_cfg.mla_heads = @intCast(H);
    c_cfg.kv_lora = LATENT;
    c_cfg.nope = NOPE;
    c_cfg.v_dim = VDIM;
    const q: wts.Affine = .{
        .w = ref(bufs[0]),
        .s = ref(bufs[1]),
        .b = ref(bufs[2]),
        .n = @intCast(WR),
        .k = LATENT,
        .bits = 8,
        .group = 64,
    };
    const mla_w: wts.Mla = .{
        .x_proj = q,
        .qr_proj = q,
        .kv_b = q,
        .o_proj = q,
        .q_norm = ref(bufs[0]),
        .kv_norm = ref(bufs[0]),
        .k_norm_w = ref(bufs[0]),
        .k_norm_b = ref(bufs[0]),
        .ape = ref(bufs[0]),
        .igate = ref(bufs[0]),
    };
    var dummy_state: @import("state.zig").State = undefined;
    var dummy_scratch: @import("state.zig").Scratch = undefined;
    var pr: prompt.Prompt = undefined;
    pr.mm = k;
    pr.att = ref(bufs[6]);
    pr.sums = ref(bufs[9]);
    pr.vals = ref(bufs[8]);
    const ctx: fwd.Ctx = .{ .k = k, .c = &c_cfg, .w = undefined, .s = &dummy_state, .sc = &dummy_scratch };

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    var at_row: u32 = 0;
    while (at_row < M_abs) : (at_row += 16) {
        const chunk = @min(@as(u32, 16), @as(u32, @intCast(M_abs)) - at_row);
        kernels.absorb8(
            k,
            enc,
            q,
            .{ .buf = bufs[3], .off = at_row * QS * 2 },
            .{ .buf = bufs[4], .off = at_row * H * LATENT * 2 },
            @intCast(QS),
            @intCast(H),
            chunk,
            NOPE,
            LATENT,
            PER_HEAD,
        );
    }
    enc.setPipeline(nax_pipe);
    for (bufs[0..4], 0..) |b, i| enc.setBuffer(b, 0, i);
    enc.setBuffer(bufs[5], 0, 4);
    enc.setValue([2]i32{ @intCast(M_abs), @intCast(QS) }, 5);
    enc.dispatchGroups(mtl.Size.of(LATENT / 64, (M_abs + 63) / 64, H), mtl.Size.of(128, 1, 1));
    var u_row: u32 = 0;
    while (u_row < M_unabs) : (u_row += 16) {
        const chunk = @min(@as(u32, 16), @as(u32, @intCast(M_unabs)) - u_row);
        kernels.unabsorb8(
            k,
            enc,
            q,
            .{ .buf = bufs[6], .off = @as(usize, u_row) * H * LATENT * 2 },
            .{ .buf = bufs[7], .off = @as(usize, u_row) * H * VDIM * 2 },
            @intCast(H),
            chunk,
            LATENT,
            VDIM,
            PER_HEAD,
            NOPE,
        );
    }
    prompt.unabsorb(&pr, &ctx, enc, &mla_w, @intCast(M_unabs));
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);

    const w_head = try a.alloc(f32, @max(NOPE * LATENT, VDIM * LATENT));
    defer a.free(w_head);
    const dec_abs = bufs[4].slice(u16, M_abs * H * LATENT);
    const nax_abs = bufs[5].slice(u16, M_abs * H * LATENT);
    for (0..H) |h| {
        for (0..NOPE) |i| {
            const wrow = h * PER_HEAD + i;
            for (0..LATENT) |j| {
                const g = wrow * (LATENT / 64) + j / 64;
                w_head[i * LATENT + j] = f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]);
            }
        }
        for (0..M_abs) |r| {
            const x_row = qp[r * QS + h * NOPE ..][0..NOPE];
            for (0..LATENT) |j| {
                var o: f64 = 0;
                for (0..NOPE) |i| o += w_head[i * LATENT + j] * f32of(x_row[i]);
                const want = bf16(@floatCast(o));
                const idx = (r * H + h) * LATENT + j;
                try std.testing.expectEqual(want, dec_abs[idx]);
                try std.testing.expectEqual(want, nax_abs[idx]);
            }
        }
    }

    const dec_unabs = bufs[7].slice(u16, (M_unabs + 1) * H * VDIM);
    const pr_unabs = bufs[8].slice(u16, (M_unabs + 1) * H * VDIM);
    for (0..H) |h| {
        for (0..VDIM) |i| {
            const wrow = h * PER_HEAD + NOPE + i;
            for (0..LATENT) |j| {
                const g = wrow * (LATENT / 64) + j / 64;
                w_head[i * LATENT + j] = f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]);
            }
        }
        for (0..M_unabs) |r| {
            const a_row = att[(r * H + h) * LATENT ..][0..LATENT];
            for (0..VDIM) |i| {
                var o: f64 = 0;
                for (0..LATENT) |j| o += w_head[i * LATENT + j] * f32of(a_row[j]);
                const want = bf16(@floatCast(o));
                const idx = (r * H + h) * VDIM + i;
                try std.testing.expectEqual(want, dec_unabs[idx]);
                try std.testing.expectEqual(want, pr_unabs[idx]);
            }
        }
    }
    for (pr_unabs[M_unabs * H * VDIM ..]) |sentinel| try std.testing.expectEqual(@as(u16, 0x7fc0), sentinel);
}

test "8/64 intact kv_b absorb_nax_8b (TP1/TP2), absorb8, and unabsorb8 match attn_check bounds" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var k: kernels.Kernels = undefined;
    k.absorb_8b = try pipeFromSource(device, sources.glm_kvb_q8, "glm_absorb_8b");
    defer k.absorb_8b.deinit();
    k.unabsorb_8b = try pipeFromSource(device, sources.glm_kvb_q8, "glm_unabsorb_8b");
    defer k.unabsorb_8b.deinit();
    const raw1 = try std.mem.concat(a, u8, &.{ "#define GLM_KV_BITS 8\n", sources.glm_absorb_nax });
    defer a.free(raw1);
    const src1 = try frags.source(device, a, raw1);
    defer a.free(src1);
    const nax1 = try pipeFromSource(device, src1, "glm_absorb_nax");
    defer nax1.deinit();
    const raw2 = try std.mem.concat(a, u8, &.{ "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n", sources.glm_absorb_nax });
    defer a.free(raw2);
    const src2 = try frags.source(device, a, raw2);
    defer a.free(src2);
    const nax2 = try pipeFromSource(device, src2, "glm_absorb_nax");
    defer nax2.deinit();
    try checkAbsorbCase(device, queue, &k, nax1, 64);
    try checkAbsorbCase(device, queue, &k, nax2, 32);
}

test "8/64 intact kv_b prompt/decode paths match pinned serial bits, including pre-M5 33-row unabsorb" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var k: kernels.Kernels = undefined;
    k.m3_fast = !device.tensorUnits();
    k.absorb_8b = try pipeFromSource(device, sources.glm_kvb_q8, "glm_absorb_8b");
    defer k.absorb_8b.deinit();
    k.unabsorb_8b = try pipeFromSource(device, sources.glm_kvb_q8, "glm_unabsorb_8b");
    defer k.unabsorb_8b.deinit();
    const mm_native = try compileMm8(device, a, false);
    defer deinitMm(&mm_native);
    const mm_m3 = try compileMm8(device, a, true);
    defer deinitMm(&mm_m3);

    const raw1 = try std.mem.concat(a, u8, &.{ "#define GLM_KV_BITS 8\n", sources.glm_absorb_nax });
    defer a.free(raw1);
    const src1 = try frags.source(device, a, raw1);
    defer a.free(src1);
    const nax1 = try pipeFromSource(device, src1, "glm_absorb_nax");
    defer nax1.deinit();
    const raw2 = try std.mem.concat(a, u8, &.{ "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n", sources.glm_absorb_nax });
    defer a.free(raw2);
    const src2 = try frags.source(device, a, raw2);
    defer a.free(src2);
    const nax2 = try pipeFromSource(device, src2, "glm_absorb_nax");
    defer nax2.deinit();

    var wp_native: wide.Pipes = undefined;
    wp_native.mm8 = mm_native;
    wp_native.mm_bm = if (device.tensorUnits()) 64 else 32;
    k.wide = wp_native;
    try checkExactPromptAndDecode(a, device, queue, &k, nax1, 64, 70, 65);
    try checkExactPromptAndDecode(a, device, queue, &k, nax2, 32, 70, 33);

    // Pre-M5 mm8 (TF_GLM_M3_FAST + TF_SIMD_FRAGS) uses 32-row tiles; a 33-row prompt must compute row 32.
    var wp_m3: wide.Pipes = undefined;
    wp_m3.mm8 = mm_m3;
    wp_m3.mm_bm = 32;
    k.wide = wp_m3;
    k.m3_fast = true;
    try checkExactPromptAndDecode(a, device, queue, &k, nax1, 64, 33, 33);
}
