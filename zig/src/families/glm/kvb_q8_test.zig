//! GPU tests for GLM 8/64 kv_b decode (FP32 simd_sum) and prompt (BF16-part fragment) paths vs FP64 serial oracles.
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
const kvb_q8 = @import("kvb_q8.zig");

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

/// Named FP64 serial oracle for kv_b absorb using exact affine dequant w = f32(s) * q + f32(b).
fn serialAbsorbOracle(
    w_head: []f32,
    wb: []const u8,
    sc: []const u16,
    bi: []const u16,
    qp: []const u16,
    out: []f64,
    H: usize,
    M: usize,
    QS: usize,
    NOPE: usize,
    LATENT: usize,
    PER_HEAD: usize,
) void {
    const ng = LATENT / 64;
    for (0..H) |h| {
        for (0..NOPE) |i| {
            const wrow = h * PER_HEAD + i;
            for (0..LATENT) |j| {
                const g = wrow * ng + j / 64;
                w_head[i * LATENT + j] = f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]);
            }
        }
        for (0..M) |r| {
            const acc = out[(r * H + h) * LATENT ..][0..LATENT];
            @memset(acc, 0);
            const x_row = qp[r * QS + h * NOPE ..][0..NOPE];
            for (0..NOPE) |i| {
                const xv: f64 = f32of(x_row[i]);
                const w_row = w_head[i * LATENT ..][0..LATENT];
                for (0..LATENT) |j| acc[j] += @as(f64, w_row[j]) * xv;
            }
        }
    }
}

/// Named FP64 serial oracle for kv_b unabsorb using exact affine dequant w = f32(s) * q + f32(b).
fn serialUnabsorbOracle(
    w_head: []f32,
    wb: []const u8,
    sc: []const u16,
    bi: []const u16,
    att: []const u16,
    out: []f64,
    H: usize,
    M: usize,
    LATENT: usize,
    VDIM: usize,
    PER_HEAD: usize,
    ROW_OFF: usize,
) void {
    const ng = LATENT / 64;
    for (0..H) |h| {
        for (0..VDIM) |i| {
            const wrow = h * PER_HEAD + ROW_OFF + i;
            for (0..LATENT) |j| {
                const g = wrow * ng + j / 64;
                w_head[i * LATENT + j] = f32of(sc[g]) * @as(f32, @floatFromInt(wb[wrow * LATENT + j])) + f32of(bi[g]);
            }
        }
        for (0..M) |r| {
            const a_row = att[(r * H + h) * LATENT ..][0..LATENT];
            const dst = out[(r * H + h) * VDIM ..][0..VDIM];
            for (0..VDIM) |i| {
                var o: f64 = 0;
                const w_row = w_head[i * LATENT ..][0..LATENT];
                for (0..LATENT) |j| o += @as(f64, w_row[j]) * @as(f64, f32of(a_row[j]));
                dst[i] = o;
            }
        }
    }
}

fn expectOracleBound(actual: []const u16, oracle: []const f64, rel_div: f64, abs_floor: f64) !void {
    try std.testing.expectEqual(oracle.len, actual.len);
    for (actual, oracle) |got, want| {
        const err = @abs(@as(f64, f32of(got)) - want);
        const allow = @max(@abs(want) / rel_div, abs_floor);
        try std.testing.expect(err <= allow);
    }
}

fn expectOracleBits(actual: []const u16, oracle: []const f64) !void {
    try std.testing.expectEqual(oracle.len, actual.len);
    for (actual, oracle) |got, want| try std.testing.expectEqual(bf16(@floatCast(want)), got);
}

fn runCase(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    nax_pipe: mtl.Pipeline,
    H: usize,
    M_abs: usize,
    M_unabs: usize,
    dyadic: bool,
    seed: u64,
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
    const qp = bufs[3].slice(u16, M_abs * QS);
    const att = bufs[6].slice(u16, M_unabs * H * LATENT);
    if (dyadic) {
        // Exact dyadic BF16 operands with full 0..255 codes so every accumulation order gives unique bits.
        for (wb, 0..) |*q, idx| q.* = @intCast((idx * 17 + idx / LATENT * 31) & 0xff);
        for (sc, bi, 0..) |*s, *b, idx| {
            s.* = bf16(@as(f32, @floatFromInt(1 + (idx % 5))) * 0x1p-10);
            b.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 3 + 1) % 9)) - 4)) * 0x1p-4);
        }
        for (qp, 0..) |*v, idx| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 5 + 2) % 7)) - 3)) * 0x1p-3);
        for (att, 0..) |*v, idx| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + 1) % 7)) - 3)) * 0x1p-3);
    } else {
        var prng = std.Random.DefaultPrng.init(seed ^ @as(u64, H));
        const rnd = prng.random();
        rnd.bytes(wb);
        for (sc, bi) |*s, *b| {
            s.* = bf16((rnd.float(f32) + 0.5) / 512.0);
            b.* = bf16(-(rnd.float(f32) + 0.5) * 0.25);
        }
        for (qp) |*v| v.* = bf16(rnd.float(f32) * 4 - 2);
        for (att) |*v| v.* = bf16(rnd.float(f32) * 4 - 2);
    }
    @memset(bufs[4].slice(u16, M_abs * H * LATENT), 0x7fc0);
    @memset(bufs[5].slice(u16, M_abs * H * LATENT), 0x7fc0);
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
        kvb_q8.absorb8(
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
        kvb_q8.unabsorb8(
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
    const abs_oracle = try a.alloc(f64, M_abs * H * LATENT);
    defer a.free(abs_oracle);
    serialAbsorbOracle(w_head, wb, sc, bi, qp, abs_oracle, H, M_abs, QS, NOPE, LATENT, PER_HEAD);
    const dec_abs = bufs[4].slice(u16, M_abs * H * LATENT);
    const nax_abs = bufs[5].slice(u16, M_abs * H * LATENT);
    if (dyadic) {
        try expectOracleBits(dec_abs, abs_oracle);
        try expectOracleBits(nax_abs, abs_oracle);
    } else {
        try expectOracleBound(dec_abs, abs_oracle, 250.0, 6e-5);
        try expectOracleBound(nax_abs, abs_oracle, 250.0, 6e-5);
    }

    const unabs_oracle = try a.alloc(f64, M_unabs * H * VDIM);
    defer a.free(unabs_oracle);
    serialUnabsorbOracle(w_head, wb, sc, bi, att, unabs_oracle, H, M_unabs, LATENT, VDIM, PER_HEAD, NOPE);
    const dec_unabs = bufs[7].slice(u16, (M_unabs + 1) * H * VDIM);
    const pr_unabs = bufs[8].slice(u16, (M_unabs + 1) * H * VDIM);
    if (dyadic) {
        try expectOracleBits(dec_unabs[0 .. M_unabs * H * VDIM], unabs_oracle);
        try expectOracleBits(pr_unabs[0 .. M_unabs * H * VDIM], unabs_oracle);
    } else {
        try expectOracleBound(dec_unabs[0 .. M_unabs * H * VDIM], unabs_oracle, 250.0, 6e-5);
        try expectOracleBound(pr_unabs[0 .. M_unabs * H * VDIM], unabs_oracle, 250.0, 6e-5);
    }
    for (dec_unabs[M_unabs * H * VDIM ..]) |sentinel| try std.testing.expectEqual(@as(u16, 0x7fc0), sentinel);
    for (pr_unabs[M_unabs * H * VDIM ..]) |sentinel| try std.testing.expectEqual(@as(u16, 0x7fc0), sentinel);
}

fn buildNaxPipe(a: std.mem.Allocator, device: mtl.Device, prefix: []const u8, force_m3: bool) !mtl.Pipeline {
    const m3_def: []const u8 = if (force_m3) "#define TF_GLM_M3_FAST 1\n" else "";
    const raw = try std.mem.concat(a, u8, &.{ m3_def, prefix, sources.glm_absorb_nax });
    defer a.free(raw);
    const src = if (force_m3)
        try frags.precision.source(a, false, raw, sources.nax, false)
    else
        try frags.source(device, a, raw);
    defer a.free(src);
    return pipeFromSource(device, src, "glm_absorb_nax");
}

test "8/64 intact kv_b non-dyadic decode and prompt paths match FP64 serial oracles on native and pre-M5 tiles" {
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
    const nax1 = try buildNaxPipe(a, device, "#define GLM_KV_BITS 8\n", false);
    defer nax1.deinit();
    const nax2 = try buildNaxPipe(a, device, "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n", false);
    defer nax2.deinit();
    const nax1_m3 = try buildNaxPipe(a, device, "#define GLM_KV_BITS 8\n", true);
    defer nax1_m3.deinit();
    const nax2_m3 = try buildNaxPipe(a, device, "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n", true);
    defer nax2_m3.deinit();

    var wp_native: wide.Pipes = undefined;
    wp_native.mm8 = mm_native;
    wp_native.mm_bm = if (device.tensorUnits()) 64 else 32;
    k.wide = wp_native;
    try runCase(a, device, queue, &k, nax1, 64, 70, 65, false, 0xab08);
    try runCase(a, device, queue, &k, nax2, 32, 70, 33, false, 0xab08);

    // Pre-M5 mm8 (TF_GLM_M3_FAST + TF_SIMD_FRAGS) uses 32-row tiles; a 33-row prompt must compute row 32.
    var wp_m3: wide.Pipes = undefined;
    wp_m3.mm8 = mm_m3;
    wp_m3.mm_bm = 32;
    k.wide = wp_m3;
    k.m3_fast = true;
    try runCase(a, device, queue, &k, nax1_m3, 64, 33, 33, false, 0xcd08);
    try runCase(a, device, queue, &k, nax2_m3, 32, 33, 33, false, 0xcd08);
}

test "8/64 intact kv_b dyadic prompt/decode paths match pinned serial bits, including pre-M5 33-row unabsorb" {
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
    const nax1 = try buildNaxPipe(a, device, "#define GLM_KV_BITS 8\n", false);
    defer nax1.deinit();
    const nax2 = try buildNaxPipe(a, device, "#define GLM_HEADS 32\n#define GLM_KV_BITS 8\n", false);
    defer nax2.deinit();
    const nax1_m3 = try buildNaxPipe(a, device, "#define GLM_KV_BITS 8\n", true);
    defer nax1_m3.deinit();

    var wp_native: wide.Pipes = undefined;
    wp_native.mm8 = mm_native;
    wp_native.mm_bm = if (device.tensorUnits()) 64 else 32;
    k.wide = wp_native;
    try runCase(a, device, queue, &k, nax1, 64, 70, 65, true, 0);
    try runCase(a, device, queue, &k, nax2, 32, 70, 33, true, 0);

    var wp_m3: wide.Pipes = undefined;
    wp_m3.mm8 = mm_m3;
    wp_m3.mm_bm = 32;
    k.wide = wp_m3;
    k.m3_fast = true;
    try runCase(a, device, queue, &k, nax1_m3, 64, 33, 33, true, 0);
}
