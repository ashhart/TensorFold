//! Opt-in load-time Block-64 Random Hadamard Transform (RHT) + NVFP4 dense & HC quantization (Thor Stage 4A).
//! Production flags (all default OFF = 0; --exact and --mxfp8 stay 100% bit-identical when unset):
//!   - TF_THOR_DENSE_RHT4=1     -> quantize decoder linear_attn + mlp.shared_expert to RHT-NVFP4 (0.5625 B/p)
//!   - TF_THOR_HC_RHT4=1        -> quantize decoder hyper-connections (inject=true; never final mixer) to RHT-NVFP4
//!   - TF_THOR_SELF_ATTN_RHT4=1 -> opt-in also quantize 10L self_attn (default OFF per Step 4A.0 G-B winner)
//!   - TF_THOR_MTP_RHT4=1       -> opt-in also quantize MTP draft dense/HC projections (default OFF)
//!   - TF_THOR_RHT4_MSE=N       -> discrete E4M3 MSE scale search steps (default 4 per Step 4A.0 G-B winner)
//! Also retains Step 4A.0 simulation harness (`TF_THOR_RHT4_SIM`, default OFF) for reproducibility.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_projection.zig");
const mtp_exp = @import("cuda_bf16_mtp_experts.zig");
const f32ToE2m1 = mtp_exp.f32ToE2m1;
const f32ToE4m3 = mtp_exp.f32ToE4m3;

pub const block_size: usize = 64;
pub const default_mse_steps: usize = 4;

pub const e2m1_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

var logged_dense = std.atomic.Value(bool).init(false);
var logged_hc = std.atomic.Value(bool).init(false);
var logged_sim = std.atomic.Value(bool).init(false);

fn flag(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn denseEnabled() bool {
    return flag("TF_THOR_DENSE_RHT4");
}

pub fn hcEnabled() bool {
    return flag("TF_THOR_HC_RHT4");
}

pub fn selfAttnEnabled() bool {
    return flag("TF_THOR_SELF_ATTN_RHT4");
}

pub fn mtpRht4Enabled() bool {
    return denseEnabled() and flag("TF_THOR_MTP_RHT4");
}

pub fn mseSteps() usize {
    const raw = std.c.getenv("TF_THOR_RHT4_MSE") orelse return default_mse_steps;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch default_mse_steps;
}

pub fn isMtp(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mtp.") != null;
}

pub fn isDenseTarget(name: []const u8) bool {
    if (std.mem.indexOf(u8, name, ".linear_attn") != null) return true;
    if (std.mem.indexOf(u8, name, ".mlp.shared_expert") != null) return true;
    if (selfAttnEnabled() and std.mem.indexOf(u8, name, ".self_attn") != null) return true;
    return false;
}

pub fn isMtpDenseTarget(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mtp.fc_embedding") != null or
        std.mem.indexOf(u8, name, ".mtp.fc_hidden") != null;
}

pub fn isHcTargetName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "_hyper_connection.input_mix_weight_") != null or
        std.mem.indexOf(u8, name, "_hyper_connection.block_inject_weight") != null;
}

/// Whether dense projection `prefix` should be packed as RHT-NVFP4 on load.
pub fn shouldQuantizeDense(prefix: []const u8) bool {
    if (!denseEnabled()) return false;
    if (isMtp(prefix)) {
        if (!mtpRht4Enabled()) return false;
        return isDenseTarget(prefix) or isMtpDenseTarget(prefix);
    }
    return isDenseTarget(prefix);
}

/// Whether HC projection `prefix` (`inject == true` excludes final hyper_connection_mixer) should be packed as RHT-NVFP4.
pub fn shouldQuantizeHc(prefix: []const u8, inject: bool) bool {
    if (!inject or !hcEnabled()) return false;
    if (isMtp(prefix) and !mtpRht4Enabled()) return false;
    return true;
}

/// Memory estimator helper for raw checkpoint tensor names.
pub fn shouldQuantizeTensorName(name: []const u8) bool {
    if (isMtp(name) and !mtpRht4Enabled()) return false;
    return (denseEnabled() and (isDenseTarget(name) or (mtpRht4Enabled() and isMtpDenseTarget(name)))) or
        (hcEnabled() and isHcTargetName(name));
}

/// Deterministic 32-bit Rademacher sign mask (bit-exact to common/rht4.cuh `tf_rht4::sign_mask32`).
pub fn rhtSignMask32(blk: u32) u32 {
    var z: u32 = blk *% 0x9e3779b9 +% 0x85ebca6b;
    z ^= z >> 16;
    z *%= 0x85ebca6b;
    z ^= z >> 13;
    return z;
}

inline fn signAt(block: usize, blk_idx: usize, j: usize) f32 {
    const mask: u32 = if (block == 64)
        rhtSignMask32(@intCast(blk_idx * 2 + (j >> 5)))
    else
        rhtSignMask32(@intCast(blk_idx));
    const bit: u5 = @intCast(j & 31);
    return if (((mask >> bit) & 1) != 0) -1.0 else 1.0;
}

fn fwhtInPlace(v: []f32) void {
    const n = v.len;
    if (n <= 1) return;
    var len: usize = 1;
    while (len < n) : (len *= 2) {
        var i: usize = 0;
        while (i < n) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const inv_sqrt: f32 = switch (n) {
        16 => 0.25,
        32 => 0.17677669529663689,
        64 => 0.125,
        else => 1.0 / @sqrt(@as(f32, @floatFromInt(n))),
    };
    for (v) |*x| x.* *= inv_sqrt;
}

/// Forward RHT: T(v) = (1/sqrt(B)) H_B (v * s)
pub fn forwardRht(v: []f32, block: usize) void {
    if (block <= 1) return;
    std.debug.assert(v.len % block == 0);
    const nb = v.len / block;
    for (0..nb) |b| {
        const sl = v[b * block ..][0..block];
        for (0..block) |j| sl[j] *= signAt(block, b, j);
        fwhtInPlace(sl);
    }
}

/// Inverse RHT: T^{-1}(y) = ((1/sqrt(B)) H_B y) * s
pub fn inverseRht(v: []f32, block: usize) void {
    if (block <= 1) return;
    std.debug.assert(v.len % block == 0);
    const nb = v.len / block;
    for (0..nb) |b| {
        const sl = v[b * block ..][0..block];
        fwhtInPlace(sl);
        for (0..block) |j| sl[j] *= signAt(block, b, j);
    }
}

inline fn e4m3ToF32(c: u8) f32 {
    return @floatCast(core.quant.fp8.e4m3(c));
}

fn bf16ToF32(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
}

/// Quantize one 16-element group in the rotated basis into 8 packed E2M1 bytes + 1 E4M3 scale byte.
fn quantGroup16(sl: []const f32, global: f32, mse_steps: usize, dst_codes: []u8) u8 {
    std.debug.assert(sl.len == 16 and dst_codes.len == 8);
    var gmax: f32 = 0;
    for (sl) |v| {
        const a = @abs(v);
        if (a > gmax) gmax = a;
    }
    if (gmax == 0 or global == 0 or !std.math.isFinite(gmax)) {
        @memset(dst_codes, 0);
        return 0;
    }
    const e0 = f32ToE4m3(gmax / (6.0 * global));
    var best_e: u8 = e0;
    if (mse_steps > 0 and e0 > 1) {
        var best_err: f32 = std.math.inf(f32);
        const max_d = @min(mse_steps, @as(usize, e0 - 1));
        for (0..max_d + 1) |d| {
            const cand_e: u8 = e0 - @as(u8, @intCast(d));
            const eff = e4m3ToF32(cand_e) * global;
            if (eff == 0) continue;
            const inv = 1.0 / eff;
            var err: f32 = 0;
            for (sl) |v| {
                const q = e2m1_lut[f32ToE2m1(v * inv)] * eff;
                const diff = v - q;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_e = cand_e;
            }
        }
    }
    const eff = e4m3ToF32(best_e) * global;
    const inv: f32 = if (eff > 0) 1.0 / eff else 0.0;
    for (0..8) |j| {
        const lo = f32ToE2m1(sl[2 * j] * inv);
        const hi = f32ToE2m1(sl[2 * j + 1] * inv);
        dst_codes[j] = (lo & 0xF) | ((hi & 0xF) << 4);
    }
    return best_e;
}

const QuantWork = struct {
    src: []const u8,
    codes: []u8,
    scales: []u8,
    row_scales: []f32,
    k: usize,
    r0: usize,
    r1: usize,
    mse: usize,

    fn run(w: *const QuantWork) void {
        var row_buf: [8192]f32 = undefined;
        std.debug.assert(w.k <= row_buf.len and w.k % block_size == 0);
        const row = row_buf[0..w.k];
        const kg16 = w.k / 16;
        const k2 = w.k / 2;
        for (w.r0..w.r1) |r| {
            const src_row = w.src[r * w.k * 2 ..][0 .. w.k * 2];
            for (0..w.k) |c| row[c] = bf16ToF32(src_row, c);
            forwardRht(row, block_size);
            var rmax: f32 = 0;
            for (row) |v| {
                const a = @abs(v);
                if (a > rmax) rmax = a;
            }
            const g: f32 = if (rmax > 0 and std.math.isFinite(rmax)) rmax / (448.0 * 6.0) else 1.0;
            w.row_scales[r] = g;
            const dst_c = w.codes[r * k2 ..][0..k2];
            const dst_s = w.scales[r * kg16 ..][0..kg16];
            for (0..kg16) |grp| {
                dst_s[grp] = quantGroup16(row[grp * 16 ..][0..16], g, w.mse, dst_c[grp * 8 ..][0..8]);
            }
        }
    }
};

/// Multi-threaded Block-64 RHT + NVFP4 (per-row global scale, E4M3 gs=16, MSE search) quantization.
pub fn quantizeMatrix(src_bf16: []const u8, n: usize, k: usize, codes: []u8, scales: []u8, row_scales: []f32, mse: usize) void {
    std.debug.assert(k % block_size == 0 and src_bf16.len == n * k * 2 and codes.len == n * (k / 2) and scales.len == n * (k / 16) and row_scales.len >= n);
    @memset(row_scales[n..], 0.0);
    const n_threads: usize = if (n * k >= 65_536) @min(@as(usize, 12), n) else 1;
    if (n_threads <= 1) {
        const w: QuantWork = .{ .src = src_bf16, .codes = codes, .scales = scales, .row_scales = row_scales, .k = k, .r0 = 0, .r1 = n, .mse = mse };
        w.run();
        return;
    }
    const per = (n + n_threads - 1) / n_threads;
    var works: [12]QuantWork = undefined;
    var handles: [12]?std.Thread = @splat(null);
    for (0..n_threads) |ti| {
        const r0 = @min(n, ti * per);
        const r1 = @min(n, (ti + 1) * per);
        works[ti] = .{ .src = src_bf16, .codes = codes, .scales = scales, .row_scales = row_scales, .k = k, .r0 = r0, .r1 = r1, .mse = mse };
        handles[ti] = if (r0 < r1) (std.Thread.spawn(.{}, QuantWork.run, .{&works[ti]}) catch blk: {
            works[ti].run();
            break :blk null;
        }) else null;
    }
    for (handles[0..n_threads]) |h| if (h) |th| th.join();
}

const PackWork = struct {
    codes: []const u8,
    scales: []const u8,
    out_words: []u32,
    out_scales: []u8,
    n: usize,
    k: usize,
    t0: usize,
    t1: usize,

    fn run(w: *const PackWork) void {
        const kg = w.k / 64;
        const k2 = w.k / 2;
        const kg16 = w.k / 16;
        const offs = [8]usize{ 0, 8, 16, 24, 1, 9, 17, 25 };
        for (w.t0..w.t1) |t| {
            for (0..kg) |g| {
                const tg = t * kg + g;
                const w_base = tg * 512;
                for (0..8) |j| {
                    for (0..32) |lane| {
                        const row = t * 64 + j * 8 + (lane >> 2);
                        const base_in = g * 64 + 2 * (lane & 3);
                        for (0..2) |v| {
                            var word: u32 = 0;
                            if (row < w.n) {
                                const row_bytes = w.codes[row * k2 ..][0..k2];
                                inline for (offs, 0..) |off, p| {
                                    const input = base_in + 32 * v + off;
                                    const byte = row_bytes[input >> 1];
                                    const nib: u32 = if ((input & 1) == 0) byte & 0xF else byte >> 4;
                                    word |= nib << @intCast(4 * p);
                                }
                            }
                            w.out_words[w_base + (j * 32 + lane) * 2 + v] = word;
                        }
                    }
                }
                const s_base = tg * 64 * 4;
                for (0..64) |c| {
                    const row = t * 64 + c;
                    for (0..4) |q| {
                        w.out_scales[s_base + c * 4 + q] = if (row < w.n) w.scales[row * kg16 + g * 4 + q] else 0;
                    }
                }
            }
        }
    }
};

/// Multi-threaded packer producing output 100% bit-identical to cuda.nvfp4.packWords + cuda.nvfp4.packScales.
pub fn packTilesMt(out_words: []u32, out_scales: []u8, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
    const npad = cuda.nvfp4.padded(n);
    const nt = npad / 64;
    const kg = k / 64;
    std.debug.assert(out_words.len == nt * kg * 512 and out_scales.len == npad * (k / 16));
    const n_threads: usize = if (npad * k >= 262_144) @min(@as(usize, 12), nt) else 1;
    if (n_threads <= 1) {
        const pw: PackWork = .{ .codes = codes, .scales = scales, .out_words = out_words, .out_scales = out_scales, .n = n, .k = k, .t0 = 0, .t1 = nt };
        pw.run();
        return;
    }
    const per = (nt + n_threads - 1) / n_threads;
    var works: [12]PackWork = undefined;
    var handles: [12]?std.Thread = @splat(null);
    for (0..n_threads) |ti| {
        const t0 = @min(nt, ti * per);
        const t1 = @min(nt, (ti + 1) * per);
        works[ti] = .{ .codes = codes, .scales = scales, .out_words = out_words, .out_scales = out_scales, .n = n, .k = k, .t0 = t0, .t1 = t1 };
        handles[ti] = if (t0 < t1) (std.Thread.spawn(.{}, PackWork.run, .{&works[ti]}) catch blk: {
            works[ti].run();
            break :blk null;
        }) else null;
    }
    for (handles[0..n_threads]) |h| if (h) |th| th.join();
}

/// Quantize BF16 [n, k] on host with Block-64 RHT + NVFP4 (per-row global scale, E4M3 gs=16, MSE-4) and upload to device.
pub fn uploadAsRht4(a: std.mem.Allocator, d: *const cuda.Driver, t: core.safetensors.Tensor, is_hc: bool) !projection.Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % block_size != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const mse = mseSteps();
    if (is_hc) {
        if (!logged_hc.swap(true, .acq_rel))
            std.log.info("flashnext(thor): TF_THOR_HC_RHT4=1 packing decoder HC projections to Block-64 RHT-NVFP4 (MSE={d}, 0.5625 B/p)", .{mse});
    } else {
        if (!logged_dense.swap(true, .acq_rel))
            std.log.info("flashnext(thor): TF_THOR_DENSE_RHT4=1 packing dense projections (linear_attn/shared_expert, self_attn={s}, MSE={d}, 0.5625 B/p)", .{ if (selfAttnEnabled()) "on" else "mxfp8", mse });
    }
    const npad = cuda.nvfp4.padded(n);
    const codes = try a.alloc(u8, count / 2);
    defer a.free(codes);
    const scales = try a.alloc(u8, count / 16);
    defer a.free(scales);
    const row_scales = try a.alloc(f32, npad);
    defer a.free(row_scales);
    quantizeMatrix(t.bytes, n, k, codes, scales, row_scales, mse);

    const packed_words = try a.alloc(u32, (npad / 64) * (k / 64) * 512);
    defer a.free(packed_words);
    const packed_scales = try a.alloc(u8, npad * (k / 16));
    defer a.free(packed_scales);
    packTilesMt(packed_words, packed_scales, codes, scales, n, k);

    var p = projection.Projection.empty(d);
    p.w = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(packed_words));
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(d, packed_scales);
    errdefer p.s.free();
    p.b = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(row_scales));
    p.n = n;
    p.k = k;
    p.native = .{
        .mode = .rht4,
        .codes = p.w.ptr,
        .scales = p.s.ptr,
        .row_scales = p.b.ptr,
        .scale = 1.0,
        .n = @intCast(n),
        .k = @intCast(k),
        .npad = @intCast(npad),
    };
    return p;
}

// ---- Step 4A.0 exact quality simulator (TF_THOR_RHT4_SIM, default OFF) ----

pub const SimFmt = enum { nvfp4_row, nvfp4_tensor, fp16_g16, fp16_g32, mxfp4 };
pub const SimMask = enum { all, no_sa, no_hc, lin_sh, lin_only, hc_only, all_no_hcup, no_sa_no_hcup, all_no_sa_in };
pub const SimCfg = struct { block: usize = 64, fmt: SimFmt = .nvfp4_row, mse: usize = 4, mask: SimMask = .no_sa };

pub fn simConfig() ?SimCfg {
    const raw = std.c.getenv("TF_THOR_RHT4_SIM") orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return null;
    var cfg: SimCfg = .{};
    var it = std.mem.tokenizeScalar(u8, s, ',');
    while (it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        const k = kv[0..eq];
        const v = kv[eq + 1 ..];
        if (std.mem.eql(u8, k, "B")) {
            cfg.block = std.fmt.parseInt(usize, v, 10) catch 64;
        } else if (std.mem.eql(u8, k, "MSE")) {
            cfg.mse = std.fmt.parseInt(usize, v, 10) catch 4;
        } else if (std.mem.eql(u8, k, "FMT")) {
            cfg.fmt = std.meta.stringToEnum(SimFmt, v) orelse .nvfp4_row;
        } else if (std.mem.eql(u8, k, "MASK")) {
            cfg.mask = std.meta.stringToEnum(SimMask, v) orelse .no_sa;
        }
    }
    return cfg;
}

pub fn simMatchesDense(cfg: SimCfg, prefix: []const u8) bool {
    const is_lin = std.mem.indexOf(u8, prefix, ".linear_attn") != null;
    const is_sa = std.mem.indexOf(u8, prefix, ".self_attn") != null;
    const is_sa_out = is_sa and std.mem.indexOf(u8, prefix, ".o_proj") != null;
    const is_sh = std.mem.indexOf(u8, prefix, ".mlp.shared_expert") != null;
    return switch (cfg.mask) {
        .all, .no_hc, .all_no_hcup => is_lin or is_sa or is_sh,
        .no_sa, .lin_sh, .no_sa_no_hcup => is_lin or is_sh,
        .lin_only => is_lin,
        .hc_only => false,
        .all_no_sa_in => is_lin or is_sa_out or is_sh,
    };
}

pub fn simMatchesHc(cfg: SimCfg, inject: bool, is_up: bool) bool {
    if (!inject) return false;
    return switch (cfg.mask) {
        .all, .no_sa, .hc_only, .all_no_sa_in => true,
        .all_no_hcup, .no_sa_no_hcup => !is_up,
        .no_hc, .lin_sh, .lin_only => false,
    };
}

fn quantDequantBlockNvfp4(sl: []f32, global: f32, mse_steps: usize) void {
    var dst: [8]u8 = undefined;
    const best_e = quantGroup16(sl, global, mse_steps, &dst);
    const eff = e4m3ToF32(best_e) * global;
    for (0..8) |j| {
        sl[2 * j] = e2m1_lut[dst[j] & 0xF] * eff;
        sl[2 * j + 1] = e2m1_lut[dst[j] >> 4] * eff;
    }
}

const SimWork = struct {
    src: []const u8,
    dst: []u8,
    k: usize,
    r0: usize,
    r1: usize,
    cfg: SimCfg,

    fn run(w: *const SimWork) void {
        var row_buf: [8192]f32 = undefined;
        const row = row_buf[0..w.k];
        for (w.r0..w.r1) |r| {
            const src_row = w.src[r * w.k * 2 ..][0 .. w.k * 2];
            for (0..w.k) |c| row[c] = bf16ToF32(src_row, c);
            forwardRht(row, w.cfg.block);
            var rmax: f32 = 0;
            for (row) |v| rmax = @max(rmax, @abs(v));
            const g: f32 = if (rmax > 0) rmax / (448.0 * 6.0) else 1.0;
            var off: usize = 0;
            while (off < w.k) : (off += 16) quantDequantBlockNvfp4(row[off..][0..16], g, w.cfg.mse);
            inverseRht(row, w.cfg.block);
            const dst_row = w.dst[r * w.k * 2 ..][0 .. w.k * 2];
            for (0..w.k) |c| std.mem.writeInt(u16, dst_row[c * 2 ..][0..2], core.bf16_round.bits(row[c]), .little);
        }
    }
};

pub fn uploadSimBf16(a: std.mem.Allocator, d: *const cuda.Driver, t: core.safetensors.Tensor, cfg: SimCfg) !projection.Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    if (!logged_sim.swap(true, .acq_rel)) {
        std.log.info("flashnext(thor): TF_THOR_RHT4_SIM active (B={d}, FMT={s}, MSE={d}, MASK={s})", .{ cfg.block, @tagName(cfg.fmt), cfg.mse, @tagName(cfg.mask) });
    }
    const dst = try a.alloc(u8, t.bytes.len);
    defer a.free(dst);
    const n_threads: usize = if (n * k >= 65_536) @min(@as(usize, 12), n) else 1;
    if (n_threads <= 1) {
        const w: SimWork = .{ .src = t.bytes, .dst = dst, .k = k, .r0 = 0, .r1 = n, .cfg = cfg };
        w.run();
    } else {
        const per = (n + n_threads - 1) / n_threads;
        var works: [12]SimWork = undefined;
        var handles: [12]?std.Thread = @splat(null);
        for (0..n_threads) |ti| {
            const r0 = @min(n, ti * per);
            const r1 = @min(n, (ti + 1) * per);
            works[ti] = .{ .src = t.bytes, .dst = dst, .k = k, .r0 = r0, .r1 = r1, .cfg = cfg };
            handles[ti] = if (r0 < r1) (std.Thread.spawn(.{}, SimWork.run, .{&works[ti]}) catch blk: {
                works[ti].run();
                break :blk null;
            }) else null;
        }
        for (handles[0..n_threads]) |h| if (h) |th| th.join();
    }
    return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = dst });
}

test "RHT forward + inverse is exact identity for B=16, 32, 64" {
    var prng = std.Random.DefaultPrng.init(20261205);
    for ([_]usize{ 16, 32, 64 }) |block| {
        var orig: [128]f32 = undefined;
        var work: [128]f32 = undefined;
        for (0..128) |i| {
            orig[i] = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000))) * 0.001;
            work[i] = orig[i];
        }
        forwardRht(&work, block);
        var x: [128]f32 = undefined;
        var xt: [128]f32 = undefined;
        var dot_orig: f64 = 0;
        for (0..128) |i| {
            x[i] = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000))) * 0.001;
            xt[i] = x[i];
            dot_orig += @as(f64, x[i]) * @as(f64, orig[i]);
        }
        forwardRht(&xt, block);
        var dot_rot: f64 = 0;
        for (0..128) |i| dot_rot += @as(f64, xt[i]) * @as(f64, work[i]);
        try std.testing.expect(@abs(dot_orig - dot_rot) < 1e-4);
        inverseRht(&work, block);
        for (0..128) |i| try std.testing.expect(@abs(orig[i] - work[i]) < 1e-5);
    }
}

test "packTilesMt is 100% bit-identical to cuda.nvfp4.packWords + packScales and quantizeMatrix round-trips" {
    const a = std.testing.allocator;
    const n: usize = 135;
    const k: usize = 192;
    const npad = cuda.nvfp4.padded(n);
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    var prng = std.Random.DefaultPrng.init(42);
    for (src, 0..) |*v, i| {
        const base = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i32, -1000, 1000))) * 0.001;
        v.* = core.bf16_round.bits(if (i % 64 == 7) base * 12.0 else base);
    }
    const codes = try a.alloc(u8, n * (k / 2));
    defer a.free(codes);
    const scales = try a.alloc(u8, n * (k / 16));
    defer a.free(scales);
    const row_scales = try a.alloc(f32, npad);
    defer a.free(row_scales);
    quantizeMatrix(std.mem.sliceAsBytes(src), n, k, codes, scales, row_scales, 4);

    // Check padding row scales are zero and real rows are positive
    for (0..n) |r| try std.testing.expect(row_scales[r] > 0);
    for (n..npad) |r| try std.testing.expectEqual(@as(f32, 0.0), row_scales[r]);

    // Check packTilesMt bit-exactness vs reference cuda.nvfp4.packWords / packScales
    const w_mt = try a.alloc(u32, (npad / 64) * (k / 64) * 512);
    defer a.free(w_mt);
    const s_mt = try a.alloc(u8, npad * (k / 16));
    defer a.free(s_mt);
    packTilesMt(w_mt, s_mt, codes, scales, n, k);

    const w_ref = try a.alloc(u32, w_mt.len);
    defer a.free(w_ref);
    const s_ref = try a.alloc(u8, s_mt.len);
    defer a.free(s_ref);
    cuda.nvfp4.packWords(w_ref, codes, n, k);
    cuda.nvfp4.packScales(s_ref, scales, n, k);
    try std.testing.expectEqualSlices(u32, w_ref, w_mt);
    try std.testing.expectEqualSlices(u8, s_ref, s_mt);

    // Check round-trip reconstruction accuracy in original basis
    var sq_err: f64 = 0;
    var sq_ref: f64 = 0;
    var dec: [192]f32 = undefined;
    for (0..n) |r| {
        const rs = row_scales[r];
        for (0..k / 16) |grp| {
            const eff = e4m3ToF32(scales[r * (k / 16) + grp]) * rs;
            for (0..8) |j| {
                const byte = codes[r * (k / 2) + grp * 8 + j];
                dec[grp * 16 + 2 * j] = e2m1_lut[byte & 0xF] * eff;
                dec[grp * 16 + 2 * j + 1] = e2m1_lut[byte >> 4] * eff;
            }
        }
        inverseRht(&dec, 64);
        for (0..k) |c| {
            const orig: f64 = @as(f32, @bitCast(@as(u32, src[r * k + c]) << 16));
            const d = orig - @as(f64, dec[c]);
            sq_err += d * d;
            sq_ref += orig * orig;
        }
    }
    try std.testing.expect(@sqrt(sq_err / sq_ref) < 0.14);
}
