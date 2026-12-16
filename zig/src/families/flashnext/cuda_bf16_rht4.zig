//! Opt-in load-time Block-64 Random Hadamard Transform (RHT) + NVFP4 dense & HC quantization (Thor Stage 4A / EAQ v2).
//! Production flags (all default OFF = 0; --exact and --mxfp8 stay 100% bit-identical when unset):
//!   - TF_THOR_DENSE_ALL_NVFP4=1 -> single master toggle enabling ALL 7 dense/HC targets (lin_in, lin_out, shared,
//!                                  self_attn, self_attn_out, hc_down, hc_up; individual =0 overrides still respected)
//!   - TF_THOR_DENSE_RHT4=1     -> quantize decoder linear_attn.in_proj (12352x2048) + target-lossless MTP to RHT-NVFP4 (0.5625 B/p)
//!   - TF_THOR_HC_RHT4=1        -> quantize decoder hc_down (input_mix_weight_down + block_inject_weight, inject=true) to RHT-NVFP4
//!   - TF_THOR_HC_UP_RHT4=1            -> opt-in also quantize hc_up (8192x256 bottleneck; default OFF per EAQ KL attribution)
//!   - TF_THOR_HC_UP_RHT4_SKIP_FIRST=N -> protect first N decoder layers (0..N-1) of hc_up in MXFP8 while N..end run RHT4 (default 0)
//!   - TF_THOR_HC_UP_RHT4_SKIP_LAST=N  -> protect last N decoder layers of hc_up in MXFP8 (default 0)
//!   - TF_THOR_LIN_OUT_RHT4=1          -> opt-in also quantize linear_attn.out_proj (default OFF per EAQ KL attribution)
//!   - TF_THOR_LIN_OUT_RHT4_SKIP_FIRST=N -> protect first N decoder layers of linear_attn.out_proj in MXFP8 (default 0)
//!   - TF_THOR_SHARED_RHT4=1           -> opt-in also quantize mlp.shared_expert (default OFF per EAQ KL/speed attribution)
//!   - TF_THOR_SHARED_RHT4_SKIP_FIRST=N -> protect first N decoder layers of mlp.shared_expert in MXFP8 (default 0)
//!   - TF_THOR_SELF_ATTN_RHT4=1        -> opt-in also quantize 10L self_attn (default OFF per Step 4A.0 G-B winner)
//!   - TF_THOR_SELF_ATTN_OUT_RHT4=1    -> opt-in quantize self_attn.o_proj only (keeping q/k/v/qsa in MXFP8; default OFF)
//!   - TF_THOR_MTP_RHT4=0              -> disable target-lossless MTP draft dense/HC RHT4 (default ON when TF_THOR_DENSE_RHT4=1)
//!   - TF_THOR_RHT4_MSE=N              -> discrete E4M3 MSE scale search range [e0-N .. e0+1] (default 10 per EAQ sweep)
//!   - TF_THOR_V13_F1_EPIQ=1           -> V13-F1 EAQ + fused-epilogue MXFP8 mode: protects {L0,L1,L38,L39} in MXFP8/BF16
//!                                        and keeps linear_attn.out_proj + self_attn.o_proj in MXFP8 for fused epilogue
//!   - TF_THOR_V13_EAQ_LAYERS=<spec>   -> explicit EAQ protected layer mask (e.g. "0,1,38,39", "0-1,38-39", "default", "none";
//!                                        alias TF_THOR_V13_EAQ_SKIP)
//! Also retains Step 4A.0 simulation harness (`TF_THOR_RHT4_SIM`, default OFF) for reproducibility.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const shape = @import("flashnext_shape");
const projection = @import("cuda_projection.zig");
const mtp_exp = @import("cuda_bf16_mtp_experts.zig");
const f32ToE2m1 = mtp_exp.f32ToE2m1;
const f32ToE4m3 = mtp_exp.f32ToE4m3;

pub const block_size: usize = 64;
pub const default_mse_steps: usize = 10;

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

fn flagDefault(name: [*:0]const u8, default_val: bool) bool {
    const raw = std.c.getenv(name) orelse return default_val;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    return default_val;
}

fn envUsize(name: [*:0]const u8, default_val: usize) usize {
    const raw = std.c.getenv(name) orelse return default_val;
    return std.fmt.parseInt(usize, std.mem.span(raw), 10) catch default_val;
}

/// Pure env resolver for `TF_THOR_V12_DENSE=0/1` and `TF_THOR_DENSE_ALL_NVFP4=0/1`.
pub fn allDenseNvfp4For(v12_dense: ?[]const u8, all_nvfp4: ?[]const u8) bool {
    if (v12_dense) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    if (all_nvfp4) |s| return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    return false;
}

/// Single master toggle enabling ALL dense + HC NVFP4 targets (lin_in, lin_out, shared, self_attn, self_attn_out,
/// hc_down, hc_up) via `TF_THOR_V12_DENSE=1`, `TF_THOR_DENSE_ALL_NVFP4=1`, or `TF_THOR_V13=1` (unless overridden `=0`).
/// Default OFF (0) so v11 production behavior is 100% preserved.
pub fn allDenseNvfp4Enabled() bool {
    const v12 = if (std.c.getenv("TF_THOR_V12_DENSE")) |v| std.mem.span(v) else null;
    const all = if (std.c.getenv("TF_THOR_DENSE_ALL_NVFP4")) |v| std.mem.span(v) else null;
    if (v12 != null or all != null) return allDenseNvfp4For(v12, all);
    const v13 = if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
    return f1EpiqEnabledFor(v13);
}

/// Pure env resolver for V13-F1 EAQ + fused-epilogue MXFP8 mode (`TF_THOR_V13_F1_EPIQ=0/1`).
pub fn f1EpiqEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn f1EpiqEnabled() bool {
    const raw = if (std.c.getenv("TF_THOR_V13_F1_EPIQ")) |v| std.mem.span(v) else null;
    if (raw) |s| return f1EpiqEnabledFor(s);
    const v13 = if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
    return f1EpiqEnabledFor(v13);
}

/// Default EAQ boundary protection mask: first 2 and last 2 decoder layers ({0, 1, 38, 39} for 40L Qwen4-35B).
pub fn defaultEaqLayerMask(total_layers: usize) u64 {
    const n = @min(total_layers, 64);
    if (n == 0) return 0;
    var mask: u64 = 0;
    if (n <= 4) {
        for (0..n) |i| mask |= @as(u64, 1) << @intCast(i);
        return mask;
    }
    mask |= (@as(u64, 1) << 0) | (@as(u64, 1) << 1);
    mask |= (@as(u64, 1) << @intCast(n - 2)) | (@as(u64, 1) << @intCast(n - 1));
    return mask;
}

/// Parse an EAQ protected-layer specification (e.g. "0,1,38,39", "0-1,38-39", "default", "1", "none", "off", "0").
pub fn parseEaqLayerMask(raw: []const u8, total_layers: usize) u64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off") or
        std.ascii.eqlIgnoreCase(trimmed, "false")) return 0;
    if (std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true") or
        std.ascii.eqlIgnoreCase(trimmed, "default")) return defaultEaqLayerMask(total_layers);
    const limit = @min(total_layers, 64);
    var mask: u64 = 0;
    var it = std.mem.tokenizeAny(u8, trimmed, ", ");
    while (it.next()) |tok| {
        if (std.mem.indexOfScalar(u8, tok, '-')) |dash| {
            const lo = std.fmt.parseInt(usize, tok[0..dash], 10) catch continue;
            const hi = std.fmt.parseInt(usize, tok[dash + 1 ..], 10) catch continue;
            if (lo > hi) continue;
            var li = lo;
            while (li <= hi and li < limit) : (li += 1) {
                mask |= @as(u64, 1) << @intCast(li);
            }
        } else {
            const li = std.fmt.parseInt(usize, tok, 10) catch continue;
            if (li < limit) mask |= @as(u64, 1) << @intCast(li);
        }
    }
    return mask;
}

/// Pure EAQ mask resolver honoring `TF_THOR_V13_EAQ_LAYERS` > `TF_THOR_V13_EAQ_SKIP` > `TF_THOR_V13_F1_EPIQ=1` default.
pub fn resolveEaqLayerMask(layers_env: ?[]const u8, skip_env: ?[]const u8, f1_epiq_env: ?[]const u8, total_layers: usize) u64 {
    if (layers_env) |s| return parseEaqLayerMask(s, total_layers);
    if (skip_env) |s| return parseEaqLayerMask(s, total_layers);
    if (f1EpiqEnabledFor(f1_epiq_env)) return defaultEaqLayerMask(total_layers);
    return 0;
}

pub fn eaqProtectedMask() u64 {
    const layers = if (std.c.getenv("TF_THOR_V13_EAQ_LAYERS")) |v| std.mem.span(v) else null;
    const skip = if (std.c.getenv("TF_THOR_V13_EAQ_SKIP")) |v| std.mem.span(v) else null;
    const epiq = if (std.c.getenv("TF_THOR_V13_F1_EPIQ")) |v| std.mem.span(v) else if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
    return resolveEaqLayerMask(layers, skip, epiq, shape.layers_n);
}

/// True if decoder tensor `prefix` belongs to an EAQ-protected layer (stays MXFP8/BF16, never quantized to RHT4-NVFP4).
pub fn isEaqProtectedLayer(prefix: []const u8, mask: u64) bool {
    if (mask == 0 or isMtp(prefix)) return false;
    const li = parseLayerIdx(prefix) orelse return false;
    return li < 64 and ((mask >> @intCast(li)) & 1) != 0;
}

pub fn denseEnabled() bool {
    return flagDefault("TF_THOR_DENSE_RHT4", allDenseNvfp4Enabled());
}

pub fn hcEnabled() bool {
    return flagDefault("TF_THOR_HC_RHT4", allDenseNvfp4Enabled());
}

pub fn hcUpEnabled() bool {
    return flagDefault("TF_THOR_HC_UP_RHT4", allDenseNvfp4Enabled() and !f1EpiqEnabled());
}

pub fn hcUpSkipFirst() usize {
    return envUsize("TF_THOR_HC_UP_RHT4_SKIP_FIRST", 0);
}

pub fn hcUpSkipLast() usize {
    return envUsize("TF_THOR_HC_UP_RHT4_SKIP_LAST", 0);
}

pub fn linOutEnabled() bool {
    return flagDefault("TF_THOR_LIN_OUT_RHT4", allDenseNvfp4Enabled() and !f1EpiqEnabled());
}

pub fn linOutSkipFirst() usize {
    return envUsize("TF_THOR_LIN_OUT_RHT4_SKIP_FIRST", 0);
}

pub fn sharedEnabled() bool {
    return flagDefault("TF_THOR_SHARED_RHT4", allDenseNvfp4Enabled());
}

pub fn sharedSkipFirst() usize {
    return envUsize("TF_THOR_SHARED_RHT4_SKIP_FIRST", 0);
}

pub fn selfAttnEnabled() bool {
    return flagDefault("TF_THOR_SELF_ATTN_RHT4", allDenseNvfp4Enabled());
}

pub fn selfAttnOutEnabled() bool {
    return flagDefault("TF_THOR_SELF_ATTN_OUT_RHT4", allDenseNvfp4Enabled() and !f1EpiqEnabled());
}

pub fn selfAttnOutSkipFirst() usize {
    return envUsize("TF_THOR_SELF_ATTN_OUT_RHT4_SKIP_FIRST", 0);
}

pub const TargetFlags = struct {
    lin_in: bool,
    lin_out: bool,
    shared: bool,
    self_attn: bool,
    self_attn_out: bool,
    hc_down: bool,
    hc_up: bool,
};

/// Pure env resolution helper for unit-testing `TF_THOR_DENSE_ALL_NVFP4` + `TF_THOR_V13_F1_EPIQ` without mutating process env.
pub fn targetFlagsForV13(
    all_dense_nvfp4: bool,
    f1_epiq: bool,
    dense: ?bool,
    lin_out: ?bool,
    shared: ?bool,
    self_attn: ?bool,
    self_attn_out: ?bool,
    hc: ?bool,
    hc_up: ?bool,
) TargetFlags {
    const d = dense orelse all_dense_nvfp4;
    const h = hc orelse all_dense_nvfp4;
    const out_default = all_dense_nvfp4 and !f1_epiq;
    return .{
        .lin_in = d,
        .lin_out = d and (lin_out orelse out_default),
        .shared = d and (shared orelse all_dense_nvfp4),
        .self_attn = d and (self_attn orelse all_dense_nvfp4),
        .self_attn_out = d and (self_attn_out orelse out_default),
        .hc_down = h,
        .hc_up = h and (hc_up orelse out_default),
    };
}

/// Pure env resolution helper for unit-testing `TF_THOR_DENSE_ALL_NVFP4` without mutating process env.
pub fn targetFlagsFor(all_dense_nvfp4: bool, dense: ?bool, lin_out: ?bool, shared: ?bool, self_attn: ?bool, self_attn_out: ?bool, hc: ?bool, hc_up: ?bool) TargetFlags {
    return targetFlagsForV13(all_dense_nvfp4, false, dense, lin_out, shared, self_attn, self_attn_out, hc, hc_up);
}

/// Pure per-prefix RHT4 quantization decision for dense projections under explicit flags & EAQ protection mask.
pub fn denseTargetAllowedFor(name: []const u8, flags: TargetFlags, eaq_mask: u64, lin_out_skip: usize, shared_skip: usize, self_attn_out_skip: usize, total_layers: usize) bool {
    if (!flags.lin_in) return false;
    if (isEaqProtectedLayer(name, eaq_mask)) return false;
    if (std.mem.indexOf(u8, name, ".linear_attn") != null) {
        if (std.mem.indexOf(u8, name, ".out_proj") != null) {
            return flags.lin_out and layerRangeAllowed(name, lin_out_skip, 0, total_layers);
        }
        return true;
    }
    if (std.mem.indexOf(u8, name, ".mlp.shared_expert") != null) {
        return flags.shared and layerRangeAllowed(name, shared_skip, 0, total_layers);
    }
    if (std.mem.indexOf(u8, name, ".self_attn") != null) {
        if (std.mem.indexOf(u8, name, ".o_proj") != null) {
            return flags.self_attn_out and layerRangeAllowed(name, self_attn_out_skip, 0, total_layers);
        }
        return flags.self_attn;
    }
    return false;
}

pub fn mtpRht4Enabled() bool {
    return denseEnabled() and flagDefault("TF_THOR_MTP_RHT4", true);
}

pub fn mseSteps() usize {
    return envUsize("TF_THOR_RHT4_MSE", default_mse_steps);
}

/// Pure layer-index gate shared by loader, memory estimator, and unit tests.
pub fn layerRangeAllowed(prefix: []const u8, skip_first: usize, skip_last: usize, total_layers: usize) bool {
    const li = parseLayerIdx(prefix) orelse return true;
    if (li < skip_first) return false;
    if (skip_last > 0 and li + skip_last >= total_layers) return false;
    return true;
}

pub fn hcUpAllowedFor(prefix: []const u8, enabled: bool, skip_first: usize, skip_last: usize, total_layers: usize) bool {
    if (!enabled) return false;
    return layerRangeAllowed(prefix, skip_first, skip_last, total_layers);
}

pub fn isMtp(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mtp.") != null;
}

pub fn isDenseTarget(name: []const u8) bool {
    if (isEaqProtectedLayer(name, eaqProtectedMask())) return false;
    if (std.mem.indexOf(u8, name, ".linear_attn") != null) {
        if (std.mem.indexOf(u8, name, ".out_proj") != null) {
            return linOutEnabled() and layerRangeAllowed(name, linOutSkipFirst(), 0, shape.layers_n);
        }
        return true;
    }
    if (std.mem.indexOf(u8, name, ".mlp.shared_expert") != null) {
        return sharedEnabled() and layerRangeAllowed(name, sharedSkipFirst(), 0, shape.layers_n);
    }
    if (std.mem.indexOf(u8, name, ".self_attn") != null) {
        if (std.mem.indexOf(u8, name, ".o_proj") != null) {
            return selfAttnOutEnabled() and layerRangeAllowed(name, selfAttnOutSkipFirst(), 0, shape.layers_n);
        }
        return selfAttnEnabled();
    }
    return false;
}

pub fn isMtpDenseTarget(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mtp.fc_embedding") != null or
        std.mem.indexOf(u8, name, ".mtp.fc_hidden") != null;
}

pub fn isHcTargetName(name: []const u8) bool {
    if (isEaqProtectedLayer(name, eaqProtectedMask())) return false;
    if (std.mem.indexOf(u8, name, "_hyper_connection.input_mix_weight_down") != null or
        std.mem.indexOf(u8, name, "_hyper_connection.block_inject_weight") != null) return true;
    if (std.mem.indexOf(u8, name, "_hyper_connection.input_mix_weight_up") != null) {
        return hcUpAllowedFor(name, hcUpEnabled(), hcUpSkipFirst(), hcUpSkipLast(), shape.layers_n);
    }
    return false;
}

/// Whether dense projection `prefix` should be packed as RHT-NVFP4 on load.
pub fn shouldQuantizeDense(prefix: []const u8) bool {
    if (!denseEnabled()) return false;
    if (isMtp(prefix)) {
        if (!mtpRht4Enabled()) return false;
        return std.mem.indexOf(u8, prefix, ".linear_attn") != null or
            std.mem.indexOf(u8, prefix, ".self_attn") != null or
            std.mem.indexOf(u8, prefix, ".mlp.shared_expert") != null or
            isMtpDenseTarget(prefix);
    }
    return isDenseTarget(prefix);
}

/// Whether HC projection `prefix` (`inject == true` excludes final hyper_connection_mixer) should be packed as RHT-NVFP4.
pub fn shouldQuantizeHc(prefix: []const u8, inject: bool, is_up: bool) bool {
    if (!inject or !hcEnabled()) return false;
    if (isMtp(prefix)) return mtpRht4Enabled();
    if (isEaqProtectedLayer(prefix, eaqProtectedMask())) return false;
    if (is_up) return hcUpAllowedFor(prefix, hcUpEnabled(), hcUpSkipFirst(), hcUpSkipLast(), shape.layers_n);
    return true;
}

/// Memory estimator helper for raw checkpoint tensor names.
pub fn shouldQuantizeTensorName(name: []const u8) bool {
    if (isMtp(name)) {
        if (!mtpRht4Enabled()) return false;
        return std.mem.indexOf(u8, name, ".linear_attn") != null or
            std.mem.indexOf(u8, name, ".self_attn") != null or
            std.mem.indexOf(u8, name, ".mlp.shared_expert") != null or
            isMtpDenseTarget(name) or
            std.mem.indexOf(u8, name, "_hyper_connection.input_mix_weight_") != null or
            std.mem.indexOf(u8, name, "_hyper_connection.block_inject_weight") != null;
    }
    return (denseEnabled() and isDenseTarget(name)) or (hcEnabled() and isHcTargetName(name));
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
    const words = @max(@as(usize, 1), block / 32);
    const mask: u32 = rhtSignMask32(@intCast(blk_idx * words + (j >> 5)));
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
        128 => 0.08838834764831845,
        256 => 0.0625,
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
        const e_hi: u8 = if (e0 < 126) e0 + 1 else e0;
        const e_lo: u8 = if (e0 > mse_steps + 1) e0 - @as(u8, @intCast(mse_steps)) else 1;
        var cand_e: u8 = e_lo;
        while (cand_e <= e_hi) : (cand_e += 1) {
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
            std.log.info("flashnext(thor): {s} packing decoder HC (down=rht4, up={s}, skip_first={d}, skip_last={d}, eaq_mask=0x{x}, MSE={d}, 0.5625 B/p)", .{
                if (allDenseNvfp4Enabled()) "TF_THOR_DENSE_ALL_NVFP4=1" else "TF_THOR_HC_RHT4=1",
                if (hcUpEnabled()) "rht4" else "mxfp8",
                hcUpSkipFirst(),
                hcUpSkipLast(),
                eaqProtectedMask(),
                mse,
            });
    } else {
        if (!logged_dense.swap(true, .acq_rel))
            std.log.info("flashnext(thor): {s} packing dense (lin_in=rht4, lin_out={s}(skip={d}), shared={s}(skip={d}), self_attn={s}, self_attn_out={s}, mtp={s}, f1_epiq={}, eaq_mask=0x{x}, MSE={d}, 0.5625 B/p)", .{
                if (allDenseNvfp4Enabled()) "TF_THOR_DENSE_ALL_NVFP4=1" else "TF_THOR_DENSE_RHT4=1",
                if (linOutEnabled()) "rht4" else "mxfp8",
                linOutSkipFirst(),
                if (sharedEnabled()) "rht4" else "mxfp8",
                sharedSkipFirst(),
                if (selfAttnEnabled()) "rht4" else "mxfp8",
                if (selfAttnOutEnabled()) "rht4" else "mxfp8",
                if (mtpRht4Enabled()) "rht4" else "mxfp8",
                f1EpiqEnabled(),
                eaqProtectedMask(),
                mse,
            });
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
pub const SimMask = enum {
    all,
    no_sa,
    no_hc,
    lin_sh,
    lin_only,
    hc_only,
    all_no_hcup,
    no_sa_no_hcup,
    all_no_sa_in,
    drop_sh,
    drop_hcdown,
    drop_lin_out,
    drop_lin_in,
    lin_in_only,
    drop_sh_hcup,
    drop_sh_hcdown,
    drop_sh_linout,
    drop_L0_1,
    drop_L38_39,
    drop_ends_2,
    drop_ends_4,
    drop_lin_ab,
    drop_hc_inj,
    sh_only,
    hcup_only,
    hcdown_only,
    lin_out_only,
};
pub const SimCfg = struct {
    block: usize = 64,
    fmt: SimFmt = .nvfp4_row,
    mse: usize = 4,
    mask: SimMask = .no_sa,
    qmode: usize = 0, // 0=orig, 1=search e0+1..e0-12, 2=row-scale lattice opt + e0+1..e0-10
    min_layer: usize = 0,
    max_layer: usize = 99,
};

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
        } else if (std.mem.eql(u8, k, "Q")) {
            cfg.qmode = std.fmt.parseInt(usize, v, 10) catch 0;
        } else if (std.mem.eql(u8, k, "L0")) {
            cfg.min_layer = std.fmt.parseInt(usize, v, 10) catch 0;
        } else if (std.mem.eql(u8, k, "L1")) {
            cfg.max_layer = std.fmt.parseInt(usize, v, 10) catch 99;
        }
    }
    return cfg;
}

pub fn parseLayerIdx(prefix: []const u8) ?usize {
    const needle = ".layers.";
    const pos = std.mem.indexOf(u8, prefix, needle) orelse return null;
    const rest = prefix[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

fn layerAllowed(cfg: SimCfg, prefix: []const u8) bool {
    const li = parseLayerIdx(prefix) orelse return true;
    if (li < cfg.min_layer or li > cfg.max_layer) return false;
    return switch (cfg.mask) {
        .drop_L0_1 => li >= 2,
        .drop_L38_39 => li <= 37,
        .drop_ends_2 => li >= 2 and li <= 37,
        .drop_ends_4 => li >= 4 and li <= 35,
        else => true,
    };
}

pub fn simMatchesDense(cfg: SimCfg, prefix: []const u8) bool {
    if (!layerAllowed(cfg, prefix)) return false;
    const is_lin = std.mem.indexOf(u8, prefix, ".linear_attn") != null;
    const is_lin_out = is_lin and std.mem.indexOf(u8, prefix, ".out_proj") != null;
    const is_lin_in = is_lin and !is_lin_out;
    const is_sa = std.mem.indexOf(u8, prefix, ".self_attn") != null;
    const is_sa_out = is_sa and std.mem.indexOf(u8, prefix, ".o_proj") != null;
    const is_sh = std.mem.indexOf(u8, prefix, ".mlp.shared_expert") != null;
    return switch (cfg.mask) {
        .all, .no_hc, .all_no_hcup => is_lin or is_sa or is_sh,
        .no_sa, .lin_sh, .no_sa_no_hcup, .drop_hcdown, .drop_L0_1, .drop_L38_39, .drop_ends_2, .drop_ends_4, .drop_lin_ab, .drop_hc_inj => is_lin or is_sh,
        .drop_sh, .drop_sh_hcup, .drop_sh_hcdown, .lin_only => is_lin,
        .drop_lin_out => is_lin_in or is_sh,
        .drop_lin_in => is_lin_out or is_sh,
        .lin_in_only, .drop_sh_linout => is_lin_in,
        .lin_out_only => is_lin_out,
        .sh_only => is_sh,
        .hc_only, .hcup_only, .hcdown_only => false,
        .all_no_sa_in => is_lin or is_sa_out or is_sh,
    };
}

pub fn simMatchesHc(cfg: SimCfg, prefix: []const u8, inject: bool, is_up: bool) bool {
    if (!inject or !layerAllowed(cfg, prefix)) return false;
    return switch (cfg.mask) {
        .all, .no_sa, .hc_only, .all_no_sa_in, .drop_sh, .drop_lin_out, .drop_lin_in, .drop_sh_linout, .drop_L0_1, .drop_L38_39, .drop_ends_2, .drop_ends_4, .drop_lin_ab, .drop_hc_inj => true,
        .all_no_hcup, .no_sa_no_hcup, .drop_sh_hcup, .hcdown_only => !is_up,
        .drop_hcdown, .drop_sh_hcdown, .hcup_only => is_up,
        .no_hc, .lin_sh, .lin_only, .lin_in_only, .sh_only, .lin_out_only => false,
    };
}

fn quantGroup16Ext(sl: []const f32, global: f32, mse_down: usize, try_up: bool, dst_codes: []u8, err_out: ?*f32) u8 {
    var gmax: f32 = 0;
    for (sl) |v| gmax = @max(gmax, @abs(v));
    if (gmax == 0 or global == 0 or !std.math.isFinite(gmax)) {
        @memset(dst_codes, 0);
        if (err_out) |eo| eo.* = 0;
        return 0;
    }
    const e0 = f32ToE4m3(gmax / (6.0 * global));
    var best_e: u8 = e0;
    var best_err: f32 = std.math.inf(f32);
    const e_hi: u8 = if (try_up and e0 < 126) e0 + 1 else e0;
    const e_lo: u8 = if (e0 > mse_down + 1) e0 - @as(u8, @intCast(mse_down)) else 1;
    var cand_e: u8 = e_lo;
    while (cand_e <= e_hi) : (cand_e += 1) {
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
    const eff = e4m3ToF32(best_e) * global;
    const inv: f32 = if (eff > 0) 1.0 / eff else 0.0;
    for (0..8) |j| {
        const lo = f32ToE2m1(sl[2 * j] * inv);
        const hi = f32ToE2m1(sl[2 * j + 1] * inv);
        dst_codes[j] = (lo & 0xF) | ((hi & 0xF) << 4);
    }
    if (err_out) |eo| eo.* = best_err;
    return best_e;
}

fn quantDequantBlockNvfp4(sl: []f32, global: f32, mse_steps: usize, try_up: bool) void {
    var dst: [8]u8 = undefined;
    const best_e = quantGroup16Ext(sl, global, mse_steps, try_up, &dst, null);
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
    skip_tail_from: usize,
    cfg: SimCfg,

    fn run(w: *const SimWork) void {
        var row_buf: [8192]f32 = undefined;
        const row = row_buf[0..w.k];
        const alphas = [_]f32{ 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 0.96, 0.92, 0.88 };
        for (w.r0..w.r1) |r| {
            const src_row = w.src[r * w.k * 2 ..][0 .. w.k * 2];
            const dst_row = w.dst[r * w.k * 2 ..][0 .. w.k * 2];
            if (r >= w.skip_tail_from) {
                @memcpy(dst_row, src_row);
                continue;
            }
            for (0..w.k) |c| row[c] = bf16ToF32(src_row, c);
            forwardRht(row, w.cfg.block);
            var rmax: f32 = 0;
            for (row) |v| rmax = @max(rmax, @abs(v));
            var g: f32 = if (rmax > 0) rmax / (448.0 * 6.0) else 1.0;
            const try_up = w.cfg.qmode >= 1;
            const mse_down: usize = if (w.cfg.qmode >= 1) @max(w.cfg.mse, 10) else w.cfg.mse;
            if (w.cfg.qmode >= 2 and rmax > 0) {
                var best_g = g;
                var best_tot: f64 = std.math.inf(f64);
                var tmp_dst: [8]u8 = undefined;
                for (alphas) |a| {
                    const cg = g * a;
                    var tot: f64 = 0;
                    var off: usize = 0;
                    while (off < w.k) : (off += 16) {
                        var ge: f32 = 0;
                        _ = quantGroup16Ext(row[off..][0..16], cg, mse_down, true, &tmp_dst, &ge);
                        tot += @as(f64, ge);
                    }
                    if (tot < best_tot) {
                        best_tot = tot;
                        best_g = cg;
                    }
                }
                g = best_g;
            }
            var off: usize = 0;
            while (off < w.k) : (off += 16) quantDequantBlockNvfp4(row[off..][0..16], g, mse_down, try_up);
            inverseRht(row, w.cfg.block);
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
        std.log.info("flashnext(thor): TF_THOR_RHT4_SIM active (B={d}, FMT={s}, MSE={d}, Q={d}, MASK={s}, L={d}..{d})", .{ cfg.block, @tagName(cfg.fmt), cfg.mse, cfg.qmode, @tagName(cfg.mask), cfg.min_layer, cfg.max_layer });
    }
    var skip_tail: usize = n;
    if (cfg.mask == .drop_lin_ab and n == 12352 and k == 2048) skip_tail = n - 64;
    if (cfg.mask == .drop_hc_inj and n == 260 and k == 8192) skip_tail = 256;
    const dst = try a.alloc(u8, t.bytes.len);
    defer a.free(dst);
    const n_threads: usize = if (n * k >= 65_536) @min(@as(usize, 12), n) else 1;
    if (n_threads <= 1) {
        const w: SimWork = .{ .src = t.bytes, .dst = dst, .k = k, .r0 = 0, .r1 = n, .skip_tail_from = skip_tail, .cfg = cfg };
        w.run();
    } else {
        const per = (n + n_threads - 1) / n_threads;
        var works: [12]SimWork = undefined;
        var handles: [12]?std.Thread = @splat(null);
        for (0..n_threads) |ti| {
            const r0 = @min(n, ti * per);
            const r1 = @min(n, (ti + 1) * per);
            works[ti] = .{ .src = t.bytes, .dst = dst, .k = k, .r0 = r0, .r1 = r1, .skip_tail_from = skip_tail, .cfg = cfg };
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

test "selective HC up RHT4 layer protection: SKIP_FIRST=4 protects L0..L3 and quantizes L4..L39" {
    var buf: [128]u8 = undefined;
    for (0..40) |li| {
        const pfx = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.attn_hyper_connection", .{li});
        try std.testing.expect(!hcUpAllowedFor(pfx, false, 4, 0, 40));
        try std.testing.expectEqual(li >= 4, hcUpAllowedFor(pfx, true, 4, 0, 40));
        try std.testing.expectEqual(li >= 4 and li <= 37, hcUpAllowedFor(pfx, true, 4, 2, 40));
    }
    // Non-indexed prefix stays allowed when enabled
    try std.testing.expect(hcUpAllowedFor("language_model.model.hyper_connection_mixer", true, 4, 2, 40));
}

test "TF_THOR_DENSE_ALL_NVFP4 master toggle enables all 7 targets while preserving v11 default OFF" {
    // Default OFF: every target disabled when unset.
    const off = targetFlagsFor(false, null, null, null, null, null, null, null);
    try std.testing.expect(!off.lin_in and !off.lin_out and !off.shared and !off.self_attn and !off.self_attn_out and !off.hc_down and !off.hc_up);
    // TF_THOR_DENSE_ALL_NVFP4=1: all 7 targets enabled.
    const on = targetFlagsFor(true, null, null, null, null, null, null, null);
    try std.testing.expect(on.lin_in and on.lin_out and on.shared and on.self_attn and on.self_attn_out and on.hc_down and on.hc_up);
    // Explicit per-target opt-out remains respected for sensitivity ablations.
    const ablate = targetFlagsFor(true, null, null, false, false, null, null, false);
    try std.testing.expect(ablate.lin_in and ablate.lin_out and !ablate.shared and !ablate.self_attn and ablate.self_attn_out and ablate.hc_down and !ablate.hc_up);
    // TF_THOR_V12_DENSE master toggle precedence over TF_THOR_DENSE_ALL_NVFP4.
    try std.testing.expect(!allDenseNvfp4For(null, null));
    try std.testing.expect(allDenseNvfp4For("1", null));
    try std.testing.expect(!allDenseNvfp4For("0", "1"));
    try std.testing.expect(allDenseNvfp4For(null, "1"));
}

test "V13-F1 EAQ layer protection protects {L0,L1,L38,L39} and keeps out_proj/o_proj on MXFP8 while preserving overrides" {
    const def40 = defaultEaqLayerMask(40);
    const expect40: u64 = (@as(u64, 1) << 0) | (@as(u64, 1) << 1) | (@as(u64, 1) << 38) | (@as(u64, 1) << 39);
    try std.testing.expectEqual(expect40, def40);
    try std.testing.expectEqual(expect40, parseEaqLayerMask("0,1,38,39", 40));
    try std.testing.expectEqual(expect40, parseEaqLayerMask("0-1,38-39", 40));
    try std.testing.expectEqual(expect40, parseEaqLayerMask("default", 40));
    try std.testing.expectEqual(@as(u64, 0), parseEaqLayerMask("none", 40));
    try std.testing.expectEqual(@as(u64, 0), parseEaqLayerMask("0", 40));
    try std.testing.expectEqual(@as(u64, 0), resolveEaqLayerMask(null, null, null, 40));
    try std.testing.expectEqual(expect40, resolveEaqLayerMask(null, null, "1", 40));
    try std.testing.expectEqual(@as(u64, 0), resolveEaqLayerMask("none", null, "1", 40));
    try std.testing.expectEqual((@as(u64, 1) << 0) | (@as(u64, 1) << 39), resolveEaqLayerMask("0,39", "default", "1", 40));
    try std.testing.expectEqual(expect40, resolveEaqLayerMask(null, "1", null, 40));

    // V13-F1 with TF_THOR_V12_DENSE=1 + TF_THOR_V13_F1_EPIQ=1:
    // - lin_in, self_attn.proj, shared_expert, hc_down stay RHT4 on L2..L37
    // - lin_out, self_attn.o_proj, and hc_up (pre-tiled to BF16 in thor_hc = 0.00 ms cost!) stay MXFP8 across ALL 40 layers
    // - {L0, L1, L38, L39} stay MXFP8/BF16 across ALL projections
    const f1 = targetFlagsForV13(true, true, null, null, null, null, null, null, null);
    try std.testing.expect(f1.lin_in and !f1.lin_out and f1.shared and f1.self_attn and !f1.self_attn_out and f1.hc_down and !f1.hc_up);

    // Explicit opt-in override still allows forcing lin_out / self_attn_out / hc_up to RHT4 for ablations.
    const force_out = targetFlagsForV13(true, true, null, true, null, null, true, null, true);
    try std.testing.expect(force_out.lin_out and force_out.self_attn_out and force_out.hc_up);

    var buf: [128]u8 = undefined;
    for (0..40) |li| {
        const protected = (li == 0 or li == 1 or li == 38 or li == 39);
        const lin_in = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.linear_attn.in_proj", .{li});
        try std.testing.expectEqual(!protected, denseTargetAllowedFor(lin_in, f1, def40, 0, 0, 0, 40));
        const lin_out = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.linear_attn.out_proj", .{li});
        try std.testing.expect(!denseTargetAllowedFor(lin_out, f1, def40, 0, 0, 0, 40));
        const sa_in = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.self_attn.", .{li});
        try std.testing.expectEqual(!protected, denseTargetAllowedFor(sa_in, f1, def40, 0, 0, 0, 40));
        const sa_out = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.self_attn.o_proj", .{li});
        try std.testing.expect(!denseTargetAllowedFor(sa_out, f1, def40, 0, 0, 0, 40));
        const sh = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp.shared_expert.down_proj", .{li});
        try std.testing.expectEqual(!protected, denseTargetAllowedFor(sh, f1, def40, 0, 0, 0, 40));
        const hc = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.attn_hyper_connection", .{li});
        try std.testing.expectEqual(protected, isEaqProtectedLayer(hc, def40));
    }
    // MTP draft layers are never blocked by decoder EAQ mask.
    try std.testing.expect(!isEaqProtectedLayer("language_model.mtp.layers.0.self_attn.o_proj", def40));
}
