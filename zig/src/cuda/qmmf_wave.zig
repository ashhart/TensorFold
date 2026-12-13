//! Wave-balanced split-K selection for sm_12x qmmf decode projections (TF_QMMF_WAVE_SPLITK=1).
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const q = @import("qmmf.zig");

/// Resident blocks per SM assumed by the wave model (two per SM: 340 on 170 SMs).
pub const wave_fill: usize = 2;

/// Decode launch model for <= 16 rows: 64-col blocks, or 32-col (MXFP8/BF16) and 16-col (BF16) below thresholds.
pub const Wave = struct {
    sms: usize,
    half_below: usize,
    quarter_below: usize,

    /// Shipped thresholds for a device (matches Lane.load).
    pub fn forDevice(sms: usize) !Wave {
        const half = try q.halfBelow(sms);
        return .{ .sms = sms, .half_below = half, .quarter_below = if (sms >= 96 and half != 0) q.quarter_below_default else 0 };
    }

    /// Blocks launched by a 16-row call of `n` outputs with `sk` K slices.
    pub fn blocks(w: Wave, mode: q.Mode, n: usize, sk: usize) usize {
        const b64 = (n + 63) / 64;
        const b32 = (n + 31) / 32;
        if (mode == .bf16 and w.quarter_below != 0 and b32 * sk < w.quarter_below) return (n + 15) / 16 * sk;
        if ((mode == .bf16 or mode == .mxfp8) and w.half_below != 0 and b64 * sk < w.half_below) return b32 * sk;
        return b64 * sk;
    }

    /// Modelled call time in unsliced-block units: whole waves of wave_fill * sms plus slice overhead.
    pub fn cost(w: Wave, mode: q.Mode, n: usize, sk: usize) f64 {
        const slots = wave_fill * w.sms;
        const waves = (w.blocks(mode, n, sk) + slots - 1) / slots;
        return @as(f64, @floatFromInt(waves)) / @as(f64, @floatFromInt(sk)) + 0.01 * @as(f64, @floatFromInt(sk - 1));
    }
};

/// True when `sk` is a valid pinned K-slice count (power of two <= 8 dividing k/group with >= 8 groups/slice).
pub fn validSlices(k: usize, sk: u32) bool {
    const groups = k / q.group;
    return k % q.group == 0 and sk != 0 and sk <= 8 and sk & (sk - 1) == 0 and groups % sk == 0 and (sk == 1 or groups / sk >= 8);
}

/// Choose a K-slice count from shape and device alone; keeps `base` unless the model is >= 5% faster.
pub fn waveSplitK(mode: q.Mode, n: usize, k: usize, w: Wave, base: u32) u32 {
    var best = base;
    var best_cost = w.cost(mode, n, base);
    const limit = best_cost * 0.95;
    var sk: u32 = 1;
    while (sk <= 8) : (sk *= 2) {
        if (!validSlices(k, sk)) continue;
        const c = w.cost(mode, n, sk);
        if (c < limit and c < best_cost) {
            best = sk;
            best_cost = c;
        }
    }
    return best;
}

/// TF_QMMF_WAVE_SPLITK (default 0): sm_12x decode projections pin K slices to fill whole SM waves.
pub fn waveSplitEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_QMMF_WAVE_SPLITK", false);
}

/// Pin `w` to wave-balanced K slices on sm_12x when `enabled` is true; off/pinned/other modes skip CUDA.
pub fn waveWeightFor(enabled: bool, d: *const Driver, w: q.Weight) !q.Weight {
    if (!enabled or w.sk != 0 or w.n == 0 or !(w.mode == .bf16 or w.mode == .mxfp8 or w.mode == .fp4)) return w;
    var dev: abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var major: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
    if (major < 12) return w;
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
    const base = q.splitK(w.n, w.k);
    const sk = waveSplitK(w.mode, w.n, w.k, try Wave.forDevice(@intCast(@max(sms, 1))), base);
    if (sk == base) return w;
    return q.pinned(w, sk) catch w;
}

/// Pin `w` to wave-balanced K slices on sm_12x when TF_QMMF_WAVE_SPLITK=1; leaves pinned or other modes untouched.
pub fn waveWeight(d: *const Driver, w: q.Weight) !q.Weight {
    if (w.sk != 0 or w.n == 0 or !(w.mode == .bf16 or w.mode == .mxfp8 or w.mode == .fp4)) return w;
    return waveWeightFor(try waveSplitEnabled(), d, w);
}
