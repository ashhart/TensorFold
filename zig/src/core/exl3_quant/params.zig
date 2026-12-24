//! EXL3 quantizer parameters, alignment geometry, and validation.
const std = @import("std");
const format = @import("exl3_format");

pub const Codebook = format.Codebook;
pub const Width = format.Width;
pub const hadamard_dim: usize = format.hadamard_dim;
pub const tile_dim: usize = 16;
pub const tile_elems: usize = 256;
pub const num_states: usize = 65536;

/// Per-layer quantization options controlling codebook, precision, and refinement.
pub const Options = struct {
    width: Width = .{ .halves = 8 },
    codebook: Codebook = .mul1,
    seed: u64 = 0x5446_4558_4C33_0001,
    /// Fold per-output-column RMS scales into svh before rotation.
    out_scales: bool = true,
    /// Apply closed-form post-quantization svh least-squares refit.
    refit_svh: bool = true,
    /// Initial relative diagonal damping for Hessian Cholesky (scaled by mean diag).
    damp: f64 = 0.01,
    /// Number of tiles processed concurrently on GPU (0 = auto from memory budget).
    tile_batch: u32 = 0,
    /// Soft workspace budget in MiB for GPU ping-pong DP and traceback buffers.
    workspace_mib: u32 = 512,
    /// Use 12-bit Threadgroup-SRAM DDFSE Viterbi (`tf_exl3q_viterbi_tiles_fast`) instead of exact 16-bit DP.
    fast_sram: bool = false,
    /// Input-channel Hessian salience exponent for suh balancing (0.0 = disabled, 0.05..0.35).
    suh_alpha: f32 = 0.0,
    /// Output-channel Fisher sensitivity exponent for svh balancing (0.0 = disabled, 0.05..0.35).
    svh_gamma: f32 = 0.0,
    /// Optional per-output-channel sensitivity vector [n_orig] (e.g. diagonal Fisher H_out).
    out_sens: ?[]const f32 = null,
    /// Run a 2nd LDLQ pass using refitted svh and monotonically keep the lower-proxy_err result.
    refine_pass: bool = false,
    /// Optimize trellis operating-point scale per 128-column Hadamard group with Hessian/Fisher weighting.
    per_group_g: bool = false,
    /// Pass Cholesky intra-tile diagonal Hessian weights diag(R_bb^T R_bb) into Viterbi DP.
    intra_tile_weights: bool = false,
    /// Permute 128-row Hadamard blocks by ascending Hessian trace so highest-trace blocks quantize first.
    block_actorder: bool = false,
};

/// Quality telemetry returned for one quantized projection.
pub const Stats = struct {
    k_orig: usize,
    n_orig: usize,
    k_pad: usize,
    n_pad: usize,
    /// Relative Frobenius weight error ||W - W_hat||_F / ||W||_F.
    rel_err: f64,
    /// Relative Hessian-weighted proxy error sqrt(tr(dW^T H dW) / tr(W^T H W)).
    proxy_err: f64,
    /// Signal-to-noise ratio in dB (-20 * log10(rel_err)).
    snr_db: f64,
    /// Final damping factor accepted by the block-LDL Cholesky solver.
    damp_used: f64,
    /// True when fallback to data-free (H = I) occurred or no Hessian was supplied.
    data_free: bool,
};

/// Owned output buffers of one quantized EXL3 linear layer.
pub const QuantizedLayer = struct {
    trellis: []i16,
    suh: []f16,
    svh: []f16,
    k: usize,
    n: usize,
    width: Width,
    codebook: Codebook,
    stats: Stats,

    pub fn deinit(self: *QuantizedLayer, gpa: std.mem.Allocator) void {
        gpa.free(self.trellis);
        gpa.free(self.suh);
        gpa.free(self.svh);
        self.* = undefined;
    }

    pub fn tileCount(self: QuantizedLayer) usize {
        return (self.k / tile_dim) * (self.n / tile_dim);
    }
};

/// Rounds a dimension up to the next multiple of 128 required by EXL3 Hadamard blocks.
pub fn pad128(dim: usize) !usize {
    if (dim == 0) return error.InvalidShape;
    const rem = dim % hadamard_dim;
    if (rem == 0) return dim;
    return std.math.add(usize, dim, hadamard_dim - rem);
}

/// Validates width and codebook compatibility against the EXL3 format specification.
pub fn validateWidth(w: Width, cb: Codebook) !void {
    if (w.halves < 2 or w.halves > 16) return error.UnsupportedExl3Width;
    if (w.isHalf() and (cb != .mul1 or w.halves > 7)) return error.UnsupportedExl3Width;
}

/// Validates all options before launching host or GPU work.
pub fn validateOptions(o: Options) !void {
    try validateWidth(o.width, o.codebook);
    if (!std.math.isFinite(o.damp) or o.damp <= 0.0) return error.InvalidDamping;
    if (!std.math.isFinite(o.suh_alpha) or o.suh_alpha < 0.0 or o.suh_alpha > 0.5) return error.InvalidDamping;
    if (!std.math.isFinite(o.svh_gamma) or o.svh_gamma < 0.0 or o.svh_gamma > 0.5) return error.InvalidDamping;
    if (o.svh_gamma > 0.0) if (o.out_sens) |sens| {
        for (sens) |v| if (!std.math.isFinite(v) or v < 0.0) return error.InvalidDamping;
    };
}

/// Number of new bits emitted into the circular bitstream at tile step p in 0..255.
pub inline fn stepBits(w: Width, p: usize) u5 {
    if (!w.isHalf()) return @intCast(w.halves / 2);
    const ka: u5 = @intCast((w.halves - 1) / 2);
    return ka + @as(u5, @intCast(p & 1));
}

/// Maximum number of new bits per step for a width (ka + 1 for half-bits, bits for integers).
pub inline fn maxStepBits(w: Width) u5 {
    return if (w.isHalf()) @intCast((w.halves + 1) / 2) else @intCast(w.halves / 2);
}

/// Minimum number of new bits per step for a width (ka for half-bits, bits for integers).
pub inline fn minStepBits(w: Width) u5 {
    return if (w.isHalf()) @intCast((w.halves - 1) / 2) else @intCast(w.halves / 2);
}

/// Marker magic value for safetensors codebook identification (null for inst3).
pub fn markerInfo(cb: Codebook) ?struct { name: []const u8, value: u32 } {
    return switch (cb) {
        .inst3 => null,
        .mcg => .{ .name = "mcg", .value = format.McgMul },
        .mul1 => .{ .name = "mul1", .value = format.Mul1Mul },
    };
}

/// Computes the exact RMS of all 65,536 fp16 values of a codebook.
pub fn codebookRms(cb: Codebook) f64 {
    var sum_sq: f64 = 0.0;
    for (0..num_states) |s| {
        const v: f64 = @floatCast(format.codebookValue(cb, @intCast(s)));
        sum_sq += v * v;
    }
    return @sqrt(sum_sq / @as(f64, num_states));
}

/// Computes the maximum absolute fp16 value representable by a codebook.
pub fn codebookMax(cb: Codebook) f64 {
    var max_v: f64 = 0.0;
    for (0..num_states) |s| {
        const av: f64 = @abs(@as(f64, @floatCast(format.codebookValue(cb, @intCast(s)))));
        if (av > max_v) max_v = av;
    }
    return max_v;
}

/// Builds the full 65,536-entry fp32 codebook lookup table matching exl3_format bit-exact.
pub fn buildCodebookTable(cb: Codebook, out: *[num_states]f32) void {
    for (0..num_states) |s| {
        out[s] = @floatCast(format.codebookValue(cb, @intCast(s)));
    }
}

/// Pads row-major [k_orig, n_orig] matrix to zero-padded [k_pad, n_pad] (multiples of 128).
pub fn padMatrix(gpa: std.mem.Allocator, src: []const f32, k_orig: usize, n_orig: usize) !struct {
    data: []f32,
    k_pad: usize,
    n_pad: usize,
} {
    const k_pad = try pad128(k_orig);
    const n_pad = try pad128(n_orig);
    if (src.len != try std.math.mul(usize, k_orig, n_orig)) return error.InvalidShape;
    const total = try std.math.mul(usize, k_pad, n_pad);
    const out = try gpa.alloc(f32, total);
    @memset(out, 0.0);
    for (0..k_orig) |r| {
        @memcpy(out[r * n_pad ..][0..n_orig], src[r * n_orig ..][0..n_orig]);
    }
    return .{ .data = out, .k_pad = k_pad, .n_pad = n_pad };
}

test "padding and step bit counts match exl3_format streamEnds" {
    try std.testing.expectEqual(@as(usize, 128), try pad128(1));
    try std.testing.expectEqual(@as(usize, 128), try pad128(128));
    try std.testing.expectEqual(@as(usize, 256), try pad128(129));
    try validateWidth(.{ .halves = 3 }, .mul1);
    try validateWidth(.{ .halves = 5 }, .mul1);
    try validateWidth(.{ .halves = 7 }, .mul1);
    try std.testing.expectError(error.UnsupportedExl3Width, validateWidth(.{ .halves = 3 }, .mcg));
    try std.testing.expectError(error.UnsupportedExl3Width, validateWidth(.{ .halves = 9 }, .mul1));

    const widths = [_]u16{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 };
    for (widths) |h| {
        const w: Width = .{ .halves = h };
        var ends: [256]u32 = undefined;
        format.streamEnds(w, &ends);
        var prev: u32 = 0;
        for (0..256) |p| {
            try std.testing.expectEqual(ends[p] - prev, @as(u32, stepBits(w, p)));
            prev = ends[p];
        }
        try std.testing.expectEqual(@as(u32, 128 * h), prev);
    }
}
