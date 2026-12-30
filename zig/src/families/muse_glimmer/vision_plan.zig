//! Muse Glimmer 1.5's host-only image plan (windows, position taps, rotary, merge) and vision weight decoders.
const std = @import("std");
const VisionConfig = @import("vision_config.zig").VisionConfig;

const Allocator = std.mem.Allocator;

pub const Span = struct { start: u32, len: u32 };

/// One image's host tables, every row in window order (transformers' get_vision_window_index).
pub const Plan = struct {
    gh: u32,
    gw: u32,
    /// Window-ordered row -> raster patch.
    perm: []u32,
    /// Each window's rows, in order; together they cover every row once.
    windows: []Span,
    /// grid_sample's four taps a row (h0 w0, h0 w1, h1 w0, h1 w1) into the position table, and their weights.
    tap_idx: []i32,
    tap_w: []f32,
    /// The rotary's fp32 cos and sin [rows, head_dim / 2]: the column's angles, then the row's (matching CUDA).
    cos: []f32,
    sin: []f32,
    /// Merged row o's four window-ordered sources, src[4 o + q], q = 2 dy + dx.
    merge_src: []u32,

    pub fn rows(p: *const Plan) u32 {
        return p.gh * p.gw;
    }

    pub fn tokens(p: *const Plan) u32 {
        return p.rows() / 4;
    }

    pub fn init(a: Allocator, c: *const VisionConfig, gh: u32, gw: u32) !Plan {
        if (gh == 0 or gw == 0 or c.merge_size != 2 or gh % c.merge_size != 0 or gw % c.merge_size != 0) return error.InvalidVisionGrid;
        if (c.pos_emb_height == 0 or c.pos_emb_width == 0 or c.pos_emb_height != c.pos_emb_width) return error.InvalidVisionGrid;
        if (c.num_attention_heads == 0 or c.hidden_size == 0 or c.hidden_size % c.num_attention_heads != 0) return error.InvalidVisionGrid;
        const n64 = std.math.mul(u64, gh, gw) catch return error.InvalidVisionGrid;
        if (n64 > std.math.maxInt(u32)) return error.InvalidVisionGrid;
        const n: usize = @intCast(n64);
        const half: usize = c.headDim() / 2;
        if (half == 0 or half % 2 != 0) return error.InvalidVisionGrid;
        var p: Plan = .{ .gh = gh, .gw = gw, .perm = &.{}, .windows = &.{}, .tap_idx = &.{}, .tap_w = &.{}, .cos = &.{}, .sin = &.{}, .merge_src = &.{} };
        errdefer p.deinit(a);
        p.perm = try a.alloc(u32, n);
        const inv = try a.alloc(u32, n);
        defer a.free(inv);
        const win = c.pos_emb_height; // window_size / patch_size: 448 / 14
        const n_win = ((gh + win - 1) / win) * ((gw + win - 1) / win);
        p.windows = try a.alloc(Span, n_win);
        var at: u32 = 0;
        var wi: usize = 0;
        var wr: u32 = 0;
        while (wr < gh) : (wr += win) {
            var wc: u32 = 0;
            while (wc < gw) : (wc += win) {
                const start = at;
                for (wr..@min(wr + win, gh)) |r| for (wc..@min(wc + win, gw)) |col| {
                    const orig: u32 = @intCast(r * gw + col);
                    p.perm[at] = orig;
                    inv[orig] = at;
                    at += 1;
                };
                p.windows[wi] = .{ .start = start, .len = at - start };
                wi += 1;
            }
        }

        p.tap_idx = try a.alloc(i32, n * 4);
        p.tap_w = try a.alloc(f32, n * 4);
        p.cos = try a.alloc(f32, n * half);
        p.sin = try a.alloc(f32, n * half);
        const side = c.pos_emb_height;
        const quarter = half / 2;
        var inv_freq: [64]f64 = undefined;
        if (quarter > inv_freq.len) return error.InvalidVisionGrid;
        const theta: f64 = @floatCast(c.rope_theta);
        for (0..quarter) |j| {
            const e: f64 = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half));
            inv_freq[j] = 1.0 / std.math.pow(f64, theta, e);
        }
        const gh_eff = if (c.use_ij_pos_encoding) gh else gw;
        const gw_eff = if (c.use_ij_pos_encoding) gw else gh;
        for (p.perm, 0..) |orig, r| {
            const row = orig / gw;
            const col = orig % gw;
            const py = orig / gw_eff;
            const px = orig % gw_eff;
            const h = axisTaps(py, gh_eff, side);
            const w = axisTaps(px, gw_eff, side);
            for (0..2) |i| for (0..2) |j| {
                p.tap_idx[r * 4 + i * 2 + j] = @intCast(h.tap[i] * side + w.tap[j]);
                p.tap_w[r * 4 + i * 2 + j] = h.w[i] * w.w[j];
            };
            // transformers: positions (h, w) flipped to (w, h), plus one; cos = [f(w), f(h)] in f64->f32 (CUDA parity)
            const pos = [2]f64{ @floatFromInt(col + 1), @floatFromInt(row + 1) };
            for (0..2) |axis| for (0..quarter) |j| {
                const angle = pos[axis] * inv_freq[j];
                p.cos[r * half + axis * quarter + j] = @floatCast(@cos(angle));
                p.sin[r * half + axis * quarter + j] = @floatCast(@sin(angle));
            };
        }

        p.merge_src = try a.alloc(u32, n);
        const ow = gw / 2;
        for (0..n / 4) |o| {
            const by = o / ow;
            const bx = o % ow;
            for (0..4) |q| {
                const raster = (2 * by + q / 2) * gw + 2 * bx + q % 2;
                p.merge_src[o * 4 + q] = inv[raster];
            }
        }
        return p;
    }

    pub fn deinit(p: *Plan, a: Allocator) void {
        a.free(p.perm);
        a.free(p.windows);
        a.free(p.tap_idx);
        a.free(p.tap_w);
        a.free(p.cos);
        a.free(p.sin);
        a.free(p.merge_src);
        p.* = undefined;
    }
};

const Taps = struct { tap: [2]u32, w: [2]f32 };

/// Bilinear align_corners=False zero-padded axis taps, rounding `side / size` first to match CUDA vision.cu.
fn axisTaps(index: u32, size: u32, side: u32) Taps {
    const scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(size));
    const pos: f32 = (@as(f32, @floatFromInt(index)) + 0.5) * scale - 0.5;
    const fl: i64 = @intFromFloat(@floor(pos));
    const ce: i64 = fl + 1;
    const frac: f32 = pos - @as(f32, @floatFromInt(fl));
    const side_i: i64 = side;
    const fl_ok = fl >= 0 and fl < side_i;
    const ce_ok = ce >= 0 and ce < side_i;
    return .{
        .tap = .{
            @intCast(std.math.clamp(fl, 0, side_i - 1)),
            @intCast(std.math.clamp(ce, 0, side_i - 1)),
        },
        .w = .{
            if (fl_ok) 1.0 - frac else 0.0,
            if (ce_ok) frac else 0.0,
        },
    };
}

/// fp32 to bf16 bits, nearest with ties to even (NaN kept).
pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// OCP e4m3fn (no infinities, S.1111.111 NaN).
pub fn e4m3(b: u8) f32 {
    const e: u32 = (b >> 3) & 0xf;
    const m: f32 = @floatFromInt(b & 7);
    const mag: f32 = if (e == 0xf and (b & 7) == 7)
        std.math.nan(f32)
    else if (e == 0)
        m * 0x1p-9
    else
        std.math.ldexp(1.0 + m / 8.0, @as(i32, @intCast(e)) - 7);
    return if (b & 0x80 != 0) -mag else mag;
}

/// OCP e8m0 scale: 2^(s - 127), 0xff NaN.
pub fn e8m0(s: u8) f32 {
    if (s == 0xff) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1.0), @as(i32, s) - 127);
}

const e2m1_lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

/// MXFP8 [out, in]: e4m3 codes times one e8m0 scale per 32 inputs, to bf16 (exact: 3 mantissa bits in 8).
pub fn mxfp8(out: []u16, codes: []const u8, scales: []const u8, rows: usize, cols: usize) !void {
    if (cols % 32 != 0 or codes.len != rows * cols or scales.len != rows * cols / 32 or out.len != rows * cols) return error.InvalidShape;
    for (0..rows) |r| for (0..cols) |c| {
        const i = r * cols + c;
        out[i] = bf16Bits(e4m3(codes[i]) * e8m0(scales[r * (cols / 32) + c / 32]));
    };
}

/// W4A16 NVFP4 [out, in]: e2m1 pairs (low nibble first), one e4m3 scale per 16 inputs times the fp32 scale_2.
pub fn nvfp4(out: []u16, packed_codes: []const u8, scales: []const u8, scale2: f32, rows: usize, cols: usize) !void {
    if (cols % 16 != 0 or packed_codes.len != rows * cols / 2 or scales.len != rows * cols / 16 or out.len != rows * cols) return error.InvalidShape;
    for (0..rows) |r| for (0..cols / 16) |g| {
        const sc = e4m3(scales[r * (cols / 16) + g]) * scale2;
        for (0..8) |j| {
            const b = packed_codes[(r * cols + g * 16) / 2 + j];
            const i = r * cols + g * 16 + 2 * j;
            out[i] = bf16Bits(e2m1_lut[b & 0xf] * sc);
            out[i + 1] = bf16Bits(e2m1_lut[b >> 4] * sc);
        }
    };
}

test "window order covers each patch once, 32 x 32 windows in raster order, merge blocks stay in a window" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 66, 34);
    defer p.deinit(a);
    try std.testing.expectEqual(@as(usize, 3 * 2), p.windows.len);
    try std.testing.expectEqual(Span{ .start = 0, .len = 32 * 32 }, p.windows[0]);
    try std.testing.expectEqual(Span{ .start = 32 * 32, .len = 32 * 2 }, p.windows[1]);
    try std.testing.expectEqual(@as(u32, 66 * 34), p.windows[5].start + p.windows[5].len);
    try std.testing.expectEqual(@as(u32, 34), p.perm[32]); // window 0's second row: raster (1, 0)
    var seen = try a.alloc(bool, p.rows());
    defer a.free(seen);
    @memset(seen, false);
    for (p.perm) |o| {
        try std.testing.expect(!seen[o]);
        seen[o] = true;
    }
    for (0..p.tokens()) |o| {
        const want_raster = (2 * (o / 17)) * 34 + 2 * (o % 17);
        try std.testing.expectEqual(@as(u32, @intCast(want_raster)), p.perm[p.merge_src[o * 4]]);
        try std.testing.expectEqual(@as(u32, @intCast(want_raster + 34 + 1)), p.perm[p.merge_src[o * 4 + 3]]);
    }
}

test "position taps: a 32 x 32 grid takes the table's own rows, weight one" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 32, 32);
    defer p.deinit(a);
    for (p.perm, 0..) |orig, r| {
        var sum: f32 = 0;
        for (0..4) |t| {
            sum += p.tap_w[r * 4 + t];
            if (p.tap_w[r * 4 + t] == 1.0) try std.testing.expectEqual(@as(i32, @intCast(orig)), p.tap_idx[r * 4 + t]);
        }
        try std.testing.expectEqual(@as(f32, 1.0), sum);
    }
}

test "rotary angles: row (0, 0) is position (1, 1), the column's quarter first" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    var p = try Plan.init(a, &c, 2, 4);
    defer p.deinit(a);
    // window order of a 2 x 4 grid is raster; row 1 is (h 0, w 1): column position 2, row position 1
    try std.testing.expectEqual(@as(f32, @floatCast(@cos(@as(f64, 2.0)))), p.cos[48]);
    try std.testing.expectEqual(@as(f32, @floatCast(@cos(@as(f64, 1.0)))), p.cos[48 + 24]);
}

test "decoders: e4m3, e8m0, e2m1 values and the nibble order" {
    try std.testing.expectEqual(@as(f32, 448.0), e4m3(0x7e));
    try std.testing.expect(std.math.isNan(e4m3(0x7f)));
    try std.testing.expectEqual(@as(f32, 0x1p-9), e4m3(0x01));
    try std.testing.expectEqual(@as(f32, -1.0), e4m3(0xb8));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0(127));
    var out: [32]u16 = undefined;
    var codes: [16]u8 = @splat(0);
    codes[0] = 0x72; // element 0: 1.0, element 1: 6.0
    const scales = [2]u8{ 0x38, 0x38 }; // 1.0
    try nvfp4(&out, &codes, &scales, 2.0, 1, 32);
    try std.testing.expectEqual(bf16Bits(2.0), out[0]);
    try std.testing.expectEqual(bf16Bits(12.0), out[1]);
    var m: [32]u16 = undefined;
    var mc: [32]u8 = @splat(0x38);
    const ms = [1]u8{128};
    try mxfp8(&m, &mc, &ms, 1, 32);
    try std.testing.expectEqual(bf16Bits(2.0), m[31]);
    try std.testing.expectError(error.InvalidShape, mxfp8(&m, &mc, &ms, 1, 16));
}

test "Plan.init refuses zero position-table sides and overflowing grids" {
    const a = std.testing.allocator;
    var bad: VisionConfig = .{};
    bad.pos_emb_height = 0;
    bad.pos_emb_width = 0;
    try std.testing.expectError(error.InvalidVisionGrid, Plan.init(a, &bad, 2, 2));
    const c: VisionConfig = .{};
    try std.testing.expectError(error.InvalidVisionGrid, Plan.init(a, &c, 1 << 16, 1 << 16));
}

test "use_ij_pos_encoding=false matches CUDA vision.cu rectangular grid addressing" {
    const a = std.testing.allocator;
    var c_ij: VisionConfig = .{};
    c_ij.use_ij_pos_encoding = true;
    var c_xy: VisionConfig = .{};
    c_xy.use_ij_pos_encoding = false;

    const gh: u32 = 2;
    const gw: u32 = 6;
    var p_ij = try Plan.init(a, &c_ij, gh, gw);
    defer p_ij.deinit(a);
    var p_xy = try Plan.init(a, &c_xy, gh, gw);
    defer p_xy.deinit(a);

    const side: u32 = c_xy.pos_emb_height;
    var any_diff = false;
    for (p_xy.perm, 0..) |orig, r| {
        // Exact replica of zig/kernels/cuda/muse_glimmer/vision.cu:54-83 for use_ij=0.
        const py = orig / gh;
        const px = orig % gh;
        const h_pos = (@as(f32, @floatFromInt(py)) + 0.5) * (@as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gw))) - 0.5;
        const w_pos = (@as(f32, @floatFromInt(px)) + 0.5) * (@as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gh))) - 0.5;
        const hf: i32 = @intFromFloat(@floor(h_pos));
        const wf: i32 = @intFromFloat(@floor(w_pos));
        const hc = hf + 1;
        const wc = wf + 1;
        const h_frac = h_pos - @as(f32, @floatFromInt(hf));
        const w_frac = w_pos - @as(f32, @floatFromInt(wf));
        const hf_ok = hf >= 0 and hf < @as(i32, @intCast(side));
        const hc_ok = hc >= 0 and hc < @as(i32, @intCast(side));
        const wf_ok = wf >= 0 and wf < @as(i32, @intCast(side));
        const wc_ok = wc >= 0 and wc < @as(i32, @intCast(side));
        const hf_c: u32 = @intCast(std.math.clamp(hf, 0, @as(i32, @intCast(side)) - 1));
        const hc_c: u32 = @intCast(std.math.clamp(hc, 0, @as(i32, @intCast(side)) - 1));
        const wf_c: u32 = @intCast(std.math.clamp(wf, 0, @as(i32, @intCast(side)) - 1));
        const wc_c: u32 = @intCast(std.math.clamp(wc, 0, @as(i32, @intCast(side)) - 1));
        const om_h = 1.0 - h_frac;
        const om_w = 1.0 - w_frac;
        const want_idx = [4]i32{
            @intCast(hf_c * side + wf_c),
            @intCast(hf_c * side + wc_c),
            @intCast(hc_c * side + wf_c),
            @intCast(hc_c * side + wc_c),
        };
        const want_w = [4]f32{
            if (hf_ok and wf_ok) om_h * om_w else 0.0,
            if (hf_ok and wc_ok) om_h * w_frac else 0.0,
            if (hc_ok and wf_ok) h_frac * om_w else 0.0,
            if (hc_ok and wc_ok) h_frac * w_frac else 0.0,
        };
        for (0..4) |t| {
            try std.testing.expectEqual(want_idx[t], p_xy.tap_idx[r * 4 + t]);
            try std.testing.expectEqual(@as(u32, @bitCast(want_w[t])), @as(u32, @bitCast(p_xy.tap_w[r * 4 + t])));
            if (p_xy.tap_idx[r * 4 + t] != p_ij.tap_idx[r * 4 + t]) any_diff = true;
        }
    }
    try std.testing.expect(any_diff);
    // RoPE stays keyed on (col+1, row+1) independent of use_ij_pos_encoding.
    try std.testing.expectEqualSlices(f32, p_ij.cos, p_xy.cos);
    try std.testing.expectEqualSlices(f32, p_ij.sin, p_xy.sin);
}

test "position interpolation on 2x26 grid matches CUDA rounded side/size division bit-for-bit" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    const gh: u32 = 2;
    const gw: u32 = 26;
    const side: u32 = c.pos_emb_height;
    var p = try Plan.init(a, &c, gh, gw);
    defer p.deinit(a);

    var old_diverged: usize = 0;
    for (p.perm, 0..) |orig, r| {
        const py = orig / gw;
        const px = orig % gw;
        const h_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gh));
        const w_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gw));
        const h_pos: f32 = (@as(f32, @floatFromInt(py)) + 0.5) * h_scale - 0.5;
        const w_pos: f32 = (@as(f32, @floatFromInt(px)) + 0.5) * w_scale - 0.5;
        const hf: i32 = @intFromFloat(@floor(h_pos));
        const wf: i32 = @intFromFloat(@floor(w_pos));
        const h_frac: f32 = h_pos - @as(f32, @floatFromInt(hf));
        const w_frac: f32 = w_pos - @as(f32, @floatFromInt(wf));
        const want_w = [4]f32{
            (1.0 - h_frac) * (1.0 - w_frac),
            (1.0 - h_frac) * w_frac,
            h_frac * (1.0 - w_frac),
            h_frac * w_frac,
        };
        for (0..4) |t| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_w[t])), @as(u32, @bitCast(p.tap_w[r * 4 + t])));
        }
        // Negative control: multiplying before dividing diverges on 2x26.
        const old_w_pos: f32 = ((@as(f32, @floatFromInt(px)) + 0.5) * @as(f32, @floatFromInt(side))) / @as(f32, @floatFromInt(gw)) - 0.5;
        if (@as(u32, @bitCast(old_w_pos)) != @as(u32, @bitCast(w_pos))) old_diverged += 1;
    }
    try std.testing.expect(old_diverged > 0);
    // Patch (py=0, px=21): find its merge-ordered row and pin the 0xbc9d vs 0xbc9e BF16 boundary.
    const row_21 = std.mem.indexOfScalar(u32, p.perm, 21).?;
    const tap0_cuda = p.tap_w[row_21 * 4];
    const old_pos_21: f32 = ((@as(f32, 21.0) + 0.5) * @as(f32, @floatFromInt(side))) / @as(f32, @floatFromInt(gw)) - 0.5;
    const old_frac_21: f32 = old_pos_21 - @floor(old_pos_21);
    const tap0_old: f32 = 0.5 * (1.0 - old_frac_21);
    try std.testing.expectEqual(@as(u32, 0x3c9d8800), @as(u32, @bitCast(tap0_cuda)));
    try std.testing.expectEqual(@as(u32, 0x3c9d8a00), @as(u32, @bitCast(tap0_old)));
    // Tap-0 pos_emb = -1.0 (0xbf80) and x = 9 * 2^-21 separate CUDA (0xbc9d) from ((i+0.5)*side)/size (0xbc9e).
    const x: f32 = 9.0 * 0x1p-21;
    try std.testing.expectEqual(@as(u16, 0xbc9d), bf16Bits(x + tap0_cuda * -1.0));
    try std.testing.expectEqual(@as(u16, 0xbc9e), bf16Bits(x + tap0_old * -1.0));
}
