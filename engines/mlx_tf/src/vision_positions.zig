//! vision: Qwen3.5-VL interpolated pos_embed and 2D RoPE tables, refusing geometry their tables cannot hold.
const owner_mod = @import("vision.zig");
const VisionEncoder = owner_mod.VisionEncoder;
const VisionConfig = @import("vision_config.zig").VisionConfig;
const f32ToBf16 = owner_mod.f32ToBf16;
const std = owner_mod.std;

pub const Error = error{InvalidVisionGeometry};

/// Quarter-frequency slots in the RoPE table builder: head_dim / 4 may not exceed this.
pub const max_rope_freqs = 64;

/// Rows the merge-block walk writes for a `grid_h` x `grid_w` grid, each `width` wide; null on overflow.
fn walkedLen(ms: usize, grid_h: u32, grid_w: u32, width: usize) ?usize {
    const rows = std.math.mul(usize, @as(usize, grid_h) / ms * ms, @as(usize, grid_w) / ms * ms) catch return null;
    return std.math.mul(usize, rows, width) catch null;
}

/// Bilinear pos_embed for every patch; `pos` is the [side * side, hidden] table, side = round(sqrt(num_pos)).
pub fn qwenPosEmbed(c: VisionConfig, pos: []const f32, dst: []u16, grid_h: u32, grid_w: u32) Error!void {
    const vh = c.hidden_size;
    const ms = c.spatial_merge_size;
    if (ms == 0) return error.InvalidVisionGeometry;
    const side: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(c.num_position_embeddings)))));
    if (side == 0) return error.InvalidVisionGeometry;
    const side_sq = std.math.mul(usize, side, side) catch return error.InvalidVisionGeometry;
    const table = std.math.mul(usize, side_sq, vh) catch return error.InvalidVisionGeometry;
    if (table > pos.len) return error.InvalidVisionGeometry;
    const need = walkedLen(ms, grid_h, grid_w, vh) orelse return error.InvalidVisionGeometry;
    if (need > dst.len) return error.InvalidVisionGeometry;

    const side_f: f64 = @floatFromInt(side - 1);
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;

    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py = bh * ms + ih;
                    const px = bw * ms + iw;
                    const hy: f64 = if (grid_h > 1) (@as(f64, @floatFromInt(py)) * side_f) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
                    const wx: f64 = if (grid_w > 1) (@as(f64, @floatFromInt(px)) * side_f) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
                    const h0: usize = @intFromFloat(@floor(hy));
                    const w0: usize = @intFromFloat(@floor(wx));
                    const h1: usize = @min(h0 + 1, side - 1);
                    const w1: usize = @min(w0 + 1, side - 1);
                    const dh: f32 = @floatCast(hy - @as(f64, @floatFromInt(h0)));
                    const dw: f32 = @floatCast(wx - @as(f64, @floatFromInt(w0)));

                    const w00 = (1.0 - dh) * (1.0 - dw);
                    const w01 = (1.0 - dh) * dw;
                    const w10 = dh * (1.0 - dw);
                    const w11 = dh * dw;

                    const p00 = pos[(h0 * side + w0) * vh ..][0..vh];
                    const p01 = pos[(h0 * side + w1) * vh ..][0..vh];
                    const p10 = pos[(h1 * side + w0) * vh ..][0..vh];
                    const p11 = pos[(h1 * side + w1) * vh ..][0..vh];
                    const out_row = dst[p_idx * vh ..][0..vh];

                    for (0..vh) |d| {
                        out_row[d] = f32ToBf16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

/// 2D vision RoPE cos/sin tables, [patch, head_dim / 2] each: row frequencies, then column frequencies.
pub fn qwenRopeTables(c: VisionConfig, cos_dst: []f32, sin_dst: []f32, grid_h: u32, grid_w: u32) Error!void {
    if (c.num_heads == 0) return error.InvalidVisionGeometry;
    const hd = c.headDim();
    const half_d = hd / 2;
    const q_d = hd / 4;
    if (q_d > max_rope_freqs) return error.InvalidVisionGeometry;
    const ms = c.spatial_merge_size;
    if (ms == 0) return error.InvalidVisionGeometry;
    const need = walkedLen(ms, grid_h, grid_w, half_d) orelse return error.InvalidVisionGeometry;
    if (need > cos_dst.len or need > sin_dst.len) return error.InvalidVisionGeometry;

    var inv_freq: [max_rope_freqs]f64 = @splat(0.0);
    for (0..q_d) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
    }

    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py: f64 = @floatFromInt(bh * ms + ih);
                    const px: f64 = @floatFromInt(bw * ms + iw);
                    const c_row = cos_dst[p_idx * half_d ..][0..half_d];
                    const s_row = sin_dst[p_idx * half_d ..][0..half_d];
                    for (0..q_d) |i| {
                        const ay = py * inv_freq[i];
                        const ax = px * inv_freq[i];
                        c_row[i] = @floatCast(@cos(ay));
                        s_row[i] = @floatCast(@sin(ay));
                        c_row[q_d + i] = @floatCast(@cos(ax));
                        s_row[q_d + i] = @floatCast(@sin(ax));
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

pub const Methods = struct {
    pub fn computeQwenPosEmbed(self: *const VisionEncoder, dst: []u16, grid_h: u32, grid_w: u32) Error!void {
        return qwenPosEmbed(self.c, self.qwen_pos_f32, dst, grid_h, grid_w);
    }

    pub fn computeQwenRopeTables(self: *const VisionEncoder, cos_dst: []f32, sin_dst: []f32, grid_h: u32, grid_w: u32) Error!void {
        return qwenRopeTables(self.c, cos_dst, sin_dst, grid_h, grid_w);
    }
};
