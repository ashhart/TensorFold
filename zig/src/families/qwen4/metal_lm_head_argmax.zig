//! Opt-in zero-TG-memory 2-stage register-pipelined dual-row BF16 lm_head + fail-closed argmax Metal contract.
const std = @import("std");
const router = @import("metal_fused_router.zig");

pub const switch_name = "TF_QWEN4_FUSED_ARGMAX";
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/lm_head_argmax_p2.metal");
pub const kernel_part = "qwen4_lm_head_argmax_p2_m1";
pub const kernel_join = "qwen4_lm_head_argmax_p2_join";

pub const part_threads: usize = 128;
pub const join_threads: usize = 32;
pub const tg_memory_bytes: usize = 0;
pub const default_cols_per_sg: usize = 64;
pub const nan_sentinel: u32 = 0xFFFF_FFFF;

/// Exact C ABI struct matching Qwen4LmHeadArgmaxArgs in lm_head_argmax_p2.metal.
pub const Args = extern struct {
    rows: u32,
    vocab: u32,
    hidden: u32,
    cols_per_sg: u32,
    num_parts: u32,
    aligned16: u32,
};

comptime {
    if (@sizeOf(Args) != 24 or @alignOf(Args) != 4) {
        @compileError("Qwen4LmHeadArgmaxArgs layout differs from lm_head_argmax_p2.metal");
    }
}

/// Whether this process opted into fused BF16 LM-head greedy argmax; malformed values are refused.
pub fn requested() !bool {
    return @import("sys").environment.read(bool, switch_name, false);
}

pub const Plan = struct {
    args: Args,
    grid_x: usize,
    grid_y: usize,
    parts_u32: usize,
    parts_bytes: usize,
    out_bytes: usize,
};

/// Validates dimensions, computes zero-TG-memory pass-1/pass-2 dispatch geometry and scratch sizes.
pub fn plan(
    rows: usize,
    vocab: usize,
    hidden: usize,
    x_addr: usize,
    w_addr: usize,
    cols_per_sg: usize,
) !Plan {
    if (rows == 0 or rows > std.math.maxInt(u32)) return error.Qwen4LmHeadShape;
    if (vocab == 0 or vocab > std.math.maxInt(u32)) return error.Qwen4LmHeadShape;
    if (hidden == 0 or hidden > std.math.maxInt(u32)) return error.Qwen4LmHeadShape;
    if (cols_per_sg < 2 or (cols_per_sg & 1) != 0 or cols_per_sg > std.math.maxInt(u32)) {
        return error.Qwen4LmHeadShape;
    }
    _ = try std.math.mul(usize, try std.math.mul(usize, rows, hidden), 2);
    _ = try std.math.mul(usize, try std.math.mul(usize, vocab, hidden), 2);
    const num_parts = (vocab + cols_per_sg - 1) / cols_per_sg;
    if (num_parts == 0 or num_parts > std.math.maxInt(u32)) return error.Qwen4LmHeadShape;
    const grid_x = (num_parts + 3) / 4;
    const row_parts = try std.math.mul(usize, rows, num_parts);
    const parts_u32 = try std.math.mul(usize, row_parts, 2);
    const parts_bytes = try std.math.mul(usize, parts_u32, @sizeOf(u32));
    const out_bytes = try std.math.mul(usize, rows, @sizeOf(u32));
    const aligned16: u32 = if ((x_addr & 15) == 0 and (w_addr & 15) == 0 and (hidden & 7) == 0) 1 else 0;
    return .{
        .args = .{
            .rows = @intCast(rows),
            .vocab = @intCast(vocab),
            .hidden = @intCast(hidden),
            .cols_per_sg = @intCast(cols_per_sg),
            .num_parts = @intCast(num_parts),
            .aligned16 = aligned16,
        },
        .grid_x = grid_x,
        .grid_y = rows,
        .parts_u32 = parts_u32,
        .parts_bytes = parts_bytes,
        .out_bytes = out_bytes,
    };
}

/// Fail-closed validation of argmax output token IDs: rejects 0xffffffffu non-finite sentinel or out-of-vocab IDs.
pub fn validateTokens(ids: []const u32, vocab: usize) !void {
    if (vocab == 0) return error.Qwen4LmHeadShape;
    for (ids) |id| {
        if (id == nan_sentinel or id >= vocab) return error.NonFiniteLogit;
    }
}

pub fn Pipes(comptime M: type) type {
    return struct {
        const Self = @This();
        part: M.Pipeline,
        join: M.Pipeline,

        /// Compiles both zero-TG-memory argmax pipelines and validates Apple GPU threadgroup limits.
        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const part = try M.Pipeline.init(device, lib, kernel_part, false);
            errdefer part.deinit();
            if (part.maxThreads() < part_threads or part.simdWidth() != 32) return error.WeightOnlyThreads;
            const join = try M.Pipeline.init(device, lib, kernel_join, false);
            errdefer join.deinit();
            if (join.maxThreads() < join_threads or join.simdWidth() != 32) return error.WeightOnlyThreads;
            return .{ .part = part, .join = join };
        }

        pub fn deinit(self: *Self) void {
            self.join.deinit();
            self.part.deinit();
            self.* = undefined;
        }

        /// Encodes the exact-order dual-row projection pass and the 32-lane join.
        pub fn encode(
            self: *const Self,
            enc: M.ComputeEncoder,
            p: Plan,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            w_off: usize,
            parts_buf: M.Buffer,
            parts_off: usize,
            out_buf: M.Buffer,
            out_off: usize,
        ) void {
            enc.setPipeline(self.part);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w_buf, w_off, 1);
            enc.setBuffer(parts_buf, parts_off, 2);
            enc.setBytes(std.mem.asBytes(&p.args), 3);
            enc.dispatchGroups(M.Size.of(p.grid_x, p.grid_y, 1), M.Size.of(part_threads, 1, 1));
            enc.barrier();
            enc.setPipeline(self.join);
            enc.setBuffer(parts_buf, parts_off, 0);
            enc.setBuffer(out_buf, out_off, 1);
            enc.setBytes(std.mem.asBytes(&p.args), 2);
            enc.dispatchGroups(M.Size.of(p.grid_y, 1, 1), M.Size.of(join_threads, 1, 1));
            enc.barrier();
        }
    };
}

fn leafUpdate(best_v: *f32, best_id: *u32, bad: *bool, sum: f32, col: u32) void {
    const v = router.bf16ToF32(router.f32ToBf16(sum));
    if (!std.math.isFinite(v)) {
        bad.* = true;
        best_v.* = std.math.nan(f32);
        best_id.* = nan_sentinel;
        return;
    }
    if (!bad.* and (best_id.* == nan_sentinel or v > best_v.* or (v == best_v.* and col < best_id.*))) {
        best_v.* = v;
        best_id.* = col;
    }
}

fn mergePair(best_v: *f32, best_id: *u32, ov: f32, oc: u32) void {
    if (std.math.isNan(ov)) {
        best_v.* = std.math.nan(f32);
        best_id.* = nan_sentinel;
        return;
    }
    if (std.math.isNan(best_v.*) or oc == nan_sentinel) return;
    if (best_id.* == nan_sentinel or ov > best_v.* or (ov == best_v.* and oc < best_id.*)) {
        best_v.* = ov;
        best_id.* = oc;
    }
}

/// Unfused CPU FP32 reference: computes full BF16 logits and applies fail-closed lowest-index argmax.
pub fn refArgmaxCpu(
    a: std.mem.Allocator,
    x: []const u16,
    w: []const u16,
    rows: usize,
    vocab: usize,
    hidden: usize,
    aligned16: bool,
    out_ids: []u32,
) !void {
    const p = try plan(rows, vocab, hidden, if (aligned16) 0 else 2, 0, default_cols_per_sg);
    if (x.len != rows * hidden or w.len != vocab * hidden or out_ids.len != rows) return error.Qwen4LmHeadShape;
    const logits = try a.alloc(u16, vocab);
    defer a.free(logits);
    for (0..rows) |row| {
        const xr = x[row * hidden ..][0..hidden];
        for (0..vocab) |col| {
            const wr = w[col * hidden ..][0..hidden];
            logits[col] = router.f32ToBf16(@import("metal_lm_head_order.zig").column(xr, wr, p.args.aligned16 != 0));
        }
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = nan_sentinel;
        var bad = false;
        for (0..vocab) |col| {
            leafUpdate(&best_v, &best_id, &bad, router.bf16ToF32(logits[col]), @intCast(col));
        }
        out_ids[row] = if (bad or std.math.isNan(best_v)) nan_sentinel else best_id;
    }
}

/// Host partition and join simulator using the serving projection's FMA and reduction order.
pub fn simPipelinedArgmax(
    a: std.mem.Allocator,
    x: []const u16,
    w: []const u16,
    rows: usize,
    vocab: usize,
    hidden: usize,
    aligned16: bool,
    cols_per_sg: usize,
    out_ids: []u32,
) !void {
    const p = try plan(rows, vocab, hidden, if (aligned16) 0 else 2, 0, cols_per_sg);
    if (x.len != rows * hidden or w.len != vocab * hidden or out_ids.len != rows) return error.Qwen4LmHeadShape;
    const parts = try a.alloc(u32, p.parts_u32);
    defer a.free(parts);
    const num_parts: usize = p.args.num_parts;

    for (0..rows) |row| {
        const xr = x[row * hidden ..][0..hidden];
        for (0..num_parts) |part| {
            const sg_lo = part * cols_per_sg;
            const sg_hi = if (sg_lo < vocab) @min(sg_lo + cols_per_sg, vocab) else sg_lo;
            var best_v: f32 = -std.math.inf(f32);
            var best_id: u32 = nan_sentinel;
            var bad = false;
            var j0 = sg_lo;
            while (j0 < sg_hi) : (j0 += 2) {
                const j1 = j0 + 1;
                const has1 = j1 < sg_hi;
                const safe_j1 = if (has1) j1 else j0;
                const w0 = w[j0 * hidden ..][0..hidden];
                const w1 = w[safe_j1 * hidden ..][0..hidden];
                const order = @import("metal_lm_head_order.zig");
                leafUpdate(&best_v, &best_id, &bad, order.column(xr, w0, p.args.aligned16 != 0), @intCast(j0));
                if (has1) leafUpdate(&best_v, &best_id, &bad, order.column(xr, w1, p.args.aligned16 != 0), @intCast(j1));
            }
            const at = (row * num_parts + part) * 2;
            parts[at] = @bitCast(if (bad) std.math.nan(f32) else best_v);
            parts[at + 1] = if (bad) nan_sentinel else best_id;
        }
    }

    for (0..rows) |row| {
        var lv: [32]f32 = @splat(-std.math.inf(f32));
        var lid: [32]u32 = @splat(nan_sentinel);
        const base = row * num_parts * 2;
        for (0..32) |lane| {
            var i = lane;
            while (i < num_parts) : (i += 32) {
                const ov: f32 = @bitCast(parts[base + i * 2]);
                const oc = parts[base + i * 2 + 1];
                mergePair(&lv[lane], &lid[lane], ov, oc);
            }
        }
        var o: usize = 16;
        while (o > 0) : (o >>= 1) {
            var next_v = lv;
            var next_id = lid;
            for (0..32) |lane| {
                mergePair(&next_v[lane], &next_id[lane], lv[lane ^ o], lid[lane ^ o]);
            }
            lv = next_v;
            lid = next_id;
        }
        out_ids[row] = if (std.math.isNan(lv[0])) nan_sentinel else lid[0];
    }
}
