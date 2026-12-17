//! Opt-in fused single-TG Qwen4 MoE router, bitonic Top-K, FP32 softmax, and shared-gate Metal contract.
const std = @import("std");

pub const switch_name = "TF_QWEN4_FUSED_ROUTER";
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3_router_fused.metal");
pub const kernel_r1 = "qwen4_moe_exl3_fused_router_topk_r1";
pub const kernel_m = "qwen4_moe_exl3_fused_router_topk_m";

pub const max_staged_hidden: usize = 2048;
pub const max_experts: usize = 256;
pub const max_top_k: usize = 16;
pub const tg_threads: usize = 256;
pub const tg_memory_bytes: usize = 5120;

/// Exact C ABI struct matching Qwen4FusedRouterArgs in moe_exl3_router_fused.metal.
pub const Args = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    has_shared: u32,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Args) != 24 or @alignOf(Args) != 4) {
        @compileError("Qwen4FusedRouterArgs layout differs from moe_exl3_router_fused.metal");
    }
}

/// Whether this process opted into the fused single-TG router kernel; malformed values are refused.
pub fn requested() !bool {
    return @import("sys").environment.read(bool, switch_name, false);
}

pub const Plan = struct {
    args: Args,
    single_row: bool,
    grid_x: usize,
    threads: usize,
};

/// Validates shape and 16-byte alignment constraints for the TG-staged fused router kernel.
pub fn plan(
    rows: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    has_shared: bool,
    x_offset: usize,
    rw_offset: usize,
    srw_offset: usize,
) !Plan {
    if (rows == 0 or rows > std.math.maxInt(u32)) return error.Qwen4RouterShape;
    if (hidden == 0 or hidden > max_staged_hidden or (hidden & 7) != 0) return error.Qwen4RouterShape;
    if (num_experts == 0 or num_experts > max_experts) return error.Qwen4RouterShape;
    if (top_k == 0 or top_k > max_top_k or top_k > num_experts) return error.Qwen4RouterShape;
    if (rows >= 32 and num_experts >= 32) return error.Qwen4RouterShape;
    if ((x_offset & 15) != 0 or (rw_offset & 15) != 0) return error.Qwen4RouterAlignment;
    if (has_shared and (srw_offset & 15) != 0) return error.Qwen4RouterAlignment;
    _ = try std.math.mul(usize, try std.math.mul(usize, rows, hidden), 2);
    _ = try std.math.mul(usize, try std.math.mul(usize, rows, top_k), 4);
    return .{
        .args = .{
            .rows = @intCast(rows),
            .hidden = @intCast(hidden),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
            .has_shared = @intFromBool(has_shared),
        },
        .single_row = rows == 1,
        .grid_x = rows,
        .threads = tg_threads,
    };
}

/// Returns true when the given dimensions and offsets satisfy the fused router kernel contract.
pub fn canHandle(
    rows: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    has_shared: bool,
    x_offset: usize,
    rw_offset: usize,
    srw_offset: usize,
) bool {
    _ = plan(rows, hidden, num_experts, top_k, has_shared, x_offset, rw_offset, srw_offset) catch return false;
    return true;
}

pub fn Pipes(comptime M: type) type {
    return struct {
        const Self = @This();
        r1: M.Pipeline,
        multi: M.Pipeline,

        /// Compiles both single-row and multi-row fused router pipelines and checks threadgroup limits.
        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const r1 = try M.Pipeline.init(device, lib, kernel_r1, false);
            errdefer r1.deinit();
            if (r1.maxThreads() < tg_threads or r1.simdWidth() != 32) return error.Qwen4RouteThreadLimit;
            const multi = try M.Pipeline.init(device, lib, kernel_m, false);
            errdefer multi.deinit();
            if (multi.maxThreads() < tg_threads or multi.simdWidth() != 32) return error.Qwen4RouteThreadLimit;
            return .{ .r1 = r1, .multi = multi };
        }

        pub fn deinit(self: *Self) void {
            self.multi.deinit();
            self.r1.deinit();
            self.* = undefined;
        }

        /// Encodes the fused single-TG (or 1-TG-per-row) router + Top-K + shared-gate dispatch.
        pub fn encode(
            self: *const Self,
            enc: M.ComputeEncoder,
            p: Plan,
            x_buf: M.Buffer,
            x_off: usize,
            rw_buf: M.Buffer,
            rw_off: usize,
            srw_buf: M.Buffer,
            srw_off: usize,
            picks_buf: M.Buffer,
            picks_off: usize,
            weights_buf: M.Buffer,
            weights_off: usize,
            sg_buf: M.Buffer,
            sg_off: usize,
            with_barrier: bool,
        ) void {
            enc.setPipeline(if (p.single_row) self.r1 else self.multi);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(rw_buf, rw_off, 1);
            enc.setBuffer(srw_buf, srw_off, 2);
            enc.setBuffer(picks_buf, picks_off, 3);
            enc.setBuffer(weights_buf, weights_off, 4);
            enc.setBuffer(sg_buf, sg_off, 5);
            enc.setBytes(std.mem.asBytes(&p.args), 6);
            enc.dispatchGroups(M.Size.of(p.grid_x, 1, 1), M.Size.of(p.threads, 1, 1));
            if (with_barrier) enc.barrier();
        }
    };
}

/// Converts raw IEEE BF16 bits to f32 without rounding loss.
pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Rounds f32 to IEEE BF16 round-to-nearest-even, quieting NaN to match Metal bfloat().
pub fn f32ToBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((b >> 16) | 0x40);
    const lsb = (b >> 16) & 1;
    const rounded = b +% 0x7fff +% lsb;
    return @truncate(rounded >> 16);
}

/// Exact Metal total order matching q4_fused_route_better and moe_contract.zig.
pub fn routeBetter(v: f32, id: i32, best_v: f32, best_id: i32) bool {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (std.math.isNan(v)) return !std.math.isNan(best_v) or id < best_id;
    if (std.math.isNan(best_v)) return false;
    return v > best_v or (v == best_v and id < best_id);
}

/// Deterministic FP32 pairwise dot product of 8 BF16 values matching q4_fused_router_dot8.
pub fn dot8(x: *const [8]u16, w: *const [8]u16) f32 {
    const p0 = (bf16ToF32(w[0]) * bf16ToF32(x[0]) + bf16ToF32(w[1]) * bf16ToF32(x[1])) +
        (bf16ToF32(w[2]) * bf16ToF32(x[2]) + bf16ToF32(w[3]) * bf16ToF32(x[3]));
    const p1 = (bf16ToF32(w[4]) * bf16ToF32(x[4]) + bf16ToF32(w[5]) * bf16ToF32(x[5])) +
        (bf16ToF32(w[6]) * bf16ToF32(x[6]) + bf16ToF32(w[7]) * bf16ToF32(x[7]));
    return p0 + p1;
}

/// Unfused CPU FP32 reference: full BF16 logits, exact sort, FP32 softmax, and shared-gate dot product.
pub fn refUnfusedRoute(
    a: std.mem.Allocator,
    x: []const u16,
    router_w: []const u16,
    shared_w: ?[]const u16,
    rows: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    picks_out: []i32,
    weights_out: []u16,
    shared_gate_out: ?[]u16,
) !void {
    _ = try plan(rows, hidden, num_experts, top_k, shared_w != null, 0, 0, 0);
    if (x.len != rows * hidden or router_w.len != num_experts * hidden) return error.Qwen4RouterShape;
    if (picks_out.len != rows * top_k or weights_out.len != rows * top_k) return error.Qwen4RouterShape;
    if (shared_w) |sw| {
        if (sw.len != hidden) return error.Qwen4RouterShape;
        const sg = shared_gate_out orelse return error.Qwen4RouterShape;
        if (sg.len != rows) return error.Qwen4RouterShape;
    }
    const Ranked = struct {
        v: f32,
        id: i32,
        fn less(_: void, lhs: @This(), rhs: @This()) bool {
            return routeBetter(lhs.v, lhs.id, rhs.v, rhs.id);
        }
    };
    const logits = try a.alloc(u16, num_experts);
    defer a.free(logits);
    const ranked = try a.alloc(Ranked, num_experts);
    defer a.free(ranked);
    for (0..rows) |row| {
        const xr = x[row * hidden ..][0..hidden];
        for (0..num_experts) |e| {
            const wr = router_w[e * hidden ..][0..hidden];
            logits[e] = f32ToBf16(@import("metal_router_order.zig").unfused(xr, wr));
            ranked[e] = .{ .v = bf16ToF32(logits[e]), .id = @intCast(e) };
        }
        std.mem.sort(Ranked, ranked, {}, Ranked.less);
        const hi = ranked[0].v;
        var exps: [max_top_k]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..top_k) |k| {
            exps[k] = @exp(ranked[k].v - hi);
            sum += exps[k];
        }
        for (0..top_k) |k| {
            picks_out[row * top_k + k] = ranked[k].id;
            weights_out[row * top_k + k] = f32ToBf16(exps[k] / sum);
        }
        if (shared_w) |sw| {
            shared_gate_out.?[row] = f32ToBf16(@import("metal_router_order.zig").unfused(xr, sw));
        }
    }
}

/// Host simulator of qwen4_moe_exl3_fused_router_topk: TG staging, 8x32 bitonic sort, sg0 merge, softmax.
pub fn simFusedRouter(
    a: std.mem.Allocator,
    x: []const u16,
    router_w: []const u16,
    shared_w: ?[]const u16,
    rows: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    picks_out: []i32,
    weights_out: []u16,
    shared_gate_out: ?[]u16,
) !void {
    _ = try plan(rows, hidden, num_experts, top_k, shared_w != null, 0, 0, 0);
    if (x.len != rows * hidden or router_w.len != num_experts * hidden) return error.Qwen4RouterShape;
    if (picks_out.len != rows * top_k or weights_out.len != rows * top_k) return error.Qwen4RouterShape;
    if (shared_w) |sw| {
        if (sw.len != hidden) return error.Qwen4RouterShape;
        const sg = shared_gate_out orelse return error.Qwen4RouterShape;
        if (sg.len != rows) return error.Qwen4RouterShape;
    }
    const xs = try a.alloc(u16, max_staged_hidden);
    defer a.free(xs);
    const sg_v = try a.alloc(f32, 8 * max_top_k);
    defer a.free(sg_v);
    const sg_id = try a.alloc(i32, 8 * max_top_k);
    defer a.free(sg_id);

    for (0..rows) |row| {
        @memcpy(xs[0..hidden], x[row * hidden ..][0..hidden]);
        for (0..8) |sg| {
            var vals: [32]f32 = undefined;
            var ids: [32]i32 = undefined;
            for (0..32) |lane| {
                const tid = sg * 32 + lane;
                if (tid < num_experts) {
                    const wr = router_w[tid * hidden ..][0..hidden];
                    const do_shared = (tid == 0 and shared_w != null);
                    const acc = @import("metal_router_order.zig").fused(xs[0..hidden], wr);
                    vals[lane] = bf16ToF32(f32ToBf16(acc));
                    ids[lane] = @intCast(tid);
                    if (do_shared) shared_gate_out.?[row] = f32ToBf16(@import("metal_router_order.zig").fused(xs[0..hidden], shared_w.?));
                } else {
                    vals[lane] = -std.math.inf(f32);
                    ids[lane] = -1;
                }
            }
            var stage: usize = 2;
            while (stage <= 32) : (stage <<= 1) {
                var stride: usize = stage >> 1;
                while (stride > 0) : (stride >>= 1) {
                    var next_v = vals;
                    var next_id = ids;
                    for (0..32) |lane| {
                        const partner = lane ^ stride;
                        const want_best_low = (lane & stage) == 0;
                        const is_low = (lane & stride) == 0;
                        const want_better = (is_low == want_best_low);
                        const take = if (want_better)
                            routeBetter(vals[partner], ids[partner], vals[lane], ids[lane])
                        else
                            routeBetter(vals[lane], ids[lane], vals[partner], ids[partner]);
                        if (take) {
                            next_v[lane] = vals[partner];
                            next_id[lane] = ids[partner];
                        }
                    }
                    vals = next_v;
                    ids = next_id;
                }
            }
            for (0..top_k) |k| {
                sg_v[sg * max_top_k + k] = vals[k];
                sg_id[sg * max_top_k + k] = ids[k];
            }
        }
        const cand_count = 8 * top_k;
        var alive: [8 * max_top_k]bool = @splat(false);
        var cv: [8 * max_top_k]f32 = @splat(-std.math.inf(f32));
        var cid: [8 * max_top_k]i32 = @splat(-1);
        for (0..cand_count) |idx| {
            const src_sg = idx / top_k;
            const rank = idx - src_sg * top_k;
            cv[idx] = sg_v[src_sg * max_top_k + rank];
            cid[idx] = sg_id[src_sg * max_top_k + rank];
            alive[idx] = cid[idx] >= 0;
        }
        var out_ids: [max_top_k]i32 = undefined;
        var out_vals: [max_top_k]f32 = undefined;
        for (0..top_k) |k| {
            var best_v: f32 = -std.math.inf(f32);
            var best_id: i32 = -1;
            for (0..cand_count) |idx| {
                if (!alive[idx]) continue;
                if (routeBetter(cv[idx], cid[idx], best_v, best_id)) {
                    best_v = cv[idx];
                    best_id = cid[idx];
                }
            }
            out_ids[k] = best_id;
            out_vals[k] = best_v;
            for (0..cand_count) |idx| {
                if (alive[idx] and cid[idx] == best_id) alive[idx] = false;
            }
        }
        const hi = out_vals[0];
        var sum: f32 = 0.0;
        for (0..top_k) |k| {
            out_vals[k] = @exp(out_vals[k] - hi);
            sum += out_vals[k];
        }
        for (0..top_k) |k| {
            picks_out[row * top_k + k] = out_ids[k];
            weights_out[row * top_k + k] = f32ToBf16(out_vals[k] / sum);
        }
    }
}
