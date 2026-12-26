//! Metal compute pipelines and typed encoders for Loop4-HC v3.0 workspace entry, cross-pass mixers and LoopCD.
const std = @import("std");
const loop_cfg = @import("loop4hc_config.zig");
const loop_w = @import("loop4hc_weights.zig");

pub const max_query_dim: usize = 128;
pub const max_rank: usize = 256;

pub const DepthAttendParams = extern struct {
    rows: u32,
    hc_count: u32,
    hidden: u32,
    query_dim: u32,
    prev_count: u32,
    is_entry: u32,
    eps: f32,
};

pub const LowRankAParams = extern struct {
    rows: u32,
    in_dim: u32,
    rank: u32,
};

pub const LowRankBParams = extern struct {
    rows: u32,
    hc_count: u32,
    hidden: u32,
    rank: u32,
    eps: f32,
};

pub const CdHiddenParams = extern struct {
    rows: u32,
    hc_count: u32,
    hidden: u32,
    omega: f32,
    eps: f32,
};

fn inlined(comptime text: []const u8, comptime name: []const u8, comptime part: []const u8) []const u8 {
    @setEvalBranchQuota(1_000_000);
    const include = "#include \"" ++ name ++ "\"\n";
    const at = std.mem.indexOf(u8, text, include).?;
    return text[0..at] ++ part ++ text[at + include.len ..];
}

const loop4hc_src = inlined(@embedFile("../../../kernels/metal/qwen4/loop4hc.metal"), "../core/bf16_round.metal", @embedFile("../../../kernels/metal/core/bf16_round.metal"));

pub fn source() []const u8 {
    return loop4hc_src;
}

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize };
        pub const ScratchViews = struct { tilde: View, cat: View, base_rms: View, mid: View };
        pub const names = [_][]const u8{
            "qwen4_loop4hc_depth_attend",
            "qwen4_loop4hc_lowrank_a",
            "qwen4_loop4hc_lowrank_b_gate",
            "qwen4_loop4hc_cd_hidden",
        };
        device: M.Device,
        pipes: [4]M.Pipeline = undefined,
        count: usize = 0,

        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source(), M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = device };
            errdefer out.deinit();
            for (names) |name| {
                const pipe = try M.Pipeline.init(device, lib, name, false);
                out.pipes[out.count] = pipe;
                out.count += 1;
                if (pipe.maxThreads() < 256 or pipe.simdWidth() != 32) return error.Qwen4Loop4HcThreads;
            }
            return out;
        }

        /// The owner drains its queue before releasing pipelines referenced by earlier encoders.
        pub fn deinit(k: *Self) void {
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            k.* = undefined;
        }

        fn checkView(k: *const Self, v: View, min_bytes: usize, align_bytes: usize) !void {
            if (v.buffer.deviceId() != k.device.id) return error.Qwen4Loop4HcContext;
            if (v.offset > v.buffer.length() or v.len > v.buffer.length() - v.offset or v.len < min_bytes) {
                return error.Qwen4Loop4HcBuffer;
            }
            if (v.offset % align_bytes != 0) return error.Qwen4Loop4HcAlignment;
        }

        fn rangeView(buf: M.Buffer, r: loop_w.Range) View {
            return .{ .buffer = buf, .offset = r.offset, .len = r.bytes };
        }

        fn encodeBridge(
            k: *const Self,
            e: M.ComputeEncoder,
            adp: loop_cfg.Adapter,
            rows: usize,
            is_entry: bool,
            rank: usize,
            weights_buf: M.Buffer,
            q_proj_t: loop_w.Range,
            k_proj_t: loop_w.Range,
            norm_s_w1: loop_w.Range,
            norm_a_w1: loop_w.Range,
            down_a: loop_w.Range,
            up_b: loop_w.Range,
            pass: loop_w.PassLayout,
            base: View,
            prevs: []const View,
            scratch: ScratchViews,
            out: View,
        ) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4Loop4HcContext;
            if (rows == 0 or adp.hc_count == 0 or adp.hidden_size == 0) return error.Qwen4Loop4HcShape;
            if (adp.query_dim == 0 or adp.query_dim > max_query_dim) return error.Qwen4Loop4HcShape;
            if (rank == 0 or rank > max_rank) return error.Qwen4Loop4HcShape;
            if (prevs.len == 0 or prevs.len > loop_w.max_extra_slots) return error.Qwen4Loop4HcShape;

            const s = adp.streamDim();
            const in_dim = if (is_entry) 2 * s else s;
            const bf16_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, s), 2);
            const f32_s = try std.math.mul(usize, try std.math.mul(usize, rows, s), 4);
            const f32_cat = try std.math.mul(usize, try std.math.mul(usize, rows, in_dim), 4);
            const f32_rms = try std.math.mul(usize, try std.math.mul(usize, rows, adp.hc_count), 4);
            const f32_mid = try std.math.mul(usize, try std.math.mul(usize, rows, rank), 4);

            try k.checkView(base, bf16_bytes, 2);
            try k.checkView(out, bf16_bytes, 2);
            for (prevs) |pv| try k.checkView(pv, bf16_bytes, 2);
            try k.checkView(scratch.tilde, f32_s, 4);
            try k.checkView(scratch.cat, f32_cat, 4);
            try k.checkView(scratch.base_rms, f32_rms, 4);
            try k.checkView(scratch.mid, f32_mid, 4);
            const sq_b = try std.math.mul(usize, try std.math.mul(usize, s, adp.query_dim), 4);
            const s_b = try std.math.mul(usize, s, 4);
            const da_b = try std.math.mul(usize, try std.math.mul(usize, rank, in_dim), 4);
            const ub_b = try std.math.mul(usize, try std.math.mul(usize, s, rank), 4);
            const hq_b = try std.math.mul(usize, try std.math.mul(usize, adp.hc_count, adp.query_dim), 4);
            const sb_b = try std.math.mul(usize, try std.math.mul(usize, prevs.len + 1, adp.hc_count), 4);
            for ([_]struct { r: loop_w.Range, need: usize }{
                .{ .r = q_proj_t, .need = sq_b },   .{ .r = k_proj_t, .need = sq_b },
                .{ .r = norm_s_w1, .need = s_b },   .{ .r = norm_a_w1, .need = s_b },
                .{ .r = down_a, .need = da_b },     .{ .r = up_b, .need = ub_b },
                .{ .r = pass.q_emb, .need = hq_b }, .{ .r = pass.slot_bias, .need = sb_b },
                .{ .r = pass.g_a, .need = s_b },    .{ .r = pass.g_b, .need = s_b },
            }) |item| {
                try k.checkView(rangeView(weights_buf, item.r), item.need, 4);
            }

            const p0 = prevs[0];
            const p1 = if (prevs.len > 1) prevs[1] else prevs[0];
            const p2 = if (prevs.len > 2) prevs[2] else prevs[0];

            const dp: DepthAttendParams = .{
                .rows = @intCast(rows),
                .hc_count = @intCast(adp.hc_count),
                .hidden = @intCast(adp.hidden_size),
                .query_dim = @intCast(adp.query_dim),
                .prev_count = @intCast(prevs.len),
                .is_entry = @intFromBool(is_entry),
                .eps = adp.rms_eps,
            };
            e.setPipeline(k.pipes[0]);
            e.setBuffer(base.buffer, base.offset, 0);
            e.setBuffer(p0.buffer, p0.offset, 1);
            e.setBuffer(p1.buffer, p1.offset, 2);
            e.setBuffer(p2.buffer, p2.offset, 3);
            e.setBuffer(weights_buf, q_proj_t.offset, 4);
            e.setBuffer(weights_buf, k_proj_t.offset, 5);
            e.setBuffer(weights_buf, pass.q_emb.offset, 6);
            e.setBuffer(weights_buf, pass.slot_bias.offset, 7);
            e.setBuffer(weights_buf, norm_s_w1.offset, 8);
            e.setBuffer(weights_buf, norm_a_w1.offset, 9);
            e.setBuffer(scratch.tilde.buffer, scratch.tilde.offset, 10);
            e.setBuffer(scratch.cat.buffer, scratch.cat.offset, 11);
            e.setBuffer(scratch.base_rms.buffer, scratch.base_rms.offset, 12);
            e.setBytes(std.mem.asBytes(&dp), 13);
            e.dispatchGroups(M.Size.of(rows, adp.hc_count, 1), M.Size.of(256, 1, 1));
            e.barrier();

            const lp_a: LowRankAParams = .{
                .rows = @intCast(rows),
                .in_dim = @intCast(in_dim),
                .rank = @intCast(rank),
            };
            e.setPipeline(k.pipes[1]);
            e.setBuffer(scratch.cat.buffer, scratch.cat.offset, 0);
            e.setBuffer(weights_buf, down_a.offset, 1);
            e.setBuffer(scratch.mid.buffer, scratch.mid.offset, 2);
            e.setBytes(std.mem.asBytes(&lp_a), 3);
            e.dispatchGroups(M.Size.of(rank, rows, 1), M.Size.of(256, 1, 1));
            e.barrier();

            const lp_b: LowRankBParams = .{
                .rows = @intCast(rows),
                .hc_count = @intCast(adp.hc_count),
                .hidden = @intCast(adp.hidden_size),
                .rank = @intCast(rank),
                .eps = adp.rms_eps,
            };
            e.setPipeline(k.pipes[2]);
            e.setBuffer(base.buffer, base.offset, 0);
            e.setBuffer(scratch.tilde.buffer, scratch.tilde.offset, 1);
            e.setBuffer(scratch.mid.buffer, scratch.mid.offset, 2);
            e.setBuffer(weights_buf, up_b.offset, 3);
            e.setBuffer(scratch.base_rms.buffer, scratch.base_rms.offset, 4);
            e.setBuffer(weights_buf, pass.g_a.offset, 5);
            e.setBuffer(weights_buf, pass.g_b.offset, 6);
            e.setBuffer(out.buffer, out.offset, 7);
            e.setBytes(std.mem.asBytes(&lp_b), 8);
            e.dispatchGroups(M.Size.of(rows, adp.hc_count, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn encodeWorkspaceEntry(
            k: *const Self,
            e: M.ComputeEncoder,
            adp: loop_cfg.Adapter,
            rows: usize,
            weights_buf: M.Buffer,
            layout: loop_w.SlabLayout,
            p_idx: usize,
            base: View,
            prevs: []const View,
            scratch: ScratchViews,
            out: View,
        ) !void {
            if (p_idx >= layout.extra_passes or prevs.len != p_idx + 1) return error.Qwen4Loop4HcShape;
            const en = layout.entry;
            try k.encodeBridge(e, adp, rows, true, adp.entry_rank, weights_buf, en.q_proj_t, en.k_proj_t, en.norm_s_w1, en.norm_a_w1, en.down_a, en.up_b, en.passes[p_idx], base, prevs, scratch, out);
        }

        pub fn encodeCrossPassMixer(
            k: *const Self,
            e: M.ComputeEncoder,
            adp: loop_cfg.Adapter,
            rows: usize,
            weights_buf: M.Buffer,
            layout: loop_w.SlabLayout,
            mixer_idx: usize,
            p_idx: usize,
            base: View,
            prevs: []const View,
            scratch: ScratchViews,
            out: View,
        ) !void {
            if (mixer_idx >= loop_cfg.mixer_count or p_idx >= layout.extra_passes or prevs.len != p_idx + 1) {
                return error.Qwen4Loop4HcShape;
            }
            const mx = layout.mixers[mixer_idx];
            try k.encodeBridge(e, adp, rows, false, adp.mixer_rank, weights_buf, mx.q_proj_t, mx.k_proj_t, mx.norm_w1, mx.norm_w1, mx.down_a, mx.up_b, mx.passes[p_idx], base, prevs, scratch, out);
        }

        pub fn encodeCdHidden(
            k: *const Self,
            e: M.ComputeEncoder,
            rows: usize,
            hc_count: usize,
            hidden: usize,
            omega: f32,
            eps: f32,
            final_s: View,
            ref_s: View,
            out: View,
        ) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4Loop4HcContext;
            if (rows == 0 or hc_count == 0 or hidden == 0) return error.Qwen4Loop4HcShape;
            if (!std.math.isFinite(omega) or omega < 0) return error.Qwen4Loop4HcShape;
            const bf16_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, try std.math.mul(usize, hc_count, hidden)), 2);
            try k.checkView(final_s, bf16_bytes, 2);
            try k.checkView(ref_s, bf16_bytes, 2);
            try k.checkView(out, bf16_bytes, 2);
            const cp: CdHiddenParams = .{
                .rows = @intCast(rows),
                .hc_count = @intCast(hc_count),
                .hidden = @intCast(hidden),
                .omega = omega,
                .eps = eps,
            };
            e.setPipeline(k.pipes[3]);
            e.setBuffer(final_s.buffer, final_s.offset, 0);
            e.setBuffer(ref_s.buffer, ref_s.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setBytes(std.mem.asBytes(&cp), 3);
            e.dispatchGroups(M.Size.of(rows, hc_count, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }
    };
}
