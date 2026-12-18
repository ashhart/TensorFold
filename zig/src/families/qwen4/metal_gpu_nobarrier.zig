//! Barrier-free twins of the BF16 HC encoders: the same dispatches, leaving the closing barrier to the caller.
const std = @import("std");
const wo = @import("core").weight_only;
const Bf16 = @import("metal_bf16.zig");

// Argument layouts the bound kernels read; the recording test pins them to the barriered encoders' bytes.
const HcNormArgs = extern struct { rows: u32, hidden: u32, streams: u32, eps: f32 };
const HcWbNormArgs = extern struct { rows: u32, hidden: u32, streams: u32, round_mid: u32, eps: f32, pad0: u32 = 0 };
const HcUpMixArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32 };
const HcDownInjectArgs = extern struct { rows: u32, n_down: u32, n_inj: u32, k: u32, ldy_down: u32, ldy_inj: u32, streams: u32, pad0: u32 = 0 };

/// Pipeline slots of `metal_bf16.Kernels(M).pipes` these encoders bind.
pub const Pipe = struct {
    pub const hc_norm_fused = 8;
    pub const hc_up_mix_r1 = 9;
    pub const hc_writeback_norm = 18;
    pub const hc_down_inject_ksplit_r1 = 24;
    pub const embed_broadcast = 28;
};

pub fn Encoders(comptime M: type) type {
    const K = Bf16.Kernels(M);
    return struct {
        /// `K.hcNormFused` without its barrier: one dispatch, every stream of every row.
        pub fn hcNormFused(k: *const K, enc: M.ComputeEncoder, rows: usize, hidden: usize, streams: usize, eps: f32, h_buf: M.Buffer, h_off: usize, nw_buf: M.Buffer, y_buf: M.Buffer, y_off: usize) void {
            const args: HcNormArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .streams = @intCast(streams), .eps = eps };
            enc.setPipeline(k.pipes[Pipe.hc_norm_fused]);
            enc.setBuffer(h_buf, h_off, 0);
            enc.setBuffer(nw_buf, 0, 1);
            enc.setBuffer(y_buf, y_off, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(M.Size.of(streams, rows, 1), M.Size.of(256, 1, 1));
        }

        /// `K.hcWritebackNorm` without its barrier.
        pub fn hcWritebackNorm(
            k: *const K,
            enc: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            streams: usize,
            round_mid: u32,
            eps: f32,
            h_buf: M.Buffer,
            h_off: usize,
            br_buf: M.Buffer,
            br_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
            nw_buf: M.Buffer,
            normed_buf: M.Buffer,
        ) void {
            const args: HcWbNormArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .streams = @intCast(streams), .round_mid = round_mid, .eps = eps };
            enc.setPipeline(k.pipes[Pipe.hc_writeback_norm]);
            enc.setBuffer(h_buf, h_off, 0);
            enc.setBuffer(br_buf, br_off, 1);
            enc.setBuffer(inj_buf, inj_off, 2);
            enc.setBuffer(nw_buf, 0, 3);
            enc.setBuffer(normed_buf, 0, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(streams, rows, 1), M.Size.of(256, 1, 1));
        }

        /// `K.embedBroadcast` without its barrier.
        pub fn embedBroadcast(k: *const K, enc: M.ComputeEncoder, src: M.Buffer, src_off: usize, dst: M.Buffer, dst_off: usize, rows: usize, hidden: usize, streams: usize) void {
            const h8: u32 = @intCast(hidden / 8);
            const args = [4]u32{ h8, @intCast(streams), @intCast(rows), 0 };
            enc.setPipeline(k.pipes[Pipe.embed_broadcast]);
            enc.setBuffer(src, src_off, 0);
            enc.setBuffer(dst, dst_off, 1);
            enc.setBytes(std.mem.asBytes(&args), 2);
            enc.dispatchGroups(M.Size.of((@as(usize, h8) + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
        }

        /// `K.hcUpMix` without its barrier; false (nothing encoded) where the Q8 cache would take it, which barriers.
        pub fn hcUpMix(k: *K, enc: M.ComputeEncoder, rows: usize, hidden: usize, kdim: usize, streams: usize, low_buf: M.Buffer, low_off: usize, w_buf: M.Buffer, normed_buf: M.Buffer, normed_off: usize, y_buf: M.Buffer, y_off: usize) bool {
            const args: HcUpMixArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .k = @intCast(kdim), .streams = @intCast(streams) };
            if (rows >= 32 and hidden >= 32) if (k.nax) |nax| {
                enc.setPipeline(nax.hc_up_mix);
                enc.setBuffer(low_buf, low_off, 0);
                enc.setBuffer(w_buf, 0, 1);
                enc.setBuffer(normed_buf, normed_off, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(M.Size.of((hidden + 63) / 64, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
                return true;
            };
            if (k.q8 != null) return false;
            const pipe_idx: usize = Pipe.hc_up_mix_r1 + @as(usize, if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3);
            const tg_threads: usize = if (rows == 1) 128 else 64;
            const grid_x: usize = if (rows == 1) (hidden + 7) / 8 else (hidden + 1) / 2;
            enc.setPipeline(k.pipes[pipe_idx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(normed_buf, normed_off, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_threads, 1, 1));
            return true;
        }

        /// `K.encodeHcDownInject` without its barrier; false (nothing encoded) where the Q8 cache would take it.
        pub fn hcDownInject(
            k: *K,
            enc: M.ComputeEncoder,
            down_p: wo.Params,
            inj_p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_down: M.Buffer,
            w_inj: M.Buffer,
            y_down: M.Buffer,
            y_down_off: usize,
            ldy_down: usize,
            y_inj: M.Buffer,
            y_inj_off: usize,
            ldy_inj: usize,
            streams: u32,
        ) bool {
            const rows: u32 = @intCast(down_p.rows);
            const n_down: u32 = @intCast(down_p.n);
            const n_inj: u32 = @intCast(inj_p.n);
            const kdim: u32 = @intCast(down_p.k);
            const args: HcDownInjectArgs = .{ .rows = rows, .n_down = n_down, .n_inj = n_inj, .k = kdim, .ldy_down = @intCast(ldy_down), .ldy_inj = @intCast(ldy_inj), .streams = streams };
            if (rows >= 32 and n_down >= 32 and n_inj <= 64 and (y_down_off & 7) == 0 and (y_inj_off & 7) == 0) if (k.nax) |nax| {
                enc.setPipeline(nax.hc_down_inject);
                bindDownInject(enc, x_buf, x_off, w_down, w_inj, y_down, y_down_off, y_inj, y_inj_off, &args);
                enc.dispatchGroups(M.Size.of((@as(usize, n_down) + 63) / 64 + 1, (@as(usize, rows) + 63) / 64, 1), M.Size.of(128, 1, 1));
                return true;
            };
            if (k.q8 != null) return false;
            if (n_down <= 640 and kdim >= 1024) {
                const row_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
                const grid_y: usize = if (row_idx == 3) (@as(usize, rows) + 15) / 16 else 1;
                enc.setPipeline(k.pipes[Pipe.hc_down_inject_ksplit_r1 + row_idx]);
                bindDownInject(enc, x_buf, x_off, w_down, w_inj, y_down, y_down_off, y_inj, y_inj_off, &args);
                enc.dispatchGroups(M.Size.of(@as(usize, n_down) + @as(usize, n_inj), grid_y, 1), M.Size.of(128, 1, 1));
                return true;
            }
            // the two projections read the same input and write apart, so neither waits on the other
            k.encodeAct(enc, down_p, x_buf, x_off, w_down, y_down, y_down_off, ldy_down, 0, 1, streams, false);
            k.encodeAct(enc, inj_p, x_buf, x_off, w_inj, y_inj, y_inj_off, ldy_inj, 0, 2, streams, false);
            return true;
        }

        fn bindDownInject(enc: M.ComputeEncoder, x_buf: M.Buffer, x_off: usize, w_down: M.Buffer, w_inj: M.Buffer, y_down: M.Buffer, y_down_off: usize, y_inj: M.Buffer, y_inj_off: usize, args: *const HcDownInjectArgs) void {
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w_down, 0, 1);
            enc.setBuffer(w_inj, 0, 2);
            enc.setBuffer(y_down, y_down_off, 3);
            enc.setBuffer(y_inj, y_inj_off, 4);
            enc.setBytes(std.mem.asBytes(args), 5);
        }
    };
}
