//! Prefix-forked streams with memory-backed admission and bounded decode launches.
pub const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");

const Model = model_mod.Model;
const Buffer = mtl.Buffer;
const nowMs = model_mod.nowMs;

pub const host = @import("batch_host.zig");

// Matching Metal POD parameter structs
const EmbedParams = extern struct { rows: u32, hidden: u32 };
pub const NormParams = extern struct { rows: u32, hidden: u32, sums_stride: u32, eps: f32 };
pub const GdnNormParams = extern struct { rows: u32, nv: u32, dv: u32, in_proj_stride: u32, z_offset: u32, sums_stride: u32, eps: f32 };
pub const GdnConvParams = extern struct { rows: u32, nk: u32, nv: u32, qkv_dim: u32, in_proj_stride: u32, b_offset: u32, a_offset: u32, commit_single: u32, save_qkv: u32 };
pub const GdnHistCommitParams = extern struct { qkv_dim: u32, in_proj_stride: u32, src0: u32, src1: u32, src2: u32 };
pub const GdnScanParams = extern struct { rows: u32, nk: u32, nv: u32, commit_state: u32 };
pub const GdnBatchConvParams = extern struct { rows: u32, nk: u32, nv: u32, qkv_dim: u32, in_proj_stride: u32, b_offset: u32, a_offset: u32, hist_stream_stride4: u32 };
pub const GdnBatchScanParams = extern struct { rows: u32, nk: u32, nv: u32, state_stream_stride4: u32 };
pub const ForkPrepParams = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, qkv_stride: u32, suffix_stream_stride: u32, eps: f32 };
pub const ForkFlashParams = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, qkv_stride: u32, sums_stride: u32, prefix_len: u32, suffix_stream_stride: u32, scale: f32 };
pub const MlpActParams = extern struct { rows: u32, inter: u32, sums_stride: u32 };
pub const ArgmaxParams = extern struct { vocab: u32, chunks: u32, rows: u32 };
const CopyParams = extern struct { count: u32 };

pub const StreamSpec = struct {
    delta_tokens: []const u32,
    max_tokens: usize = 256,
    sampling: samp_mod.SamplingParams = .{},
};

pub const WaveStats = host.WaveStats;

pub const StreamTokenCallback = *const fn (ctx: ?*anyopaque, stream_idx: usize, tok_id: u32) void;

pub const ForkBatchEngine = struct {
    a: std.mem.Allocator,
    m: *Model,
    capacity_streams: usize,
    max_suffix: u32,

    gdn_states_buf: Buffer,
    gdn_hists_buf: Buffer,
    k_suffix_buf: Buffer,
    v_suffix_buf: Buffer,
    row_streams_buf: Buffer,

    state_layer_stride: usize,
    hist_layer_stride: usize,
    suffix_stream_bytes: usize,
    suffix_layer_stride: usize,

    pub fn timeMs(_: *const ForkBatchEngine) f64 {
        return nowMs();
    }

    pub fn init(a: std.mem.Allocator, m: *Model, num_streams: usize, max_suffix: u32) !ForkBatchEngine {
        try host.admit(0, num_streams);
        const cap = num_streams;
        const n_lin = m.c.numLinearLayers();
        const n_full = m.c.numFullLayers();

        const state_layer_stride = try host.bytes(cap, m.gdn_state_stride);
        const hist_layer_stride = try host.bytes(cap, m.gdn_hist_stride);
        const suffix_stream_bytes = try host.aligned(try host.bytes(try host.bytes(try host.bytes(max_suffix, m.c.num_kv_heads), m.c.head_dim), 2));
        const suffix_layer_stride = try host.bytes(cap, suffix_stream_bytes);

        errdefer m.ctx.commitResidency();
        const gs = try m.ctx.allocBuffer(try host.bytes(n_lin, state_layer_stride));
        errdefer m.ctx.freeBuffer(gs);
        const gh = try m.ctx.allocBuffer(try host.bytes(n_lin, hist_layer_stride));
        errdefer m.ctx.freeBuffer(gh);
        const ks = try m.ctx.allocBuffer(try host.bytes(n_full, suffix_layer_stride));
        errdefer m.ctx.freeBuffer(ks);
        const vs = try m.ctx.allocBuffer(try host.bytes(n_full, suffix_layer_stride));
        errdefer m.ctx.freeBuffer(vs);
        const rs = try m.ctx.allocBuffer(@as(usize, m.max_rows) * 4);
        errdefer m.ctx.freeBuffer(rs);

        m.ctx.commitResidency();

        return .{
            .a = a,
            .m = m,
            .capacity_streams = cap,
            .max_suffix = max_suffix,
            .gdn_states_buf = gs,
            .gdn_hists_buf = gh,
            .k_suffix_buf = ks,
            .v_suffix_buf = vs,
            .row_streams_buf = rs,
            .state_layer_stride = state_layer_stride,
            .hist_layer_stride = hist_layer_stride,
            .suffix_stream_bytes = suffix_stream_bytes,
            .suffix_layer_stride = suffix_layer_stride,
        };
    }

    pub fn ensureCapacity(self: *ForkBatchEngine, n: usize) !void {
        try host.admit(0, n);
        if (n <= self.capacity_streams) return;
        const next = try ForkBatchEngine.init(self.a, self.m, n, self.max_suffix);
        self.deinit();
        self.* = next;
    }

    pub fn deinit(self: *ForkBatchEngine) void {
        self.m.ctx.freeBuffer(self.row_streams_buf);
        self.m.ctx.freeBuffer(self.v_suffix_buf);
        self.m.ctx.freeBuffer(self.k_suffix_buf);
        self.m.ctx.freeBuffer(self.gdn_hists_buf);
        self.m.ctx.freeBuffer(self.gdn_states_buf);
        self.m.ctx.commitResidency();
    }

    /// Clone Model's primary GDN state & conv history into stream slots `0..n_streams` in ONE command buffer.
    pub fn forkGdnState(self: *ForkBatchEngine, n_streams: usize) !void {
        const m = self.m;
        try @import("owner_lifecycle.zig").admitStaging(m);
        const n_lin = m.c.numLinearLayers();
        const state_u4: u32 = @intCast(m.gdn_state_stride / 16);
        const hist_u4: u32 = @intCast(m.gdn_hist_stride / 16);

        var cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(m.p.copy_u4);

        for (0..n_lin) |lin_idx| {
            const src_s = m.gdn_state_buf.view(lin_idx * m.gdn_state_stride);
            const src_h = m.gdn_hist_buf.view(lin_idx * m.gdn_hist_stride);
            for (0..n_streams) |sid| {
                const dst_s = self.gdn_states_buf.view(lin_idx * self.state_layer_stride + sid * m.gdn_state_stride);
                enc.setRef(src_s, 0);
                enc.setRef(dst_s, 1);
                enc.setValue(CopyParams{ .count = state_u4 }, 2);
                enc.dispatchThreads(.{ .width = state_u4, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                const dst_h = self.gdn_hists_buf.view(lin_idx * self.hist_layer_stride + sid * m.gdn_hist_stride);
                enc.setRef(src_h, 0);
                enc.setRef(dst_h, 1);
                enc.setValue(CopyParams{ .count = hist_u4 }, 2);
                enc.dispatchThreads(.{ .width = hist_u4, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        enc.end();
        cb.commit();
        try m.ctx.waitIdle();
    }

    /// Prefill one stream's delta tokens into its own suffix KV + GDN slot while attending to read-only shared prefix.
    pub fn prefillStreamDelta(
        self: *ForkBatchEngine,
        sid: usize,
        prefix_len: u32,
        delta: []const u32,
        sampling: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
    ) !u32 {
        const m = self.m;
        try @import("owner_lifecycle.zig").admitStaging(m);
        const cap = m.max_rows;
        var offset: usize = 0;
        var suffix_pos: u32 = 0;
        var first_tok: u32 = 0;

        while (offset < delta.len) {
            const rows: u32 = @intCast(@min(delta.len - offset, cap));
            const is_last = (offset + rows == delta.len);

            const tok_dst = m.tokens_buf.slice(u32, rows);
            const pos_dst = m.positions_buf.slice(u32, rows);
            const slot_dst = m.kv_slots_buf.slice(u32, rows);
            const seq_dst = m.seq_lens_buf.slice(u32, rows);
            const win_dst = m.conv_windows_buf.slice([4]u32, rows);
            const step_dst = m.scan_steps_buf.slice(u32, rows);
            const rs_dst = self.row_streams_buf.slice(u32, rows);

            for (0..rows) |r| {
                const ur: u32 = @intCast(r);
                tok_dst[r] = delta[offset + r];
                pos_dst[r] = prefix_len + suffix_pos + ur;
                slot_dst[r] = suffix_pos + ur;
                seq_dst[r] = suffix_pos + ur + 1;
                win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
                step_dst[r] = ur;
                rs_dst[r] = @intCast(sid);
            }

            try self.executeForkedSingleStream(sid, prefix_len, rows, is_last);
            suffix_pos += rows;
            offset += rows;
            if (is_last) {
                first_tok = try m.sampleRow(0, sampling, rng);
            }
        }
        return first_tok;
    }

    pub const executeForkedSingleStream = @import("batch_single.zig").Methods.executeForkedSingleStream;

    // Each decode launch uses the existing sixteen-row tile.
    pub const stepBatch = @import("batch_step.zig").Methods.stepBatch;

    // Share the prefix and retain separate state for every admitted stream.
    pub const runWave = @import("batch_wave.zig").runWave;
};
