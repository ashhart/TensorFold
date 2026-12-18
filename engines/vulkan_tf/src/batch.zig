// Prefix-forked streams with memory-backed admission and bounded decode launches.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kops = @import("kernels_ops.zig");
const samp_mod = @import("sampler.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
const ceilDiv = kops.ceilDiv;

pub const host = @import("batch_host.zig");

pub const StreamSpec = struct {
    delta_tokens: []const u32,
    max_tokens: u32 = 256,
    sampling: samp_mod.SamplingParams = .{},
};

pub const WaveStats = host.WaveStats;

pub const StreamTokenCallback = *const fn (ctx: ?*anyopaque, stream_idx: usize, tok_id: u32) bool;

// Compute longest common token prefix across multiple prompts for automatic prefix sharing.
pub fn longestCommonPrefix(prompts: []const []const u32) usize {
    if (prompts.len == 0) return 0;
    var min_len = prompts[0].len;
    for (prompts[1..]) |p| {
        if (p.len < min_len) min_len = p.len;
    }
    var lcp: usize = 0;
    while (lcp < min_len) : (lcp += 1) {
        const tok = prompts[0][lcp];
        for (prompts[1..]) |p| {
            if (p[lcp] != tok) return lcp;
        }
    }
    return lcp;
}

const BatchPipelines = @import("batch_pipelines.zig").BatchPipelines;
pub const buildRopeKvWriteForked = @import("batch_rope.zig").buildRopeKvWriteForked;
pub const buildGqaAttnForked = @import("batch_attention.zig").buildGqaAttnForked;
pub const buildGdnConv1dBatched = @import("batch_gdn.zig").buildGdnConv1dBatched;
pub const buildGdnRecurrenceBatched = @import("batch_gdn.zig").buildGdnRecurrenceBatched;
pub const WaveRunner = struct {
    a: std.mem.Allocator,
    m: *Model,
    p: BatchPipelines,
    capacity_streams: usize,
    max_suffix: u32,
    max_batch_rows: u32,

    bufs: std.ArrayList(Buffer) = .empty,
    gdn_convs_buf: Buffer = .{},
    gdn_states_buf: Buffer = .{},
    k_suffix_buf: Buffer = .{},
    v_suffix_buf: Buffer = .{},

    tokens_buf: Buffer = .{},
    positions_buf: Buffer = .{},
    kv_slots_buf: Buffer = .{},
    seq_lens_buf: Buffer = .{},
    row_streams_buf: Buffer = .{},
    out_toks_buf: Buffer = .{},
    batch_logits_buf: Buffer = .{},
    host_row_logits: []f32 = &.{},

    conv_layer_stride: usize = 0,
    state_layer_stride: usize = 0,
    suffix_stream_bytes: usize = 0,
    suffix_layer_stride: usize = 0,

    pub fn timeMs(_: *const WaveRunner) f64 {
        return os.nowMs();
    }

    pub fn init(a: std.mem.Allocator, m: *Model, num_streams: usize, max_suffix: u32) !WaveRunner {
        if (m.c.n_routed_experts > 0 or m.c.use_mla or m.c.numMambaLayers() > 0 or m.c.numShortConvLayers() > 0) {
            return error.Unsupported;
        }
        try host.admit(0, num_streams);
        const cap = num_streams;
        const ms = @max(@as(u32, 16), max_suffix);
        const p = try BatchPipelines.compile(a, m.ctx, m.c, &m.w);

        var wr = WaveRunner{
            .a = a,
            .m = m,
            .p = p,
            .capacity_streams = cap,
            .max_suffix = ms,
            .max_batch_rows = m.max_rows,
        };
        errdefer wr.deinit();

        const n_lin = m.c.numLinearLayers();
        const n_full = m.c.numFullLayers();

        if (n_lin > 0) {
            wr.conv_layer_stride = try host.bytes(cap, m.gdn_conv_stride);
            wr.state_layer_stride = try host.bytes(cap, m.gdn_state_stride);
            wr.gdn_convs_buf = try wr.allocDevBuf(try host.bytes(n_lin, wr.conv_layer_stride));
            wr.gdn_states_buf = try wr.allocDevBuf(try host.bytes(n_lin, wr.state_layer_stride));
        }
        if (n_full > 0) {
            wr.suffix_stream_bytes = try host.aligned(try host.bytes(try host.bytes(ms, m.c.maxKvWidth()), 2));
            wr.suffix_layer_stride = try host.bytes(cap, wr.suffix_stream_bytes);
            wr.k_suffix_buf = try wr.allocDevBuf(try host.bytes(n_full, wr.suffix_layer_stride));
            wr.v_suffix_buf = try wr.allocDevBuf(try host.bytes(n_full, wr.suffix_layer_stride));
        }

        const mr: usize = wr.max_batch_rows;
        wr.tokens_buf = try wr.allocHostBuf(try host.bytes(mr, 4));
        wr.positions_buf = try wr.allocHostBuf(try host.bytes(mr, 4));
        wr.kv_slots_buf = try wr.allocHostBuf(try host.bytes(mr, 4));
        wr.seq_lens_buf = try wr.allocHostBuf(try host.bytes(mr, 4));
        wr.row_streams_buf = try wr.allocHostBuf(try host.bytes(mr, 4));
        wr.out_toks_buf = try wr.allocHostBuf(try host.bytes(cap, 4));
        wr.batch_logits_buf = try wr.allocDevBuf(try host.bytes(try host.bytes(@min(cap, m.max_rows), m.c.vocab_size), 4));
        wr.host_row_logits = try a.alloc(f32, m.c.vocab_size);

        return wr;
    }

    pub fn ensureCapacity(self: *WaveRunner, n: usize) !void {
        try host.admit(0, n);
        if (n <= self.capacity_streams) return;
        const next = try WaveRunner.init(self.a, self.m, n, self.max_suffix);
        self.deinit();
        self.* = next;
    }

    pub fn deinit(self: *WaveRunner) void {
        self.m.ctx.waitIdle() catch {};
        if (self.host_row_logits.len > 0) {
            self.a.free(self.host_row_logits);
            self.host_row_logits = &.{};
        }
        for (self.bufs.items) |b| self.m.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        self.p.deinit();
    }

    fn allocDevBuf(self: *WaveRunner, len: usize) !Buffer {
        const b = try self.m.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.m.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    fn allocHostBuf(self: *WaveRunner, len: usize) !Buffer {
        const b = try self.m.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.m.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    pub fn forkGdnState(self: *WaveRunner, n_streams: usize) !void {
        const m = self.m;
        const n_lin = m.c.numLinearLayers();
        if (n_lin == 0) return;

        const cb = m.ctx.beginCommandBuffer();
        for (0..n_lin) |li| {
            const src_c = li * m.gdn_conv_stride;
            const src_s = li * m.gdn_state_stride;
            for (0..n_streams) |sid| {
                const dst_c = li * self.conv_layer_stride + sid * m.gdn_conv_stride;
                const dst_s = li * self.state_layer_stride + sid * m.gdn_state_stride;
                cb.copyBuffer(self.gdn_convs_buf, dst_c, m.gdn_conv_buf, src_c, m.gdn_conv_stride);
                cb.copyBuffer(self.gdn_states_buf, dst_s, m.gdn_state_buf, src_s, m.gdn_state_stride);
            }
        }
        try cb.commit();
        try m.ctx.waitIdle();
    }

    pub fn dispatchLinear(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_is_f16: bool) bool {
        return self.m.dispatchLinear(enc, x_ref, lw, y_ref, rows, x_is_f16);
    }

    pub fn dispatchRmsNorm(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, w: NormWeight, out_ref: BufferRef, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(x_ref, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(self.m.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    pub fn dispatchAddRmsNorm(self: *const WaveRunner, enc: *gpu.Encoder, a_ref: BufferRef, b_ref: BufferRef, w: NormWeight, out_norm: BufferRef, out_sum_addr: u64, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.add_rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(a_ref, 0);
        enc.setRef(b_ref, 1);
        enc.setRef(w.ref, 2);
        enc.setRef(out_norm, 3);
        enc.setAddr(out_sum_addr, 4);
        enc.setU32Pair(dim, rows, 5);
        enc.setF32U32(self.m.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 6);
        enc.dispatchGroups(rows, 1, 1);
    }

    pub fn dispatchBiasAdd(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, bias: NormWeight, cols: u32, rows: u32) void {
        enc.setPipeline(self.p.bias_add.?);
        enc.setRef(x_ref, 0);
        enc.setRef(bias.ref, 1);
        enc.setU32Pair(cols, rows, 2);
        enc.setU32Pair(@backingInt(bias.dtype), 0, 3);
        enc.dispatchGroups(ceilDiv(cols, kops.vec_wg_size), rows, 1);
    }

    pub const executeForked = @import("batch_execute.zig").Methods.executeForked;

    // Sample token for row from the most recent forwardBatch/delta prefill pass.
    pub fn sampleRow(self: *WaveRunner, row: usize, params: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
        if (params.temperature <= 1e-6) {
            var tok: u32 = 0;
            try self.m.ctx.download(self.out_toks_buf, row * 4, std.mem.asBytes(&tok));
            return tok;
        }
        const vocab = self.m.c.vocab_size;
        try self.m.ctx.download(self.batch_logits_buf, row * vocab * 4, std.mem.sliceAsBytes(self.host_row_logits));
        return samp_mod.sampleF32(self.a, self.host_row_logits, params, rng, null);
    }

    // Execute ONE lockstep batched decode step for all active streams simultaneously.
    pub fn forwardBatch(
        self: *WaveRunner,
        prefix_len: u32,
        active_sids: []const u32,
        tokens: []const u32,
        suffix_positions: []const u32,
    ) !void {
        const rows: u32 = @intCast(active_sids.len);
        if (rows == 0 or rows > @min(@as(u32, 16), self.m.max_rows)) return error.InvalidBatchSize;

        const pos_arr = try self.a.alloc(u32, rows);
        defer self.a.free(pos_arr);
        const seq_arr = try self.a.alloc(u32, rows);
        defer self.a.free(seq_arr);
        for (0..rows) |r| {
            pos_arr[r] = prefix_len + suffix_positions[r];
            seq_arr[r] = suffix_positions[r] + 1;
        }

        try self.m.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens[0..rows]));
        try self.m.ctx.upload(self.positions_buf, 0, std.mem.sliceAsBytes(pos_arr[0..rows]));
        try self.m.ctx.upload(self.kv_slots_buf, 0, std.mem.sliceAsBytes(suffix_positions[0..rows]));
        try self.m.ctx.upload(self.seq_lens_buf, 0, std.mem.sliceAsBytes(seq_arr[0..rows]));
        try self.m.ctx.upload(self.row_streams_buf, 0, std.mem.sliceAsBytes(active_sids[0..rows]));

        try self.executeForked(prefix_len, rows, null, true, false);
    }

    pub fn prefillStreamDelta(
        self: *WaveRunner,
        sid: usize,
        prefix_len: u32,
        delta: []const u32,
        sampling: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
    ) !u32 {
        // The embedding lookup does not clamp delta ids: refuse one past the vocabulary before any work.
        for (delta) |t| if (t >= self.m.c.vocab_size) return error.InvalidToken;
        const cap = self.m.max_rows;
        var offset: usize = 0;
        var suffix_pos: u32 = 0;
        var first_tok: u32 = 0;

        const pos_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(pos_tmp);
        const slot_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(slot_tmp);
        const seq_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(seq_tmp);
        const sid_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(sid_tmp);

        while (offset < delta.len) {
            const rows: u32 = @intCast(@min(delta.len - offset, cap));
            const is_last = (offset + rows == delta.len);

            for (0..rows) |r| {
                const ur: u32 = @intCast(r);
                pos_tmp[r] = prefix_len + suffix_pos + ur;
                slot_tmp[r] = suffix_pos + ur;
                seq_tmp[r] = suffix_pos + ur + 1;
                sid_tmp[r] = @intCast(sid);
            }

            try self.m.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(delta[offset..][0..rows]));
            try self.m.ctx.upload(self.positions_buf, 0, std.mem.sliceAsBytes(pos_tmp[0..rows]));
            try self.m.ctx.upload(self.kv_slots_buf, 0, std.mem.sliceAsBytes(slot_tmp[0..rows]));
            try self.m.ctx.upload(self.seq_lens_buf, 0, std.mem.sliceAsBytes(seq_tmp[0..rows]));
            try self.m.ctx.upload(self.row_streams_buf, 0, std.mem.sliceAsBytes(sid_tmp[0..rows]));

            try self.executeForked(prefix_len, rows, sid, false, is_last);
            suffix_pos += rows;
            offset += rows;
            if (is_last) {
                first_tok = try self.sampleRow(0, sampling, rng);
            }
        }
        return first_tok;
    }

    // Execute a full prefix-forked wave: shared prefill once -> state fork -> delta prefills -> lockstep decode.
    pub const runWave = @import("batch_wave.zig").runWave;

    // Convenience endpoint wrapper for /v1/stream-parallel and vktf_stream_parallel.
    pub fn streamParallel(
        self: *WaveRunner,
        shared_prefix: []const u32,
        specs: []const StreamSpec,
        on_token: ?StreamTokenCallback,
        cb_ctx: ?*anyopaque,
    ) !WaveStats {
        return self.runWave(shared_prefix, specs, null, self.a, on_token, cb_ctx);
    }
};

pub const ForkBatchEngine = WaveRunner;

test "batch spirv kernels validate and lcp prefix split" {
    const a = std.testing.allocator;

    const k1 = try buildRopeKvWriteForked(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildGqaAttnForked(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildGdnConv1dBatched(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildGdnRecurrenceBatched(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const p0 = [_]u32{ 1, 2, 3, 10, 11 };
    const p1 = [_]u32{ 1, 2, 3, 20, 21, 22 };
    const p2 = [_]u32{ 1, 2, 3, 30 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };
    try std.testing.expectEqual(@as(usize, 3), longestCommonPrefix(&prompts));
}

test "wave: delta token ids past the vocabulary refuse before staging" {
    var m: Model = undefined;
    m.max_rows = 4;
    m.c.vocab_size = 10;
    var wr: WaveRunner = undefined;
    wr.a = std.testing.allocator;
    wr.m = &m;
    var rng = samp_mod.Rng.init(1);
    try std.testing.expectError(error.InvalidToken, wr.prefillStreamDelta(0, 0, &.{ 1, 10 }, .{}, &rng));
    try std.testing.expectError(error.InvalidToken, wr.prefillStreamDelta(0, 0, &.{std.math.maxInt(u32)}, .{}, &rng));
}
