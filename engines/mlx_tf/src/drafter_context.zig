//! drafter: flushBacklog, runContextAppend, encodeContextProject in their own module.
const owner_mod = @import("drafter.zig");
const DflashPrepParams = owner_mod.DflashPrepParams;
const Drafter = owner_mod.Drafter;
const NormParams = owner_mod.NormParams;
const RowSumsParams = owner_mod.RowSumsParams;
const eps = owner_mod.eps;
const hidden = owner_mod.hidden;
const kv_width = owner_mod.kv_width;
const mtl = owner_mod.mtl;
const num_heads = owner_mod.num_heads;
const num_kv_heads = owner_mod.num_kv_heads;
const num_layers = owner_mod.num_layers;
const tap_width = owner_mod.tap_width;
const window_size = owner_mod.window_size;
const dispatchQk = owner_mod.Drafter.dispatchQk;
const max_ctx_batch = owner_mod.Drafter.max_ctx_batch;
const sums_stride = owner_mod.Drafter.sums_stride;

const bounds = @import("drafter_bounds.zig");
const backlog = @import("drafter_backlog.zig");
const BacklogPlan = backlog.Plan(window_size, max_ctx_batch);

/// Each backlog chunk through the unchanged context projection, which ends in a barrier.
const BacklogChunks = struct {
    d: *Drafter,
    pub fn encodeChunk(o: BacklogChunks, enc: *mtl.Encoder, c: backlog.Chunk) void {
        o.d.encodeContextProject(enc, c);
    }
};

pub const Methods = struct {
    /// Append every backlog chunk in one command buffer; a short unwrapped tail is left for `propose` to fuse.
    pub fn flushBacklog(self: *Drafter) !void {
        const plan = try BacklogPlan.make(self.committed_end, self.ctx_begin, self.ctx_end);
        self.ctx_begin = plan.clamped_begin;
        self.ctx_end = plan.clamped_end;
        try backlog.appendAll(self.ctx, BacklogChunks{ .d = self }, plan.chunks());
        self.ctx_begin = plan.ctx_begin;
        self.ctx_end = plan.ctx_end;
    }

    pub fn runContextAppend(self: *Drafter, ring_slot: u32, first_pos: u32, rows: u32) !void {
        const span = try bounds.contextSpan(window_size, max_ctx_batch, ring_slot, first_pos, rows);
        if (!self.ctx.canReset()) return error.ModelBusy;
        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeContextProject(&enc, span);
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
    }

    pub fn encodeContextProject(self: *Drafter, enc: *mtl.Encoder, span: bounds.ContextSpan) void {
        const rows = span.rows;
        const tap_ref = self.ring_buf.view(@as(usize, span.slot) * tap_width * 2);

        // 1. Tap group sums -> fc [5120, 25600] -> hidden_norm + ctx_sums
        enc.setPipeline(self.p_row_sums);
        enc.setRef(tap_ref, 0);
        enc.setBuffer(self.ctx_sums_buf, 0, 1);
        enc.setValue(RowSumsParams{ .rows = rows, .width = tap_width, .sums_stride = sums_stride }, 2);
        enc.dispatchGroups(.{ .width = tap_width / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchQk(enc, tap_ref, self.fc, self.ctx_sums_buf.view(0), self.ctx_h_buf.view(0), rows);
        enc.barrier();

        enc.setPipeline(self.target.p.rms_norm_sums);
        enc.setBuffer(self.ctx_h_buf, 0, 0);
        enc.setRef(self.hidden_norm, 1);
        enc.setBuffer(self.ctx_normed_buf, 0, 2);
        enc.setBuffer(self.ctx_sums_buf, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 2. Project K & V for all 5 layers and store into sliding KV ring
        for (0..num_layers) |li| {
            const l = self.layers[li];
            self.dispatchQk(enc, self.ctx_normed_buf.view(0), l.kv_proj, self.ctx_sums_buf.view(0), self.ctx_kv_buf.view(0), rows);
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.ctx_kv_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4); // unused for is_ctx=1
            enc.setBuffer(l.k_ctx, 0, 5);
            enc.setBuffer(l.v_ctx, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = rows,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = 2 * kv_width,
                .is_ctx = 1,
                .base_pos = span.first_pos,
                .window = window_size,
                .eps = eps,
            }, 7);
            enc.dispatchGroups(.{ .width = num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }
};
