//! The layer program preserves Python's pending residual and only exposes post-block native tap rows.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const wts = @import("gpu_weights.zig");
const Config = @import("config.zig").Config;
/// A tensor in a frame buffer: the `Reduce` callbacks pass refs, so the type the seam API exposes here.
pub const Ref = @import("projection.zig").Ref;
const Frame = @import("gpu_frame.zig").Frame;
const ane_mlp = @import("ane_mlp.zig");
const norm_steer = @import("norm_steer_gpu.zig");

pub const Mixer = struct {
    ptr: *anyopaque,
    gdn: *const fn (*anyopaque, mtl.ComputeEncoder, usize, wts.Gdn, *Frame, u32) anyerror!void,
    attention: *const fn (*anyopaque, mtl.ComputeEncoder, usize, wts.Attention, *Frame, u32) anyerror!void,
    tap: ?*const fn (*anyopaque, mtl.ComputeEncoder, usize, Ref, u32) anyerror!void = null,
    /// A pass that keeps no row and has no other reader of the last layer: that layer writes keys and values only.
    keys: ?*const fn (*anyopaque, mtl.ComputeEncoder, usize, wts.Attention, *Frame, u32) anyerror!void = null,
};
/// Staged references (tf-qwen27-run only): the stream after each stage, the final norm and the head's rows.
const stage_planes = @import("stage_planes.zig");

/// A pipeline stage's part of the model (RFC #2005): layers [first, end); `heads` runs the final norm and head too.
pub const StageSpan = struct {
    first: usize,
    end: usize,
    heads: bool,
    /// The boundary rows: h (the stream) and r (the pending block output), bf16 rows of `hidden`, out then in.
    hop: ?Hop = null,
};
/// Whether a pass over `span` runs layer `index` (null: the whole model runs every layer).
pub fn holds(span: ?StageSpan, index: usize) bool {
    const sp = span orelse return true;
    return index >= sp.first and index < sp.end;
}
/// Host hands for the boundary's two planes, h then r, `rows` rows each; the ring's give and take.
pub const Hop = struct {
    ptr: *anyopaque,
    give: *const fn (*anyopaque, h: []const u8, r: []const u8, rows: u32) anyerror!void,
    take: *const fn (*anyopaque, h: []u8, r: []u8, rows: u32) anyerror!void,
};

/// One exchange: `x` its index, `ref` this rank's `width` columns of the seam in the window's slot for x.
pub const Seam = struct { x: u32, ref: Ref };

/// A rank's per-layer all-gather behind one interface: transport is a model flag, not a fork in the layer program.
pub const Reduce = struct {
    ptr: *anyopaque,
    /// Pure, and taken BEFORE the producer kernel writes `ref`: this seam's index and where this rank's part goes.
    part: *const fn (*anyopaque) Seam,
    /// This rank's own columns of the seam's input rows into x's slot: a bf16 copy, so it carries the frame's bits.
    stage: *const fn (*anyopaque, *mtl.ComputeEncoder, u32, Ref, u32, u32, u32) void,
    /// Relays x, waits for the peer's columns, and reopens the encoder: the caller uses the reopened copy.
    gather: *const fn (*anyopaque, *mtl.ComputeEncoder, u32, Ref, Ref, u32, u32, u32) void,
    /// Out of band: a seam cannot fail while encoding, so `failed()` is checked after each seam and command buffer.
    failed: *const fn (*anyopaque) bool,
    /// Head seam: this rank's argmax over `lo..lo+n` (stride `stride`) meets the peer's in `picks`, one u32 a row.
    argmax: ?*const fn (*anyopaque, *mtl.ComputeEncoder, u32, Ref, u32, u32, u32, u32, Ref) void = null,
    pub fn next(r: Reduce) Seam {
        return r.part(r.ptr);
    }
    /// The next exchange's index, for a seam whose part the kernel writes itself (`argmax` writes the picks).
    pub fn nextX(r: Reduce) u32 {
        return r.part(r.ptr).x;
    }
    /// A seam's input rows: stage this rank's columns of `src`, then take both halves of the frame into `out`.
    pub fn rowsIn(r: Reduce, e: *mtl.ComputeEncoder, se: Seam, src: Ref, rows: u32, width: u32, stride: u32, out: Ref, out_stride: u32) void {
        r.stage(r.ptr, e, se.x, src, rows, width, stride);
        r.gather(r.ptr, e, se.x, se.ref, out, rows, width, out_stride);
    }
    /// A seam's output rows: the producer wrote this rank's rows to `se.ref`; both ranks' rows land in `out`.
    pub fn rowsOut(r: Reduce, e: *mtl.ComputeEncoder, se: Seam, out: Ref, rows: u32, width: u32, out_stride: u32) void {
        r.gather(r.ptr, e, se.x, se.ref, out, rows, width, out_stride);
    }
    pub fn pick(r: Reduce, e: *mtl.ComputeEncoder, x: u32, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
        r.argmax.?(r.ptr, e, x, logits, stride, lo, n, rows, picks);
    }
    /// Whether the peer link failed out of band: after a seam, before the next seam's kernel is encoded.
    pub fn broken(r: Reduce) bool {
        return r.failed(r.ptr);
    }
};

/// Serial decode and prompt segments own separate frames and order shared caches at the mixer.
pub const Head = enum { all, last, none };
/// A verified head's dependent readback work stays in its final command buffer.
pub const Tail = struct { ptr: *anyopaque, encode: *const fn (*anyopaque, mtl.ComputeEncoder) anyerror!void };
pub const Stages = struct {
    model: *Model,
    rows: u32,
    hooks: Mixer,
    pending: ?Ref = null,
    hidden: Ref = undefined,
    residual: Ref = undefined,
    head: Head = .all,
    tail: ?Tail = null,
    /// An image prompt's rows: the frame's `takes` rows take theirs over their placeholders' embeddings.
    images: ?Ref = null,
    /// A tensor-parallel rank's all-reduce: null on one Mac, and then every seam is compiled out of the program.
    reduce: ?Reduce = null,
    /// Head seam picks (one u32 a row), required with `Reduce.argmax`: the ranks must pick the same token.
    picks: ?Ref = null,
    /// A prompt chunk's tail (prompt_tail.zig): the last layer's o projection, MLP and final norm from this row on.
    tail_from: ?u32 = null,
    /// The norm before the head: the target's, or the MTP head's own (mtp.zig).
    norm: ?wts.Tensor = null,
    /// Where the head writes its logits: the frame's, or the MTP head's own (the target's last row stays readable).
    logits: ?Ref = null,
    /// Whether the target's control-vector plan applies at the block norms; the MTP head's own block sets this false.
    steer: bool = true,
    /// A stage's layers and boundary; null runs the whole model.
    span: ?StageSpan = null,
    /// The rows layer `index`'s post and the final norm run: the tail's on the last layer, else every row.
    fn rowsAt(s: *const Stages, index: usize) Span {
        const f = &s.model.frame;
        if (s.tail_from) |t0| if (index + 1 == s.model.config.layers) return .{ .t0 = t0, .n = s.rows - t0, .dims = f.get(.tail_dims) };
        return .{ .t0 = 0, .n = s.rows, .dims = f.get(.dims) };
    }
    /// The boundary rows as host bytes of the shared frame (h, then r): the GPU is idle when the hop reads or writes.
    fn boundaryRows(s: *const Stages, h: Ref, r: Ref) [2][]u8 {
        const n = @as(usize, s.rows) * s.model.config.hidden * 2;
        return .{ h.buffer.contents()[h.offset..][0..n], r.buffer.contents()[r.offset..][0..n] };
    }
    /// Ends and waits for the lane's command buffer (its boundary rows written), then opens the next behind the fence.
    fn drain(s: *Stages, lane: *@import("core").segments.Lane) !void {
        lane.fence.update(lane.enc);
        lane.enc.end();
        lane.cb.commit();
        lane.cb.wait();
        if (lane.cb.failure()) |msg| {
            std.log.err("command buffer failed: {s}", .{msg});
            return error.GpuFailed;
        }
        lane.cb = s.model.queue.commandBuffer();
        lane.enc = lane.cb.compute(.concurrent);
        lane.fence.wait(lane.enc);
    }
    pub fn begin(s: *Stages, lane: *@import("core").segments.Lane) !void {
        const m = s.model;
        if (s.rows == 0 or s.rows > m.frame.capacity or lane.k != 0) return error.BadFrameRows;
        s.hidden = m.frame.get(.hidden);
        s.residual = m.frame.get(.residual);
        if (s.span) |sp| if (sp.first > 0) { // a later stage: the rows come from the one before, h and r
            const hop = sp.hop orelse return error.StageHopMissing;
            s.pending = m.frame.get(.output);
            const p = s.boundaryRows(s.hidden, s.pending.?);
            try hop.take(hop.ptr, p[0], p[1], s.rows);
            return;
        };
        if (m.weights.embed_bf16) |t| {
            try m.glue.embeddingBf16(lane.enc, m.config.hidden, m.config.vocab, wts.ref(t), m.frame.get(.ids), s.hidden, s.rows);
        } else {
            try m.glue.embedding(lane.enc, m.config, m.weights.embed, m.frame.get(.ids), s.hidden, s.rows);
        }
        lane.enc.barrier();
        if (s.images) |rows| {
            m.glue.imageRows(lane.enc, s.hidden, rows, m.frame.get(.takes), @intCast(m.config.hidden), s.rows);
            lane.enc.barrier();
        }
        if (stage_planes.on) try stage_planes.record(s.model.glue, lane.enc, .embed, s.hidden, s.rows);
    }
    pub fn wait(_: *Stages, _: usize) @import("core").segments.Wait {
        return .mixer;
    }
    pub fn handoff(_: *Stages, _: *@import("core").segments.Lane, _: usize) !void {}
    pub fn pre(s: *Stages, lane: *@import("core").segments.Lane, index: usize) !void {
        if (!holds(s.span, index)) return;
        const m = s.model;
        const f = &m.frame;
        const e = lane.enc;
        const layer = layerAt(m, index);
        const h: u32 = @intCast(m.config.hidden);
        f.nrm_ctx = null; // every layer clears it: a deferred norm is consumed by its own mixer or dropped
        if (m.config.mhc_roles[index] != .none) {
            const tap: ?@import("loop.zig").TapHook = if (s.hooks.tap) |cb| .{ .ptr = s.hooks.ptr, .cb = cb } else null;
            try @import("loop.zig").preMhc(&m.mhc.?, &m.kernels, m.config, index, layer, m.weights.mhc[m.config.exec_phys[index]], &s.hidden, &s.residual, &s.pending, f, s.rows, e, tap);
            return;
        }
        // The direction for the block before this one rides along with the norm that adds that block's output.
        const dir = if (s.pending != null) s.direction(index - 1) else null;
        if (dir) |d| {
            try norm_steer.encode(&m.kernels, d.plan, e, s.hidden, s.pending.?, wts.ref(layer.norm), f.get(.eps), f.get(.dims), s.residual, f.get(.input), f.get(.sums), d.buffer, h, s.rows);
        } else {
            // input_norm defers into mixer tf_sq_nrm quants (first writes HO); barred when a tap/planes read races it.
            const mixer_scalar = switch (layer.mixer) {
                .attention => |a| a.kv.n != 0,
                .linear => |g| g.zba.n != 0,
            };
            if (s.reduce == null and s.hooks.tap == null and !stage_planes.on and m.lora == null and mixer_scalar and s.rows <= 2) {
                f.nrm_ctx = .{ .h = s.hidden, .r = s.pending, .wt = wts.ref(layer.norm), .eps = f.get(.eps), .ho = s.residual, .width = h, .rows = s.rows, .shift = m.config.shift_norms };
            }
            if (f.nrm_ctx == null) try m.kernels.normShift(e, s.hidden, s.pending, wts.ref(layer.norm), f.get(.eps), f.get(.dims), s.residual, f.get(.input), f.get(.sums), h, s.rows, m.config.shift_norms);
        }
        e.barrier();
        if (s.pending != null) {
            std.mem.swap(Ref, &s.hidden, &s.residual);
            // The residual now holds the output of the block before this one, which is layer `index - 1`.
            if (s.hooks.tap) |tap| try tap(s.hooks.ptr, e, index - 1, s.hidden, s.rows);
            if (stage_planes.on) try stage_planes.record(s.model.glue, e, .{ .block = index - 1 }, s.hidden, s.rows);
        }
    }
    /// The last layer of a pass whose other rows nothing reads: q, attention, o and the MLP have no reader.
    fn keysOnly(s: *const Stages, index: usize) bool {
        return s.hooks.keys != null and s.head == .none and index + 1 == s.model.config.layers;
    }
    pub fn mixer(s: *Stages, lane: *@import("core").segments.Lane, index: usize) !void {
        if (!holds(s.span, index)) return;
        const m = s.model;
        if (s.keysOnly(index)) {
            try s.hooks.keys.?(s.hooks.ptr, lane.enc, index, layerAt(m, index).mixer.attention, &m.frame, s.rows);
            lane.enc.barrier();
            return;
        }
        switch (layerAt(m, index).mixer) {
            .linear => |g| try s.hooks.gdn(s.hooks.ptr, lane.enc, index, g, &m.frame, s.rows),
            .attention => |a| try s.hooks.attention(s.hooks.ptr, lane.enc, index, a, &m.frame, s.rows),
        }
        lane.enc.barrier();
    }
    pub fn post(s: *Stages, lane: *@import("core").segments.Lane, index: usize) !void {
        if (!holds(s.span, index)) return;
        if (s.keysOnly(index)) return;
        const m = s.model;
        const f = &m.frame;
        var e = lane.enc;
        const layer = layerAt(m, index);
        const h: u32 = @intCast(m.config.hidden);
        const t = s.rowsAt(index);
        const out = switch (layer.mixer) {
            .linear => |g| g.out,
            .attention => |a| a.out,
        };
        // Seam A: a rank owns output rows, not a K half: gather the mixer's columns before o_proj, its rows after.
        const split_attention = s.reduce != null and m.shard.splitsAttention();
        var out_in = t.at(f.get(.mixer_out), out.k);
        if (split_attention) {
            std.debug.assert(m.shard.ranks == 2); // two Macs: gather's other half is the peer's half
            const cols: u32 = @intCast(@divExact(out.k, 2)); // this rank's mixer columns, rows contiguous in `.mixer_out`
            const first = s.reduce.?.next();
            s.reduce.?.rowsIn(&e, first, out_in, s.rows, cols, cols, f.get(.mixed), out.k);
            lane.enc = e; // rowsIn reopened the encoder; the lane carries it to the next layer
            if (s.reduce.?.broken()) return error.PairFailed;
            e.barrier();
            out_in = f.get(.mixed);
        }
        const out_sums = if (outSums(m, s.reduce)) sums(f, .sums, s.rows) else null;
        const product = if (split_attention) s.reduce.?.next() else null;
        if (product) |sm| try m.kernels.quant(lane.enc, out, out_in, out_sums, f.get(.dims), sm.ref, s.rows) else try m.kernels.quant(lane.enc, out, out_in, out_sums, t.dims, t.at(f.get(.output), h), t.n);
        lane.enc.barrier();
        if (m.lora) |*lora| {
            const out_slot: @import("lora_gpu.zig").Slot = if (layer.mixer == .linear) .out else .o;
            try lora.apply(lane.enc, index, out_slot, out_in, t.at(f.get(.output), h), h, 0, t.n);
        }
        if (product) |sm| {
            s.reduce.?.rowsOut(&e, sm, f.get(.output), s.rows, out.n, h);
            lane.enc = e;
            if (s.reduce.?.broken()) return error.PairFailed;
            e.barrier();
        }
        // ANE slices run the shared columns and the GPU the rest; hoisted so the norm's fused branch can see it.
        const shared = if (m.ane) |sh| m.kernels.prompt and s.rows <= sh.capacity() else false;
        var fused_nrm = false;
        if (m.config.mhc_roles[index] != .none) {
            try @import("loop.zig").postMhcMid(&m.mhc.?, &m.kernels, m.config, layer, m.weights.mhc[m.config.exec_phys[index]], f, s.rows, e);
        } else {
            // post_norm's only dense-path reader is gate_up: tf_sq_nrm stages the norm in its GEMV and writes HO.
            fused_nrm = !shared and layer.moe == null and s.reduce == null and m.lora == null and
                try m.kernels.nrmQuant(e, layer.gu, t.at(s.hidden, h), t.at(f.get(.output), h), wts.ref(layer.post_norm), f.get(.eps), t.at(s.residual, h), t.at(f.get(.mixed), layer.gu.n), h, t.n, m.config.shift_norms);
            if (!fused_nrm) try m.kernels.normShift(e, t.at(s.hidden, h), t.at(f.get(.output), h), wts.ref(layer.post_norm), f.get(.eps), t.dims, t.at(s.residual, h), t.at(f.get(.input), h), t.sums(f.get(.sums)), h, t.n, m.config.shift_norms);
            e.barrier();
            std.mem.swap(Ref, &s.hidden, &s.residual);
            if (stage_planes.on) try stage_planes.record(s.model.glue, e, .{ .mixer = index }, s.hidden, s.rows);
        }
        if (comptime @hasDecl(@import("core"), "exl3_projection")) if (layer.exl3_moe) |*emo| {
            const shared_out = t.at(f.get(.mixed), h);
            if (emo.shared_affine) {
                const width: u32 = @intCast(m.config.intermediate);
                var up = f.get(.mixed);
                up.offset += @as(usize, width) * 2;
                const in_sums: @import("quant_gpu.zig").Sums = .{ .ref = t.sums(f.get(.sums)), .stride = sums(f, .sums, s.rows).stride };
                try m.kernels.quant(lane.enc, layer.gu, t.at(f.get(.input), h), in_sums, t.dims, t.at(f.get(.mixed), layer.gu.n), t.n);
                lane.enc.barrier();
                const act = t.at(f.get(.activated), width);
                try m.kernels.mlp(lane.enc, t.at(f.get(.mixed), layer.gu.n), t.at(up, layer.gu.n), t.dims, act, t.sums(f.get(.act_sums)), width, t.n);
                lane.enc.barrier();
                const act_sums: @import("quant_gpu.zig").Sums = .{ .ref = t.sums(f.get(.act_sums)), .stride = sums(f, .act_sums, s.rows).stride };
                try m.kernels.quant(lane.enc, layer.down, act, act_sums, t.dims, shared_out, t.n);
                lane.enc.barrier();
            }
            try m.kernels.exl3.?.encodeMoe(m.kernels.profiler, lane.enc, m.config, emo, f, t.at(f.get(.input), h), t.at(f.get(.output), h), shared_out, t.n);
            s.pending = f.get(.output);
            return;
        };
        if (layer.moe) |*mo| if (!m.moe.?.sorted(mo, m.kernels.prompt)) {
            // decode rows: the routed block runs the shared expert as one more slot of the experts' kernel
            try m.moe.?.block(lane.enc, m.config, mo, f, s.rows, m.kernels.prompt);
            lane.enc.barrier();
            s.pending = f.get(.output);
            return;
        };
        var up = f.get(.mixed);
        up.offset += @as(usize, m.config.intermediate) * 2;
        const width: u32 = @intCast(m.config.intermediate);
        var glu_done = false;
        // No ANE share on a pair (a rank's MLP columns are the GPU's); the assert keeps the branches from disagreeing.
        std.debug.assert(s.reduce == null or m.ane == null);
        if (if (shared) m.ane else null) |share| {
            // ANE slices run the shared columns; the GPU adds its remaining columns.
            const used: u32 = (s.rows + ane_mlp.width - 1) / ane_mlp.width;
            const v = share.next(index, used);
            const planes = Ref{ .buffer = share.outputs[0].buffer };
            const own = share.columns / 64;
            const all = width / 64;
            for (0..used) |slice| try m.kernels.aneInput(e, f.get(.input), f.get(.dims), .{ .buffer = share.inputs[slice].buffer }, h, width, share.columns, @intCast(slice * ane_mlp.width));
            try share.signal(lane, v[0]);
            try m.kernels.quantSkip(lane.enc, layer.gu, f.get(.input), sums(f, .sums, s.rows), f.get(.dims), f.get(.mixed), s.rows, share.columns / 32);
            lane.enc.barrier();
            try m.kernels.mlpAne(lane.enc, f.get(.mixed), up, f.get(.dims), f.get(.activated), f.get(.act_sums), planes, h, width, share.columns, s.rows, own, all - own);
            lane.enc.barrier();
            try m.kernels.quantCut(lane.enc, layer.down, f.get(.activated), sums(f, .act_sums, s.rows), f.get(.dims), .{ .buffer = share.partial }, s.rows, .{ own, all - own });
            share.wait(lane, v[1]);
            for (0..used) |slice| {
                const base: u32 = @intCast(slice * ane_mlp.width);
                try m.kernels.addAne(lane.enc, .{ .buffer = share.partial }, .{ .buffer = share.outputs[slice].buffer }, f.get(.output), h, width, share.columns, @min(ane_mlp.width, s.rows - base), base);
            }
            lane.enc.barrier();
            if (layer.moe) |*mo| {
                try m.moe.?.block(lane.enc, m.config, mo, f, s.rows, m.kernels.prompt);
                lane.enc.barrier();
            }
            s.pending = f.get(.output);
            return;
        } else {
            const in_sums: @import("quant_gpu.zig").Sums = .{ .ref = t.sums(f.get(.sums)), .stride = sums(f, .sums, s.rows).stride };
            const gu_in = t.at(f.get(.input), h);
            const gu_out = t.at(f.get(.mixed), layer.gu.n);
            if (!fused_nrm) try m.kernels.quant(e, layer.gu, gu_in, in_sums, t.dims, gu_out, t.n);
            e.barrier();
            if (m.lora) |*lora| {
                try lora.applyGroup(e, index, &.{
                    .{ .slot = .gate, .x = gu_in, .y = gu_out, .stride = layer.gu.n, .col0 = 0, .rows = t.n },
                    .{ .slot = .up, .x = gu_in, .y = gu_out, .stride = layer.gu.n, .col0 = width, .rows = t.n },
                });
            }
            glu_done = s.reduce == null and m.lora == null and try m.kernels.gluDown(e, layer.down, gu_out, t.at(up, layer.gu.n), t.at(f.get(.output), h), width, t.n);
            if (!glu_done) {
                const act = t.at(f.get(.activated), width);
                try m.kernels.mlp(e, gu_out, t.at(up, layer.gu.n), t.dims, act, t.sums(f.get(.act_sums)), width, t.n);
            }
        }
        lane.enc.barrier();
        if (!glu_done) {
            // Seam B: each rank holds its gate|up columns, so down_proj needs the peer's; `.mlp` keeps K whole.
            var down_in = t.at(f.get(.activated), width);
            const acts = if (s.reduce) |r| r.next() else null;
            if (acts) |sm| {
                s.reduce.?.rowsIn(&e, sm, down_in, s.rows, width, width, f.get(.mixed), layer.down.k);
                lane.enc = e;
                if (s.reduce.?.broken()) return error.PairFailed;
                e.barrier();
                down_in = f.get(.mixed);
            }
            // The MLP is column-split on every pair (`.mlp` mode splits it too), so its seam is unconditional there.
            const split_down = layer.down.n != h;
            const seam_b = if (s.reduce != null and split_down) s.reduce.?.next() else null;
            // A gathered frame's group sums are the peer's to write, so the kernel derives them where there is no peer.
            const act_sums: @import("quant_gpu.zig").Sums = .{ .ref = t.sums(f.get(.act_sums)), .stride = sums(f, .act_sums, s.rows).stride };
            const down_sums: ?@import("quant_gpu.zig").Sums = if (s.reduce == null) act_sums else null;
            if (seam_b) |sm| try m.kernels.quant(lane.enc, layer.down, down_in, down_sums, f.get(.dims), sm.ref, s.rows) else try m.kernels.quant(lane.enc, layer.down, down_in, down_sums, t.dims, t.at(f.get(.output), h), t.n);
            lane.enc.barrier();
            if (m.lora) |*lora| {
                try lora.apply(lane.enc, index, .down, down_in, t.at(f.get(.output), h), h, 0, t.n);
            }
            if (seam_b) |sm| {
                s.reduce.?.rowsOut(&e, sm, f.get(.output), s.rows, layer.down.n, h);
                lane.enc = e;
                if (s.reduce.?.broken()) return error.PairFailed;
                e.barrier();
            }
        }
        if (layer.moe) |*mo| {
            // the shared expert's rows in f.output take the routed experts' weighted rows and the shared gate
            try m.moe.?.block(lane.enc, m.config, mo, f, s.rows, m.kernels.prompt);
            lane.enc.barrier();
        }
        if (m.config.mhc_roles[index] != .none) {
            const tap: ?@import("loop.zig").TapHook = if (s.hooks.tap) |cb| .{ .ptr = s.hooks.ptr, .cb = cb } else null;
            const next_l: ?wts.Layer = if (index + 1 < m.config.layers) m.weights.layers[index + 1] else null;
            const next_ml: ?@import("loop.zig").MhcLayer = if (index + 1 < m.config.layers) m.weights.mhc[m.config.exec_phys[index + 1]] else null;
            try @import("loop.zig").postMhcEnd(&m.mhc.?, &m.kernels, m.config, index, next_l, next_ml, &s.hidden, &s.pending, f, s.rows, lane.enc, tap);
            return;
        }
        s.pending = f.get(.output);
    }
    pub fn finish(s: *Stages, lane: *@import("core").segments.Lane) !void {
        const m = s.model;
        const f = &m.frame;
        if (s.span) |sp| if (sp.hop) |hop| { // this stage's rows on to the next; rank 0 takes the last stage's back
            try s.drain(lane);
            const out = s.boundaryRows(s.hidden, s.pending orelse return error.StageNoRows);
            try hop.give(hop.ptr, out[0], out[1], s.rows);
            if (!sp.heads) return;
            s.hidden = f.get(.hidden);
            s.residual = f.get(.residual);
            s.pending = f.get(.output);
            const in = s.boundaryRows(s.hidden, s.pending.?);
            try hop.take(hop.ptr, in[0], in[1], s.rows);
        };
        if (s.span) |sp| if (!sp.heads) return;
        // The head seam reopens the encoder, so it goes back in the lane; rank 0's half-vocab argmax is not a token.
        var e = lane.enc;
        if (s.keysOnly(m.config.layers - 1)) return if (s.tail) |tail| tail.encode(tail.ptr, e);
        const h: u32 = @intCast(m.config.hidden);
        const t = s.rowsAt(m.config.layers - 1);
        const pending: ?Ref = if (s.pending) |p| t.at(p, h) else null;
        // The last block's output is layer `layers - 1`, and the direction for it rides along with the norm.
        const dir = if (pending != null) s.direction(m.config.layers - 1) else null;
        if (dir) |d| {
            try norm_steer.encode(&m.kernels, d.plan, e, t.at(s.hidden, h), pending.?, wts.ref(s.norm orelse m.weights.norm), f.get(.eps), t.dims, t.at(s.residual, h), t.at(f.get(.input), h), t.sums(f.get(.sums)), d.buffer, h, t.n);
        } else {
            try m.kernels.normShift(e, t.at(s.hidden, h), pending, wts.ref(s.norm orelse m.weights.norm), f.get(.eps), t.dims, t.at(s.residual, h), t.at(f.get(.input), h), t.sums(f.get(.sums)), h, t.n, m.config.shift_norms);
        }
        e.barrier();
        std.mem.swap(Ref, &s.hidden, &s.residual);
        // The residual now holds the output of the last block, which is layer `layers - 1`.
        if (s.hooks.tap) |tap| try tap(s.hooks.ptr, e, m.config.layers - 1, s.hidden, s.rows);
        if (stage_planes.on) {
            // the last block is the residual stream; final is the normed rows the head reads (f.input)
            try stage_planes.record(m.glue, e, .{ .block = m.config.layers - 1 }, s.hidden, s.rows);
            try stage_planes.record(m.glue, e, .final, f.get(.input), s.rows);
        }
        if (s.head == .all and s.rows > @import("gpu_frame.zig").logit_rows) return error.BadFrameRows;
        if (s.head != .none) {
            var input = f.get(.input);
            var head_sums = sums(f, .sums, s.rows);
            if (s.head == .last) {
                input.offset += @as(usize, s.rows - 1) * m.config.hidden * 2;
                head_sums.ref.offset += @as(usize, s.rows - 1) * 4;
            }
            try m.kernels.quant(e, m.weights.head, input, head_sums, f.get(.dims), s.logits orelse f.get(.logits), if (s.head == .last) 1 else s.rows);
            if (stage_planes.on) if (stage_planes.active != null) {
                e.barrier();
                try stage_planes.record(m.glue, e, .logits, f.get(.logits), if (s.head == .last) 1 else s.rows);
            };
        }
        e.barrier();
        if (s.reduce) |r| {
            if (s.head != .none) {
                const picks = s.picks orelse return error.HeadSeamMissing;
                const seam = r.argmax orelse return error.HeadSeamMissing;
                const span = m.shard.vocabRows();
                const local_rows: u32 = if (s.head == .last) 1 else s.rows;
                seam(r.ptr, &e, r.nextX(), f.get(.logits), @intCast(m.config.vocab), @intCast(span.from), @intCast(span.len), local_rows, picks);
                lane.enc = e; // the head seam reopened the encoder; the caller commits this one
                if (r.broken()) return error.PairFailed;
            }
        }
        if (s.tail) |tail| try tail.encode(tail.ptr, e);
    }

    /// The direction that steers the layer whose residual just landed; none in force (or off) means nothing done.
    pub fn direction(s: *const Stages, layer: usize) ?Direction {
        if (!s.steer) return null;
        const plan = s.model.steer orelse return null;
        const buffer = plan.dir(@intCast(layer)) orelse return null;
        return .{ .plan = plan, .buffer = buffer };
    }

    /// A direction on the device and the plan it belongs to, whose alpha it is added at.
    pub const Direction = struct {
        plan: *@import("steer.zig").Plan,
        buffer: mtl.Buffer,
    };
};

/// `e` is the caller's encoder, but seams reopen it: the final one is written back through the pointer, so commit it.
pub fn encode(m: *Model, e: *mtl.ComputeEncoder, rows: u32, mixer: Mixer) !void {
    var stages = Stages{ .model = m, .rows = rows, .hooks = mixer };
    try run(m, e, &stages);
}

/// The tensor-parallel entry point: the one-Mac program with each layer's all-reduces inserted behind `reduce`.
pub fn encodeTp(m: *Model, e: *mtl.ComputeEncoder, rows: u32, mixer: Mixer, reduce: Reduce) !void {
    var stages = Stages{ .model = m, .rows = rows, .hooks = mixer, .reduce = reduce };
    try run(m, e, &stages);
}

fn run(m: *Model, e: *mtl.ComputeEncoder, stages: *Stages) !void {
    // `cb`/`fence` stay undefined: a seam is the only closer, and it orders its writes through the transport's fence.
    var lane = @import("core").segments.Lane{ .k = 0, .cb = undefined, .enc = e.*, .fence = undefined };
    defer e.* = lane.enc;
    try stages.begin(&lane);
    for (0..m.config.layers) |index| {
        try stages.pre(&lane, index);
        try stages.mixer(&lane, index);
        try stages.post(&lane, index);
    }
    try stages.finish(&lane);
}

/// Rows [t0, t0 + n) of a pass: a row-major ref's rows from t0 on, group sums at their rows, and their dims.
const Span = struct {
    t0: u32,
    n: u32,
    dims: Ref,
    fn at(t: Span, r: Ref, width: usize) Ref {
        return .{ .buffer = r.buffer, .offset = r.offset + @as(usize, t.t0) * width * 2 };
    }
    fn sums(t: Span, r: Ref) Ref {
        return .{ .buffer = r.buffer, .offset = r.offset + @as(usize, t.t0) * 4 };
    }
};

/// Block `index` of the layer program; one past the last is the MTP head's block (mtp.zig).
pub fn layerAt(m: *const Model, index: usize) wts.Layer {
    return if (index == m.config.layers) m.weights.mtp.?.layer else m.weights.layers[index];
}

/// A norm's or the MLP gate's group sums for the frame's padded rows.
pub fn sums(f: *Frame, field: @import("gpu_frame.zig").Field, rows: u32) @import("quant_gpu.zig").Sums {
    return .{ .ref = f.get(field), .stride = @import("quant_gpu.zig").padded(rows) };
}

/// Producer sums stay off after the repeated four-stream M5 regression; standalone sums keep the consumer ordering.
pub fn outSums(m: anytype, reduce: anytype) bool {
    _ = m;
    _ = reduce;
    return false;
}
