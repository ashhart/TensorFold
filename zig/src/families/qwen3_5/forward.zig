//! Shared row projections with segment-local recurrence and causal attention, encoded through the native Metal queue.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const ane_share = @import("ane_share.zig");
const c = @import("config.zig");
const explain = @import("explain.zig");
const twin = @import("twin.zig");
const simd = @import("core").row_projection.simd;
const Buffer = mtl.Buffer;
pub const Segment = struct { cache: *st.Cache, rows: usize };
pub const Head = enum { last, all };

const Encoder = struct {
    e: mtl.ComputeEncoder,
    m: *Model,
    fast: bool,

    fn pipe(self: Encoder, comptime key: []const u8) void {
        self.e.setPipeline(self.m.kernels.get(key));
    }
    fn tensor(self: Encoder, t: wts.Tensor, slot: usize) void {
        self.e.setBuffer(t.buffer, t.offset, slot);
    }
    fn run(self: Encoder, grid: [3]usize, group: [3]usize) void {
        self.e.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
    }
    fn sync(self: Encoder) void {
        if (self.fast) self.e.barrier();
    }
    fn projection(self: Encoder, linear: wts.Linear, x: Buffer, offset: usize, y: Buffer, y_offset: usize, rows: usize) void {
        const p = self.m.kernels.projection(linear.outputs, linear.inputs).?;
        explain.reportProjection(linear.outputs, linear.inputs, rows);
        if (self.m.twins) |*t| if (t.call(linear.outputs, linear.inputs, rows)) |one| {
            return simd.encode(self.e, one, twin.matrix(linear), x, offset, y, y_offset);
        };
        self.e.setPipeline(p.pipeline);
        self.e.setBuffer(x, offset, 0);
        self.e.setValue([2]i32{ @intCast(rows), @intCast(linear.inputs) }, 1);
        self.tensor(linear.weight, 2);
        self.tensor(linear.scales, 3);
        self.tensor(linear.biases, 4);
        self.e.setValue([1]f32{1}, 5);
        self.e.setBuffer(y, y_offset, 6);
        self.run(.{ p.threads * ((linear.outputs + p.columns - 1) / p.columns), (rows + 7) / 8, 1 }, .{ p.threads, 1, 1 });
    }
    fn norm(self: Encoder, h: Buffer, residual: ?Buffer, weight: wts.Tensor, x: Buffer, rows: usize) void {
        if (residual) |r| {
            self.pipe("norm");
            self.e.setBuffer(h, 0, 0);
            self.e.setBuffer(r, 0, 1);
            self.tensor(weight, 2);
            self.e.setValue(c.eps, 3);
            self.e.setBuffer(h, 0, 4);
            self.e.setBuffer(x, 0, 5);
        } else {
            self.pipe("norm_nores");
            self.e.setBuffer(h, 0, 0);
            self.tensor(weight, 1);
            self.e.setValue(c.eps, 2);
            self.e.setBuffer(x, 0, 3);
        }
        self.run(.{ 128, rows, 1 }, .{ 128, 1, 1 });
    }
};

pub fn run(m: *Model, s: *st.Scratch, segments: []const Segment, tokens: []const u32, record: bool, head: Head, fast: bool, gpu_picks: []const bool) !void {
    if (tokens.len == 0 or tokens.len > s.rows or (record and tokens.len > st.batch_rows)) return error.QwenRowsExceeded;
    var total: usize = 0;
    for (segments) |seg| {
        if (seg.rows == 0 or seg.cache.len + seg.rows > seg.cache.capacity) return error.QwenContextFull;
        total += seg.rows;
    }
    if (total != tokens.len or (head == .all and total > st.batch_rows) or (!record and segments.len != 1)) return error.InvalidQwenSegments;
    if (gpu_picks.len != 0 and gpu_picks.len != segments.len) return error.InvalidQwenSegments;
    for (tokens) |id| if (id >= c.vocab) return error.InvalidQwenToken;
    @memcpy(s.ids.slice(u32, total), tokens);
    var base: usize = 0;
    const windows = s.windows.slice(i32, total * c.conv_taps);
    for (segments) |seg| {
        for (0..seg.rows) |r| for (0..c.conv_taps) |tap| {
            windows[(base + r) * c.conv_taps + tap] = @intCast(r + tap);
        };
        base += seg.rows;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var cb = m.queue.commandBuffer();
    var enc = Encoder{ .e = cb.compute(if (fast) .concurrent else .serial), .m = m, .fast = fast };
    var e = enc.e;
    enc.pipe("qwen35_embed");
    e.setBuffer(s.ids, 0, 0);
    enc.tensor(m.weights.embedding.weight, 1);
    enc.tensor(m.weights.embedding.scales, 2);
    enc.tensor(m.weights.embedding.biases, 3);
    e.setBuffer(s.h, 0, 4);
    enc.run(.{ 1024, total, 1 }, .{ 256, 1, 1 });
    enc.sync();
    for (m.weights.blocks, 0..) |block, i| {
        enc.norm(s.h, if (i == 0) null else s.r, block.input_norm, s.x, total);
        enc.sync();
        switch (block.mixer) {
            .delta => |d| delta(enc, s, d, i, segments, record, total),
            .attention => |a| attention(enc, s, a, i, segments, total, !record and head == .last),
        }
        enc.norm(s.h, s.r, block.post_norm, s.x, total);
        enc.sync();
        try mlp(&enc, &cb, s, block, i, total);
    }
    e = enc.e; // an ANE handoff may have ended and reopened the encoder inside mlp
    enc.norm(s.h, s.r, m.weights.norm, s.x, total);
    explain.reportHead(head == .all, total);
    enc.sync();
    if (head == .all) enc.projection(m.weights.head(), s.x, 0, s.logits, 0, total) else {
        enc.projection(m.weights.head(), s.x, (total - 1) * c.hidden * 2, s.logits, 0, 1);
    }
    var any_pick = false;
    if (fast) for (gpu_picks) |pick| {
        any_pick = any_pick or pick;
    };
    if (any_pick) {
        enc.sync();
        base = 0;
        for (segments, gpu_picks) |seg, pick| {
            if (pick) for (0..seg.rows) |row| greedyPick(enc, s.logits, (base + row) * c.vocab * 2, s.picks, (base + row) * 4);
            base += seg.rows;
        }
    }
    publish(m, cb, e, s, segments, record);
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("Qwen forward: {s}\n", .{msg});
        return error.GpuFailed;
    }
    if (m.ane) |sh| try sh.drain();
    base = 0;
    for (segments, 0..) |seg, i| {
        const logit_row = if (head == .all) base + seg.rows - 1 else 0;
        if (!(fast and gpu_picks.len > 0 and gpu_picks[i]))
            @memcpy(seg.cache.logits.contents()[0 .. c.vocab * 2], (s.logits.contents() + logit_row * c.vocab * 2)[0 .. c.vocab * 2]);
        seg.cache.commit(base, seg.rows, record);
        base += seg.rows;
    }
}

/// Ends the pass's kernels, then copies each segment's newest states into its cache on the GPU, after them.
fn publish(m: *Model, cb: mtl.CommandBuffer, e: mtl.ComputeEncoder, s: *st.Scratch, segments: []const Segment, record: bool) void {
    // runPartial's tap waits on its first buffer; ANE handoffs open each encoder behind the last: covers kernels
    e.updateFence(m.fence.id);
    e.end();
    const bl = cb.blit();
    bl.waitForFence(m.fence.id);
    var base: usize = 0;
    for (segments) |seg| {
        seg.cache.publish(s, bl, base, seg.rows, record);
        base += seg.rows;
    }
    bl.end();
}

/// Partial forward to `layer_sem`; residuals at `layer_lex` -> `tap_lex`, at `layer_sem` -> `s.h` (bf16).
pub fn runPartial(
    m: *Model,
    s: *st.Scratch,
    cache: *st.Cache,
    tokens: []const u32,
    layer_lex: usize,
    layer_sem: usize,
    tap_lex: Buffer,
    fast: bool,
) !void {
    const total = tokens.len;
    if (total == 0 or total > s.rows) return error.QwenRowsExceeded;
    if (cache.len + total > cache.capacity) return error.QwenContextFull;
    if (layer_lex >= layer_sem or layer_sem + 1 >= c.layers) return error.InvalidLayerTap;
    for (tokens) |id| if (id >= c.vocab) return error.InvalidQwenToken;

    @memcpy(s.ids.slice(u32, total), tokens);
    const windows = s.windows.slice(i32, total * c.conv_taps);
    for (0..total) |r| for (0..c.conv_taps) |tap| {
        windows[r * c.conv_taps + tap] = @intCast(r + tap);
    };

    const segs = [_]Segment{.{ .cache = cache, .rows = total }};
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var cb = m.queue.commandBuffer();
    var enc = Encoder{ .e = cb.compute(if (fast) .concurrent else .serial), .m = m, .fast = fast };
    enc.pipe("qwen35_embed");
    enc.e.setBuffer(s.ids, 0, 0);
    enc.tensor(m.weights.embedding.weight, 1);
    enc.tensor(m.weights.embedding.scales, 2);
    enc.tensor(m.weights.embedding.biases, 3);
    enc.e.setBuffer(s.h, 0, 4);
    enc.run(.{ 1024, total, 1 }, .{ 256, 1, 1 });
    enc.sync();

    for (m.weights.blocks, 0..) |block, i| {
        enc.norm(s.h, if (i == 0) null else s.r, block.input_norm, s.x, total);
        enc.sync();
        if (i == layer_lex + 1) {
            // `s.h` is untracked Metal storage: commit and wait before reading it.
            enc.e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("Qwen partial forward (lex): {s}\n", .{msg});
                return error.GpuFailed;
            }
            @memcpy(tap_lex.contents()[0 .. total * c.hidden * 2], s.h.contents()[0 .. total * c.hidden * 2]);
            cb = m.queue.commandBuffer();
            enc = Encoder{ .e = cb.compute(if (fast) .concurrent else .serial), .m = m, .fast = fast };
        }
        if (i == layer_sem + 1) break;
        switch (block.mixer) {
            .delta => |d| delta(enc, s, d, i, &segs, false, total),
            .attention => |a| attention(enc, s, a, i, &segs, total, false),
        }
        enc.norm(s.h, s.r, block.post_norm, s.x, total);
        enc.sync();
        try mlp(&enc, &cb, s, block, i, total);
    }
    publish(m, cb, enc.e, s, &segs, false);
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("Qwen partial forward: {s}\n", .{msg});
        return error.GpuFailed;
    }
    if (m.ane) |sh| try sh.drain();
    cache.commit(0, total, false);
}

fn deltaProjection(enc: Encoder, s: *st.Scratch, d: wts.Delta, total: usize) void {
    const e = enc.e;
    enc.pipe("qwen35_delta_qkv_zab");
    e.setBuffer(s.x, 0, 0);
    e.setValue([2]i32{ @intCast(total), c.hidden }, 1);
    for ([_]wts.Linear{ d.qkv, d.z, d.a, d.b }, 0..) |linear, i| {
        enc.tensor(linear.weight, 2 + i * 4);
        enc.tensor(linear.scales, 3 + i * 4);
        enc.tensor(linear.biases, 4 + i * 4);
    }
    e.setValue([1]f32{1}, 18);
    for ([_]Buffer{ s.qkv, s.z, s.a, s.b }, [4]usize{ 5, 9, 13, 17 }) |out, slot| e.setBuffer(out, 0, slot);
    enc.run(.{ 256 * 192, (total + 7) / 8, 4 }, .{ 256, 1, 1 });
}

fn attentionProjection(enc: Encoder, s: *st.Scratch, a: wts.Attention, total: usize) void {
    const e = enc.e;
    enc.pipe("qwen35_attention_qkv");
    e.setBuffer(s.x, 0, 0);
    e.setValue([2]i32{ @intCast(total), c.hidden }, 1);
    for ([_]wts.Linear{ a.q, a.k, a.v }, 0..) |linear, i| {
        enc.tensor(linear.weight, 2 + i * 4);
        enc.tensor(linear.scales, 3 + i * 4);
        enc.tensor(linear.biases, 4 + i * 4);
    }
    e.setValue([1]f32{1}, 14);
    for ([_]Buffer{ s.qraw, s.k, s.v }, [3]usize{ 5, 9, 13 }) |out, slot| e.setBuffer(out, 0, slot);
    enc.run(.{ 256 * 128, (total + 7) / 8, 3 }, .{ 256, 1, 1 });
}

fn headNorms(enc: Encoder, s: *st.Scratch, a: wts.Attention, total: usize) void {
    const e = enc.e;
    enc.pipe("qwen35_head_norms");
    e.setBuffer(s.qraw, 0, 0);
    e.setBuffer(s.k, 0, 1);
    enc.tensor(a.q_norm, 2);
    enc.tensor(a.k_norm, 3);
    e.setBuffer(s.q, 0, 4);
    e.setBuffer(s.knorm, 0, 5);
    e.setValue(@as(u32, @intCast(total)), 6);
    enc.run(.{ 64 * total * (c.query_heads + c.kv_heads), 1, 1 }, .{ 64, 1, 1 });
}

/// A projection's output rows [skip, outputs): a contiguous suffix of the affine tensors as its own Linear.
fn tail(l: wts.Linear, skip: usize) wts.Linear {
    const words = l.inputs * 4 / 32;
    const tables = l.inputs / c.group;
    var t = l;
    t.weight.offset += skip * words * 4;
    t.weight.bytes -= skip * words * 4;
    t.weight.shape[0] -= skip;
    t.scales.offset += skip * tables * 2;
    t.scales.bytes -= skip * tables * 2;
    t.scales.shape[0] -= skip;
    t.biases.offset += skip * tables * 2;
    t.biases.bytes -= skip * tables * 2;
    t.biases.shape[0] -= skip;
    t.outputs -= skip;
    return t;
}

/// The handoff's borrowed view of the caller's buffer and encoder; signal/wait swap both in place.
const Lane = struct {
    cb: mtl.CommandBuffer,
    enc: mtl.ComputeEncoder,
    fence: LaneFence,
};

/// The share's MTLFence token, exposing the pair of encoder calls ane_share's handoff needs.
const LaneFence = struct {
    id: mtl.objc.Id,
    pub fn update(f: LaneFence, e: mtl.ComputeEncoder) void {
        e.updateFence(f.id);
    }
    pub fn wait(f: LaneFence, e: mtl.ComputeEncoder) void {
        e.waitForFence(f.id);
    }
};

fn mlp(enc: *Encoder, cb: *mtl.CommandBuffer, s: *st.Scratch, block: wts.Layer, index: usize, total: usize) !void {
    var e = enc.e;
    // The ANE owns raw gate/up columns [0,columns); the GPU does silu(gate)*up in fp32 and keeps the down projection.
    var columns: usize = 0;
    var used: u32 = 0;
    var pair: [2]u64 = .{ 0, 0 };
    if (enc.m.ane) |sh| {
        // Passes a merged decode round could reach stay on the GPU: tokens must not depend on co-batched rows.
        if (total > st.batch_rows and total <= sh.capacity()) {
            used = @intCast((total + ane_share.width - 1) / ane_share.width);
            pair = sh.next(index, used);
            for (0..used) |si| {
                enc.pipe("qwen35_ane_pack");
                e.setBuffer(s.x, 0, 0);
                e.setBuffer(sh.inputs[si].buffer, 0, 1);
                e.setValue(@as(i32, @intCast(si * ane_share.width)), 2);
                e.setValue(@as(i32, @intCast(total)), 3);
                e.setValue(@as(u32, c.hidden), 4);
                enc.run(.{ ane_share.width, c.hidden, 1 }, .{ ane_share.width, 1, 1 });
            }
            // Metal 4 defers events and overlaps encoders: the handoff commits; the next encoder waits on the fence.
            var lane = Lane{ .cb = cb.*, .enc = e, .fence = .{ .id = sh.fence } };
            try sh.signal(&lane, pair[0], if (enc.fast) .concurrent else .serial);
            cb.* = lane.cb;
            enc.e = lane.enc;
            e = enc.e;
            columns = sh.columns;
        }
    }
    if (columns > 0) {
        enc.projection(tail(block.gate, columns), s.x, 0, s.gate, 0, total);
        enc.projection(tail(block.up, columns), s.x, 0, s.up, 0, total);
    } else if (enc.fast) {
        enc.pipe("qwen35_gate_up_act");
        e.setBuffer(s.x, 0, 0);
        e.setValue([2]i32{ @intCast(total), c.hidden }, 1);
        for ([_]wts.Linear{ block.gate, block.up }, 0..) |linear, i| {
            enc.tensor(linear.weight, 2 + i * 4);
            enc.tensor(linear.scales, 3 + i * 4);
            enc.tensor(linear.biases, 4 + i * 4);
        }
        e.setValue([1]f32{1}, 5);
        for ([_]Buffer{ s.gate, s.up, s.act }, [3]usize{ 9, 10, 11 }) |out, slot| e.setBuffer(out, 0, slot);
        enc.run(.{ 256 * 192, (total + 7) / 8, 1 }, .{ 256, 1, 1 });
    } else {
        enc.projection(block.gate, s.x, 0, s.gate, 0, total);
        enc.projection(block.up, s.x, 0, s.up, 0, total);
        enc.pipe("mlp_act");
        e.setBuffer(s.gate, 0, 0);
        e.setBuffer(s.up, 0, 1);
        e.setBuffer(s.act, 0, 2);
        enc.run(.{ c.intermediate, total, 1 }, .{ 256, 1, 1 });
    }
    enc.sync();
    if (columns > 0) {
        const sh = enc.m.ane.?;
        // The merge needs the program's output: end, record the wait on this buffer's commit, reopen behind the fence.
        var lane = Lane{ .cb = cb.*, .enc = e, .fence = .{ .id = sh.fence } };
        sh.wait(&lane, pair[1], if (enc.fast) .concurrent else .serial);
        cb.* = lane.cb;
        enc.e = lane.enc;
        e = enc.e;
        const tail_cols = c.intermediate - columns;
        for (0..used) |si| {
            const base = si * ane_share.width;
            const slice_rows = @min(@as(usize, ane_share.width), total - base);
            enc.pipe("qwen35_ane_merge");
            e.setBuffer(sh.outputs[si].buffer, 0, 0);
            e.setBuffer(s.gate, base * tail_cols * 2, 1);
            e.setBuffer(s.up, base * tail_cols * 2, 2);
            e.setBuffer(s.act, base * c.intermediate * 2, 3);
            e.setValue(@as(i32, @intCast(columns)), 4);
            e.setValue(@as(i32, @intCast(c.intermediate)), 5);
            enc.run(.{ c.intermediate, slice_rows, 1 }, .{ 256, 1, 1 });
        }
        enc.sync();
    }
    enc.projection(block.down, s.act, 0, s.r, 0, total);
    enc.sync();
}

fn greedyPick(enc: Encoder, logits: Buffer, logits_offset: usize, picks: Buffer, pick_offset: usize) void {
    enc.pipe("qwen35_argmax");
    enc.e.setBuffer(logits, logits_offset, 0);
    enc.e.setBuffer(picks, pick_offset, 1);
    enc.e.setValue(@as(u32, c.vocab), 2); // the kernel's buffer(2) is `constant uint&`: a typed u32, not a comptime_int
    enc.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn greedyOne(m: *Model, logits: Buffer, logits_offset: usize, picks: Buffer, pick_offset: usize) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    const enc = Encoder{ .e = cb.compute(.serial), .m = m, .fast = false };
    greedyPick(enc, logits, logits_offset, picks, pick_offset);
    enc.e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("Qwen greedy pick: {s}\n", .{msg});
        return error.GpuFailed;
    }
}

pub const no_pick: u32 = 0x80000000;

pub fn gpuPick(fast: bool, sampled: bool, logged: bool, masked: bool) bool {
    return fast and !sampled and !logged and !masked;
}

fn delta(enc: Encoder, s: *st.Scratch, d: wts.Delta, layer: usize, segments: []const Segment, record: bool, total: usize) void {
    const e = enc.e;
    if (enc.fast) deltaProjection(enc, s, d, total) else {
        enc.projection(d.qkv, s.x, 0, s.qkv, 0, total);
        enc.projection(d.z, s.x, 0, s.z, 0, total);
        enc.projection(d.a, s.x, 0, s.a, 0, total);
        enc.projection(d.b, s.x, 0, s.b, 0, total);
    }
    enc.sync();
    var base: usize = 0;
    const snapshot = s.snapshots[layer].?;
    explain.reportRecurrence(record, total);
    for (segments) |seg| {
        const cache = seg.cache.blocks[layer].delta;
        enc.pipe("gdn_pre");
        e.setBuffer(s.qkv, base * c.conv_dim * 2, 0);
        e.setBuffer(cache.conv, 0, 1);
        enc.tensor(d.conv, 2);
        e.setBuffer(s.windows, base * c.conv_taps * 4, 3);
        e.setBuffer(s.a, base * c.linear_heads * 2, 4);
        e.setBuffer(s.b, base * c.linear_heads * 2, 5);
        enc.tensor(d.a_log, 6);
        enc.tensor(d.dt_bias, 7);
        for ([_]Buffer{ s.q, s.k, s.v }, 8..) |b, slot| e.setBuffer(b, base * c.hidden * 2, slot);
        e.setBuffer(s.g, base * c.linear_heads * 4, 11);
        e.setBuffer(s.beta, base * c.linear_heads * 2, 12);
        e.setBuffer(snapshot.conv, base * st.conv_bytes, 13);
        enc.run(.{ 32, 3 * c.linear_heads, seg.rows }, .{ 32, 1, 1 });
        enc.sync();
        enc.pipe("gdn_chain");
        for ([_]Buffer{ s.q, s.k, s.v }, 0..) |b, slot| e.setBuffer(b, base * c.hidden * 2, slot);
        e.setBuffer(s.g, base * c.linear_heads * 4, 3);
        e.setBuffer(s.beta, base * c.linear_heads * 2, 4);
        e.setBuffer(cache.recurrence, 0, 5);
        e.setValue([2]i32{ @intCast(seg.rows), @intFromBool(record) }, 6);
        e.setBuffer(s.y, base * c.hidden * 2, 7);
        e.setBuffer(snapshot.recurrence, if (record) base * st.delta_bytes else 0, 8);
        enc.run(.{ 32, c.linear_dim, c.linear_heads }, .{ 32, 4, 1 });
        base += seg.rows;
    }
    enc.sync();
    enc.pipe("gdn_post");
    e.setBuffer(s.y, 0, 0);
    e.setBuffer(s.z, 0, 1);
    enc.tensor(d.norm, 2);
    e.setValue(c.eps, 3);
    e.setBuffer(s.mix, 0, 4);
    enc.run(.{ 32, c.linear_heads, total }, .{ 32, 1, 1 });
    enc.sync();
    enc.projection(d.out, s.mix, 0, s.r, 0, total);
    enc.sync();
}

/// Paired heads serve long contiguous prompt passes only; decode, verify, extraction and short work keep attn_partial.
pub fn pairs(prompt: bool, paged: bool, len: usize, rows: usize) bool {
    return prompt and !paged and rows >= 8 and len + rows >= pair_context;
}
pub const pair_context = 2048; // attended positions from which a prompt segment counts as long

fn attention(enc: Encoder, s: *st.Scratch, a: wts.Attention, layer: usize, segments: []const Segment, total: usize, prompt: bool) void {
    const e = enc.e;
    if (enc.fast) attentionProjection(enc, s, a, total) else {
        enc.projection(a.q, s.x, 0, s.qraw, 0, total);
        enc.projection(a.k, s.x, 0, s.k, 0, total);
        enc.projection(a.v, s.x, 0, s.v, 0, total);
    }
    enc.sync();
    if (enc.fast) headNorms(enc, s, a, total) else {
        enc.pipe("qwen35_head_norm");
        e.setBuffer(s.qraw, 0, 0);
        enc.tensor(a.q_norm, 1);
        e.setBuffer(s.q, 0, 2);
        e.setValue([4]u32{ @intCast(total), c.query_heads, 2 * c.hidden, 2 * c.head_dim }, 3);
        enc.run(.{ 64 * total * c.query_heads, 1, 1 }, .{ 64, 1, 1 });
        enc.pipe("qwen35_head_norm");
        e.setBuffer(s.k, 0, 0);
        enc.tensor(a.k_norm, 1);
        e.setBuffer(s.knorm, 0, 2);
        e.setValue([4]u32{ @intCast(total), c.kv_heads, c.kv_heads * c.head_dim, c.head_dim }, 3);
        enc.run(.{ 64 * total * c.kv_heads, 1, 1 }, .{ 64, 1, 1 });
    }
    enc.sync();
    var base: usize = 0;
    for (segments) |seg| {
        const cache = seg.cache.blocks[layer].attention;
        explain.reportAttention(seg.cache.paged != null, seg.rows, seg.cache.len + seg.rows);
        enc.pipe("qwen35_queries");
        e.setBuffer(s.q, 0, 0);
        e.setBuffer(s.queries, 0, 1);
        e.setValue([4]u32{ @intCast(seg.cache.len), @intCast(total), @intCast(base), 0 }, 2);
        enc.run(.{ c.head_dim, c.query_heads, seg.rows }, .{ 256, 1, 1 });
        // paged: keys and values at this layer's part of the arena, and the stream's table to its pages
        const part: [2]usize = if (seg.cache.paged != null) .{ st.pagePart(layer / 4, false), st.pagePart(layer / 4, true) } else .{ 0, 0 };
        if (seg.cache.paged != null) enc.pipe("qwen35_keys_paged") else enc.pipe("qwen35_keys");
        e.setBuffer(s.knorm, 0, 0);
        e.setBuffer(s.v, 0, 1);
        e.setBuffer(cache.keys, part[0], 2);
        e.setBuffer(cache.values, part[1], 3);
        e.setValue([4]u32{ @intCast(seg.cache.len), @intCast(seg.cache.capacity), @intCast(base), 0 }, 4);
        if (seg.cache.paged) |p| paging(e, p, 5);
        enc.run(.{ c.head_dim, c.kv_heads, seg.rows }, .{ 256, 1, 1 });
        enc.sync();
        const nch = (seg.cache.len + seg.rows + 127) / 128;
        const dims = [8]i32{ @intCast(seg.cache.len), @intCast(seg.rows), @intCast(seg.cache.capacity), @intCast(nch), 0, @intCast(total), @intCast(base), 0 };
        const pair = if (pairs(prompt, seg.cache.paged != null, seg.cache.len, seg.rows)) enc.m.head_pair else null;
        if (pair) |p| e.setPipeline(p) else if (seg.cache.paged != null) enc.pipe("qwen35_attn_partial_paged") else enc.pipe("attn_partial");
        e.setBuffer(s.queries, 0, 0);
        e.setBuffer(cache.keys, part[0], 1);
        e.setBuffer(cache.values, part[1], 2);
        e.setValue(@as(f32, 1.0 / 16.0), 3);
        e.setBytes(std.mem.asBytes(&dims), 4);
        e.setBuffer(s.pm, 0, 5);
        e.setBuffer(s.pl, 0, 6);
        e.setBuffer(s.po, 0, 7);
        if (seg.cache.paged) |p| paging(e, p, 8);
        if (pair != null) {
            enc.run(.{ 128, seg.rows, (c.query_heads / 2) * nch }, .{ 128, 1, 1 });
        } else enc.run(.{ 512, nch, c.kv_heads * seg.rows }, .{ 512, 1, 1 });
        enc.sync();
        enc.pipe("attn_merge");
        e.setBuffer(s.pm, 0, 0);
        e.setBuffer(s.pl, 0, 1);
        e.setBuffer(s.po, 0, 2);
        e.setBytes(std.mem.asBytes(&dims), 3);
        e.setBuffer(s.y, base * c.hidden * 2, 4);
        enc.run(.{ 32, c.query_heads, seg.rows }, .{ 32, 1, 1 });
        base += seg.rows;
    }
    enc.sync();
    enc.pipe("qwen35_attention_gate");
    e.setBuffer(s.y, 0, 0);
    e.setBuffer(s.qraw, 0, 1);
    e.setBuffer(s.mix, 0, 2);
    enc.run(.{ c.hidden, total, 1 }, .{ 256, 1, 1 });
    enc.sync();
    enc.projection(a.out, s.mix, 0, s.r, 0, total);
    enc.sync();
}

/// A paged stream's table at `slot` and the page's bytes after it, for the paged kernels.
fn paging(e: mtl.ComputeEncoder, p: st.Paged, slot: usize) void {
    e.setBuffer(p.pages.tables.buf.?, p.pages.tables.offset(p.lane), slot);
    e.setValue(@as(u64, p.pages.arena.page_bytes), slot + 1);
}
