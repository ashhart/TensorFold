//! Transformer pass adapter used by MOSS-Image prompt refinement and per-step verification on Metal.
const mtl = @import("metal");
const cfg = @import("config.zig");
const host = @import("host.zig");
const tf = @import("transformer.zig");
const model = @import("model.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

const Model = model.Model;
const Prompt = model.Prompt;
const H = cfg.hidden;
const F = cfg.ffn;
const half = cfg.head_dim / 2;

pub const Pass = struct {
    t: *Model,
    p: *const Prompt,
    cb: ?mtl.CommandBuffer = null,
    enc: ?mtl.ComputeEncoder = null,

    fn slot(ps: *const Pass, which: tf.Slot, rows: usize) Ref {
        const t = ps.t;
        return switch (which) {
            .x => t.x,
            .xn => t.xn,
            .qr => t.qr,
            .kr => t.kr,
            .vr => t.vr,
            .att => t.att,
            .y => t.y,
            .ug => t.ug,
            .ug_gate => t.ug.at(rows * F * 2),
            .ug_pair => t.ug.at(F * 2),
            .s => t.s,
            .lat => t.lat,
            .vel => t.vel,
            .ctx => t.ctx,
        };
    }

    fn normW(ps: *const Pass, which: tf.NormWeight) Ref {
        const w = &ps.t.w;
        return switch (which) {
            .block_norm1 => |i| w.blocks[i].norm1,
            .block_norm2 => |i| w.blocks[i].norm2,
            .text_norm1 => |i| w.text[i].norm1,
            .text_norm2 => |i| w.text[i].norm2,
            .final_norm => w.final_norm,
        };
    }

    fn weight(ps: *const Pass, which: tf.Weight) Ref {
        const w = &ps.t.w;
        return switch (which) {
            .block_q => |i| w.blocks[i].q,
            .block_k => |i| w.blocks[i].k,
            .block_v => |i| w.blocks[i].v,
            .block_o => |i| w.blocks[i].o,
            .block_up_gate => |i| w.blocks[i].up_gate,
            .block_down => |i| w.blocks[i].down,
            .final_out => w.final_out,
        };
    }

    fn biasedW(ps: *const Pass, which: tf.BiasedWeight) struct { Ref, Ref } {
        const w = &ps.t.w;
        return switch (which) {
            .text_in => .{ w.text_in, w.text_in_b },
            .video_in => .{ w.video_in, w.video_in_b },
            .text_qkv => |i| .{ w.text[i].qkv, w.text[i].qkv_b },
            .text_proj => |i| .{ w.text[i].proj, w.text[i].proj_b },
            .text_up => |i| .{ w.text[i].up, w.text[i].up_b },
            .text_gate => |i| .{ w.text[i].gate, w.text[i].gate_b },
            .text_down => |i| .{ w.text[i].down, w.text[i].down_b },
        };
    }

    pub fn beginStep(ps: *Pass) !void {
        const cb = ps.t.queue.commandBuffer();
        ps.cb = cb;
        ps.enc = cb.compute(.serial);
    }

    pub fn endStep(ps: *Pass) !void {
        const cb = ps.cb.?;
        const e = ps.enc.?;
        ps.enc = null;
        ps.cb = null;
        _ = try Model.finish(cb, e, 0, 0);
    }

    pub fn loadStream(ps: *Pass, input: []const u16) !void {
        @memcpy(Model.halves(ps.t.x, input.len), input);
    }

    pub fn saveStream(ps: *Pass, out: []u16) !void {
        @memcpy(out, Model.halves(ps.t.x, out.len));
    }

    pub fn norm(ps: *Pass, w: tf.NormWeight, rows: usize, m: ?tf.Modulated) !void {
        ps.t.norm(ps.enc.?, rows, ps.normW(w), m);
    }

    pub fn linear(ps: *Pass, src: tf.Slot, w: tf.Weight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
        ps.t.linear(ps.enc.?, ps.slot(src, rows), ps.weight(w), ps.slot(dst, rows), rows, n, k);
    }

    pub fn linearBias(ps: *Pass, src: tf.Slot, w: tf.BiasedWeight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
        const wb = ps.biasedW(w);
        ps.t.linearBias(ps.enc.?, ps.slot(src, rows), wb[0], wb[1], ps.slot(dst, rows), rows, n, k);
    }

    pub fn jointAttend(ps: *Pass, layer: usize, rows: usize) !void {
        const t = ps.t;
        const b = t.w.blocks[layer];
        const e = ps.enc.?;
        t.heads(e, t.qr, t.kr, t.vr, H, b.q_norm, b.k_norm, ps.p.cos(), ps.p.sin(t.image), rows);
        t.k.attention(e, t.q, t.k_, t.v, t.att, rows, cfg.heads);
    }

    pub fn textAttend(ps: *Pass, layer: usize, rows: usize) !void {
        const t = ps.t;
        const b = t.w.text[layer];
        const e = ps.enc.?;
        const rope = t.image * half * 4;
        t.heads(e, t.ug, t.ug.at(H * 2), t.ug.at(2 * H * 2), 3 * H, b.q_norm, b.k_norm, ps.p.cos().at(rope), ps.p.sin(t.image).at(rope), rows);
        t.k.attention(e, t.q, t.k_, t.v, t.att, rows, cfg.heads);
    }

    pub fn gateAdd(ps: *Pass, rows: usize, gate: host.Vector) !void {
        ps.t.gateAdd(ps.enc.?, rows, gate);
    }

    pub fn situ(ps: *Pass, hidden: tf.Slot, gate: tf.Slot, rows: usize, stride: usize) !void {
        ps.t.situ(ps.enc.?, ps.slot(hidden, rows), ps.slot(gate, rows), rows, stride);
    }
};
