//! Inkling 2 Mini cross-pass messages and message gates: real Metal dispatches.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("inkling2_loop_plan");
const prefill_one_tg = @import("prefill_one_tg.zig");
const Profile = @import("profile.zig").Profile;

pub const hidden: u32 = plan.hidden;
pub const rank: u32 = plan.rank;
pub const message_entries: u32 = plan.message_entries;
pub const max_rows: u32 = 4096;
pub const default_rows: u32 = 512;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const RowsArgs = plan.RowsArgs;

/// Bytes of gate scratch a row: normalized [h | m] in BF16, then zeta's 64 BF16.
const gate_row_elems: u32 = 2 * hidden + rank;
const gate_row_bytes: usize = @as(usize, gate_row_elems) * 2;

pub const Pipelines = struct {
    messages_rms: mtl.Pipeline,
    messages: mtl.Pipeline,
    gates: mtl.Pipeline,
    zeta: mtl.Pipeline,
    blend: mtl.Pipeline,
    gates_vec4: ?mtl.Pipeline = null,
    messages_w7: ?mtl.Pipeline = null,
    zeta_wide16: ?mtl.Pipeline = null,
    blend_w7: ?mtl.Pipeline = null,
    zeta_8x16: ?mtl.Pipeline = null,
    blend_32x32: ?mtl.Pipeline = null,
    gates_zeta_r3: ?mtl.Pipeline = null,
    gates_zeta_r4: ?mtl.Pipeline = null,
    gates_zeta_r4_sh3: ?mtl.Pipeline = null,
    blend_64x96: ?mtl.Pipeline = null,
    messages_weights: ?mtl.Pipeline = null,
    gates_zeta_r4_otf: ?mtl.Pipeline = null,
    gates_zeta_r4_sh3_otf: ?mtl.Pipeline = null,
    blend_64x96_otf: ?mtl.Pipeline = null,
    rms_inv: mtl.Buffer,
    /// The gates' intermediates for up to `rows_cap` rows of each of `max_gates` tuples.
    scratch: mtl.Buffer,
    rows_cap: u32 = default_rows,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadFor(device, default_rows);
    }
    pub fn loadFor(device: mtl.Device, rows_cap: u32) !Pipelines {
        return loadSourceForOpts(device, sources.loop, rows_cap, false, false);
    }
    pub fn loadWith(device: mtl.Device, rows_cap: u32, prof: Profile) !Pipelines {
        return loadSourceForOpts(device, sources.loop, rows_cap, prof.prefill_one_tg, prof.prefill_loop_w7);
    }
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceFor(device, text, default_rows);
    }
    pub fn loadSourceFor(device: mtl.Device, text: []const u8, rows_cap: u32) !Pipelines {
        return loadSourceForOpts(device, text, rows_cap, false, false);
    }
    fn loadSourceForOpts(device: mtl.Device, text: []const u8, rows_cap: u32, want_gates_vec4: bool, prefill_loop_w7: bool) !Pipelines {
        std.debug.assert(rows_cap > 0 and rows_cap <= max_rows);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var messages_rms = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_rms", false);
        errdefer messages_rms.deinit();
        var messages = try mtl.Pipeline.init(device, lib, plan.Kind.messages.symbol(), false);
        errdefer messages.deinit();
        const gate_pipeline = try mtl.Pipeline.init(device, lib, plan.Kind.gates.symbol(), false);
        errdefer gate_pipeline.deinit();
        const zeta = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta", false);
        errdefer zeta.deinit();
        const blend = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend", false);
        errdefer blend.deinit();
        var gates_vec4: ?mtl.Pipeline = null;
        errdefer if (gates_vec4) |pipe| pipe.deinit();
        if (want_gates_vec4) {
            const vlib = try mtl.Library.fromSource(device, sources.loop_vec4, mtl.CompileOptions.mlx());
            defer vlib.deinit();
            gates_vec4 = try mtl.Pipeline.init(device, vlib, "tf_inkling2_loop_gates_vec4", false);
            if (gates_vec4.?.maxThreads() < 256) return error.LoopThreads;
        }
        var messages_w7: ?mtl.Pipeline = null;
        var zeta_wide16: ?mtl.Pipeline = null;
        var blend_w7: ?mtl.Pipeline = null;
        var zeta_8x16: ?mtl.Pipeline = null;
        var blend_32x32: ?mtl.Pipeline = null;
        var gates_zeta_r3: ?mtl.Pipeline = null;
        var gates_zeta_r4: ?mtl.Pipeline = null;
        var gates_zeta_r4_sh3: ?mtl.Pipeline = null;
        var blend_64x96: ?mtl.Pipeline = null;
        var messages_weights: ?mtl.Pipeline = null;
        var gates_zeta_r4_otf: ?mtl.Pipeline = null;
        var gates_zeta_r4_sh3_otf: ?mtl.Pipeline = null;
        var blend_64x96_otf: ?mtl.Pipeline = null;
        errdefer if (blend_64x96_otf) |pipe| pipe.deinit();
        errdefer if (gates_zeta_r4_sh3_otf) |pipe| pipe.deinit();
        errdefer if (gates_zeta_r4_otf) |pipe| pipe.deinit();
        errdefer if (messages_weights) |pipe| pipe.deinit();
        errdefer if (blend_64x96) |pipe| pipe.deinit();
        errdefer if (gates_zeta_r4_sh3) |pipe| pipe.deinit();
        errdefer if (gates_zeta_r4) |pipe| pipe.deinit();
        errdefer if (gates_zeta_r3) |pipe| pipe.deinit();
        errdefer if (blend_32x32) |pipe| pipe.deinit();
        errdefer if (zeta_8x16) |pipe| pipe.deinit();
        errdefer if (blend_w7) |pipe| pipe.deinit();
        errdefer if (zeta_wide16) |pipe| pipe.deinit();
        errdefer if (messages_w7) |pipe| pipe.deinit();
        if (prefill_loop_w7) {
            messages_w7 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_messages_w7", false) catch null;
            zeta_wide16 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta_wide16", false) catch null;
            blend_w7 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_w7", false) catch null;
            zeta_8x16 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta_8x16", false) catch null;
            blend_32x32 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_32x32", false) catch null;
            gates_zeta_r3 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates_zeta_r3", false) catch null;
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates_zeta_r4", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 1024) gates_zeta_r4 = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates_zeta_r4_sh3", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 1024) gates_zeta_r4_sh3 = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_64x96", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 512) blend_64x96 = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_messages_weights", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 256) messages_weights = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates_zeta_r4_otf", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 1024) gates_zeta_r4_otf = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates_zeta_r4_sh3_otf", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 1024) gates_zeta_r4_sh3_otf = pipe else pipe.deinit();
            }
            if (mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_64x96_otf", false) catch null) |pipe| {
                if (pipe.maxThreads() >= 512) blend_64x96_otf = pipe else pipe.deinit();
            }
            if (zeta_wide16 != null and blend_w7 != null) {
                std.log.info("inkling2_loop: prefill loop W7 enabled (8x16 zeta + 32x32 blend + 8-entry messages)", .{});
            }
        }
        const scratch_opts = if (rows_cap > 64) mtl.ResourceOptions.private else mtl.ResourceOptions.shared;
        const rms_inv = try device.buffer(@as(usize, rows_cap) * 2 * @sizeOf(f32), scratch_opts);
        errdefer rms_inv.deinit();
        const scratch = try device.buffer(max_gates * @as(usize, rows_cap) * gate_row_bytes, scratch_opts);
        return .{ .messages_rms = messages_rms, .messages = messages, .gates = gate_pipeline, .zeta = zeta, .blend = blend, .gates_vec4 = gates_vec4, .messages_w7 = messages_w7, .zeta_wide16 = zeta_wide16, .blend_w7 = blend_w7, .zeta_8x16 = zeta_8x16, .blend_32x32 = blend_32x32, .gates_zeta_r3 = gates_zeta_r3, .gates_zeta_r4 = gates_zeta_r4, .gates_zeta_r4_sh3 = gates_zeta_r4_sh3, .blend_64x96 = blend_64x96, .messages_weights = messages_weights, .gates_zeta_r4_otf = gates_zeta_r4_otf, .gates_zeta_r4_sh3_otf = gates_zeta_r4_sh3_otf, .blend_64x96_otf = blend_64x96_otf, .rms_inv = rms_inv, .scratch = scratch, .rows_cap = rows_cap };
    }
    pub fn deinit(p: *Pipelines) void {
        p.scratch.deinit();
        p.rms_inv.deinit();
        if (p.blend_64x96_otf) |pipe| pipe.deinit();
        if (p.gates_zeta_r4_sh3_otf) |pipe| pipe.deinit();
        if (p.gates_zeta_r4_otf) |pipe| pipe.deinit();
        if (p.messages_weights) |pipe| pipe.deinit();
        if (p.blend_64x96) |pipe| pipe.deinit();
        if (p.gates_zeta_r4_sh3) |pipe| pipe.deinit();
        if (p.gates_zeta_r4) |pipe| pipe.deinit();
        if (p.gates_zeta_r3) |pipe| pipe.deinit();
        if (p.blend_32x32) |pipe| pipe.deinit();
        if (p.zeta_8x16) |pipe| pipe.deinit();
        if (p.blend_w7) |pipe| pipe.deinit();
        if (p.zeta_wide16) |pipe| pipe.deinit();
        if (p.messages_w7) |pipe| pipe.deinit();
        if (p.gates_vec4) |pipe| pipe.deinit();
        p.blend.deinit();
        p.zeta.deinit();
        p.gates.deinit();
        p.messages.deinit();
        p.messages_rms.deinit();
        p.* = undefined;
    }

    pub fn canOtf(p: *const Pipelines) bool {
        return p.messages_weights != null and p.gates_zeta_r4_otf != null and p.blend_64x96_otf != null;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

/// Output layout is [token][12 core layers][q,k,v,mlp][H], all binary32.
pub fn crossPassMessageAttention(p: *const Pipelines, e: mtl.ComputeEncoder, bank0: Ref, bank1: Ref, q_mlp: Ref, kv: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= p.rows_cap);
    const args = GateArgs{ .rows = rows, .stride = hidden, .roles = 1, .scratch_stride = p.rows_cap * gate_row_elems };
    const inv_ref: Ref = .{ .buf = p.rms_inv };
    e.setPipeline(p.messages_rms);
    bind(e, &.{ bank0, bank1, inv_ref });
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    if (rows >= 16) if (p.messages_w7) |mw7| {
        e.setPipeline(mw7);
        bind(e, &.{ bank0, bank1, q_mlp, kv, inv_ref, out });
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of(rows, message_entries / 8, 1), mtl.Size.of(256, 1, 1));
        return;
    };
    e.setPipeline(p.messages);
    bind(e, &.{ bank0, bank1, q_mlp, kv, inv_ref, out });
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(rows * message_entries, 1, 1), mtl.Size.of(256, 1, 1));
}

const GateArgs = extern struct { rows: u32, stride: u32, roles: u32, scratch_stride: u32 };

/// One controller tuple; h, m and output are [token][H] binary32 tensors.
pub fn gates(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref, rows: u32) void {
    gatesStrided(p, e, h, m, down, forget, gain, out, rows, hidden);
}

/// As gates, with row r's m at `m_stride` binary32 values from row r - 1's.
pub fn gatesStrided(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref, rows: u32, m_stride: u32) void {
    gatesEach(p, e, &.{.{ .h = h, .m = m, .down = down, .forget = forget, .gain = gain, .out = out }}, rows, m_stride);
}

/// Controller tuples one call gates together: a visit's three attention roles.
pub const max_gates = 3;
pub const Gate = struct { h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref };

pub const ZetaState = struct { zeta: Ref, scratch_stride: u32 };

/// First two gate stages (unit-RMS normalize + down projection into zeta) ending with a barrier.
pub fn gatesPrepZeta(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, rows: u32, m_stride: u32) ZetaState {
    std.debug.assert(rows > 0 and rows <= p.rows_cap and items.len > 0 and items.len <= max_gates);
    const roles: u32 = @intCast(items.len);
    const scratch_stride = p.rows_cap * gate_row_elems;
    const args = GateArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    const norm_ref = normalizedOf(p, 0);
    const zeta_ref = zetaOf(p, 0);
    if (rows > 64) {
        if (roles == 3 and sameRef(slot0.h, slot1.h) and sameRef(slot0.h, slot2.h)) {
            if (p.gates_zeta_r4_sh3) |gz_sh3| {
                e.setPipeline(gz_sh3);
                bind(e, &.{ slot0.h, slot0.m, slot1.m, slot2.m, slot0.down, slot1.down, slot2.down, zeta_ref });
                e.setValue(args, 8);
                e.dispatchGroups(mtl.Size.of((rows + 3) / 4, 1, 1), mtl.Size.of(1024, 1, 1));
                e.barrier();
                return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
            }
        }
        if (p.gates_zeta_r4) |gz4| {
            e.setPipeline(gz4);
            bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, slot0.down, slot1.down, slot2.down, zeta_ref });
            e.setValue(args, 10);
            e.dispatchGroups(mtl.Size.of((rows + 3) / 4, 1, roles), mtl.Size.of(1024, 1, 1));
            e.barrier();
            return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
        }
        if (p.gates_zeta_r3) |gz| {
            e.setPipeline(gz);
            bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, slot0.down, slot1.down, slot2.down, zeta_ref });
            e.setValue(args, 10);
            e.dispatchGroups(mtl.Size.of((rows + 2) / 3, 1, roles), mtl.Size.of(256, 1, 1));
            e.barrier();
            return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
        }
    }
    e.setPipeline(if (rows > 64) (p.gates_vec4 orelse p.gates) else p.gates);
    bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, norm_ref });
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, roles), mtl.Size.of(256, 1, 1));
    e.barrier();
    if (rows > 64 and p.zeta_8x16 != null) {
        e.setPipeline(p.zeta_8x16.?);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank / 16, (rows + 7) / 8, roles), mtl.Size.of(128, 1, 1));
    } else if (rows > 64 and p.zeta_wide16 != null) {
        e.setPipeline(p.zeta_wide16.?);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank / 16, (rows + 15) / 16, roles), mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.zeta);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank / 8, rows, roles), mtl.Size.of(256, 1, 1));
    }
    e.barrier();
    return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
}

/// gatesStrided for up to `max_gates` roles fused along grid.z with barriers between steps; outputs must be distinct.
pub fn gatesEach(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, rows: u32, m_stride: u32) void {
    const z = gatesPrepZeta(p, e, items, rows, m_stride);
    const roles: u32 = @intCast(items.len);
    const args = GateArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = z.scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    if (rows > 64 and p.blend_64x96 != null) {
        e.setPipeline(p.blend_64x96.?);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchGroups(mtl.Size.of((hidden + 95) / 96, (rows + 63) / 64, roles), mtl.Size.of(512, 1, 1));
    } else if (rows > 64 and p.blend_32x32 != null) {
        e.setPipeline(p.blend_32x32.?);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchGroups(mtl.Size.of((hidden + 31) / 32, (rows + 31) / 32, roles), mtl.Size.of(256, 1, 1));
    } else if (rows > 64 and p.blend_w7 != null) {
        e.setPipeline(p.blend_w7.?);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchGroups(mtl.Size.of(hidden / 16, (rows + 15) / 16, roles), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(p.blend);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchThreads(mtl.Size.of(hidden, rows, roles), mtl.Size.of(32, 1, 1));
    }
}

pub fn normalizedRef(p: *const Pipelines) Ref {
    return normalizedOf(p, 0);
}
pub fn zetaRef(p: *const Pipelines) Ref {
    return zetaOf(p, 0);
}
pub fn scratchStride(p: *const Pipelines) u32 {
    return p.rows_cap * gate_row_elems;
}

fn normalizedOf(p: *const Pipelines, tuple: usize) Ref {
    return .{ .buf = p.scratch, .off = tuple * @as(usize, p.rows_cap) * gate_row_bytes };
}
fn zetaOf(p: *const Pipelines, tuple: usize) Ref {
    return .{ .buf = p.scratch, .off = tuple * @as(usize, p.rows_cap) * gate_row_bytes + @as(usize, p.rows_cap) * 2 * hidden * 2 };
}

fn sameRef(a: Ref, b: Ref) bool {
    return a.buf.id == b.buf.id and a.off == b.off;
}

pub fn canPrefillNormFuse(p: *const Pipelines) bool {
    return p.blend_64x96 != null;
}

pub fn useOtf(p: *const Pipelines, rows: u32) bool {
    return rows > 64 and p.canOtf();
}

/// Fused RMS + 48-entry softmax weights (float2 per entry) written into compact msg_w and rms_inv.
pub fn crossPassMessageWeights(p: *const Pipelines, e: mtl.ComputeEncoder, bank0: Ref, bank1: Ref, q_mlp: Ref, kv: Ref, msg_w: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= p.rows_cap);
    const args = GateArgs{ .rows = rows, .stride = hidden, .roles = 1, .scratch_stride = p.rows_cap * gate_row_elems };
    e.setPipeline(p.messages_weights.?);
    bind(e, &.{ bank0, bank1, q_mlp, kv, .{ .buf = p.rms_inv }, msg_w });
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn gatesPrepZetaOtf(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, bank0: Ref, bank1: Ref, msg_w: Ref, entry0: u32, rows: u32) ZetaState {
    std.debug.assert(rows > 0 and rows <= p.rows_cap and items.len > 0 and items.len <= max_gates);
    const roles: u32 = @intCast(items.len);
    const scratch_stride = p.rows_cap * gate_row_elems;
    const args = GateArgs{ .rows = rows, .stride = entry0, .roles = roles, .scratch_stride = scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    const inv_ref: Ref = .{ .buf = p.rms_inv };
    const zeta_ref = zetaOf(p, 0);
    if (roles == 3 and sameRef(slot0.h, slot1.h) and sameRef(slot0.h, slot2.h)) {
        if (p.gates_zeta_r4_sh3_otf) |gz_sh3| {
            e.setPipeline(gz_sh3);
            bind(e, &.{ slot0.h, bank0, bank1, inv_ref, msg_w, slot0.down, slot1.down, slot2.down, zeta_ref });
            e.setValue(args, 9);
            e.dispatchGroups(mtl.Size.of((rows + 3) / 4, 1, 1), mtl.Size.of(1024, 1, 1));
            e.barrier();
            return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
        }
    }
    e.setPipeline(p.gates_zeta_r4_otf.?);
    bind(e, &.{ slot0.h, slot1.h, slot2.h, bank0, bank1, inv_ref, msg_w, slot0.down, slot1.down, slot2.down, zeta_ref });
    e.setValue(args, 11);
    e.dispatchGroups(mtl.Size.of((rows + 3) / 4, 1, roles), mtl.Size.of(1024, 1, 1));
    e.barrier();
    return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
}

fn dispatchBlendOtf(p: *const Pipelines, e: mtl.ComputeEncoder, refs: []const Ref, args: GateArgs, rows: u32, roles: u32) void {
    e.setPipeline(p.blend_64x96_otf.?);
    bind(e, refs);
    e.setValue(args, 17);
    e.dispatchGroups(mtl.Size.of((hidden + 95) / 96, (rows + 63) / 64, roles), mtl.Size.of(512, 1, 1));
}

pub fn gatesEachOtf(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, bank0: Ref, bank1: Ref, msg_w: Ref, entry0: u32, rows: u32) void {
    const z = gatesPrepZetaOtf(p, e, items, bank0, bank1, msg_w, entry0, rows);
    const roles: u32 = @intCast(items.len);
    const args = GateArgs{ .rows = rows, .stride = entry0, .roles = roles, .scratch_stride = z.scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    const inv_ref: Ref = .{ .buf = p.rms_inv };
    dispatchBlendOtf(p, e, &.{ slot0.h, slot1.h, slot2.h, bank0, bank1, inv_ref, msg_w, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out }, args, rows, roles);
}

/// Prefill OTF gate + norm streaming each role through slot 0 gated scratch so bank0/bank1 + gated stay SLC-hot.
pub fn gatesEachNormPrefillOtf(
    p: *const Pipelines,
    ot: *const prefill_one_tg.Pipelines,
    e: mtl.ComputeEncoder,
    items: []const Gate,
    bank0: Ref,
    bank1: Ref,
    msg_w: Ref,
    entry0: u32,
    nws: [3]prefill_one_tg.Ref,
    outs: [3]prefill_one_tg.Ref,
    rows: u32,
) void {
    const z = gatesPrepZetaOtf(p, e, items, bank0, bank1, msg_w, entry0, rows);
    const inv_ref: Ref = .{ .buf = p.rms_inv };
    const scratch_out = items[0].out;
    const scratch_norm = prefill_one_tg.Ref{ .buf = scratch_out.buf, .off = scratch_out.off };
    for (items, 0..) |it, ro| {
        const z_ro = zetaOf(p, ro);
        const args1 = GateArgs{ .rows = rows, .stride = entry0 + @as(u32, @intCast(ro)), .roles = 1, .scratch_stride = z.scratch_stride };
        dispatchBlendOtf(p, e, &.{ it.h, it.h, it.h, bank0, bank1, inv_ref, msg_w, z_ro, it.forget, it.forget, it.forget, it.gain, it.gain, it.gain, scratch_out, scratch_out, scratch_out }, args1, rows, 1);
        e.barrier();
        prefill_one_tg.normF32(ot, e, .{ scratch_norm, scratch_norm, scratch_norm }, .{ nws[ro], nws[ro], nws[ro] }, .{ outs[ro], outs[ro], outs[ro] }, 1, rows);
        if (ro + 1 < items.len) e.barrier();
    }
}

/// Prefill gate + norm streaming blend + norm_f32_reg per role through slot 0 gated scratch.
pub fn gatesEachNormPrefill(
    p: *const Pipelines,
    ot: *const prefill_one_tg.Pipelines,
    e: mtl.ComputeEncoder,
    items: []const Gate,
    nws: [3]prefill_one_tg.Ref,
    outs: [3]prefill_one_tg.Ref,
    rows: u32,
    m_stride: u32,
) void {
    const z = gatesPrepZeta(p, e, items, rows, m_stride);
    const scratch_out = items[0].out;
    const scratch_norm = prefill_one_tg.Ref{ .buf = scratch_out.buf, .off = scratch_out.off };
    const args1 = GateArgs{ .rows = rows, .stride = m_stride, .roles = 1, .scratch_stride = z.scratch_stride };
    const bl = p.blend_64x96.?;
    for (items, 0..) |it, ro| {
        const z_ro = zetaOf(p, ro);
        e.setPipeline(bl);
        bind(e, &.{ it.h, it.h, it.h, it.m, it.m, it.m, z_ro, it.forget, it.forget, it.forget, it.gain, it.gain, it.gain, scratch_out, scratch_out, scratch_out });
        e.setValue(args1, 16);
        e.dispatchGroups(mtl.Size.of((hidden + 95) / 96, (rows + 63) / 64, 1), mtl.Size.of(512, 1, 1));
        e.barrier();
        prefill_one_tg.normF32(ot, e, .{ scratch_norm, scratch_norm, scratch_norm }, .{ nws[ro], nws[ro], nws[ro] }, .{ outs[ro], outs[ro], outs[ro] }, 1, rows);
        if (ro + 1 < items.len) e.barrier();
    }
}
