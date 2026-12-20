//! Safetensors loading and on-the-fly Metal 4 NAX Q8_g64 packing for DFlash-2.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const st_bridge = @import("core_bridge").safetensors;
const cfg = @import("dflash2_config.zig");
const state_mod = @import("state.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3_dflash = @import("exl3_dflash.zig");

const Ref = store.Ref;
const DConfig = cfg.DConfig;
const DLayer = cfg.DLayer;
const DfPipelines = cfg.DfPipelines;
const Q8Mat = cfg.Q8Mat;
const Q8SetupArgs = cfg.Q8SetupArgs;

const DfTensorEntry = struct {
    offset: usize,
    dtype: st_bridge.DType,
    shape: [3]u32,
    rank: u8,
};

pub const LoadedWeights = struct {
    map: ?mtl.MappedFile = null,
    weight_buf: ?mtl.Buffer = null,
    small_buf: ?mtl.Buffer = null,
    fc: Ref,
    hidden_norm: Ref,
    norm: Ref,
    sel_proj: Ref,
    pred_cb: Ref,
    succ_cb: Ref,
    layers: []DLayer,

    pub fn deinit(self: *LoadedWeights, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
        if (self.small_buf) |b| b.deinit();
        if (self.weight_buf) |b| b.deinit();
        if (self.map) |*m| m.deinit();
    }
};

pub const Q8Packed = struct {
    layer_bits: cfg.PackBits = .q8,
    lmh_bits: cfg.PackBits = .q8,
    fc_q8: Q8Mat = .{},
    sel_proj_q8: Q8Mat = .{},
    q8_wp: ?mtl.Buffer = null,
    q8_sp: ?mtl.Buffer = null,
    lmh_wp: ?mtl.Buffer = null,
    lmh_sp: ?mtl.Buffer = null,

    pub fn deinit(self: *Q8Packed) void {
        if (self.lmh_sp) |b| b.deinit();
        if (self.lmh_wp) |b| b.deinit();
        if (self.q8_sp) |b| b.deinit();
        if (self.q8_wp) |b| b.deinit();
    }
};

fn getTensor(
    ent: *const std.StringHashMapUnmanaged(DfTensorEntry),
    buf: mtl.Buffer,
    name: []const u8,
    shape: []const u32,
) !Ref {
    const e = ent.get(name) orelse {
        std.log.err("muse_glimmer dflash2: missing tensor {s}", .{name});
        return error.MissingDrafterTensor;
    };
    if (e.rank != shape.len or !std.mem.eql(u32, e.shape[0..e.rank], shape)) {
        std.log.err("muse_glimmer dflash2: shape mismatch for {s}: got {any}, want {any}", .{ name, e.shape[0..e.rank], shape });
        return error.DrafterTensorShape;
    }
    return .{ .buf = buf, .off = e.offset };
}

pub fn loadWeights(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    device: mtl.Device,
    c: DConfig,
    dir: []const u8,
) !LoadedWeights {
    const st_path = try std.fs.path.joinZ(aa, &.{ dir, "model.safetensors" });
    var map = try mtl.MappedFile.open(st_path);
    errdefer map.deinit();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const weight_buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, opts);
    errdefer weight_buf.deinit();

    const bytes = map.bytes[0..map.size];
    store.adviseSequential(bytes);
    if (bytes.len < 8) return error.BadSafetensors;
    const hlen = try st_bridge.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
    const data_off = 8 + hlen;
    const hdr = try st_bridge.parseHeader(aa, bytes[8..data_off], bytes.len - data_off);

    var entries = std.StringHashMapUnmanaged(DfTensorEntry){};
    for (hdr.keys(), hdr.values()) |key, val| {
        if (val.rank > 3 or val.dtype != .bf16) continue;
        var e = DfTensorEntry{
            .offset = data_off + val.begin,
            .dtype = val.dtype,
            .shape = .{ 1, 1, 1 },
            .rank = val.rank,
        };
        for (val.shape[0..val.rank], 0..) |d, i| {
            e.shape[i] = std.math.cast(u32, d) orelse return error.BadSafetensors;
        }
        try entries.put(aa, key, e);
    }

    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const V = c.vocab;
    const DYN = c.convDynDim();

    const fc = try getTensor(&entries, weight_buf, "fc.weight", &.{ H, c.ntaps * H });
    const hidden_norm = try getTensor(&entries, weight_buf, "hidden_norm.weight", &.{H});
    const norm = try getTensor(&entries, weight_buf, "norm.weight", &.{H});
    const sel_proj = try getTensor(&entries, weight_buf, "candidate_selector.hidden_projection.weight", &.{ c.sel_rank, H });
    const pred_cb = try getTensor(&entries, weight_buf, "candidate_selector.predecessor_codebook", &.{ V, c.sel_rank });
    const succ_cb = try getTensor(&entries, weight_buf, "candidate_selector.successor_codebook", &.{ V, c.sel_rank });

    const layers = try gpa.alloc(DLayer, c.layers);
    errdefer gpa.free(layers);
    var nb: [160]u8 = undefined;
    for (0..c.layers) |li| {
        layers[li] = .{
            .in_norm = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}), &.{H}),
            .post_norm = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{H}),
            .q_norm = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{c.head_dim}),
            .k_norm = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{c.head_dim}),
            .q_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ Q, H }),
            .k_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ KV, H }),
            .v_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ KV, H }),
            .o_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ H, Q }),
            .mlp_gate = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ I, H }),
            .mlp_up = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ I, H }),
            .mlp_down = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ H, I }),
            .aconv_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
            .aconv_base = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
            .mconv_proj = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
            .mconv_base = try getTensor(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
        };
    }

    return .{
        .map = map,
        .weight_buf = weight_buf,
        .fc = fc,
        .hidden_norm = hidden_norm,
        .norm = norm,
        .sel_proj = sel_proj,
        .pred_cb = pred_cb,
        .succ_cb = succ_cb,
        .layers = layers,
    };
}

fn dispatchPack(
    e: mtl.ComputeEncoder,
    pipe: mtl.Pipeline,
    src: Ref,
    wp_buf: mtl.Buffer,
    sp_buf: mtl.Buffer,
    m: Q8Mat,
    n: u32,
    k: u32,
) void {
    e.setPipeline(pipe);
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(wp_buf, m.wp_off, 1);
    e.setBuffer(sp_buf, m.sp_off, 2);
    e.setValue(Q8SetupArgs{ .N = n, .K = k }, 3);
    e.dispatchGroups(mtl.Size.of(k / 64, n / 16, 1), mtl.Size.of(128, 1, 1));
}

pub fn packQ8(
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const DfPipelines,
    c: DConfig,
    loaded: *LoadedWeights,
    target_lm_head: exl3_w.Linear,
    layer_bits: cfg.PackBits,
    lmh_bits: cfg.PackBits,
) !Q8Packed {
    var out = Q8Packed{ .layer_bits = layer_bits, .lmh_bits = lmh_bits };
    errdefer out.deinit();

    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const V = c.vocab;
    const DYN = c.convDynDim();

    const qp_lay = pipes.quantPipe(layer_bits) orelse return out;
    const qp_lmh = pipes.quantPipe(lmh_bits) orelse return out;
    const bn_mask: u32 = @max(layer_bits.denseBn(), lmh_bits.denseBn()) - 1;
    const k_mask: u32 = if (layer_bits == .q8 or lmh_bits == .q8) 511 else 255;
    const can_pack = pipes.densePipe(layer_bits, false, false) != null and
        pipes.densePipe(lmh_bits, true, false) != null and
        pipes.guSwigluPipe(layer_bits) != null and
        (H & k_mask) == 0 and (I & k_mask) == 0 and (Q & k_mask) == 0 and
        (KV & bn_mask) == 0 and (DYN & bn_mask) == 0 and (c.sel_rank & bn_mask) == 0 and (V & bn_mask) == 0;
    if (!can_pack) return out;

    const PackCursor = struct {
        bits: cfg.PackBits,
        wp: usize = 0,
        sp: usize = 0,
        fn alloc(self: *@This(), n: u32, k: u32) Q8Mat {
            const m = Q8Mat{ .wp_off = self.wp, .sp_off = self.sp };
            const elems: usize = @as(usize, n) * @as(usize, k);
            self.wp += self.bits.wpBytes(elems);
            self.sp += self.bits.spBytes(elems);
            return m;
        }
    };
    var cur = PackCursor{ .bits = layer_bits };
    out.fc_q8 = cur.alloc(H, c.ntaps * H);
    out.sel_proj_q8 = cur.alloc(c.sel_rank, H);
    for (loaded.layers) |*lay| {
        lay.q_q8 = cur.alloc(Q, H);
        lay.k_q8 = cur.alloc(KV, H);
        lay.v_q8 = cur.alloc(KV, H);
        lay.o_q8 = cur.alloc(H, Q);
        lay.mlp_gate_q8 = cur.alloc(I, H);
        lay.mlp_up_q8 = cur.alloc(I, H);
        lay.mlp_down_q8 = cur.alloc(H, I);
        lay.aconv_q8 = cur.alloc(DYN, H);
        lay.mconv_q8 = cur.alloc(DYN, H);
    }

    const is_exl3_opt = (target_lm_head == .exl3) or (layer_bits == .q4);
    const opts = (if (is_exl3_opt) mtl.ResourceOptions.private else mtl.ResourceOptions.shared) | mtl.ResourceOptions.untracked;
    out.q8_wp = try device.buffer(cur.wp, opts);
    out.q8_sp = try device.buffer(cur.sp, opts);
    // Pack drafter copy of target lm_head as Q4_g64 (4.5 bpw -> 0.75 GB, zero acceptance loss)
    const lmh_elems: usize = @as(usize, V) * @as(usize, H);
    out.lmh_wp = try device.buffer(lmh_bits.wpBytes(lmh_elems), opts);
    out.lmh_sp = try device.buffer(lmh_bits.spBytes(lmh_elems), opts);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.concurrent);
    dispatchPack(enc, qp_lay, loaded.fc, out.q8_wp.?, out.q8_sp.?, out.fc_q8, H, c.ntaps * H);
    dispatchPack(enc, qp_lay, loaded.sel_proj, out.q8_wp.?, out.q8_sp.?, out.sel_proj_q8, c.sel_rank, H);
    for (loaded.layers) |*lay| {
        dispatchPack(enc, qp_lay, lay.q_proj, out.q8_wp.?, out.q8_sp.?, lay.q_q8, Q, H);
        dispatchPack(enc, qp_lay, lay.k_proj, out.q8_wp.?, out.q8_sp.?, lay.k_q8, KV, H);
        dispatchPack(enc, qp_lay, lay.v_proj, out.q8_wp.?, out.q8_sp.?, lay.v_q8, KV, H);
        dispatchPack(enc, qp_lay, lay.o_proj, out.q8_wp.?, out.q8_sp.?, lay.o_q8, H, Q);
        dispatchPack(enc, qp_lay, lay.mlp_gate, out.q8_wp.?, out.q8_sp.?, lay.mlp_gate_q8, I, H);
        dispatchPack(enc, qp_lay, lay.mlp_up, out.q8_wp.?, out.q8_sp.?, lay.mlp_up_q8, I, H);
        dispatchPack(enc, qp_lay, lay.mlp_down, out.q8_wp.?, out.q8_sp.?, lay.mlp_down_q8, H, I);
        dispatchPack(enc, qp_lay, lay.aconv_proj, out.q8_wp.?, out.q8_sp.?, lay.aconv_q8, DYN, H);
        dispatchPack(enc, qp_lay, lay.mconv_proj, out.q8_wp.?, out.q8_sp.?, lay.mconv_q8, DYN, H);
    }
    switch (target_lm_head) {
        .bf16 => |ref| {
            dispatchPack(enc, qp_lmh, ref, out.lmh_wp.?, out.lmh_sp.?, .{}, V, H);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.MuseGlimmerGpuFailed;
        },
        .exl3 => |em| {
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.MuseGlimmerGpuFailed;
            try exl3_dflash.packExl3LmHead(device, queue, qp_lmh, lmh_bits, em, V, H, out.lmh_wp.?, out.lmh_sp.?);
        },
    }
    // Compact live BF16 tensors (norms/codebooks/conv + prefill fc/k/v) and unmap the full drafter file.
    try compactLiveBf16(device, c, loaded);
    return out;
}

fn compactLiveBf16(device: mtl.Device, c: DConfig, loaded: *LoadedWeights) !void {
    const map = loaded.map orelse return;
    const wb = loaded.weight_buf orelse return;
    const mb = map.bytes;
    const align_b: usize = 256;
    const H: usize = c.hidden;
    const KV: usize = c.kvDim();
    const V: usize = c.vocab;
    const cb_bytes: usize = V * c.sel_rank * 2;
    const norm_bytes: usize = H * 2;
    const qk_norm_bytes: usize = @as(usize, c.head_dim) * 2;
    const conv_base_bytes: usize = 2 * @as(usize, c.conv_k) * H * 2;
    const fc_bytes: usize = H * (@as(usize, c.ntaps) * H) * 2;
    const kv_proj_bytes: usize = KV * H * 2;

    const addSz = struct {
        fn go(cur: *usize, n: usize) usize {
            const off = std.mem.alignForward(usize, cur.*, align_b);
            cur.* = off + n;
            return off;
        }
    }.go;

    var total: usize = 0;
    _ = addSz(&total, norm_bytes); // hidden_norm
    _ = addSz(&total, norm_bytes); // norm
    _ = addSz(&total, cb_bytes); // pred_cb
    _ = addSz(&total, cb_bytes); // succ_cb
    _ = addSz(&total, fc_bytes); // fc (>16-row prefill)
    for (0..loaded.layers.len) |_| {
        _ = addSz(&total, norm_bytes); // in_norm
        _ = addSz(&total, norm_bytes); // post_norm
        _ = addSz(&total, qk_norm_bytes); // q_norm
        _ = addSz(&total, qk_norm_bytes); // k_norm
        _ = addSz(&total, conv_base_bytes); // aconv_base
        _ = addSz(&total, conv_base_bytes); // mconv_base
        _ = addSz(&total, kv_proj_bytes); // k_proj (>16-row prefill)
        _ = addSz(&total, kv_proj_bytes); // v_proj (>16-row prefill)
    }

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const small = try device.buffer(total, opts);
    errdefer small.deinit();
    const dst = small.contents();
    var cur: usize = 0;
    const copyRef = struct {
        fn go(src_bytes: []const u8, out_ptr: [*]u8, buf: mtl.Buffer, off_cur: *usize, r: *Ref, n: usize) void {
            const off = std.mem.alignForward(usize, off_cur.*, align_b);
            @memcpy(out_ptr[off .. off + n], src_bytes[r.off .. r.off + n]);
            r.* = .{ .buf = buf, .off = off };
            off_cur.* = off + n;
        }
    }.go;

    copyRef(mb, dst, small, &cur, &loaded.hidden_norm, norm_bytes);
    copyRef(mb, dst, small, &cur, &loaded.norm, norm_bytes);
    copyRef(mb, dst, small, &cur, &loaded.pred_cb, cb_bytes);
    copyRef(mb, dst, small, &cur, &loaded.succ_cb, cb_bytes);
    copyRef(mb, dst, small, &cur, &loaded.fc, fc_bytes);
    const dead = Ref{ .buf = small, .off = 0 };
    loaded.sel_proj = dead;
    for (loaded.layers) |*lay| {
        copyRef(mb, dst, small, &cur, &lay.in_norm, norm_bytes);
        copyRef(mb, dst, small, &cur, &lay.post_norm, norm_bytes);
        copyRef(mb, dst, small, &cur, &lay.q_norm, qk_norm_bytes);
        copyRef(mb, dst, small, &cur, &lay.k_norm, qk_norm_bytes);
        copyRef(mb, dst, small, &cur, &lay.aconv_base, conv_base_bytes);
        copyRef(mb, dst, small, &cur, &lay.mconv_base, conv_base_bytes);
        copyRef(mb, dst, small, &cur, &lay.k_proj, kv_proj_bytes);
        copyRef(mb, dst, small, &cur, &lay.v_proj, kv_proj_bytes);
        lay.q_proj = dead;
        lay.o_proj = dead;
        lay.mlp_gate = dead;
        lay.mlp_up = dead;
        lay.mlp_down = dead;
        lay.aconv_proj = dead;
        lay.mconv_proj = dead;
    }

    store.evictMmapPages(mb);
    wb.deinit();
    map.deinit();
    loaded.weight_buf = null;
    loaded.map = null;
    loaded.small_buf = small;
}

pub fn growKvBuffers(
    a: std.mem.Allocator,
    device: mtl.Device,
    kc: []mtl.Buffer,
    vc: []mtl.Buffer,
    old_slots: u32,
    new_slots: u32,
    ring_size: u32,
    kv_row: usize,
    streams: []const state_mod.StreamState,
    resident: ?mtl.ResidencySet,
) !void {
    const slot_bytes: usize = @as(usize, ring_size) * kv_row;
    const want_bytes: usize = @as(usize, new_slots) * slot_bytes;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const allocOne = struct {
        fn one(dev: mtl.Device, ob: mtl.Buffer, os: u32, sb: usize, wb: usize, ss: []const state_mod.StreamState) !mtl.Buffer {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const nb = try dev.buffer(wb, opts);
            const old_b = ob.slice(u8, @as(usize, os) * sb);
            const new_b = nb.slice(u8, wb);
            for (0..os) |s| {
                if (s < ss.len and ss[s].pos == 0) continue;
                const base = s * sb;
                @memcpy(new_b[base .. base + sb], old_b[base .. base + sb]);
            }
            return nb;
        }
    }.one;
    const tmp = try a.alloc(mtl.Buffer, kc.len * 2);
    defer a.free(tmp);
    var built: usize = 0;
    errdefer for (0..built) |i| tmp[i].deinit();
    for (kc, vc) |kb, vb| {
        tmp[built] = try allocOne(device, kb, old_slots, slot_bytes, want_bytes, streams);
        built += 1;
        tmp[built] = try allocOne(device, vb, old_slots, slot_bytes, want_bytes, streams);
        built += 1;
    }
    var idx: usize = 0;
    for (kc, vc) |*kb, *vb| {
        const ok = kb.*;
        kb.* = tmp[idx];
        idx += 1;
        state_mod.State.swapResidency(resident, ok, kb.*);
        const ov = vb.*;
        vb.* = tmp[idx];
        idx += 1;
        state_mod.State.swapResidency(resident, ov, vb.*);
    }
    if (resident) |r| r.requestResidency();
}

pub const DfScratch = struct {
    taps_buf: mtl.Buffer,
    ctx_raw: mtl.Buffer,
    ctx: mtl.Buffer,
    k_tmp: mtl.Buffer,
    v_tmp: mtl.Buffer,
    x: mtl.Buffer,
    h: mtl.Buffer,
    dyn: mtl.Buffer,
    c16: mtl.Buffer,
    q: mtl.Buffer,
    a_out: mtl.Buffer,
    part_o: mtl.Buffer,
    part_m: mtl.Buffer,
    part_l: mtl.Buffer,
    o: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    logits: mtl.Buffer,
    p1_v: mtl.Buffer,
    p1_i: mtl.Buffer,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    sg_h: mtl.Buffer,
    out_drafts: mtl.Buffer,
    edge_probs: mtl.Buffer,

    pub fn init(device: mtl.Device, c: DConfig, max_rows: u32, logits_stride: u32) !DfScratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const H: usize = c.hidden;
        const I: usize = c.intermediate;
        const Q: usize = c.qDim();
        const KV: usize = c.kvDim();
        const V: usize = @max(c.vocab, logits_stride);
        const DYN: usize = c.convDynDim();
        const R: usize = @max(max_rows, c.block_size);
        const B: usize = c.block_size;
        const B1: usize = B - 1;

        const taps_buf = try device.buffer(R * c.ntaps * H * 2, opts);
        errdefer taps_buf.deinit();
        const ctx_raw = try device.buffer(R * H * 2, opts);
        errdefer ctx_raw.deinit();
        const ctx = try device.buffer(R * H * 2, opts);
        errdefer ctx.deinit();
        const k_tmp = try device.buffer(c.layers * R * KV * 2, opts);
        errdefer k_tmp.deinit();
        const v_tmp = try device.buffer(c.layers * R * KV * 2, opts);
        errdefer v_tmp.deinit();
        const x = try device.buffer(B * H * 2, opts);
        errdefer x.deinit();
        const h = try device.buffer(B * H * 2, opts);
        errdefer h.deinit();
        const dyn = try device.buffer(B * DYN * 2, opts);
        errdefer dyn.deinit();
        const c16 = try device.buffer(B * H * 2, opts);
        errdefer c16.deinit();
        const q = try device.buffer(B * Q * 2, opts);
        errdefer q.deinit();
        const a_out = try device.buffer(B * Q * 2, opts);
        errdefer a_out.deinit();
        const df_part_slots: usize = B * c.n_heads * 8;
        const part_o = try device.buffer(df_part_slots * c.head_dim * 4, opts);
        errdefer part_o.deinit();
        const part_m = try device.buffer(df_part_slots * 4, opts);
        errdefer part_m.deinit();
        const part_l = try device.buffer(df_part_slots * 4, opts);
        errdefer part_l.deinit();
        const o = try device.buffer(B * H * 2, opts);
        errdefer o.deinit();
        const mlp_gate = try device.buffer(B * I * 2, opts);
        errdefer mlp_gate.deinit();
        const mlp_up = try device.buffer(B * I * 2, opts);
        errdefer mlp_up.deinit();
        const mlp_act = try device.buffer(B * I * 2, opts);
        errdefer mlp_act.deinit();
        const logits = try device.buffer(B1 * V * 4, opts);
        errdefer logits.deinit();
        const p1_v = try device.buffer(B1 * cfg.topk_chunks * cfg.topk_k * 4, opts);
        errdefer p1_v.deinit();
        const p1_i = try device.buffer(B1 * cfg.topk_chunks * cfg.topk_k * 4, opts);
        errdefer p1_i.deinit();
        const uv = try device.buffer(B1 * cfg.topk_k * 4, opts);
        errdefer uv.deinit();
        const ui = try device.buffer(B1 * cfg.topk_k * 4, opts);
        errdefer ui.deinit();
        const sg_h = try device.buffer(B1 * c.sel_rank * 2, opts);
        errdefer sg_h.deinit();
        const out_drafts = try device.buffer(B1 * 4, opts);
        errdefer out_drafts.deinit();
        const edge_probs = try device.buffer(B1 * cfg.topk_k * cfg.topk_k * 4, opts);
        errdefer edge_probs.deinit();

        return .{
            .taps_buf = taps_buf,
            .ctx_raw = ctx_raw,
            .ctx = ctx,
            .k_tmp = k_tmp,
            .v_tmp = v_tmp,
            .x = x,
            .h = h,
            .dyn = dyn,
            .c16 = c16,
            .q = q,
            .a_out = a_out,
            .part_o = part_o,
            .part_m = part_m,
            .part_l = part_l,
            .o = o,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_act = mlp_act,
            .logits = logits,
            .p1_v = p1_v,
            .p1_i = p1_i,
            .uv = uv,
            .ui = ui,
            .sg_h = sg_h,
            .out_drafts = out_drafts,
            .edge_probs = edge_probs,
        };
    }

    pub fn appendBuffers(sc: *const DfScratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, &.{
            sc.taps_buf,   sc.ctx_raw, sc.ctx,     sc.k_tmp,  sc.v_tmp,
            sc.x,          sc.h,       sc.dyn,     sc.c16,    sc.q,
            sc.a_out,      sc.part_o,  sc.part_m,  sc.part_l, sc.o,
            sc.mlp_gate,   sc.mlp_up,  sc.mlp_act, sc.logits, sc.p1_v,
            sc.p1_i,       sc.uv,      sc.ui,      sc.sg_h,   sc.out_drafts,
            sc.edge_probs,
        });
    }

    pub fn deinit(sc: *DfScratch) void {
        sc.edge_probs.deinit();
        sc.out_drafts.deinit();
        sc.sg_h.deinit();
        sc.ui.deinit();
        sc.uv.deinit();
        sc.p1_i.deinit();
        sc.p1_v.deinit();
        sc.logits.deinit();
        sc.mlp_act.deinit();
        sc.mlp_up.deinit();
        sc.mlp_gate.deinit();
        sc.o.deinit();
        sc.part_l.deinit();
        sc.part_m.deinit();
        sc.part_o.deinit();
        sc.a_out.deinit();
        sc.q.deinit();
        sc.c16.deinit();
        sc.dyn.deinit();
        sc.h.deinit();
        sc.x.deinit();
        sc.v_tmp.deinit();
        sc.k_tmp.deinit();
        sc.ctx.deinit();
        sc.ctx_raw.deinit();
        sc.taps_buf.deinit();
    }
};
