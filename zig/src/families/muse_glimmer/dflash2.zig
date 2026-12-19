//! Muse Glimmer 1.5 DFlash-2 speculative drafter (BF16 zero-copy Metal 4).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const shards_mod = @import("shards.zig");
const kernels = @import("kernels.zig");

const Ref = store.Ref;
pub const topk_chunks: u32 = 64;
pub const topk_k: u32 = 16;

pub const DConfig = struct {
    layers: u32 = 5,
    hidden: u32 = 6656,
    intermediate: u32 = 19968,
    n_heads: u32 = 32,
    n_kv: u32 = 8,
    head_dim: u32 = 128,
    vocab: u32 = 202048,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
    block_size: u32 = 16,
    mask_token_id: u32 = 201818,
    conv_k: u32 = 2,
    conv_g: u32 = 16,
    sel_rank: u32 = 256,
    sel_top_k: u32 = 16,
    taps: [8]u32 = @splat(0),
    ntaps: u32 = 0,

    pub fn qDim(c: DConfig) u32 {
        return c.n_heads * c.head_dim;
    }

    pub fn kvDim(c: DConfig) u32 {
        return c.n_kv * c.head_dim;
    }

    pub fn convGroups(c: DConfig) u32 {
        return c.hidden / c.conv_g;
    }

    pub fn convDynDim(c: DConfig) u32 {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn tapIndexOf(c: DConfig, layer: usize) ?u32 {
        for (c.taps[0..c.ntaps], 0..) |t, i| {
            if (t == layer) return @intCast(i);
        }
        return null;
    }

    pub fn parse(a: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = blk: {
            const arr = top.get("architectures") orelse break :blk "";
            if (arr == .array and arr.array.items.len > 0 and arr.array.items[0] == .string) break :blk arr.array.items[0].string;
            break :blk "";
        };
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;

        var c = DConfig{
            .layers = try needU32(top, "num_hidden_layers"),
            .hidden = try needU32(top, "hidden_size"),
            .intermediate = try needU32(top, "intermediate_size"),
            .n_heads = try needU32(top, "num_attention_heads"),
            .n_kv = try needU32(top, "num_key_value_heads"),
            .head_dim = optU32(top, "head_dim") orelse 128,
            .vocab = try needU32(top, "vocab_size"),
            .sliding_window = optU32(top, "sliding_window") orelse 2048,
            .rms_norm_eps = optF32(top, "rms_norm_eps") orelse 1e-5,
            .block_size = pickU32(df, top, "block_size") orelse 16,
            .mask_token_id = pickU32(df, top, "mask_token_id") orelse return error.MissingMaskToken,
            .conv_k = pickU32(df, top, "conv_kernel_size") orelse 2,
            .conv_g = pickU32(df, top, "conv_group_size") orelse 16,
            .sel_rank = pickU32(df, top, "selector_rank") orelse 256,
            .sel_top_k = pickU32(df, top, "selector_top_k") orelse 16,
        };
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (optF32(rp.object, "rope_theta")) |th| c.rope_theta = th;
        };
        if (optF32(top, "rope_theta")) |th| c.rope_theta = th;

        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingTapIds;
        if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > c.taps.len) return error.BadTapIds;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0) return error.BadTapIds;
            c.taps[i] = @intCast(v.integer);
            c.ntaps += 1;
        }
        if (c.head_dim != 128 or c.sel_rank != 256 or c.sel_top_k != 16) return error.UnsupportedDrafterGeometry;
        if (c.block_size < 2 or c.block_size > 16) return error.UnsupportedDrafterBlock;
        if (c.hidden % c.conv_g != 0) return error.UnsupportedDrafterGeometry;
        return c;
    }

    pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !DConfig {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20));
        defer a.free(text);
        return parse(a, text);
    }
};

pub const DLayer = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: Ref,
    k_norm: Ref,
    q_proj: Ref,
    k_proj: Ref,
    v_proj: Ref,
    o_proj: Ref,
    mlp_gate: Ref,
    mlp_up: Ref,
    mlp_down: Ref,
    aconv_proj: Ref,
    aconv_base: Ref,
    mconv_proj: Ref,
    mconv_base: Ref,
};

pub const DfTapArgs = extern struct { rows: u32, hidden: u32, ntaps: u32, tap_idx: u32 };
pub const DfEmbedArgs = extern struct { hidden: u32, block: u32, anchor_tok: u32, mask_tok: u32 };
pub const DfQkRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    ring_size: u32,
    ring_mask: u32,
    slot: u32,
    pos0: u32,
    mode: u32,
    eps: f32,
    theta: f32,
};
pub const DfConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32 };
pub const DfAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    slot: u32,
    pos0: u32,
    window: u32,
    ring_size: u32,
    ring_mask: u32,
    sm_scale: f32,
};
pub const DfTopkP1Args = extern struct { vocab: u32, rows: u32, chunks: u32, out_mult: f32, softcap: f32 };
pub const DfTopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
pub const DfWalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, anchor_tok: u32 };

pub const DfPipelines = struct {
    tap: mtl.Pipeline,
    block_embed: mtl.Pipeline,
    qk_norm_rope_kv: mtl.Pipeline,
    conv_prep: mtl.Pipeline,
    conv_finish_add: mtl.Pipeline,
    attn: mtl.Pipeline,
    softcap_topk_p1: mtl.Pipeline,
    topk_p2: mtl.Pipeline,
    walk: mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !DfPipelines {
        return .{
            .tap = try mtl.Pipeline.init(dev, lib, "mg_df_tap", false),
            .block_embed = try mtl.Pipeline.init(dev, lib, "mg_df_block_embed", false),
            .qk_norm_rope_kv = try mtl.Pipeline.init(dev, lib, "mg_df_qk_norm_rope_kv", false),
            .conv_prep = try mtl.Pipeline.init(dev, lib, "mg_df_conv_prep", false),
            .conv_finish_add = try mtl.Pipeline.init(dev, lib, "mg_df_conv_finish_add", false),
            .attn = try mtl.Pipeline.init(dev, lib, "mg_df_attn", false),
            .softcap_topk_p1 = try mtl.Pipeline.init(dev, lib, "mg_df_softcap_topk_p1", false),
            .topk_p2 = try mtl.Pipeline.init(dev, lib, "mg_df_topk_p2", false),
            .walk = try mtl.Pipeline.init(dev, lib, "mg_df_walk", false),
        };
    }

    pub fn deinit(p: *DfPipelines) void {
        p.tap.deinit();
        p.block_embed.deinit();
        p.qk_norm_rope_kv.deinit();
        p.conv_prep.deinit();
        p.conv_finish_add.deinit();
        p.attn.deinit();
        p.softcap_topk_p1.deinit();
        p.topk_p2.deinit();
        p.walk.deinit();
    }
};

const st_bridge = @import("core_bridge").safetensors;

const DfTensorEntry = struct {
    offset: usize,
    dtype: st_bridge.DType,
    shape: [3]u32,
    rank: u8,
};

pub const Drafter = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    c: DConfig,
    slots: u32,
    ring_size: u32,
    map: mtl.MappedFile,
    weight_buf: mtl.Buffer,
    pipes: DfPipelines,

    fc: Ref,
    hidden_norm: Ref,
    norm: Ref,
    sel_proj: Ref,
    pred_cb: Ref,
    succ_cb: Ref,
    layers: []DLayer,

    kc: []mtl.Buffer,
    vc: []mtl.Buffer,

    // Scratch buffers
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

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        lib: mtl.Library,
        target_cfg: config.Config,
        dir: []const u8,
        slots: u32,
        max_rows: u32,
        ring_size: u32,
    ) !*Drafter {
        const dr = try gpa.create(Drafter);
        errdefer gpa.destroy(dr);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const c = try DConfig.loadFromDir(aa, io, dir);
        if (c.hidden != target_cfg.hidden or c.vocab != target_cfg.vocab) return error.DrafterTargetMismatch;
        for (c.taps[0..c.ntaps]) |t| if (t >= target_cfg.layers) return error.DrafterTapOutOfRange;

        const st_path = try std.fs.path.joinZ(aa, &.{ dir, "model.safetensors" });
        var map = try mtl.MappedFile.open(st_path);
        errdefer map.deinit();
        const weight_buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer weight_buf.deinit();

        const bytes = map.bytes[0..map.size];
        if (bytes.len < 8) return error.BadSafetensors;
        const hlen = try st_bridge.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
        const data_off = 8 + hlen;
        const hdr = try st_bridge.parseHeader(aa, bytes[8..data_off], bytes.len - data_off);

        var entries = std.StringHashMapUnmanaged(DfTensorEntry){};
        for (hdr.keys(), hdr.values()) |key, val| {
            if (val.rank > 3 or val.dtype != .bf16) continue;
            var e = DfTensorEntry{ .offset = data_off + val.begin, .dtype = val.dtype, .shape = .{ 1, 1, 1 }, .rank = val.rank };
            for (val.shape[0..val.rank], 0..) |d, i| e.shape[i] = std.math.cast(u32, d) orelse return error.BadSafetensors;
            try entries.put(aa, key, e);
        }

        const lookup = struct {
            fn get(ent: *const std.StringHashMapUnmanaged(DfTensorEntry), buf: mtl.Buffer, name: []const u8, shape: []const u32) !Ref {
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
        }.get;

        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;
        const DYN = c.convDynDim();

        const fc = try lookup(&entries, weight_buf, "fc.weight", &.{ H, c.ntaps * H });
        const hidden_norm = try lookup(&entries, weight_buf, "hidden_norm.weight", &.{H});
        const norm = try lookup(&entries, weight_buf, "norm.weight", &.{H});
        const sel_proj = try lookup(&entries, weight_buf, "candidate_selector.hidden_projection.weight", &.{ c.sel_rank, H });
        const pred_cb = try lookup(&entries, weight_buf, "candidate_selector.predecessor_codebook", &.{ V, c.sel_rank });
        const succ_cb = try lookup(&entries, weight_buf, "candidate_selector.successor_codebook", &.{ V, c.sel_rank });

        const layers = try gpa.alloc(DLayer, c.layers);
        errdefer gpa.free(layers);
        var nb: [160]u8 = undefined;
        for (0..c.layers) |li| {
            layers[li] = .{
                .in_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}), &.{H}),
                .post_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{H}),
                .q_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{c.head_dim}),
                .k_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{c.head_dim}),
                .q_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ Q, H }),
                .k_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ KV, H }),
                .v_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ KV, H }),
                .o_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ H, Q }),
                .mlp_gate = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ I, H }),
                .mlp_up = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ I, H }),
                .mlp_down = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ H, I }),
                .aconv_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .aconv_base = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
                .mconv_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .mconv_base = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
            };
        }

        var pipes = try DfPipelines.init(device, lib);
        errdefer pipes.deinit();

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kv_row: usize = @as(usize, KV) * 2;
        const kc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(kc);
        const vc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(vc);
        var built: usize = 0;
        errdefer for (0..built) |i| {
            kc[i].deinit();
            vc[i].deinit();
        };
        const cache_bytes = @as(usize, slots) * ring_size * kv_row;
        while (built < c.layers) : (built += 1) {
            kc[built] = try device.buffer(cache_bytes, opts);
            errdefer kc[built].deinit();
            vc[built] = try device.buffer(cache_bytes, opts);
        }

        const R: usize = @max(max_rows, c.block_size);
        const B: usize = c.block_size;
        const B1: usize = B - 1;

        const taps_buf = try device.buffer(R * c.ntaps * H * 2, opts);
        errdefer taps_buf.deinit();
        const ctx_raw = try device.buffer(R * H * 2, opts);
        errdefer ctx_raw.deinit();
        const ctx = try device.buffer(R * H * 2, opts);
        errdefer ctx.deinit();
        const k_tmp = try device.buffer(R * KV * 2, opts);
        errdefer k_tmp.deinit();
        const v_tmp = try device.buffer(R * KV * 2, opts);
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
        const p1_v = try device.buffer(B1 * topk_chunks * topk_k * 4, opts);
        errdefer p1_v.deinit();
        const p1_i = try device.buffer(B1 * topk_chunks * topk_k * 4, opts);
        errdefer p1_i.deinit();
        const uv = try device.buffer(B1 * topk_k * 4, opts);
        errdefer uv.deinit();
        const ui = try device.buffer(B1 * topk_k * 4, opts);
        errdefer ui.deinit();
        const sg_h = try device.buffer(B1 * c.sel_rank * 2, opts);
        errdefer sg_h.deinit();
        const out_drafts = try device.buffer(B1 * 4, opts);
        errdefer out_drafts.deinit();

        dr.* = .{
            .a = gpa,
            .arena = arena,
            .c = c,
            .slots = slots,
            .ring_size = ring_size,
            .map = map,
            .weight_buf = weight_buf,
            .pipes = pipes,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .sel_proj = sel_proj,
            .pred_cb = pred_cb,
            .succ_cb = succ_cb,
            .layers = layers,
            .kc = kc,
            .vc = vc,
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
        };
        return dr;
    }

    pub fn buffers(dr: *const Drafter, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.append(a, dr.weight_buf);
        try out.appendSlice(a, dr.kc);
        try out.appendSlice(a, dr.vc);
        try out.appendSlice(a, &.{
            dr.taps_buf, dr.ctx_raw, dr.ctx,      dr.k_tmp, dr.v_tmp,
            dr.x,        dr.h,       dr.dyn,      dr.c16,   dr.q,
            dr.a_out,    dr.o,       dr.mlp_gate, dr.mlp_up, dr.mlp_act,
            dr.logits,   dr.p1_v,    dr.p1_i,     dr.uv,    dr.ui,
            dr.sg_h,     dr.out_drafts,
        });
    }

    pub fn deinit(dr: *Drafter) void {
        dr.out_drafts.deinit();
        dr.sg_h.deinit();
        dr.ui.deinit();
        dr.uv.deinit();
        dr.p1_i.deinit();
        dr.p1_v.deinit();
        dr.logits.deinit();
        dr.mlp_act.deinit();
        dr.mlp_up.deinit();
        dr.mlp_gate.deinit();
        dr.o.deinit();
        dr.a_out.deinit();
        dr.q.deinit();
        dr.c16.deinit();
        dr.dyn.deinit();
        dr.h.deinit();
        dr.x.deinit();
        dr.v_tmp.deinit();
        dr.k_tmp.deinit();
        dr.ctx.deinit();
        dr.ctx_raw.deinit();
        dr.taps_buf.deinit();
        for (dr.kc) |b| b.deinit();
        for (dr.vc) |b| b.deinit();
        dr.a.free(dr.kc);
        dr.a.free(dr.vc);
        dr.pipes.deinit();
        dr.a.free(dr.layers);
        dr.weight_buf.deinit();
        dr.map.deinit();
        dr.arena.deinit();
        dr.a.destroy(dr);
    }

    inline fn sync(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    fn ceilDiv(a: u32, b: u32) u32 {
        return (a + b - 1) / b;
    }

    pub fn encodeTap(dr: *const Drafter, e: mtl.ComputeEncoder, h_ref: Ref, rows: u32, tap_idx: u32) void {
        const H4 = dr.c.hidden >> 2;
        e.setPipeline(dr.pipes.tap);
        e.setBuffer(h_ref.buf, h_ref.off, 0);
        e.setBuffer(dr.taps_buf, 0, 1);
        e.setValue(DfTapArgs{ .rows = rows, .hidden = dr.c.hidden, .ntaps = dr.c.ntaps, .tap_idx = tap_idx }, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(rows, 4), 1), mtl.Size.of(64, 4, 1));
    }

    /// Project tapped target residuals -> hidden_norm -> 5 layers' context K/V into ring cache.
    pub fn encodeContextUpdate(dr: *const Drafter, k: *const kernels.Kernels, e: mtl.ComputeEncoder, mrows: Ref, rows: u32) void {
        const c = dr.c;
        const H = c.hidden;
        const KV = c.kvDim();
        const ring_mask = dr.ring_size - 1;

        k.dense(e, .{ .buf = dr.taps_buf }, dr.fc, .{ .buf = dr.ctx_raw }, false, .{
            .K = c.ntaps * H,
            .N = H,
            .rows = rows,
            .x_stride = c.ntaps * H,
            .y_stride = H,
        });
        sync(e);

        k.rmsNormPlain(e, .{ .buf = dr.ctx_raw }, dr.hidden_norm, .{ .buf = dr.ctx }, .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        for (dr.layers, 0..) |*lay, li| {
            k.dense(e, .{ .buf = dr.ctx }, lay.k_proj, .{ .buf = dr.k_tmp }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
            k.dense(e, .{ .buf = dr.ctx }, lay.v_proj, .{ .buf = dr.v_tmp }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
            sync(e);

            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, 0, 1);
            e.setBuffer(dr.v_tmp, 0, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(mrows.buf, mrows.off, 7);
            e.setValue(DfQkRopeArgs{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = 0,
                .pos0 = 0,
                .mode = 0,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            sync(e);
        }
    }

    /// Run one 16-row DFlash-2 draft block (anchor at pos0, 15 mask slots) -> 15 drafts in dr.out_drafts.
    pub fn encodeDraft(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        target_embed: Ref,
        target_lm_head: Ref,
        out_mult: f32,
        softcap: f32,
        slot: u32,
        anchor_tok: u32,
        pos0: u32,
    ) void {
        const c = dr.c;
        const B = c.block_size;
        const B1 = B - 1;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const DYN = c.convDynDim();
        const ring_mask = dr.ring_size - 1;
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        // 1. Raw block embed (row 0 = anchor_tok, rows 1..B-1 = mask_token_id) -> dr.x
        {
            const H4 = H >> 2;
            e.setPipeline(dr.pipes.block_embed);
            e.setBuffer(target_embed.buf, target_embed.off, 0);
            e.setBuffer(dr.x, 0, 1);
            e.setValue(DfEmbedArgs{ .hidden = H, .block = B, .anchor_tok = anchor_tok, .mask_tok = c.mask_token_id }, 2);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        // 2. Five DFlash-2 layers
        for (dr.layers, 0..) |*lay, li| {
            // Attention pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.in_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // Attention dynamic conv prep: dr.h -> dr.dyn, dr.c16
            k.dense(e, .{ .buf = dr.h }, lay.aconv_proj, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            e.setPipeline(dr.pipes.conv_prep);
            e.setBuffer(dr.h, 0, 0);
            e.setBuffer(dr.dyn, 0, 1);
            e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 2);
            e.setBuffer(dr.c16, 0, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // Q, K, V concurrently from dr.c16
            k.dense(e, .{ .buf = dr.c16 }, lay.q_proj, .{ .buf = dr.q }, false, .{ .K = H, .N = Q, .rows = B, .x_stride = H, .y_stride = Q });
            k.dense(e, .{ .buf = dr.c16 }, lay.k_proj, .{ .buf = dr.k_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
            k.dense(e, .{ .buf = dr.c16 }, lay.v_proj, .{ .buf = dr.v_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
            sync(e);

            // QK-norm + RoPE + draft K/V store at pos0..pos0+B-1
            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, 0, 1);
            e.setBuffer(dr.v_tmp, 0, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(dr.out_drafts, 0, 7); // unused in mode=1
            e.setValue(DfQkRopeArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = slot,
                .pos0 = pos0,
                .mode = 1,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_heads + c.n_kv, B, 1), mtl.Size.of(64, 1, 1));
            sync(e);

            // Non-causal sliding-window GQA attention
            e.setPipeline(dr.pipes.attn);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.kc[li], 0, 1);
            e.setBuffer(dr.vc[li], 0, 2);
            e.setBuffer(dr.a_out, 0, 3);
            e.setValue(DfAttnArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .slot = slot,
                .pos0 = pos0,
                .window = c.sliding_window,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .sm_scale = sm_scale,
            }, 4);
            e.dispatchGroups(mtl.Size.of(c.n_heads, B, 1), mtl.Size.of(128, 1, 1));
            sync(e);

            // O projection -> dr.o, then conv finish + residual add into dr.x
            k.dense(e, .{ .buf = dr.a_out }, lay.o_proj, .{ .buf = dr.o }, false, .{ .K = Q, .N = H, .rows = B, .x_stride = Q, .y_stride = H });
            sync(e);
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // MLP pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.post_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // MLP dynamic conv prep: dr.h -> dr.dyn, dr.c16
            k.dense(e, .{ .buf = dr.h }, lay.mconv_proj, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            e.setPipeline(dr.pipes.conv_prep);
            e.setBuffer(dr.h, 0, 0);
            e.setBuffer(dr.dyn, 0, 1);
            e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 2);
            e.setBuffer(dr.c16, 0, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // MLP gate + up concurrently from dr.c16
            k.dense(e, .{ .buf = dr.c16 }, lay.mlp_gate, .{ .buf = dr.mlp_gate }, false, .{ .K = H, .N = I, .rows = B, .x_stride = H, .y_stride = I });
            k.dense(e, .{ .buf = dr.c16 }, lay.mlp_up, .{ .buf = dr.mlp_up }, false, .{ .K = H, .N = I, .rows = B, .x_stride = H, .y_stride = I });
            sync(e);

            // SwiGLU -> dr.mlp_act
            k.swiglu(e, .{ .buf = dr.mlp_gate }, .{ .buf = dr.mlp_up }, .{ .buf = dr.mlp_act }, B * I);
            sync(e);

            // MLP down -> dr.o, then conv finish + residual add into dr.x
            k.dense(e, .{ .buf = dr.mlp_act }, lay.mlp_down, .{ .buf = dr.o }, false, .{ .K = I, .N = H, .rows = B, .x_stride = I, .y_stride = H });
            sync(e);
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        // 3. Final norm on mask rows 1..B-1 -> dr.h[0..B1]
        k.rmsNormPlain(e, .{ .buf = dr.x, .off = @as(usize, H) * 2 }, dr.norm, .{ .buf = dr.h }, .{
            .D = H,
            .rows = B1,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        // 4. Shared target LM head + CandidateSelector hidden_projection concurrently
        k.dense(e, .{ .buf = dr.h }, target_lm_head, .{ .buf = dr.logits }, true, .{ .K = H, .N = c.vocab, .rows = B1, .x_stride = H, .y_stride = c.vocab });
        k.dense(e, .{ .buf = dr.h }, dr.sel_proj, .{ .buf = dr.sg_h }, false, .{ .K = H, .N = c.sel_rank, .rows = B1, .x_stride = H, .y_stride = c.sel_rank });
        sync(e);

        // 5. Softcap + Top-16 pass 1 & pass 2
        e.setPipeline(dr.pipes.softcap_topk_p1);
        e.setBuffer(dr.logits, 0, 0);
        e.setBuffer(dr.p1_v, 0, 1);
        e.setBuffer(dr.p1_i, 0, 2);
        e.setValue(DfTopkP1Args{ .vocab = c.vocab, .rows = B1, .chunks = topk_chunks, .out_mult = out_mult, .softcap = softcap }, 3);
        e.dispatchGroups(mtl.Size.of(topk_chunks, B1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        e.setPipeline(dr.pipes.topk_p2);
        e.setBuffer(dr.p1_v, 0, 0);
        e.setBuffer(dr.p1_i, 0, 1);
        e.setBuffer(dr.uv, 0, 2);
        e.setBuffer(dr.ui, 0, 3);
        e.setValue(DfTopkP2Args{ .rows = B1, .n = topk_chunks * topk_k, .k = topk_k }, 4);
        e.dispatchGroups(mtl.Size.of(B1, 1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        // 6. CandidateSelector greedy walk -> dr.out_drafts[0..B1]
        e.setPipeline(dr.pipes.walk);
        e.setBuffer(dr.uv, 0, 0);
        e.setBuffer(dr.ui, 0, 1);
        e.setBuffer(dr.sg_h, 0, 2);
        e.setBuffer(dr.pred_cb.buf, dr.pred_cb.off, 3);
        e.setBuffer(dr.succ_cb.buf, dr.succ_cb.off, 4);
        e.setBuffer(dr.out_drafts, 0, 5);
        e.setValue(DfWalkArgs{ .slots = B1, .rank = c.sel_rank, .top = c.sel_top_k, .vocab = c.vocab, .anchor_tok = anchor_tok }, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }
};

fn optU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn needU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return optU32(obj, key) orelse error.MissingField;
}

fn pickU32(df: ?std.json.ObjectMap, top: std.json.ObjectMap, key: []const u8) ?u32 {
    if (df) |d| if (optU32(d, key)) |v| return v;
    return optU32(top, key);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}
