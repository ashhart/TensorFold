//! Resident non-expert weights, loop damp gates, vision weights, and ExpertCache ownership for GLM-5.4.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const cfg = @import("config.zig");
const sh = @import("shards.zig");
const ec = @import("expert_cache.zig");
const ep_split = @import("ep_split.zig");
const rdma = @import("rdma_moe.zig");
pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};
pub const LinearW = struct {
    w: Ref,
    s: ?Ref = null, // non-null for MXFP8 (1x32 UE8M0)
    out_dim: u32,
    in_dim: u32,
};
pub const IndexerW = struct {
    wq_b: LinearW,
    wk: LinearW,
    k_norm_w: Ref,
    k_norm_b: Ref,
    weights_proj: Ref,
};
pub const DenseMlpW = struct {
    gate: LinearW,
    up: LinearW,
    down: LinearW,
};
pub const MoeMlpW = struct {
    router_w: Ref,
    router_bias: Ref, // F32 [experts]
    shared: ?DenseMlpW = null,
};
pub const MlpW = union(enum) {
    dense: DenseMlpW,
    moe: MoeMlpW,
};
pub const LayerW = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_a: LinearW,
    q_a_norm: Ref,
    q_b: LinearW,
    kv_a: LinearW,
    kv_a_norm: Ref,
    kv_b: LinearW,
    o_proj: LinearW,
    indexer: ?IndexerW = null,
    mlp: MlpW,
};
pub const MtpW = struct {
    enorm: Ref,
    hnorm: Ref,
    eh_proj: LinearW,
    shared_head_norm: Ref,
    layer: LayerW,
};
pub const LoopGateW = struct {
    weight: Ref, // BF16 [1, hidden]
    bias: Ref, // BF16 [1]
};
pub const VisBlockW = struct {
    norm1: Ref,
    norm2: Ref,
    qkv_w: Ref,
    qkv_b: Ref,
    proj_w: Ref,
    proj_b: Ref,
    q_norm: Ref,
    k_norm: Ref,
    gate_w: Ref,
    gate_b: Ref,
    up_w: Ref,
    up_b: Ref,
    down_w: Ref,
    down_b: Ref,
};
pub const VisionW = struct {
    vc: cfg.VisionConfig,
    buf: mtl.Buffer,
    patch_w: Ref,
    patch_b: Ref,
    blocks: []VisBlockW,
    post_norm: Ref,
    down_w: Ref,
    down_b: Ref,
    merger_proj: Ref,
    merger_norm_w: Ref,
    merger_norm_b: Ref,
    merger_gate: Ref,
    merger_up: Ref,
    merger_down: Ref,

    pub fn deinit(self: *VisionW, gpa: std.mem.Allocator) void {
        gpa.free(self.blocks);
        self.buf.deinit();
    }
};
const Arena = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    slabs: std.ArrayListUnmanaged(mtl.Buffer) = .empty,
    cur_off: usize = 0,
    cur_cap: usize = 0,
    total_bytes: u64 = 0,

    const align_bytes: usize = 256;
    const default_slab_bytes: usize = 1 << 30; // 1 GiB slabs, well under any maxBufferLength
    fn alignUp(v: usize) usize {
        return (v + align_bytes - 1) & ~(align_bytes - 1);
    }
    fn allocRef(self: *Arena, byte_len: usize) !Ref {
        const need = alignUp(@max(byte_len, 16));
        if (self.slabs.items.len == 0 or self.cur_off + need > self.cur_cap) {
            const cap = @max(default_slab_bytes, need);
            const buf = try self.device.buffer(cap, mtl.ResourceOptions.shared);
            errdefer buf.deinit();
            try self.slabs.append(self.gpa, buf);
            self.cur_off = 0;
            self.cur_cap = cap;
            self.total_bytes += cap;
        }
        const ref: Ref = .{ .buf = self.slabs.items[self.slabs.items.len - 1], .off = self.cur_off };
        self.cur_off += need;
        return ref;
    }
    fn loadRaw(self: *Arena, shards: *const sh.Shards, loc: sh.TensorLoc) !Ref {
        const len: usize = @intCast(loc.byte_len);
        const ref = try self.allocRef(len);
        try shards.readExact(loc, ref.buf.contents()[ref.off .. ref.off + len]);
        return ref;
    }
    fn loadAsF32(self: *Arena, shards: *const sh.Shards, loc: sh.TensorLoc, count: usize) !Ref {
        const ref = try self.allocRef(count * 4);
        const dst = @as([*]f32, @ptrCast(@alignCast(ref.buf.contents() + ref.off)))[0..count];
        if (loc.dtype == .f32) {
            try shards.readExact(loc, std.mem.sliceAsBytes(dst));
            return ref;
        }
        if (loc.dtype == .bf16) {
            const tmp = try self.gpa.alloc(u16, count);
            defer self.gpa.free(tmp);
            try shards.readExact(loc, std.mem.sliceAsBytes(tmp));
            for (tmp, 0..) |b, i| dst[i] = @bitCast(@as(u32, b) << 16);
            return ref;
        }
        return error.TensorShape;
    }
    fn deinit(self: *Arena) void {
        for (self.slabs.items) |b| b.deinit();
        self.slabs.deinit(self.gpa);
    }
};
fn loadLinear(
    arena: *Arena,
    shards: *const sh.Shards,
    quant: cfg.QuantKind,
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
) !LinearW {
    var wb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{base_name});
    if (quant == .mxfp8) {
        var sb: [256]u8 = undefined;
        const sn = try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base_name});
        const wloc = try shards.get(wn, .f8_e4m3, &.{ out_dim, in_dim });
        const sloc = try shards.get(sn, .u8, &.{ out_dim, in_dim / 32 });
        return .{
            .w = try arena.loadRaw(shards, wloc),
            .s = try arena.loadRaw(shards, sloc),
            .out_dim = out_dim,
            .in_dim = in_dim,
        };
    }
    const wloc = try shards.get(wn, .bf16, &.{ out_dim, in_dim });
    return .{
        .w = try arena.loadRaw(shards, wloc),
        .s = null,
        .out_dim = out_dim,
        .in_dim = in_dim,
    };
}
fn loadBf16(arena: *Arena, shards: *const sh.Shards, name: []const u8, shape: []const u32) !Ref {
    const loc = try shards.get(name, .bf16, shape);
    return try arena.loadRaw(shards, loc);
}
pub fn loadVision(gpa: std.mem.Allocator, device: mtl.Device, shards: *const sh.Shards, vc: cfg.VisionConfig) !VisionW {
    var total: usize = 0;
    const addAligned = struct {
        fn f(cur: *usize, bytes: usize) usize {
            const off = cur.*;
            cur.* += (bytes + 255) & ~@as(usize, 255);
            return off;
        }
    }.f;
    const pw_loc = try shards.get("model.visual.patch_embed.proj.weight", .bf16, &.{
        vc.hidden_size, vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size,
    });
    const pb_loc = try shards.get("model.visual.patch_embed.proj.bias", .bf16, &.{vc.hidden_size});
    const pn_loc = try shards.get("model.visual.post_layernorm.weight", .bf16, &.{vc.hidden_size});
    const dw_loc = try shards.get("model.visual.downsample.weight", .bf16, &.{
        vc.out_hidden_size, vc.hidden_size, vc.spatial_merge_size, vc.spatial_merge_size,
    });
    const db_loc = try shards.get("model.visual.downsample.bias", .bf16, &.{vc.out_hidden_size});
    const mp_loc = try shards.get("model.visual.merger.proj.weight", .bf16, &.{ vc.out_hidden_size, vc.out_hidden_size });
    const mnw_loc = try shards.get("model.visual.merger.post_projection_norm.weight", .bf16, &.{vc.out_hidden_size});
    const mnb_loc = try shards.get("model.visual.merger.post_projection_norm.bias", .bf16, &.{vc.out_hidden_size});
    const mg_loc = try shards.get("model.visual.merger.gate_proj.weight", .bf16, &.{ vc.projection_intermediate_size, vc.out_hidden_size });
    const mu_loc = try shards.get("model.visual.merger.up_proj.weight", .bf16, &.{ vc.projection_intermediate_size, vc.out_hidden_size });
    const md_loc = try shards.get("model.visual.merger.down_proj.weight", .bf16, &.{ vc.out_hidden_size, vc.projection_intermediate_size });
    const BlockLocs = struct {
        n1: sh.TensorLoc,
        n2: sh.TensorLoc,
        qkv_w: sh.TensorLoc,
        qkv_b: sh.TensorLoc,
        proj_w: sh.TensorLoc,
        proj_b: sh.TensorLoc,
        qn: sh.TensorLoc,
        kn: sh.TensorLoc,
        gw: sh.TensorLoc,
        gb: sh.TensorLoc,
        uw: sh.TensorLoc,
        ub: sh.TensorLoc,
        dw: sh.TensorLoc,
        db: sh.TensorLoc,
    };
    const bl = try gpa.alloc(BlockLocs, vc.depth);
    defer gpa.free(bl);
    var nb: [160]u8 = undefined;
    for (0..vc.depth) |b| {
        const H = vc.hidden_size;
        const I = vc.intermediate_size;
        const hd = vc.headDim();
        bl[b] = .{
            .n1 = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.weight", .{b}), .bf16, &.{H}),
            .n2 = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.weight", .{b}), .bf16, &.{H}),
            .qkv_w = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.weight", .{b}), .bf16, &.{ 3 * H, H }),
            .qkv_b = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.bias", .{b}), .bf16, &.{3 * H}),
            .proj_w = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.weight", .{b}), .bf16, &.{ H, H }),
            .proj_b = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.bias", .{b}), .bf16, &.{H}),
            .qn = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.q_norm.weight", .{b}), .bf16, &.{hd}),
            .kn = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.k_norm.weight", .{b}), .bf16, &.{hd}),
            .gw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.gate_proj.weight", .{b}), .bf16, &.{ I, H }),
            .gb = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.gate_proj.bias", .{b}), .bf16, &.{I}),
            .uw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.up_proj.weight", .{b}), .bf16, &.{ I, H }),
            .ub = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.up_proj.bias", .{b}), .bf16, &.{I}),
            .dw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.down_proj.weight", .{b}), .bf16, &.{ H, I }),
            .db = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.down_proj.bias", .{b}), .bf16, &.{H}),
        };
    }
    const pw_off = addAligned(&total, @intCast(pw_loc.byte_len));
    const pb_off = addAligned(&total, @intCast(pb_loc.byte_len));
    const pn_off = addAligned(&total, @intCast(pn_loc.byte_len));
    const dw_off = addAligned(&total, @intCast(dw_loc.byte_len));
    const db_off = addAligned(&total, @intCast(db_loc.byte_len));
    const mp_off = addAligned(&total, @intCast(mp_loc.byte_len));
    const mnw_off = addAligned(&total, @intCast(mnw_loc.byte_len));
    const mnb_off = addAligned(&total, @intCast(mnb_loc.byte_len));
    const mg_off = addAligned(&total, @intCast(mg_loc.byte_len));
    const mu_off = addAligned(&total, @intCast(mu_loc.byte_len));
    const md_off = addAligned(&total, @intCast(md_loc.byte_len));
    const blocks = try gpa.alloc(VisBlockW, vc.depth);
    errdefer gpa.free(blocks);
    for (bl, 0..) |loc, b| {
        blocks[b] = .{
            .norm1 = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.n1.byte_len)) },
            .norm2 = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.n2.byte_len)) },
            .qkv_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qkv_w.byte_len)) },
            .qkv_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qkv_b.byte_len)) },
            .proj_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.proj_w.byte_len)) },
            .proj_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.proj_b.byte_len)) },
            .q_norm = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qn.byte_len)) },
            .k_norm = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.kn.byte_len)) },
            .gate_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.gw.byte_len)) },
            .gate_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.gb.byte_len)) },
            .up_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.uw.byte_len)) },
            .up_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.ub.byte_len)) },
            .down_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.dw.byte_len)) },
            .down_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.db.byte_len)) },
        };
    }
    const buf = try device.buffer(@max(total, 256), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const base = buf.contents();
    const rd = struct {
        fn copy(s: *const sh.Shards, l: sh.TensorLoc, dst: [*]u8, off: usize) !void {
            const len: usize = @intCast(l.byte_len);
            try s.readExact(l, dst[off .. off + len]);
        }
    }.copy;
    try rd(shards, pw_loc, base, pw_off);
    try rd(shards, pb_loc, base, pb_off);
    try rd(shards, pn_loc, base, pn_off);
    try rd(shards, dw_loc, base, dw_off);
    try rd(shards, db_loc, base, db_off);
    try rd(shards, mp_loc, base, mp_off);
    try rd(shards, mnw_loc, base, mnw_off);
    try rd(shards, mnb_loc, base, mnb_off);
    try rd(shards, mg_loc, base, mg_off);
    try rd(shards, mu_loc, base, mu_off);
    try rd(shards, md_loc, base, md_off);
    for (bl, 0..) |loc, b| {
        const dst = &blocks[b];
        inline for (.{
            .{ "norm1", "n1" },      .{ "norm2", "n2" },      .{ "qkv_w", "qkv_w" }, .{ "qkv_b", "qkv_b" },
            .{ "proj_w", "proj_w" }, .{ "proj_b", "proj_b" }, .{ "q_norm", "qn" },   .{ "k_norm", "kn" },
            .{ "gate_w", "gw" },     .{ "gate_b", "gb" },     .{ "up_w", "uw" },     .{ "up_b", "ub" },
            .{ "down_w", "dw" },     .{ "down_b", "db" },
        }) |pair| {
            @field(dst.*, pair[0]).buf = buf;
            try rd(shards, @field(loc, pair[1]), base, @field(dst.*, pair[0]).off);
        }
    }
    return .{
        .vc = vc,
        .buf = buf,
        .patch_w = .{ .buf = buf, .off = pw_off },
        .patch_b = .{ .buf = buf, .off = pb_off },
        .blocks = blocks,
        .post_norm = .{ .buf = buf, .off = pn_off },
        .down_w = .{ .buf = buf, .off = dw_off },
        .down_b = .{ .buf = buf, .off = db_off },
        .merger_proj = .{ .buf = buf, .off = mp_off },
        .merger_norm_w = .{ .buf = buf, .off = mnw_off },
        .merger_norm_b = .{ .buf = buf, .off = mnb_off },
        .merger_gate = .{ .buf = buf, .off = mg_off },
        .merger_up = .{ .buf = buf, .off = mu_off },
        .merger_down = .{ .buf = buf, .off = md_off },
    };
}
fn loadLayer(
    arena: *Arena,
    shards: *const sh.Shards,
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
) !LayerW {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    var indexer: ?IndexerW = null;
    if (has_indexer) {
        indexer = .{
            .wq_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora),
            .wk = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden),
            .k_norm_w = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.weight", .{lpfx}), &.{c.i_dim}),
            .k_norm_b = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.bias", .{lpfx}), &.{c.i_dim}),
            .weights_proj = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.weights_proj.weight", .{lpfx}), &.{ c.i_heads, c.hidden }),
        };
    }
    const mlp: MlpW = if (!is_moe) .{ .dense = .{
        .gate = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden),
        .up = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden),
        .down = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter),
    } } else blk: {
        const rw = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate.weight", .{lpfx}), &.{ c.experts, c.hidden });
        const rb_loc = shards.lookup(try std.fmt.bufPrint(&bp, "{s}.mlp.gate.e_score_correction_bias", .{lpfx})) orelse return error.MissingTensor;
        try rb_loc.expectAny(&.{c.experts});
        const rb = try arena.loadAsF32(shards, rb_loc, c.experts);
        var sh_w: ?DenseMlpW = null;
        if (c.shared_experts > 0) {
            const sinter = c.moe_inter * c.shared_experts;
            sh_w = .{
                .gate = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden),
                .up = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden),
                .down = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter),
            };
        }
        break :blk .{ .moe = .{ .router_w = rw, .router_bias = rb, .shared = sh_w } };
    };
    return .{
        .in_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.input_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .post_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.post_attention_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .q_a = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden),
        .q_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_layernorm.weight", .{lpfx}), &.{c.q_lora}),
        .q_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora),
        .kv_a = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden),
        .kv_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_layernorm.weight", .{lpfx}), &.{c.kv_lora}),
        .kv_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora),
        .o_proj = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim),
        .indexer = indexer,
        .mlp = mlp,
    };
}
pub const Model = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    arena: Arena,
    embed: Ref,
    lm_head: Ref,
    norm: Ref,
    loop_gates: [cfg.max_cycles]LoopGateW = undefined,
    layers: []LayerW,
    mtp: ?MtpW = null,
    experts: ec.ExpertCache,
    remote_moe: ?*rdma.Client = null,
    vision: ?VisionW = null,
    inv_freq_buf: mtl.Buffer,
    axis_map_buf: mtl.Buffer,

    pub fn load(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
    ) !Model {
        return loadWithRange(gpa, device, shards, c, expert_budget_bytes, include_vision, .{});
    }
    pub fn loadEpRank0(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        include_vision: bool,
    ) !Model {
        return loadEx(gpa, device, shards, c, 0, include_vision, .{}, true);
    }
    pub fn loadWithRange(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
        range: ec.ExpertCache.LayerRange,
    ) !Model {
        return loadEx(gpa, device, shards, c, expert_budget_bytes, include_vision, range, false);
    }
    fn loadEx(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
        range: ec.ExpertCache.LayerRange,
        ep_rank0: bool,
    ) !Model {
        var arena: Arena = .{ .gpa = gpa, .device = device };
        errdefer arena.deinit();

        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        var nb: [256]u8 = undefined;

        const embed = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{root_pfx}), &.{ c.vocab, c.hidden });
        const lm_head = try loadBf16(&arena, shards, "lm_head.weight", &.{ c.vocab, c.hidden });
        const norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{root_pfx}), &.{c.hidden});
        var loop_gates: [cfg.max_cycles]LoopGateW = undefined;
        for (0..c.loop_cycles) |r| {
            const wn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.weight", .{r});
            const wloc = shards.lookup(wn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.weight", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try wloc.expect(.bf16, &.{ 1, c.hidden });
            const bn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.bias", .{r});
            const bloc = shards.lookup(bn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.bias", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try bloc.expect(.bf16, &.{1});
            loop_gates[r] = .{
                .weight = try arena.loadRaw(shards, wloc),
                .bias = try arena.loadRaw(shards, bloc),
            };
        }
        const layers = try gpa.alloc(LayerW, c.layers);
        errdefer gpa.free(layers);

        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            layers[l] = try loadLayer(&arena, shards, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l));
        }
        var mtp_w: ?MtpW = null;
        if (c.mtp > 0) {
            const mtp_l = c.layers;
            const probe = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.eh_proj.weight", .{ root_pfx, mtp_l });
            if (shards.lookup(probe) != null) {
                var bp: [256]u8 = undefined;
                const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, mtp_l });
                mtp_w = .{
                    .enorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.enorm.weight", .{lpfx}), &.{c.hidden}),
                    .hnorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.hnorm.weight", .{lpfx}), &.{c.hidden}),
                    .eh_proj = try loadLinear(&arena, shards, .bf16, try std.fmt.bufPrint(&bp, "{s}.eh_proj", .{lpfx}), c.hidden, c.hidden * 2),
                    .shared_head_norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.shared_head.norm.weight", .{lpfx}), &.{c.hidden}),
                    .layer = try loadLayer(&arena, shards, c, root_pfx, mtp_l, true, true),
                };
            }
        }
        var vis: ?VisionW = null;
        if (include_vision) if (c.vision) |vc| {
            vis = try loadVision(gpa, device, shards, vc);
        };
        errdefer if (vis) |*v| v.deinit(gpa);

        const pairs = c.rope / 2;
        const inv_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer inv_buf.deinit();
        const inv_slice = inv_buf.slice(f32, pairs);
        for (0..pairs) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope));
            inv_slice[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp));
        }
        const axis_map = try c.buildMropeAxisMap();
        const axis_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer axis_buf.deinit();
        @memcpy(axis_buf.slice(u32, pairs), axis_map[0..pairs]);

        var experts = if (ep_rank0) try ep_split.initRank0(gpa, device, shards, c) else try ec.ExpertCache.initRange(gpa, device, shards, c, expert_budget_bytes, range);
        errdefer experts.deinit();

        if (experts.lru != null) shards.setNoCache(true);

        return .{
            .gpa = gpa,
            .c = c,
            .arena = arena,
            .embed = embed,
            .lm_head = lm_head,
            .norm = norm,
            .loop_gates = loop_gates,
            .layers = layers,
            .mtp = mtp_w,
            .experts = experts,
            .vision = vis,
            .inv_freq_buf = inv_buf,
            .axis_map_buf = axis_buf,
        };
    }
    pub fn deinit(self: *Model) void {
        if (self.remote_moe) |rm| rm.deinit();
        self.experts.deinit();
        self.axis_map_buf.deinit();
        self.inv_freq_buf.deinit();
        if (self.vision) |*v| v.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.arena.deinit();
    }
    pub fn residentBytes(self: *const Model) u64 {
        var tot = self.arena.total_bytes + self.experts.total_gpu_bytes;
        if (self.vision) |v| tot += v.buf.length();
        return tot;
    }
    pub fn collectResidentBuffers(self: *const Model, gpa: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (self.arena.slabs.items) |b| try out.append(gpa, b);
        if (self.vision) |v| try out.append(gpa, v.buf);
        try out.append(gpa, self.inv_freq_buf);
        try out.append(gpa, self.axis_map_buf);
        if (self.experts.cross_buf) |b| try out.append(gpa, b);
        for (self.experts.slabs) |mb| if (mb) |b| try out.append(gpa, b);
        for (self.experts.pinned) |pl| if (pl.jobs_buf) |b| try out.append(gpa, b);
        for (self.experts.shards.files.items) |f| if (f.buf) |b| try out.append(gpa, b);
    }
};
