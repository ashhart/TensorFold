//! Inkling 2 Mini's text checkpoint on one CUDA rank. Every scheduled visit shares these physical layer weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");
const weights = @import("weights.zig");
const cuda_exlr8 = @import("cuda_exlr8.zig");
const bind = @import("exlr8_bind.zig");

pub const Controller = weights.Controller;
pub const Attention = weights.Attention;

/// Controller order is q, k, v and MLP, matching loop_math_cuda.messages' message layout.
pub const Layer = struct {
    attn: Attention,
    attn_conv: u64,
    mlp_norm: u64,
    mlp_conv: u64,
    router: u64,
    router_bias: u64,
    experts: modelopt.Layer,
    tfq3_experts: ?cuda.tfq3.MoeLayer = null,
    tfq5_experts: ?cuda.tfq5.MoeLayer = null,
    controllers: [4]Controller,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    c: config.Config,
    p: plan_.Plan,
    embed: u64 = 0,
    embed_norm: u64 = 0,
    norm: u64 = 0,
    unembed: u64 = 0,
    output_query: u64 = 0,
    attn_queries: []u64 = &.{},
    mlp_queries: []u64 = &.{},
    cross_qm: u64 = 0,
    cross_kv: u64 = 0,
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq3_layers: std.ArrayList(cuda.tfq3.OwnedMoeLayer) = .empty,
    tfq5_tables: ?cuda.tfq5.UploadedTables = null,
    tfq5_layers: std.ArrayList(cuda.tfq5.OwnedMoeLayer) = .empty,
    /// An EXLR8 release's routed experts, every physical layer's (cuda_exlr8); the other forms stay unset.
    exlr8: ?*cuda_exlr8.Experts = null,
    bytes: usize = 0,

    pub fn hasTfq3(w: *const Weights) bool {
        return w.tfq3_tables != null or w.tfq4_tables != null or w.tfq3_layers.items.len > 0;
    }

    pub fn hasTfq5(w: *const Weights) bool {
        return w.tfq5_tables != null or w.tfq5_layers.items.len > 0;
    }

    pub fn deinit(w: *Weights) void {
        if (w.exlr8) |x| x.deinit();
        for (w.tfq5_layers.items) |*l| l.deinit();
        w.tfq5_layers.deinit(w.gpa);
        if (w.tfq5_tables) |*t| t.deinit();
        for (w.tfq3_layers.items) |*l| l.deinit();
        w.tfq3_layers.deinit(w.gpa);
        if (w.tfq4_tables) |*t| t.free();
        if (w.tfq3_tables) |*t| t.free();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.gpa.free(w.attn_queries);
        w.gpa.free(w.mlp_queries);
        w.* = undefined;
    }
};

/// All text tensors occupy one aligned device arena; expert uploads use this same bump allocator.
const Loader = struct {
    w: *Weights,
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    d: *const cuda.Driver,
    io: ?std.Io,
    dir: ?[]const u8,
    world: u32 = 1,
    rank: u32 = 0,
    /// An EXLR8 release: no routed expert is in the checkpoint; cuda_exlr8 uploads them after the text tensors.
    exlr8: bool = false,

    pub fn experts(l: *Loader, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *Layer) !void {
        out.tfq3_experts = null;
        out.tfq5_experts = null;
        if (l.exlr8) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            return;
        }
        if (p.layers[i].precision == .tfq5) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            const t5 = l.w.tfq5_tables orelse return error.MissingTfq5Tables;
            var owned = try cuda.tfq5.uploadMoeLayerSlice(l.w.gpa, l.io.?, l.d, t5, l.dir.?, i, c.text.experts, c.text.hidden, c.text.expert_inter, l.world, l.rank);
            errdefer owned.deinit();
            const layer_bytes = owned.bytes;
            try l.w.tfq5_layers.append(l.w.gpa, owned);
            out.tfq5_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else if (p.layers[i].precision == .tfq3) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            var fname_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fname_buf, "layer_{d:0>2}.tffpw", .{i});
            const layer_path = try std.fs.path.join(l.w.gpa, &.{ l.dir.?, fname });
            defer l.w.gpa.free(layer_path);
            const t3_ptr: u64 = if (l.w.tfq3_tables) |t| t.ptr else 0;
            const t4_ptr: u64 = if (l.w.tfq4_tables) |t| t.lutPtr() else 0;
            const t4_kind: u32 = if (l.w.tfq4_tables) |t| t.table_kind else 0;
            var owned = try cuda.tfq3_tp.uploadTfpwLayerExpertSlice(
                l.w.gpa,
                l.io.?,
                l.d,
                layer_path,
                t3_ptr,
                t4_ptr,
                t4_kind,
                c.text.experts,
                c.text.hidden,
                c.text.expert_inter,
                i,
                l.world,
                l.rank,
            );
            errdefer owned.deinit();
            const layer_bytes = owned.w_buf.len + owned.s_buf.len + owned.m_buf.len;
            try l.w.tfq3_layers.append(l.w.gpa, owned);
            out.tfq3_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else {
            var prefix: [96]u8 = undefined;
            out.experts = try modelopt.load(l, ck, try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i}), if (p.layers[i].precision == .nvfp4) .nvfp4 else .mxfp8, c.text.experts, c.text.hidden, c.text.expert_inter);
        }
    }

    pub fn alloc(l: *Loader, len: usize) !u64 {
        const at = std.mem.alignForward(usize, l.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > l.arena.len) return error.LoopWeightsOverflow;
        l.used = end;
        l.w.bytes += len;
        return l.arena.ptr + at;
    }

    pub fn put(l: *Loader, bytes: []const u8) !u64 {
        const p = try l.alloc(bytes.len);
        try l.arena.upload(p - l.arena.ptr, bytes);
        return p;
    }

    pub fn tensor(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return l.put((try ck.expect(name, dtype, dims)).bytes);
    }
};

const checkpointBytes = weights.checkpointBytes;

/// Load every text tensor, including all four controller triplets and both cross-pass query matrices.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Weights {
    return loadImpl(gpa, null, d, ck, c, p, null, 1, 0);
}

/// Load every text tensor plus any directory-backed TFQ3 (`TFPW` v3 + `pw_v3_tables.bin`) expert layers.
pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, 1, 0);
}

/// Load every text tensor plus rank `rank` of `world`'s TFQ3/TFQ4 expert slice from `dir`.
pub fn loadWithRank(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8, world: u32, rank: u32) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, world, rank);
}

/// An EXLR8 release on one rank: every text tensor from its non-expert file, then the routed experts `b` bound.
pub fn loadExlr8(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, b: *const bind.Bound) !Weights {
    var w = try loadCore(gpa, null, d, ck, c, p, null, 1, 0, true);
    errdefer w.deinit();
    const x = try cuda_exlr8.Experts.load(gpa, d, b, c.text.experts);
    w.exlr8 = x;
    w.bytes += x.bytes;
    return w;
}

fn loadImpl(gpa: std.mem.Allocator, io_opt: ?std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir_opt: ?[]const u8, world: u32, rank: u32) !Weights {
    return loadCore(gpa, io_opt, d, ck, c, p, dir_opt, world, rank, false);
}

fn loadCore(gpa: std.mem.Allocator, io_opt: ?std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir_opt: ?[]const u8, world: u32, rank: u32, exlr8: bool) !Weights {
    if (c.text.loop == null) return error.Inkling2LoopRequired;
    if (world > 1) _ = try cuda.tfq3_format.tfq_tp.computeExpertRange(c.text.experts, world, rank);
    var any_tfq3 = false;
    var any_tfq5 = false;
    for (p.layers[0..c.text.layers]) |layer| {
        switch (layer.precision) {
            .nvfp4, .mxfp8 => {},
            .tfq3 => any_tfq3 = true,
            .tfq5 => any_tfq5 = true,
            .exl3 => return error.UnsupportedExpertFormat,
        }
    }
    if ((any_tfq3 or any_tfq5) and (io_opt == null or dir_opt == null)) return error.UnsupportedExpertFormat;
    const total = try checkpointBytes(ck);
    var arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
    var w: Weights = .{ .gpa = gpa, .c = c.*, .p = p };
    errdefer w.deinit();
    w.buffers.append(gpa, arena) catch |err| {
        arena.free();
        return err;
    };
    if (any_tfq5) {
        const t5 = try cuda.tfq5.uploadTables(gpa, io_opt.?, d, dir_opt.?);
        w.tfq5_tables = t5;
        w.bytes += t5.buf.len;
    }
    if (any_tfq3) {
        if (cuda.tfq3_format.hasTables(gpa, io_opt.?, dir_opt.?)) {
            const tables = try cuda.tfq3.uploadTables(gpa, io_opt.?, d, dir_opt.?);
            w.tfq3_tables = tables;
            w.bytes += tables.len;
        }
        if (try cuda.tfq4.uploadTablesOptional(gpa, io_opt.?, d, dir_opt.?)) |t4| {
            w.tfq4_tables = t4;
            w.bytes += t4.buf.len;
        }
        if (w.tfq3_tables == null and w.tfq4_tables == null) return error.MissingTfq3Tables;
    }
    w.layers = try gpa.alloc(Layer, c.text.layers);
    w.attn_queries = try gpa.alloc(u64, c.text.layers);
    w.mlp_queries = try gpa.alloc(u64, c.text.layers);
    var l: Loader = .{ .w = &w, .arena = arena, .d = d, .io = io_opt, .dir = dir_opt, .world = world, .rank = rank, .exlr8 = exlr8 };
    try weights.fill(&l, ck, c, p);
    return w;
}
