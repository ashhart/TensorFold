//! Shared types, weight loader, and scratch layout for the Ling-3.3-flash DSpark Metal drafter.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const lanes = @import("lanes");
const dc = @import("native_dspark_config.zig");
const kernels = @import("native_kernels.zig");

const A = std.mem.Allocator;

pub const max_batch: usize = 8;
pub const ds_splits: u32 = 8;
pub const default_snap_rows: u32 = 2048;
pub const default_prior = [_]f64{ 0.90, 0.82, 0.74, 0.65, 0.56, 0.48, 0.40, 0.32, 0.25, 0.20, 0.16, 0.12, 0.09, 0.07, 0.05, 0.04 };

pub const ds_names = [_][:0]const u8{
    "tf_ling_dspark_tap",
    "tf_ling_dspark_kv_write",
    "tf_ling_dspark_mla_attend",
    "tf_ling_dspark_mla_merge",
    "tf_ling_dspark_markov_step",
    "tf_ling_dspark_markov_pick",
    "tf_ling_dspark_markov_row",
};

pub const DsKernel = enum { tap, kv_write, mla_attend, mla_merge, markov_step, markov_pick, markov_row };

pub const KvArgs = extern struct { rows: u32, pos0: u32, ring_cap: u32, pad: u32 = 0, eps: f32 };
pub const AttnArgs = extern struct { rows: u32, pos0: u32, heads: u32, hi: u32, window: u32, ring_cap: u32, floor: u32, q_stride: u32, scale: f32 };
pub const MarkovArgs = extern struct { vocab: u32, rank: u32, step: u32, pad: u32 = 0 };

pub const scratch_fields = [_][]const u8{
    "tap_in",    "fcx",      "hctx",    "kv_abs",  "angles_abs",
    "ids",       "angles",   "x",       "xin",     "delta",
    "qa",        "qan",      "kv",      "q",       "qlat",
    "mgate",     "g2",       "pm",      "pl",      "po",
    "olat",      "y",        "rlog",    "tids",    "tw",
    "sg",        "su",       "sact",    "sh",      "mact",
    "xin_final", "logits",   "best",    "best_id", "seq",
    "row",       "top_keys", "top_ids",
};

pub const LayerW = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_a: mtl.Buffer,
    qa_norm: mtl.Buffer,
    q_b: mtl.Buffer,
    kv_a: mtl.Buffer,
    kva_norm: mtl.Buffer,
    kv_b: mtl.Buffer,
    g: mtl.Buffer,
    o: mtl.Buffer,
    router: mtl.Buffer,
    expert_bias: mtl.Buffer,
    sh_gate: mtl.Buffer,
    sh_up: mtl.Buffer,
    sh_down: mtl.Buffer,
    experts_slab: mtl.Buffer,
    experts_desc: mtl.Buffer,
};

pub const Lane = struct {
    ring: [dc.max_layers]mtl.Buffer = undefined,
    from: u64 = 0,
    end: u64 = 0,
    held: [dc.max_block]u32 = @splat(0),
    probs: [dc.max_block]f32 = @splat(0),
    held_len: u32 = 0,
    owner: ?*lanes.Stream = null,
    restored_for: ?*lanes.Stream = null,
};

pub const Job = struct {
    lane: *Lane,
    slot: u32,
    pending: u32,
    anchor: u64,
    depth: u32,
    sampling: ?lanes.Sampling = null,
};

pub const ShardReader = struct {
    arena: std.heap.ArenaAllocator,
    map: mtl.MappedFile,
    data_off: usize,
    entries: std.StringHashMapUnmanaged(st.Entry) = .empty,

    pub fn open(gpa: A, dir: []const u8) !ShardReader {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const p_draft = try std.fs.path.joinZ(a, &.{ dir, "draft_model.safetensors" });
        const map = mtl.MappedFile.open(p_draft) catch blk: {
            const p_model = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            break :blk try mtl.MappedFile.open(p_model);
        };
        errdefer map.deinit();
        if (map.size < 8) return error.BadSafetensors;
        const hlen = try st.headerSize(std.mem.readInt(u64, map.bytes[0..8], .little), map.size);
        const data_off = 8 + hlen;
        const parsed = try st.parseHeader(a, map.bytes[8..data_off], map.size - data_off);
        var entries: std.StringHashMapUnmanaged(st.Entry) = .empty;
        try entries.ensureTotalCapacity(a, @intCast(parsed.count()));
        for (parsed.keys(), parsed.values()) |k, v| entries.putAssumeCapacity(k, v);
        return .{ .arena = arena, .map = map, .data_off = data_off, .entries = entries };
    }

    pub fn deinit(r: *ShardReader) void {
        r.map.deinit();
        r.arena.deinit();
    }

    pub fn getRaw(r: *const ShardReader, name: []const u8, want_dtype: st.DType, dims: []const usize) ![]const u8 {
        const e = r.entries.get(name) orelse {
            std.log.err("ling-dspark: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (e.dtype != want_dtype or e.rank != dims.len) {
            std.log.err("ling-dspark: bad dtype/rank for {s} (rank={d}, want={d})", .{ name, e.rank, dims.len });
            return error.BadTensorShape;
        }
        var elems: usize = 1;
        for (e.shape[0..e.rank], dims) |got, want| {
            if (got != want) {
                std.log.err("ling-dspark: bad shape for {s} (got {d}, want {d})", .{ name, got, want });
                return error.BadTensorShape;
            }
            elems *= want;
        }
        const elem_bytes: usize = switch (want_dtype) {
            .bf16, .f16 => 2,
            .f32 => 4,
            else => return error.BadTensorShape,
        };
        const bytes = r.map.bytes[r.data_off + e.begin .. r.data_off + e.end];
        if (bytes.len != elems * elem_bytes) return error.BadTensorShape;
        return bytes;
    }

    pub fn getOptRaw(r: *const ShardReader, name: []const u8, want_dtype: st.DType, dims: []const usize) !?[]const u8 {
        if (!r.entries.contains(name)) return null;
        return try r.getRaw(name, want_dtype, dims);
    }
};

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn msNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}

pub fn uploadBytes(gpa: A, device: mtl.Device, allocs: *std.ArrayList(mtl.Buffer), bytes: []const u8) !mtl.Buffer {
    const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const b = try device.buffer(@max(bytes.len, 16), buf_opts);
    errdefer b.deinit();
    @memcpy(b.slice(u8, bytes.len), bytes);
    try allocs.append(gpa, b);
    return b;
}

pub fn uploadBf16(gpa: A, device: mtl.Device, allocs: *std.ArrayList(mtl.Buffer), r: *const ShardReader, name: []const u8, dims: []const usize) !mtl.Buffer {
    const bytes = try r.getRaw(name, .bf16, dims);
    return uploadBytes(gpa, device, allocs, bytes);
}

pub fn uploadF32(gpa: A, device: mtl.Device, allocs: *std.ArrayList(mtl.Buffer), r: *const ShardReader, name: []const u8, dims: []const usize) !mtl.Buffer {
    const bytes = try r.getRaw(name, .f32, dims);
    return uploadBytes(gpa, device, allocs, bytes);
}

pub fn scratchSizes(c: *const dc.Config, absorb_chunk: u32) [scratch_fields.len]usize {
    const ac: usize = absorb_chunk;
    const h: usize = c.hidden;
    const b: usize = c.block;
    const qw: usize = c.qWidth();
    const kvw: usize = c.kvWidth();
    const ow: usize = c.outWidth();
    const n_groups: usize = (@as(usize, c.vocab) + 7) / 8;
    return .{
        ac * c.tapWidth() * 2, // tap_in
        ac * h * 2, // fcx
        ac * h * 2, // hctx
        ac * kvw * 2, // kv_abs
        @as(usize, c.ring()) * c.qk_rope * 4, // angles_abs
        max_batch * b * 4, // ids
        max_batch * b * c.qk_rope * 4, // angles
        b * h * 2, // x
        b * h * 2, // xin
        b * h * 2, // delta
        b * c.q_lora * 2, // qa
        b * c.q_lora * 2, // qan
        b * kvw * 2, // kv
        b * qw * 2, // q
        b * c.heads * c.kv_lora * 4, // qlat
        b * c.heads * 2, // mgate
        b * ow * 2, // g2
        b * c.heads * ds_splits * 4, // pm
        b * c.heads * ds_splits * 4, // pl
        b * c.heads * ds_splits * c.kv_lora * 4, // po
        b * c.heads * c.kv_lora * 4, // olat
        b * ow * 2, // y
        b * c.experts * 4, // rlog
        b * c.topk * 4, // tids
        b * c.topk * 4, // tw
        b * c.shared_inter * 2, // sg
        b * c.shared_inter * 2, // su
        b * c.shared_inter * 2, // sact
        b * h * 2, // sh
        b * c.topk * c.moe_inter * 2, // mact
        max_batch * b * h * 2, // xin_final
        b * c.vocab * 2, // logits
        n_groups * 4, // best
        n_groups * 4, // best_id
        max_batch * (dc.max_block + 1) * 4, // seq
        @as(usize, c.vocab) * 2, // row
        @import("native_dspark_draw.zig").top_bytes, // top_keys
        @import("native_dspark_draw.zig").top_bytes, // top_ids
    };
}

pub fn laneBytes(c: *const dc.Config) usize {
    return @as(usize, c.layers) * @as(usize, c.ring()) * c.kvWidth() * 2;
}

pub fn loadLayerWeights(
    gpa: A,
    device: mtl.Device,
    allocs: *std.ArrayList(mtl.Buffer),
    reader: *const ShardReader,
    c: *const dc.Config,
    pfx: []const u8,
    li: usize,
) !LayerW {
    var nb: [256]u8 = undefined;
    var lw: LayerW = undefined;
    lw.in_norm = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ pfx, li }), &.{c.hidden});
    lw.post_norm = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, li }), &.{c.hidden});
    lw.q_a = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.q_a_proj.weight", .{ pfx, li }), &.{ c.q_lora, c.hidden });
    lw.qa_norm = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.q_a_layernorm.weight", .{ pfx, li }), &.{c.q_lora});
    lw.q_b = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.q_b_proj.weight", .{ pfx, li }), &.{ c.qWidth(), c.q_lora });
    lw.kv_a = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.kv_a_proj_with_mqa.weight", .{ pfx, li }), &.{ c.kvWidth(), c.hidden });
    lw.kva_norm = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.kv_a_layernorm.weight", .{ pfx, li }), &.{c.kv_lora});
    lw.kv_b = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.kv_b_proj.weight", .{ pfx, li }), &.{ c.kvbWidth(), c.kv_lora });
    lw.g = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.g_proj.weight", .{ pfx, li }), &.{ c.heads, c.hidden });
    lw.o = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.attention.dense.weight", .{ pfx, li }), &.{ c.hidden, c.outWidth() });
    lw.router = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate.weight", .{ pfx, li }), &.{ c.experts, c.hidden });
    lw.expert_bias = try uploadF32(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate.expert_bias", .{ pfx, li }), &.{c.experts});
    lw.sh_gate = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.shared_experts.gate_proj.weight", .{ pfx, li }), &.{ c.shared_inter, c.hidden });
    lw.sh_up = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.shared_experts.up_proj.weight", .{ pfx, li }), &.{ c.shared_inter, c.hidden });
    lw.sh_down = try uploadBf16(gpa, device, allocs, reader, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.shared_experts.down_proj.weight", .{ pfx, li }), &.{ c.hidden, c.shared_inter });

    const gu_bytes = @as(usize, c.moe_inter) * c.hidden * 2;
    const dn_bytes = @as(usize, c.hidden) * c.moe_inter * 2;
    const per_expert = align16(gu_bytes) * 2 + align16(dn_bytes);
    const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const slab = try device.buffer(per_expert * c.experts, buf_opts);
    {
        errdefer slab.deinit();
        try allocs.append(gpa, slab);
    }
    const desc_buf = try device.buffer(@as(usize, c.experts) * @sizeOf(kernels.Bf16ExpertDesc), buf_opts);
    {
        errdefer desc_buf.deinit();
        try allocs.append(gpa, desc_buf);
    }

    const base = slab.gpuAddress();
    const mem = slab.contents();
    const descs = desc_buf.slice(kernels.Bf16ExpertDesc, c.experts);
    for (0..c.experts) |ex| {
        const g_off = ex * per_expert;
        const u_off = g_off + align16(gu_bytes);
        const d_off = u_off + align16(gu_bytes);
        descs[ex] = .{ .gate = base + g_off, .up = base + u_off, .down = base + d_off };

        const gw = try reader.getRaw(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ pfx, li, ex }), .bf16, &.{ c.moe_inter, c.hidden });
        const uw = try reader.getRaw(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight", .{ pfx, li, ex }), .bf16, &.{ c.moe_inter, c.hidden });
        const dw = try reader.getRaw(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight", .{ pfx, li, ex }), .bf16, &.{ c.hidden, c.moe_inter });
        @memcpy(mem[g_off..][0..gu_bytes], gw);
        @memcpy(mem[u_off..][0..gu_bytes], uw);
        @memcpy(mem[d_off..][0..dn_bytes], dw);
    }
    lw.experts_slab = slab;
    lw.experts_desc = desc_buf;
    return lw;
}
