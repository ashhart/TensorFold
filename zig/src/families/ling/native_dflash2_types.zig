//! Shared types, kernel ABI structs, and shard reader for Ling's native DFlash2 drafter.
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const dc = @import("native_dflash2_config.zig");

const A = std.mem.Allocator;

pub const absorb_rows: usize = 256;
pub const max_batch: usize = 8;
pub const default_snap_rows: u32 = 1024;
pub const coupled_top_p_slack: f64 = 0.03;
pub const default_gumbel_alpha: f64 = 0.50;
pub const q8_head_chunks: u32 = 240;
// Must satisfy chunks * topk <= 4096 for qwen4_df_topk_p2 (256 threads * 16 local slots).
pub const nax_head_chunks: u32 = 256;
pub const max_head_chunks: u32 = 256;

pub const df_names = [_][:0]const u8{
    "qwen4_df_tap",  "qwen4_df_norm", "qwen4_df_conv_norm", "qwen4_df_norm16",  "qwen4_df_prep",
    "qwen4_df_conv", "qwen4_df_attn", "qwen4_df_attn_2h2r", "qwen4_df_topk_p2", "qwen4_df_walk",
};
pub const DfKernel = enum { tap, norm, conv_norm, norm16, prep, conv, attn, attn_2h2r, topk_p2, walk };

pub const q_names = [_][:0]const u8{
    "qwen4_df_quant_q8",     "qwen4_df_q8_gemv_r1",   "qwen4_df_q8_gemv_r4",   "qwen4_df_q8_gemv_r8",
    "qwen4_df_q8_ksplit_r1", "qwen4_df_q8_ksplit_r4", "qwen4_df_q8_ksplit_r8", "qwen4_df_q8_gu_silu_r8",
    "qwen4_df_q8_head_topk",
};
pub const QKernel = enum { quant_q8, q8_r1, q8_r4, q8_r8, q8_ks_r1, q8_ks_r4, q8_ks_r8, q8_gu_silu_r8, q8_head_topk };

pub const scratch_fields = [_][]const u8{
    "tap_in", "fcx",  "hctx", "kv",  "resid", "x",  "xc", "dyn", "qkv",
    "q",      "attn", "y",    "act", "hid",   "tv", "ti", "uv",  "ui",
    "seq",    "xh",
};

pub const QuantArgs = extern struct { n: u32, k: u32 };
pub const QArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 };
pub const HeadTopkArgs = extern struct { rows: u32, n: u32, k: u32, chunks: u32, top: u32, pad0: u32 };
pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32, eps: f32 };
pub const PrepArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32 };
pub const AttnArgs = extern struct { rows: u32, pos0: u32, heads: u32, kv_heads: u32, hi: u32, window: u32, ring: u32, floor: u32, causal: u32, scale: f32 };
pub const TopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, stride: u32, vocab: u32 };

pub const default_prior = [_]f64{ 0.81, 0.67, 0.55, 0.50, 0.43, 0.37, 0.30, 0.24, 0.18, 0.14, 0.10, 0.08, 0.06, 0.04, 0.03 };

pub const QMat = struct { wq: mtl.Buffer, sc: mtl.Buffer, whi: ?mtl.Buffer = null, is_q4: bool = false };
pub const Conv = struct { base: mtl.Buffer, proj: QMat };
pub const LayerW = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    q: QMat,
    k: QMat,
    v: QMat,
    o: QMat,
    gate: QMat,
    up: QMat,
    down: QMat,
    attn_conv: Conv,
    mlp_conv: Conv,
};

pub const NaxPipes = struct {
    bf16_to_f16: mtl.Pipeline,
    quant: mtl.Pipeline,
    head_topk: mtl.Pipeline,

    pub fn load(device: mtl.Device) ?NaxPipes {
        if (!device.tensorUnits()) return null;
        const lib = mtl.Library.fromSourceNoLog(device, sources.dflash2_q6_nax, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise }) catch return null;
        defer lib.deinit();
        const bf16_to_f16 = mtl.Pipeline.initOptional(device, lib, "qwen4_df_bf16_to_f16", false) catch return null;
        errdefer bf16_to_f16.deinit();
        const quant = mtl.Pipeline.initOptional(device, lib, "qwen4_df_quant_q6_nax", false) catch return null;
        errdefer quant.deinit();
        const head_topk = mtl.Pipeline.initOptional(device, lib, "qwen4_df_q6_nax_head_topk", false) catch return null;
        if (bf16_to_f16.maxThreads() < 256 or quant.maxThreads() < 32 or head_topk.maxThreads() < 128) {
            head_topk.deinit();
            return null;
        }
        return .{ .bf16_to_f16 = bf16_to_f16, .quant = quant, .head_topk = head_topk };
    }

    pub fn deinit(p: *NaxPipes) void {
        p.head_topk.deinit();
        p.quant.deinit();
        p.bf16_to_f16.deinit();
    }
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
        const path = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
        const map = try mtl.MappedFile.open(path);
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

    pub fn getBf16(r: *const ShardReader, name: []const u8, dims: []const usize) ![]const u8 {
        const e = r.entries.get(name) orelse {
            std.log.err("ling-dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (e.dtype != .bf16 or e.rank != dims.len) {
            std.log.err("ling-dflash2: bad dtype/rank for {s} (rank={d}, want={d})", .{ name, e.rank, dims.len });
            return error.BadTensorShape;
        }
        var elems: usize = 1;
        for (e.shape[0..e.rank], dims) |got, want| {
            if (got != want) {
                std.log.err("ling-dflash2: bad shape for {s} (got {d}, want {d})", .{ name, got, want });
                return error.BadTensorShape;
            }
            elems *= want;
        }
        const bytes = r.map.bytes[r.data_off + e.begin .. r.data_off + e.end];
        if (bytes.len != elems * 2) return error.BadTensorShape;
        return bytes;
    }
};

pub const Lane = struct {
    k: [dc.max_layers]mtl.Buffer = undefined,
    v: [dc.max_layers]mtl.Buffer = undefined,
    from: u64 = 0,
    end: u64 = 0,
    held: [dc.max_block]u32 = @splat(0),
    probs: [dc.max_block]f32 = @splat(0),
    held_len: u32 = 0,
    sampled: bool = false,
    owner: ?*lanes.Stream = null,
    restored_for: ?*lanes.Stream = null,
};

pub const BufRef = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};

pub fn configuredSnapRows(window: u32) u32 {
    if (@import("sys").environment.read(?u32, "TF_LING_DFLASH_SNAP_ROWS", null) catch null) |v| return @min(v, window);
    return @min(default_snap_rows, window);
}

pub fn configuredGumbelAlpha() f64 {
    if (@import("sys").environment.read(?f64, "TF_LING_DFLASH_GUMBEL_ALPHA", null) catch null) |v| {
        if (std.math.isFinite(v)) return std.math.clamp(v, 0.0, 2.0);
    }
    return default_gumbel_alpha;
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub const BatchJob = struct {
    lane: *Lane,
    pending: u32,
    position: u64,
    anchor: u64,
    depth: u32,
    sampling: ?lanes.Sampling,
    sampled: bool,
};
