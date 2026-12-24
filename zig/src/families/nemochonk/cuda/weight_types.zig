// Exact BF16 dense and native OCP MXFP4 routed-expert weight structures for NemoChonk CUDA SM12.1.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const shards_mod = @import("shards.zig");
const kernels = @import("kernels.zig");
const kt = @import("kernel_types.zig");

const TensorLoc = shards_mod.TensorLoc;
const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const LoadOptions = struct {
    load_mtp: bool = true,
    build_shortlist: bool = false,
    rank: u32 = 0,
    world: u32 = 1,
    load_vision: bool = false,
};

pub fn sliceAxis0(loc: TensorLoc, row0: u32, n_rows: u32) TensorLoc {
    const row_bytes: usize = loc.bytes / loc.shape[0];
    var out = loc;
    out.offset += @as(u64, row0) * row_bytes;
    out.bytes = @as(usize, n_rows) * row_bytes;
    out.shape[0] = n_rows;
    return out;
}

pub const WideConn = struct {
    read_logit: Ref,
    write_logit: Ref,
    ret_logit: Ref,
    rd: [3]f32 = .{ 0, 0, 0 },
    ww: [3]f32 = .{ 0, 0, 0 },
    rt: [3]f32 = .{ 0, 0, 0 },
};

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn roundBf16(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @bitCast((u +% 0x7FFF +% lsb) & 0xFFFF0000);
}

pub fn readBf16x3(shards: *const shards_mod.Shards, loc: TensorLoc) ![3]f32 {
    var raw: [6]u8 = undefined;
    try shards.readRangeSingle(loc.shard, loc.offset, &raw);
    return .{
        bf16ToF32(std.mem.readInt(u16, raw[0..2], .little)),
        bf16ToF32(std.mem.readInt(u16, raw[2..4], .little)),
        bf16ToF32(std.mem.readInt(u16, raw[4..6], .little)),
    };
}

pub fn precomputeReadSc(v: [3]f32) [3]f32 {
    var out: [3]f32 = undefined;
    for (0..3) |s| out[s] = roundBf16(1.0 / (1.0 + @exp(-v[s])));
    return out;
}

pub const GdpSplit = struct {
    wq: DenseWeight,
    wk: DenseWeight,
    wv: DenseWeight,
    wg: DenseWeight,
    wd: DenseWeight,
    wb: DenseWeight,
};

pub const Gdp = struct {
    qkvg_fused: DenseWeight,
    db_bf16: ?DenseWeight = null,
    qkvg_sioq: ?GdpSplit = null,
    wo: DenseWeight,
    conv_q: Ref,
    conv_k: Ref,
    conv_v: Ref,
    A_log: Ref,
    dt_bias: Ref,
    o_norm: Ref,
};

pub const Indexer = struct {
    q_input_norm_w: Ref,
    q_input_norm_b: Ref,
    wq_b: DenseWeight,
    k_norm_w: Ref,
    k_norm_b: Ref,
    weights_proj: DenseWeight,
};

pub const DsaSplit = struct {
    wq: DenseWeight,
    wk: DenseWeight,
    wv: DenseWeight,
    ix_wk: ?DenseWeight = null,
};

pub const Dsa = struct {
    qkv_fused: DenseWeight,
    ix_wk_bf16: ?DenseWeight = null,
    qkv_sioq: ?DsaSplit = null,
    wo: DenseWeight,
    indexer: ?Indexer = null,
};

pub const DenseFfn = struct {
    w1: DenseWeight,
    w2: DenseWeight,
};

pub const Moe = struct {
    shortcut_read_logit: ?Ref = null,
    shortcut_rd: [3]f32 = .{ 0, 0, 0 },
    shortcut_norm: Ref,
    gate_down_fused: DenseWeight,
    gate_sioq: bool = false,
    gate: DenseWeight,
    router_biases: Ref,
    down_proj: DenseWeight,
    expert_norm: Ref,
    up_proj: DenseWeight,
    shared_w1: DenseWeight,
    shared_w2: DenseWeight,
    table: ?DeviceBuffer = null,
    experts_lo: ?DeviceBuffer = null,
    experts_hi: ?DeviceBuffer = null,
    exl3_moe: ?kt.Exl3MoeWeight = null,

    pub fn expertBytes(m: Moe) u64 {
        var n: u64 = 0;
        if (m.experts_lo) |b| n += b.len;
        if (m.experts_hi) |b| n += b.len;
        if (m.exl3_moe) |em| n += em.slab.len;
        return n;
    }

    pub fn empty() Moe {
        return .{
            .shortcut_norm = .{ .ptr = 0 },
            .gate_down_fused = undefined,
            .gate = undefined,
            .router_biases = .{ .ptr = 0 },
            .down_proj = undefined,
            .expert_norm = .{ .ptr = 0 },
            .up_proj = undefined,
            .shared_w1 = undefined,
            .shared_w2 = undefined,
        };
    }

    pub fn freeExperts(m: *Moe) void {
        if (m.table) |*t| {
            t.free();
            m.table = null;
        }
        if (m.experts_hi) |*b| {
            b.free();
            m.experts_hi = null;
        }
        if (m.experts_lo) |*b| {
            b.free();
            m.experts_lo = null;
        }
        if (m.exl3_moe) |*em| {
            em.slab.free();
            m.exl3_moe = null;
        }
    }
};

pub const Block = struct {
    spec: config.BlockSpec,
    attn_norm: Ref,
    attn_conn: WideConn,
    mixer: union(config.MixerKind) { gdp: Gdp, dsa: Dsa },
    ffn_norm: ?Ref = null,
    ffn_conn: ?WideConn = null,
    ffn: union(config.FfnKind) { none: void, dense: DenseFfn, moe: Moe },
};

pub const Head = struct {
    tok_emb_lo: Ref,
    tok_emb_hi: Ref,
    vocab_half: u32,
    emb_sharded: bool = false,
    lm_head_sharded: bool = false,
    vocab_off: u32 = 0,
    vocab_local: u32 = 0,
    read_logit: Ref,
    read_sc: [3]f32 = .{ 0, 0, 0 },
    norm: Ref,
    lm_head_lo: DenseWeight,
    lm_head_hi: DenseWeight,
    draft_lm_head: ?DenseWeight = null,
    draft_lut: ?Ref = null,
};

pub const Mtp = struct {
    norm_e: Ref,
    norm_h: Ref,
    linear: DenseWeight,
    attn_norm: Ref,
    dsa: Dsa,
    ffn_norm: Ref,
    moe: Moe,
    final_norm: Ref,
};

pub const Owned = struct {
    const slab_bytes: usize = 512 * 1024 * 1024;
    gpa: std.mem.Allocator,
    d: *const Driver,
    bufs: std.ArrayList(DeviceBuffer) = .empty,
    used: std.ArrayList(usize) = .empty,
    bytes: u64 = 0,

    pub const Slice = struct {
        ptr: cuda.abi.DevicePtr,
        buf_base: cuda.abi.DevicePtr,
    };

    pub fn allocSlice(o: *Owned, size: usize) !Slice {
        const sz = (@max(size, 16) + 255) & ~@as(usize, 255);
        if (sz >= slab_bytes) {
            const b = try DeviceBuffer.alloc(o.d, sz);
            errdefer {
                var tmp = b;
                tmp.free();
            }
            try o.bufs.append(o.gpa, b);
            try o.used.append(o.gpa, sz);
            o.bytes += sz;
            return .{ .ptr = b.ptr, .buf_base = b.ptr };
        }
        // First-fit across existing 512 MiB slabs so small tensors fill tail gaps with <0.5% waste.
        for (o.bufs.items, o.used.items) |b, *u| {
            if (u.* + sz <= b.len) {
                const ptr = b.ptr + u.*;
                u.* += sz;
                return .{ .ptr = ptr, .buf_base = b.ptr };
            }
        }
        const b = try DeviceBuffer.alloc(o.d, slab_bytes);
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try o.bufs.append(o.gpa, b);
        try o.used.append(o.gpa, sz);
        o.bytes += slab_bytes;
        return .{ .ptr = b.ptr, .buf_base = b.ptr };
    }

    pub fn deinit(o: *Owned) void {
        for (o.bufs.items) |*b| b.free();
        o.bufs.deinit(o.gpa);
        o.used.deinit(o.gpa);
    }
};

pub const PackJob = struct {
    items: [6]TensorLoc = undefined,
    n_items: u8 = 0,
    N: u32,
    K: u32,
    col_off: u32 = 0,
    col_full: u32 = 0,
    dst: *DenseWeight,

    pub fn lessThan(_: void, a: PackJob, b: PackJob) bool {
        if (a.items[0].shard != b.items[0].shard) return a.items[0].shard < b.items[0].shard;
        return a.items[0].offset < b.items[0].offset;
    }
};

pub const LoadJob = struct {
    loc: TensorLoc,
    dst_ptr: cuda.abi.DevicePtr,
    buf_base: cuda.abi.DevicePtr,

    pub fn lessThan(_: void, a: LoadJob, b: LoadJob) bool {
        if (a.loc.shard != b.loc.shard) return a.loc.shard < b.loc.shard;
        return a.loc.offset < b.loc.offset;
    }
};
