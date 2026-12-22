// Streaming exact-precision weight loader: native OCP MXFP4 experts + bit-exact LBF11 dense/head + ASCII_32K draft.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const kernels = @import("kernels.zig");
const shards_mod = @import("shards.zig");
const wt = @import("weight_types.zig");
const lbf11_mod = @import("weights_lbf11.zig");
const exl3_load = @import("weights_exl3.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Config = config.Config;
const Shards = shards_mod.Shards;
const TensorLoc = shards_mod.TensorLoc;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const LoadOptions = wt.LoadOptions;
pub const WideConn = wt.WideConn;
pub const Gdp = wt.Gdp;
pub const Indexer = wt.Indexer;
pub const Dsa = wt.Dsa;
pub const DenseFfn = wt.DenseFfn;
pub const Moe = wt.Moe;
pub const Block = wt.Block;
pub const Head = wt.Head;
pub const Mtp = wt.Mtp;
pub const Owned = wt.Owned;
const LoadJob = wt.LoadJob;
const PackJob = wt.PackJob;

const Builder = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    owned: *Owned,
    jobs: std.ArrayList(LoadJob) = .empty,
    pack_jobs: std.ArrayList(PackJob) = .empty,

    fn deinit(b: *Builder) void {
        b.pack_jobs.deinit(b.gpa);
        b.jobs.deinit(b.gpa);
    }

    fn rawTensor(b: *Builder, loc: TensorLoc) !Ref {
        const sl = try b.owned.allocSlice(loc.bytes);
        try b.jobs.append(b.gpa, .{ .loc = loc, .dst_ptr = sl.ptr, .buf_base = sl.buf_base });
        return .{ .ptr = sl.ptr };
    }

    fn rawInto(b: *Builder, loc: TensorLoc, dst_ptr: cuda.abi.DevicePtr, buf_base: cuda.abi.DevicePtr) !void {
        try b.jobs.append(b.gpa, .{ .loc = loc, .dst_ptr = dst_ptr, .buf_base = buf_base });
    }

    fn queueLbf11(b: *Builder, items: []const TensorLoc, K: u32, dst: *DenseWeight) !void {
        var total_N: u32 = 0;
        for (items) |it| total_N += it.shape[0];
        if (K % 256 != 0 or @as(u64, total_N) * K < 65536) {
            const row_bytes: usize = @as(usize, K) * 2;
            const sl = try b.owned.allocSlice(@as(usize, total_N) * row_bytes);
            var off: usize = 0;
            for (items) |it| {
                try b.rawInto(it, sl.ptr + off, sl.buf_base);
                off += @as(usize, it.shape[0]) * row_bytes;
            }
            dst.* = .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = total_N, .K = K } };
            return;
        }
        var pj = PackJob{ .N = total_N, .K = K, .dst = dst };
        pj.n_items = @intCast(items.len);
        for (items, 0..) |it, i| pj.items[i] = it;
        try b.pack_jobs.append(b.gpa, pj);
    }

    fn queueLbf11ColSlice(b: *Builder, loc: TensorLoc, k_off: u32, K: u32, k_full: u32, dst: *DenseWeight) !void {
        if (k_off == 0 and K == k_full) return b.queueLbf11(&.{loc}, K, dst);
        var pj = PackJob{ .N = loc.shape[0], .K = K, .col_off = k_off, .col_full = k_full, .dst = dst };
        pj.n_items = 1;
        pj.items[0] = loc;
        try b.pack_jobs.append(b.gpa, pj);
    }

    const BatchJob = lbf11_mod.BatchJob;

    fn executeRaw(b: *Builder, shards: *const Shards, stream: Stream, h_stage: HostBuffer, cpu_stage: []u8) !void {
        if (b.jobs.items.len == 0) return;
        std.sort.block(LoadJob, b.jobs.items, {}, LoadJob.lessThan);
        const stage_cap = @min(h_stage.bytes.len, cpu_stage.len);
        var cur_shard: ?u32 = null;
        var bytes_since_drop: u64 = 0;
        const drop_interval: u64 = 512 * 1024 * 1024;
        var batch = std.ArrayList(BatchJob).empty;
        defer batch.deinit(b.gpa);

        var ji: usize = 0;
        while (ji < b.jobs.items.len) {
            const first = b.jobs.items[ji];
            if (cur_shard) |prev| if (prev != first.loc.shard) {
                try stream.synchronize();
                shards.dropShardCache(prev);
                bytes_since_drop = 0;
                std.log.info("nemochonk_cuda: finished raw shard {d} (dropped page cache)", .{prev + 1});
            };
            cur_shard = first.loc.shard;

            if (first.loc.bytes > stage_cap) {
                var done: usize = 0;
                while (done < first.loc.bytes) {
                    const chunk = @min(stage_cap, first.loc.bytes - done);
                    try shards.readRange(first.loc.shard, first.loc.offset + done, cpu_stage[0..chunk]);
                    try stream.synchronize();
                    @memcpy(h_stage.bytes[0..chunk], cpu_stage[0..chunk]);
                    try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(first.dst_ptr + done, h_stage.bytes.ptr, chunk, stream.handle), "cuMemcpyHtoDAsync");
                    done += chunk;
                }
                bytes_since_drop += first.loc.bytes;
                if (bytes_since_drop >= drop_interval) {
                    shards.dropShardUpTo(first.loc.shard, first.loc.offset + first.loc.bytes);
                    bytes_since_drop = 0;
                }
                ji += 1;
                continue;
            }

            batch.clearRetainingCapacity();
            var used: usize = 0;
            var max_end: u64 = first.loc.offset;
            while (ji < b.jobs.items.len) {
                const nxt = b.jobs.items[ji];
                if (nxt.loc.shard != first.loc.shard) break;
                if (used + nxt.loc.bytes > stage_cap) break;
                try batch.append(b.gpa, .{ .job = nxt, .buf_off = used });
                used += nxt.loc.bytes;
                max_end = @max(max_end, nxt.loc.offset + nxt.loc.bytes);
                ji += 1;
            }

            try lbf11_mod.readBatch4(shards, first.loc.shard, batch.items, cpu_stage);
            try stream.synchronize();
            @memcpy(h_stage.bytes[0..used], cpu_stage[0..used]);

            var bi: usize = 0;
            while (bi < batch.items.len) {
                const bj = batch.items[bi];
                var run_len = bj.job.loc.bytes;
                bi += 1;
                while (bi < batch.items.len) {
                    const nb = batch.items[bi];
                    if (nb.job.buf_base != bj.job.buf_base) break;
                    if (nb.job.dst_ptr != bj.job.dst_ptr + run_len) break;
                    if (nb.buf_off != bj.buf_off + run_len) break;
                    run_len += nb.job.loc.bytes;
                    bi += 1;
                }
                try b.d.check(b.d.api.cuMemcpyHtoDAsync_v2(bj.job.dst_ptr, h_stage.bytes.ptr + bj.buf_off, run_len, stream.handle), "cuMemcpyHtoDAsync");
            }

            bytes_since_drop += used;
            if (bytes_since_drop >= drop_interval) {
                shards.dropShardUpTo(first.loc.shard, max_end);
                bytes_since_drop = 0;
            }
        }
        try stream.synchronize();
        if (cur_shard) |last| shards.dropShardCache(last);
        b.jobs.clearRetainingCapacity();
    }

    fn executeLbf11(b: *Builder, shards: *const Shards, k: *const kernels.Kernels, stream: Stream, h_stage: HostBuffer, cpu_stage: []u8) !void {
        if (b.pack_jobs.items.len == 0) return;
        std.sort.block(PackJob, b.pack_jobs.items, {}, PackJob.lessThan);
        var max_bytes: usize = 128 * 1024 * 1024;
        var max_blks: usize = 0;
        for (b.pack_jobs.items) |pj| {
            const bytes = @as(usize, pj.N) * pj.K * 2;
            if (bytes > max_bytes and bytes <= 800 * 1024 * 1024) max_bytes = bytes;
            const blks = @as(usize, pj.N) * (pj.K >> 8);
            if (blks > max_blks) max_blks = blks;
        }
        var d_tmp = try DeviceBuffer.alloc(b.d, max_bytes);
        defer d_tmp.free();
        var ps = try lbf11_mod.PackStage.init(b.gpa, b.d, k, stream, max_blks);
        defer ps.deinit();

        var cur_shard: ?u32 = null;
        for (b.pack_jobs.items) |pj| {
            const sh = pj.items[0].shard;
            if (cur_shard) |prev| if (prev != sh) shards.dropShardCache(prev);
            cur_shard = sh;
            const packed_w = if (pj.col_full > 0)
                try ps.packFromShardsColSlice(b.owned, shards, pj.items[0], pj.N, pj.col_off, pj.K, pj.col_full, h_stage, cpu_stage, d_tmp)
            else
                try ps.packFromShards(b.owned, shards, pj.items[0..pj.n_items], pj.N, pj.K, h_stage, cpu_stage, d_tmp);
            pj.dst.* = .{ .lbf11 = packed_w };
        }
        if (cur_shard) |last| shards.dropShardCache(last);
        b.pack_jobs.clearRetainingCapacity();
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn loadWideConn(shards: *const Shards, bld: *Builder, sub: u32, kind: []const u8, max_forget: f32) !WideConn {
    var b: [128]u8 = undefined;
    const rl = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), .bf16, &.{3});
    const wl = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), .bf16, &.{3});
    const rt = try shards.get(try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), .bf16, &.{3});
    const rlv = try wt.readBf16x3(shards, rl);
    const wlv = try wt.readBf16x3(shards, wl);
    const rtv = try wt.readBf16x3(shards, rt);
    var ww: [3]f32 = undefined;
    var rts: [3]f32 = undefined;
    for (0..3) |s| {
        ww[s] = wt.roundBf16(2.0 / (1.0 + @exp(-wlv[s])));
        rts[s] = wt.roundBf16(1.0 - max_forget / (1.0 + @exp(rtv[s])));
    }
    return .{
        .read_logit = try bld.rawTensor(rl),
        .write_logit = try bld.rawTensor(wl),
        .ret_logit = try bld.rawTensor(rt),
        .rd = wt.precomputeReadSc(rlv),
        .ww = ww,
        .rt = rts,
    };
}

fn queueDsa(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, h_stage: HostBuffer, c: *const Config, prefix: []const u8, has_indexer: bool, shards: *const Shards, bld: *Builder, rank: u32, world: u32, has_exl3: *bool, dst: *Dsa) !void {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const q_dim = c.attn_heads * c.head_dim;
    const q_loc = q_dim / world;
    const q_off = rank * q_loc;
    const kv_dim = c.kv_heads * c.head_dim;

    dst.* = .{ .qkv_fused = undefined, .ix_wk_bf16 = null, .wo = undefined, .indexer = null };
    const ex = if (world == 1) try exl3_load.tryLoadDsa(gpa, d, stream, c, prefix, shards, bld.owned, h_stage, has_exl3) else exl3_load.PairExl3{};
    if (ex.b) |ew| dst.wo = .{ .exl3 = ew } else {
        const wo = try shards.get(try fmt(&b, "{s}.attention.wo.weight", .{prefix}), .bf16, &.{ H, q_dim });
        try bld.queueLbf11ColSlice(wo, q_off, q_loc, q_dim, &dst.wo);
    }
    if (has_indexer) {
        const qin_w = try shards.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.weight", .{prefix}), .bf16, &.{H});
        const qin_b = try shards.get(try fmt(&b, "{s}.attention.indexer.q_input_norm.bias", .{prefix}), .bf16, &.{H});
        const wqb = try shards.get(try fmt(&b, "{s}.attention.indexer.wq_b.weight", .{prefix}), .bf16, &.{ c.ix_heads * c.ix_dim, H });
        const ix_wk = try shards.get(try fmt(&b, "{s}.attention.indexer.wk.weight", .{prefix}), .bf16, &.{ c.ix_dim, H });
        const kn_w = try shards.get(try fmt(&b, "{s}.attention.indexer.k_norm.weight", .{prefix}), .bf16, &.{c.ix_dim});
        const kn_b = try shards.get(try fmt(&b, "{s}.attention.indexer.k_norm.bias", .{prefix}), .bf16, &.{c.ix_dim});
        const wp = try shards.get(try fmt(&b, "{s}.attention.indexer.weights_proj.weight", .{prefix}), .bf16, &.{ c.ix_heads, H });
        if (ex.a) |ew| {
            dst.qkv_fused = .{ .exl3 = ew };
            dst.ix_wk_bf16 = .{ .bf16 = undefined };
            try bld.queueLbf11(&.{ix_wk}, H, &dst.ix_wk_bf16.?);
        } else {
            const wq = wt.sliceAxis0(try shards.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H }), q_off, q_loc);
            const wk = try shards.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            const wv = try shards.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
            try bld.queueLbf11(&.{ wq, wk, wv, ix_wk }, H, &dst.qkv_fused);
        }
        dst.indexer = .{
            .q_input_norm_w = try bld.rawTensor(qin_w),
            .q_input_norm_b = try bld.rawTensor(qin_b),
            .wq_b = undefined,
            .k_norm_w = try bld.rawTensor(kn_w),
            .k_norm_b = try bld.rawTensor(kn_b),
            .weights_proj = undefined,
        };
        try bld.queueLbf11(&.{wqb}, H, &dst.indexer.?.wq_b);
        try bld.queueLbf11(&.{wp}, H, &dst.indexer.?.weights_proj);
    } else if (ex.a) |ew| {
        dst.qkv_fused = .{ .exl3 = ew };
    } else {
        const wq = wt.sliceAxis0(try shards.get(try fmt(&b, "{s}.attention.wq.weight", .{prefix}), .bf16, &.{ q_dim, H }), q_off, q_loc);
        const wk = try shards.get(try fmt(&b, "{s}.attention.wk.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        const wv = try shards.get(try fmt(&b, "{s}.attention.wv.weight", .{prefix}), .bf16, &.{ kv_dim, H });
        try bld.queueLbf11(&.{ wq, wk, wv }, H, &dst.qkv_fused);
    }
}

fn queueMoe(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, h_stage: HostBuffer, c: *const Config, prefix: []const u8, has_wide: bool, shards: *const Shards, bld: *Builder, rank: u32, world: u32, has_exl3: *bool, dst: *Moe) !void {
    var b: [160]u8 = undefined;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;
    const I_loc = I / world;
    const I_off = rank * I_loc;
    const E = c.experts;

    var srl: ?Ref = null;
    var srd: [3]f32 = .{ 0, 0, 0 };
    if (has_wide) {
        const srl_loc = try shards.get(try fmt(&b, "{s}.shortcut_moe_reader.read_logit", .{prefix}), .bf16, &.{3});
        srd = wt.precomputeReadSc(try wt.readBf16x3(shards, srl_loc));
        srl = try bld.rawTensor(srl_loc);
    }
    const sn = try bld.rawTensor(try shards.get(try fmt(&b, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), .bf16, &.{H}));
    const gate = try shards.get(try fmt(&b, "{s}.gate.weight", .{prefix}), .bf16, &.{ E, H });
    const rb = try bld.rawTensor(try shards.get(try fmt(&b, "{s}.router_biases", .{prefix}), .f32, &.{E}));
    const dp = try shards.get(try fmt(&b, "{s}.routed_expert_down_proj.weight", .{prefix}), .bf16, &.{ L, H });
    const en = try bld.rawTensor(try shards.get(try fmt(&b, "{s}.routed_expert_norm.weight", .{prefix}), .bf16, &.{L}));
    const up = try shards.get(try fmt(&b, "{s}.routed_expert_up_proj.weight", .{prefix}), .bf16, &.{ H, L });
    const ex = if (world == 1) try exl3_load.tryLoadMoe(gpa, d, stream, c, prefix, shards, bld.owned, h_stage, has_exl3) else exl3_load.MoeExl3{};
    var ex_moe = ex.moe;
    errdefer if (ex_moe) |*em| em.slab.free();

    dst.* = .{
        .shortcut_read_logit = srl,
        .shortcut_rd = srd,
        .shortcut_norm = sn,
        .gate_down_fused = undefined,
        .gate = undefined,
        .router_biases = rb,
        .down_proj = undefined,
        .expert_norm = en,
        .up_proj = undefined,
        .shared_w1 = undefined,
        .shared_w2 = undefined,
        .exl3_moe = null,
    };
    try bld.queueLbf11(&.{ gate, dp }, H, &dst.gate_down_fused);
    try bld.queueLbf11(&.{up}, L, &dst.up_proj);
    if (ex.sw1) |ew| dst.shared_w1 = .{ .exl3 = ew } else {
        const sw1 = wt.sliceAxis0(try shards.get(try fmt(&b, "{s}.shared_experts.w1.weight", .{prefix}), .bf16, &.{ I, H }), I_off, I_loc);
        try bld.queueLbf11(&.{sw1}, H, &dst.shared_w1);
    }
    if (ex.sw2) |ew| dst.shared_w2 = .{ .exl3 = ew } else {
        const sw2 = try shards.get(try fmt(&b, "{s}.shared_experts.w2.weight", .{prefix}), .bf16, &.{ H, I });
        try bld.queueLbf11ColSlice(sw2, I_off, I_loc, I, &dst.shared_w2);
    }

    if (ex_moe) |em| {
        dst.exl3_moe = em;
        ex_moe = null;
    } else {
        const w1p_sz: usize = @as(usize, I) * (L / 2);
        const w1s_sz: usize = @as(usize, I) * (L / 32);
        const w2p_sz: usize = @as(usize, L) * (I / 2);
        const w2s_sz: usize = @as(usize, L) * (I / 32);
        const exp_stride: usize = (w1p_sz + w1s_sz + w2p_sz + w2s_sz + 255) & ~@as(usize, 255);
        const e_half: usize = E / 2;
        var experts_lo = try DeviceBuffer.alloc(d, e_half * exp_stride);
        errdefer experts_lo.free();
        var experts_hi = try DeviceBuffer.alloc(d, (@as(usize, E) - e_half) * exp_stride);
        errdefer experts_hi.free();

        const table_sz = @as(usize, E) * @sizeOf(kernels.ExpertPtrs);
        const table_sl = try bld.owned.allocSlice(table_sz);
        var table = DeviceBuffer{ .d = d, .ptr = table_sl.ptr, .len = table_sz, .borrowed = true };
        const host_rows = try gpa.alloc(kernels.ExpertPtrs, E);
        defer gpa.free(host_rows);

        for (0..E) |ei| {
            const e: u32 = @intCast(ei);
            const w1p = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ I, L / 2 });
            const w1s = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ I, L / 32 });
            const w2p = try shards.get(try fmt(&b, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ L, I / 2 });
            const w2s = try shards.get(try fmt(&b, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ L, I / 32 });
            const buf_base = if (ei < e_half) experts_lo.ptr else experts_hi.ptr;
            const local_i = if (ei < e_half) ei else (ei - e_half);
            const base_ptr = buf_base + local_i * exp_stride;
            try bld.rawInto(w1p, base_ptr, buf_base);
            try bld.rawInto(w1s, base_ptr + w1p_sz, buf_base);
            try bld.rawInto(w2p, base_ptr + w1p_sz + w1s_sz, buf_base);
            try bld.rawInto(w2s, base_ptr + w1p_sz + w1s_sz + w2p_sz, buf_base);
            host_rows[ei] = .{ .w1p = base_ptr, .w1s = base_ptr + w1p_sz, .w2p = base_ptr + w1p_sz + w1s_sz, .w2s = base_ptr + w1p_sz + w1s_sz + w2p_sz };
        }
        try table.upload(0, std.mem.sliceAsBytes(host_rows));
        dst.table = table;
        dst.experts_lo = experts_lo;
        dst.experts_hi = experts_hi;
    }
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: Config,
    has_exl3: bool = false,
    rank: u32 = 0,
    world: u32 = 1,
    blocks: []Block,
    ready: usize = 0,
    head: Head = undefined,
    mtp: ?Mtp = null,
    owned: Owned,
    total_vram_bytes: u64 = 0,

    pub fn localGdpHeads(m: *const Model) u32 {
        return m.c.gdp_heads / m.world;
    }
    pub fn localAttnHeads(m: *const Model) u32 {
        return m.c.attn_heads / m.world;
    }
    pub fn localGdpOutDim(m: *const Model) u32 {
        return m.localGdpHeads() * m.c.gdp_v_dim;
    }
    pub fn localGdpQkvgDbDim(m: *const Model) u32 {
        return m.c.gdpQkvgDbDim() / m.world;
    }
    pub fn localDsaQDim(m: *const Model) u32 {
        return m.localAttnHeads() * m.c.head_dim;
    }
    pub fn localDsaQkvDim(m: *const Model) u32 {
        return m.localDsaQDim() + 2 * m.c.kv_heads * m.c.head_dim;
    }
    pub fn localDsaQkvIxDim(m: *const Model) u32 {
        return m.localDsaQkvDim() + m.c.ix_dim;
    }
    pub fn localDenseInter(m: *const Model) u32 {
        return m.c.dense_inter / m.world;
    }
    pub fn localSharedInter(m: *const Model) u32 {
        return m.c.moe_inter / m.world;
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, stream: Stream, k: *const kernels.Kernels, c: Config, shards: *const Shards, opts: LoadOptions) !Model {
        const rank = opts.rank;
        const world = opts.world;
        if (world > 1 and shards.hasExl3()) return error.UnsupportedTpExl3;
        var m = Model{
            .gpa = gpa,
            .c = c,
            .rank = rank,
            .world = world,
            .blocks = try gpa.alloc(Block, c.num_blocks),
            .owned = .{ .gpa = gpa, .d = d },
        };
        errdefer m.deinit();

        var bld = Builder{ .gpa = gpa, .d = d, .owned = &m.owned };
        defer bld.deinit();
        var h_stage = try HostBuffer.alloc(d, 64 * 1024 * 1024);
        defer h_stage.free();
        const cpu_stage = try gpa.alloc(u8, 64 * 1024 * 1024);
        defer gpa.free(cpu_stage);

        const H = c.hidden;
        var b: [160]u8 = undefined;

        for (c.blocks(), 0..) |spec, bi| {
            const ms = spec.mixer_sub;
            const blk = &m.blocks[bi];
            blk.* = .{
                .spec = spec,
                .attn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.attention_norm.weight", .{ms}), .bf16, &.{H})),
                .attn_conn = try loadWideConn(shards, &bld, ms, "attention", c.max_forget),
                .mixer = if (spec.mixer == .gdp) .{ .gdp = undefined } else .{ .dsa = undefined },
                .ffn_norm = null,
                .ffn_conn = null,
                .ffn = switch (spec.ffn) {
                    .none => .{ .none = {} },
                    .dense => .{ .dense = undefined },
                    .moe => .{ .moe = undefined },
                },
            };
            switch (spec.mixer) {
                .gdp => {
                    const qd = c.gdpQDim();
                    const kd = c.gdpKDim();
                    const vd = c.gdpVDim();
                    const od = c.gdpOutDim();
                    const gh = c.gdp_heads;
                    const gb = gh * c.gdp_householder;
                    const wd = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), .bf16, &.{ gh, H }), rank * (gh / world), gh / world);
                    const wb = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), .bf16, &.{ gb, H }), rank * (gb / world), gb / world);
                    const ex = if (world == 1) try exl3_load.tryLoadGdp(gpa, d, stream, &c, ms, shards, bld.owned, h_stage, &m.has_exl3) else exl3_load.PairExl3{};
                    blk.mixer.gdp = .{
                        .qkvg_fused = undefined,
                        .db_bf16 = null,
                        .wo = undefined,
                        .conv_q = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), .bf16, &.{ qd, c.gdp_conv }), rank * (qd / world), qd / world)),
                        .conv_k = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), .bf16, &.{ kd, c.gdp_conv }), rank * (kd / world), kd / world)),
                        .conv_v = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), .bf16, &.{ vd, c.gdp_conv }), rank * (vd / world), vd / world)),
                        .A_log = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), .bf16, &.{gh}), rank * (gh / world), gh / world)),
                        .dt_bias = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), .bf16, &.{gh}), rank * (gh / world), gh / world)),
                        .o_norm = try bld.rawTensor(wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), .bf16, &.{od}), rank * (od / world), od / world)),
                    };
                    if (ex.a) |ew| {
                        blk.mixer.gdp.qkvg_fused = .{ .exl3 = ew };
                        blk.mixer.gdp.db_bf16 = .{ .bf16 = undefined };
                        try bld.queueLbf11(&.{ wd, wb }, H, &blk.mixer.gdp.db_bf16.?);
                    } else {
                        const wq = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), .bf16, &.{ qd, H }), rank * (qd / world), qd / world);
                        const wk = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), .bf16, &.{ kd, H }), rank * (kd / world), kd / world);
                        const wv = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), .bf16, &.{ vd, H }), rank * (vd / world), vd / world);
                        const wg = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), .bf16, &.{ od, H }), rank * (od / world), od / world);
                        try bld.queueLbf11(&.{ wq, wk, wv, wg, wd, wb }, H, &blk.mixer.gdp.qkvg_fused);
                    }
                    if (ex.b) |ew| blk.mixer.gdp.wo = .{ .exl3 = ew } else {
                        const wo = try shards.get(try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), .bf16, &.{ H, od });
                        try bld.queueLbf11ColSlice(wo, rank * (od / world), od / world, od, &blk.mixer.gdp.wo);
                    }
                },
                .dsa => try queueDsa(gpa, d, stream, h_stage, &c, try fmt(&b, "layers.{d}", .{ms}), spec.has_indexer, shards, &bld, rank, world, &m.has_exl3, &blk.mixer.dsa),
            }
            switch (spec.ffn) {
                .none => {},
                .dense => {
                    const fs = spec.ffn_sub;
                    const di_loc = c.dense_inter / world;
                    const di_off = rank * di_loc;
                    blk.ffn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    blk.ffn_conn = try loadWideConn(shards, &bld, fs, "ffn", c.max_forget);
                    const ex = if (world == 1) try exl3_load.tryLoadDenseFfn(gpa, d, stream, &c, fs, shards, bld.owned, h_stage, &m.has_exl3) else exl3_load.PairExl3{};
                    if (ex.a) |ew| blk.ffn.dense.w1 = .{ .exl3 = ew } else {
                        const w1 = wt.sliceAxis0(try shards.get(try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), .bf16, &.{ c.dense_inter, H }), di_off, di_loc);
                        try bld.queueLbf11(&.{w1}, H, &blk.ffn.dense.w1);
                    }
                    if (ex.b) |ew| blk.ffn.dense.w2 = .{ .exl3 = ew } else {
                        const w2 = try shards.get(try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), .bf16, &.{ H, c.dense_inter });
                        try bld.queueLbf11ColSlice(w2, di_off, di_loc, c.dense_inter, &blk.ffn.dense.w2);
                    }
                },
                .moe => {
                    const fs = spec.ffn_sub;
                    blk.ffn_norm = try bld.rawTensor(try shards.get(try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), .bf16, &.{H}));
                    blk.ffn_conn = try loadWideConn(shards, &bld, fs, "ffn", c.max_forget);
                    try queueMoe(gpa, d, stream, h_stage, &c, try fmt(&b, "layers.{d}", .{fs}), true, shards, &bld, rank, world, &m.has_exl3, &blk.ffn.moe);
                },
            }
            m.ready += 1;
        }

        const emb = try shards.get("tok_embeddings.weight", .bf16, &.{ c.vocab, H });
        const frl = try shards.get("wide_residual_readout.read_logit", .bf16, &.{3});
        const frl_sc = wt.precomputeReadSc(try wt.readBf16x3(shards, frl));
        const fnorm = try shards.get("norm.weight", .bf16, &.{H});
        const lmh = try shards.get("output.weight", .bf16, &.{ c.vocab, H });
        const v_half: u32 = c.vocab / 2;
        const shard_v = (world == 2);
        const emb_lo_loc = wt.sliceAxis0(emb, 0, v_half);
        const emb_hi_loc = wt.sliceAxis0(emb, v_half, c.vocab - v_half);
        const lmh_lo_loc = wt.sliceAxis0(lmh, 0, v_half);
        const lmh_hi_loc = wt.sliceAxis0(lmh, v_half, c.vocab - v_half);
        m.head = .{
            .tok_emb_lo = if (!shard_v or rank == 0) try bld.rawTensor(emb_lo_loc) else .{},
            .tok_emb_hi = if (!shard_v or rank == 1) try bld.rawTensor(emb_hi_loc) else .{},
            .vocab_half = v_half,
            .emb_sharded = shard_v,
            .lm_head_sharded = shard_v,
            .vocab_off = if (shard_v and rank == 1) v_half else 0,
            .vocab_local = if (!shard_v) c.vocab else if (rank == 0) v_half else (c.vocab - v_half),
            .read_logit = try bld.rawTensor(frl),
            .read_sc = frl_sc,
            .norm = try bld.rawTensor(fnorm),
            .lm_head_lo = undefined,
            .lm_head_hi = undefined,
        };
        if (!shard_v or rank == 0) try bld.queueLbf11(&.{lmh_lo_loc}, H, &m.head.lm_head_lo);
        if (!shard_v or rank == 1) try bld.queueLbf11(&.{lmh_hi_loc}, H, &m.head.lm_head_hi);

        if (opts.load_mtp and c.mtp != null) {
            m.mtp = .{
                .norm_e = try bld.rawTensor(try shards.get("mtp_norm_e.weight", .bf16, &.{H})),
                .norm_h = try bld.rawTensor(try shards.get("mtp_norm_h.weight", .bf16, &.{H})),
                .linear = undefined,
                .attn_norm = try bld.rawTensor(try shards.get("mtp_layers.0.attention_norm.weight", .bf16, &.{H})),
                .dsa = undefined,
                .ffn_norm = try bld.rawTensor(try shards.get("mtp_layers.0.ffn_norm.weight", .bf16, &.{H})),
                .moe = Moe.empty(),
                .final_norm = try bld.rawTensor(try shards.get("mtp_norm.weight", .bf16, &.{H})),
            };
            const ml = try shards.get("mtp_linear.weight", .bf16, &.{ H, 2 * H });
            try bld.queueLbf11(&.{ml}, 2 * H, &m.mtp.?.linear);
            try queueDsa(gpa, d, stream, h_stage, &c, "mtp_layers.0", true, shards, &bld, rank, world, &m.has_exl3, &m.mtp.?.dsa);
            try queueMoe(gpa, d, stream, h_stage, &c, "mtp_layers.0", false, shards, &bld, rank, world, &m.has_exl3, &m.mtp.?.moe);
        }

        try bld.executeRaw(shards, stream, h_stage, cpu_stage);
        try bld.executeLbf11(shards, k, stream, h_stage, cpu_stage);

        // Slice fused LBF11 gate_down into zero-copy gate and down_proj views for prefill.
        for (m.blocks[0..m.ready]) |*blk| if (blk.ffn == .moe) {
            blk.ffn.moe.gate = blk.ffn.moe.gate_down_fused.sliceRows(0, c.experts);
            blk.ffn.moe.down_proj = blk.ffn.moe.gate_down_fused.sliceRows(c.experts, c.latent);
        };
        if (m.mtp) |*mtp| {
            mtp.moe.gate = mtp.moe.gate_down_fused.sliceRows(0, c.experts);
            mtp.moe.down_proj = mtp.moe.gate_down_fused.sliceRows(c.experts, c.latent);
        }
        if (m.mtp != null or opts.build_shortlist) {
            // Build bit-exact LBF11 64K UTF-8 draft shortlist head + GPU LUT directly from output.weight halves.
            const dv: usize = lbf11_mod.draft_len;
            var d_draft = try DeviceBuffer.alloc(d, dv * H * 2);
            defer d_draft.free();
            var ps = try lbf11_mod.PackStage.init(gpa, d, k, stream, dv * (H >> 8));
            defer ps.deinit();
            const built = if (m.head.lm_head_sharded)
                try ps.buildAscii32kDraftHeadFromShards(io, &m.owned, shards, c.vocab, H, lmh, h_stage, d_draft)
            else
                try ps.buildAscii32kDraftHead(io, &m.owned, shards.dir, c.vocab, m.head.lm_head_lo.lbf11, m.head.lm_head_hi.lbf11, d_draft);
            m.head.draft_lm_head = built.head;
            m.head.draft_lut = built.lut;
        }

        var vram: u64 = m.owned.bytes;
        for (m.blocks[0..m.ready]) |blk| if (blk.ffn == .moe) {
            vram += blk.ffn.moe.expertBytes();
        };
        if (m.mtp) |mtp| vram += mtp.moe.expertBytes();
        m.total_vram_bytes = vram;

        std.log.info("nemochonk_cuda: loaded {s} weights into {d:.2} GiB VRAM ({d} dense slabs)", .{
            if (m.has_exl3) "EXL3 + LBF11" else "LBF11 + MXFP4",
            @as(f64, @floatFromInt(vram)) / @as(f64, 1024 * 1024 * 1024),
            m.owned.bufs.items.len,
        });
        return m;
    }

    pub fn deinit(m: *Model) void {
        if (m.mtp) |*mtp| mtp.moe.freeExperts();
        for (m.blocks[0..m.ready]) |*blk| if (blk.ffn == .moe) blk.ffn.moe.freeExperts();
        m.owned.deinit();
        m.gpa.free(m.blocks);
    }
};
