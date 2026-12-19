//! Single-dispatch batched QSA prep+cache and in-TG 16-part attention for 2..64 streams (0-ULP exact).
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const BatchPlan = @import("attention_plan.zig").BoundedPlan(max_batch_rows);
const generation = @import("metal_attention_source.zig");

pub const max_batch_rows = 8;
pub const prep_batch_name = "qwen4_attn_prep_cache_batch";
pub const attn_p16_name = "qwen4_attn_batch_p16";
pub const attn_h1_name = "qwen4_attn_batch_h1";

pub const PrepBatchStream = extern struct {
    p: u64,
    q: u64,
    kout: u64,
    iq: u64,
    vout: u64,
    iout: u64,
    row0: i32,
    rows: i32,
};

pub const AttnBatchStream = extern struct {
    q: u64,
    kc: u64,
    vc: u64,
    ids: u64,
    out: u64,
    gp: u64,
    rows: i32,
    row0: i32,
    ids_stride: i32,
    pad: i32 = 0,
    nk_sparse: [max_batch_rows]u32,
};

pub fn headGroup(g: qsa.Geometry) usize {
    const r = g.heads / g.kv;
    if (r % 4 == 0) return 4;
    if (r % 3 == 0) return 3;
    if (r % 2 == 0) return 2;
    return 1;
}

pub fn groups(g: qsa.Geometry) usize {
    return g.heads / headGroup(g);
}

const prep_batch_head =
    \\struct Q4PrepBatchStream {
    \\  const device bfloat16_t* p; device bfloat16_t* q; device bfloat16_t* kout;
    \\  device bfloat16_t* iq; device bfloat16_t* vout; device bfloat16_t* iout;
    \\  int row0; int rows;
    \\};
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_prep_cache_batch(
    \\  const constant Q4PrepBatchStream* STREAMS [[buffer(0)]],
    \\  const constant int32_t* POS_ALL [[buffer(1)]],
    \\  const device float* QW [[buffer(2)]],
    \\  const device float* KW [[buffer(3)]],
    \\  const device float* IW [[buffer(4)]],
    \\  const constant float* eps [[buffer(5)]],
    \\  const constant float* LOG2BASE [[buffer(6)]],
    \\  constant uint& N_STREAMS [[buffer(7)]],
    \\  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    \\  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    \\  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    \\  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]])
;

const prep_r_line = "  const int r = int(threadgroup_position_in_grid.z);\n";
const prep_batch_extra =
    \\  const int gr = int(threadgroup_position_in_grid.z);
    \\  uint q4_si = 0u;
    \\  while (q4_si + 1u < N_STREAMS && gr >= STREAMS[q4_si].row0 + STREAMS[q4_si].rows) ++q4_si;
    \\  const constant Q4PrepBatchStream& q4_st = STREAMS[q4_si];
    \\  const int r = gr - q4_st.row0;
    \\  const device bfloat16_t* P = q4_st.p;
    \\  const constant int32_t* POS = POS_ALL + q4_st.row0;
    \\  device bfloat16_t* Q = q4_st.q;
    \\  device bfloat16_t* Kout = q4_st.kout;
    \\  device bfloat16_t* IQ = q4_st.iq;
    \\  device bfloat16_t* Vout = q4_st.vout;
    \\  device bfloat16_t* Iout = q4_st.iout;
    \\  if (head >= NQ + NKV + NI) {
    \\    const int ex = head - (NQ + NKV + NI);
    \\    if (ex < NKV) Vout[(size_t(r) * NKV + ex) * HD + d] = P[size_t(r) * PW + (2 * NQ + NKV + ex) * HD + d];
    \\    else for (int i = d; i < IHD; i += HD) Iout[size_t(r) * IHD + i] = P[size_t(r) * PW + 2 * (NQ + NKV) * HD + NI * IHD + i];
    \\    return;
    \\  }
    \\
;

/// Builds the standalone Metal source for batched QSA prep+cache and 16-part in-TG attention.
pub fn source(a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, g);
}

pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    const edit = sources.geometry;
    const generated = try generation.sourceWith(sources, a, g);
    defer a.free(generated);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const rotary = try edit.function(generated, "inline TF_RotaryScalar tf_rotary_scalar(");
    const prep_fn = try edit.function(generated, "void qwen4_attn_prep(");
    const open = std.mem.indexOfScalar(u8, prep_fn, '{') orelse return error.Qwen4AttentionBatchSource;
    const body = try edit.once(mem, prep_fn[open..], prep_r_line, prep_batch_extra);
    const defs = try std.fmt.allocPrint(mem,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\typedef bfloat bfloat16_t;
        \\struct TF_RotaryScalar {{ float frequency, angle, cosine, sine, co, si; }};
        \\#define Q4_BATCH_H {d}
        \\#define Q4_BATCH_KVH {d}
        \\#define Q4_BATCH_HG {d}
        \\
    , .{ g.heads, g.kv, headGroup(g) });
    return std.mem.concat(a, u8, &.{
        defs,
        rotary,
        "\n",
        prep_batch_head,
        "\n",
        body,
        "\n",
        @embedFile("../../../kernels/metal/qwen4/qsa_batch.metal"),
        "\n",
    });
}

/// Dispatches 2..64 non-vision QSA streams (1..8 rows each, <=128 total rows) stage-by-stage.
pub fn encodeBatch(
    comptime M: type,
    comptime Attention: type,
    comptime Scratch: type,
    g: anytype,
    scratch: *Scratch,
    w: anytype,
    segments: anytype,
    layer: usize,
    x: anytype,
    y: anytype,
) !bool {
    if (comptime !(@hasDecl(M.ComputeEncoder, "useResources") and @hasField(M.Buffer, "id"))) return false;
    const B = segments.len;
    if (B < 2 or B > 64 or g.trace != null) return false;
    const k = &(g.attention orelse return false);
    const prep_batch = k.prep_cache_batch orelse return false;
    const attn_p16 = k.batch_p16 orelse return false;
    const attn_h1 = k.batch_h1 orelse return false;
    const geo = k.geometry;
    if (x.width != geo.projectionWidth() or y.width != geo.heads * 256) return false;
    const session = g.backend.commands orelse return false;
    if (session.queue.deviceId() != k.device.id) return false;

    const Item = struct {
        p: qsa.Call,
        plan: BatchPlan,
        z: @import("metal_attention.zig").Sizes,
        v: [18]Attention.View,
        y_view: Attention.View,
        st_addr: u64,
        blocks: usize,
        sparse_any: bool,
    };
    var items: [64]Item = undefined;
    const mark = scratch.used;
    defer scratch.rewind(mark) catch unreachable;

    const qn_v: Attention.View = .{ .buffer = w.qn.buffer, .len = w.qn.buffer.length() };
    const kn_v: Attention.View = .{ .buffer = w.kn.buffer, .len = w.kn.buffer.length() };
    const iqn_v: Attention.View = .{ .buffer = w.iqn.buffer, .len = w.iqn.buffer.length() };
    const ikn_v: Attention.View = .{ .buffer = w.ikn.buffer, .len = w.ikn.buffer.length() };
    const rope_v: Attention.View = .{ .buffer = g.rope.?, .len = g.rope.?.length() };
    var any_pool = false;
    var any_sparse = false;
    var row_off: usize = 0;
    for (segments, 0..) |seg, b| {
        const rows = seg.tokens.len;
        if (rows == 0 or rows > max_batch_rows or row_off + rows > 128) return false;
        const st = seg.state;
        if (comptime @hasField(@TypeOf(st.*), "vision")) {
            if (st.vision != null) return false;
        }
        const p: qsa.Call = .{ .rows = rows, .start = st.base_pos, .capacity = st.layout.capacity, .eps = g.c.eps };
        const plan = BatchPlan.init(geo, p) catch return false;
        const z = @import("metal_attention.zig").sizes(geo, p) catch return false;
        const l = st.layout.layers[layer];
        const xb = try x.subRows(row_off, rows);
        const yb = try y.subRows(row_off, rows);
        row_off += rows;
        var v: [18]Attention.View = undefined;
        v[0] = .{ .buffer = xb.buffer, .offset = xb.offset, .len = try xb.bytes() };
        v[1] = qn_v;
        v[2] = kn_v;
        v[3] = iqn_v;
        v[4] = ikn_v;
        v[5] = rope_v;
        const kkv = try st.kv(l.key);
        const vkv = try st.kv(l.value);
        const ikv = try st.kv(l.index);
        const pkv = try st.kv(l.pooled);
        v[8] = .{ .buffer = kkv.buffer, .offset = kkv.offset, .len = kkv.len };
        v[9] = .{ .buffer = vkv.buffer, .offset = vkv.offset, .len = vkv.len };
        v[11] = .{ .buffer = ikv.buffer, .offset = ikv.offset, .len = ikv.len };
        v[12] = .{ .buffer = pkv.buffer, .offset = pkv.offset, .len = pkv.len };
        var sparse_any = false;
        for (0..rows) |r| if (plan.sparse[r] != 0) {
            sparse_any = true;
        };
        for ([_]usize{ 6, 10 }) |idx| {
            const buf = scratch.take(1, (z.bytes[idx] + 3) / 4, .f32) catch return false;
            v[idx] = .{ .buffer = buf.buffer, .offset = buf.offset, .len = try buf.bytes() };
        }
        if (sparse_any) {
            for ([_]usize{ 13, 14 }) |idx| {
                const buf = scratch.take(1, (z.bytes[idx] + 3) / 4, .f32) catch return false;
                v[idx] = .{ .buffer = buf.buffer, .offset = buf.offset, .len = try buf.bytes() };
            }
        } else {
            v[13] = v[6];
            v[14] = v[6];
        }
        v[7] = v[6];
        v[15] = v[6];
        v[16] = v[6];
        v[17] = v[6];
        if (plan.pool_count > 0) any_pool = true;
        if (sparse_any) any_sparse = true;
        const filled: usize = @intCast(@max(1, std.mem.max(i32, plan.complete[0..rows])));
        items[b] = .{
            .p = p,
            .plan = plan,
            .z = z,
            .v = v,
            .y_view = .{ .buffer = yb.buffer, .offset = yb.offset, .len = try yb.bytes() },
            .st_addr = st.buffer.gpuAddress(),
            .blocks = @min(filled, z.score_stride),
            .sparse_any = sparse_any,
        };
    }

    const e = try session.encoder();
    const kv_row = geo.kv * 256 * 2;
    const x_addr = x.buffer.gpuAddress();
    const y_addr = y.buffer.gpuAddress();
    const sc_addr = scratch.buffer.gpuAddress();
    {
        var res_ids: [67]M.objc.Id = undefined;
        var n_ids: usize = 0;
        res_ids[n_ids] = x.buffer.id;
        n_ids += 1;
        if (y.buffer.id != x.buffer.id) {
            res_ids[n_ids] = y.buffer.id;
            n_ids += 1;
        }
        if (scratch.buffer.id != x.buffer.id and scratch.buffer.id != y.buffer.id) {
            res_ids[n_ids] = scratch.buffer.id;
            n_ids += 1;
        }
        for (segments) |seg| {
            res_ids[n_ids] = seg.state.buffer.id;
            n_ids += 1;
        }
        if (comptime @hasDecl(@TypeOf(session.*), "declareResources")) {
            session.declareResources(e, res_ids[0..n_ids], M.ResourceUsage.read | M.ResourceUsage.write);
        } else {
            e.useResources(res_ids[0..n_ids], M.ResourceUsage.read | M.ResourceUsage.write);
        }
    }
    // Stage 1: single-dispatch batched prep+cache across all streams.
    {
        var pstreams: [64]PrepBatchStream = undefined;
        var pos_all: [128]i32 = undefined;
        var rcur: i32 = 0;
        for (items[0..B], 0..) |*it, b| {
            const v = it.v;
            pstreams[b] = .{
                .p = x_addr + v[0].offset,
                .q = sc_addr + v[6].offset,
                .kout = it.st_addr + v[8].offset + it.p.start * kv_row,
                .iq = sc_addr + v[10].offset,
                .vout = it.st_addr + v[9].offset + it.p.start * kv_row,
                .iout = it.st_addr + v[11].offset + it.p.start * geo.index_dim * 2,
                .row0 = rcur,
                .rows = @intCast(it.p.rows),
            };
            @memcpy(pos_all[@intCast(rcur)..][0..it.p.rows], it.plan.positions[0..it.p.rows]);
            rcur += @intCast(it.p.rows);
        }
        const n_b: u32 = @intCast(B);
        const v0 = items[0].v;
        e.setPipeline(prep_batch);
        e.setBytes(std.mem.sliceAsBytes(pstreams[0..B]), 0);
        e.setBytes(std.mem.sliceAsBytes(pos_all[0..row_off]), 1);
        for ([_]usize{ 1, 2, 3, 5 }, [_]usize{ 2, 3, 4, 6 }) |vi, bi| e.setBuffer(v0[vi].buffer, v0[vi].offset, bi);
        e.setBytes(std.mem.asBytes(&items[0].p.eps), 5);
        e.setBytes(std.mem.asBytes(&n_b), 7);
        e.dispatchGroups(M.Size.of(1, geo.heads + geo.kv + geo.index_heads + geo.kv + 1, row_off), M.Size.of(256, 1, 1));
        e.barrier();
    }

    // Stage 2: index block pooling for streams that completed a block.
    if (any_pool) {
        e.setPipeline(k.pipes[1]);
        for (items[0..B]) |*it| {
            if (it.plan.pool_count == 0) continue;
            const v = it.v;
            const first: i32 = @intCast(it.plan.first_pool);
            e.setBuffer(v[11].buffer, v[11].offset, 0);
            e.setBytes(std.mem.asBytes(&first), 1);
            e.setBuffer(v[4].buffer, v[4].offset, 2);
            e.setBytes(std.mem.asBytes(&it.p.eps), 3);
            e.setBuffer(v[5].buffer, v[5].offset, 4);
            e.setBuffer(v[12].buffer, v[12].offset + it.plan.first_pool * geo.index_dim * 2, 5);
            e.dispatchGroups(M.Size.of(1, it.plan.pool_count, 1), M.Size.of(128, 1, 1));
        }
        e.barrier();
    }

    // Stage 3: sparse index scores + top-k selection for streams past the dense window.
    if (any_sparse) {
        e.setPipeline(k.pipes[2]);
        for (items[0..B]) |*it| {
            if (!it.sparse_any) continue;
            const v = it.v;
            const nrows = [_]i32{@intCast(it.p.rows)};
            const stride = [_]i32{@intCast(it.z.score_stride)};
            e.setBuffer(v[10].buffer, v[10].offset, 0);
            e.setBytes(std.mem.sliceAsBytes(&nrows), 1);
            e.setBuffer(v[12].buffer, v[12].offset, 2);
            e.setBytes(std.mem.sliceAsBytes(&stride), 3);
            e.setBytes(std.mem.sliceAsBytes(it.plan.complete[0..it.p.rows]), 4);
            e.setBuffer(v[13].buffer, v[13].offset, 5);
            e.dispatchGroups(M.Size.of((it.blocks + 7) / 8, (it.p.rows + 7) / 8, 1), M.Size.of(256, 1, 1));
        }
        e.barrier();
        e.setPipeline(k.pipes[3]);
        for (items[0..B]) |*it| {
            if (!it.sparse_any) continue;
            const v = it.v;
            const shape = [_]i32{ @intCast(it.p.rows), @intCast(it.z.score_stride) };
            e.setBuffer(v[13].buffer, v[13].offset, 0);
            e.setBytes(std.mem.sliceAsBytes(&shape), 1);
            e.setBytes(std.mem.sliceAsBytes(it.plan.complete[0..it.p.rows]), 2);
            e.setBytes(std.mem.sliceAsBytes(it.plan.ends[0..it.p.rows]), 3);
            e.setBuffer(v[14].buffer, v[14].offset, 4);
            e.dispatchGroups(M.Size.of(it.p.rows, 1, 1), M.Size.of(1024, 1, 1));
        }
        e.barrier();
    }

    // Stage 4: single-dispatch in-TG 16-part batched QSA + output gate (chunked <=32 streams per dispatch).
    const ids_cap: i32 = @intCast(try geo.ids());
    const scale: f32 = 0.0625;
    const gate_cfg = [_]i32{ @intCast(geo.projectionWidth()), 1, @intFromBool(g.rounding == .hf), 0 };
    const use_h1 = row_off < 16;
    var s0: usize = 0;
    while (s0 < B) : (s0 += 32) {
        const sn = @min(@as(usize, 32), B - s0);
        var bstreams: [32]AttnBatchStream = undefined;
        var rcur: i32 = 0;
        for (items[s0 .. s0 + sn], 0..) |*it, b| {
            const v = it.v;
            var nks: [max_batch_rows]u32 = @splat(0);
            for (0..it.p.rows) |r| {
                const nk_u: u32 = @intCast(it.plan.keys[r]);
                const sp_bit: u32 = if (it.plan.sparse[r] != 0) (@as(u32, 1) << 31) else 0;
                nks[r] = nk_u | sp_bit;
            }
            bstreams[b] = .{
                .q = sc_addr + v[6].offset,
                .kc = it.st_addr + v[8].offset,
                .vc = it.st_addr + v[9].offset,
                .ids = sc_addr + v[14].offset,
                .out = y_addr + it.y_view.offset,
                .gp = x_addr + v[0].offset,
                .rows = @intCast(it.p.rows),
                .row0 = rcur,
                .ids_stride = ids_cap,
                .nk_sparse = nks,
            };
            rcur += @intCast(it.p.rows);
        }
        const n_b: u32 = @intCast(sn);
        e.setPipeline(if (use_h1) attn_h1 else attn_p16);
        e.setBytes(std.mem.sliceAsBytes(bstreams[0..sn]), 0);
        e.setBytes(std.mem.asBytes(&n_b), 1);
        e.setBytes(std.mem.asBytes(&scale), 2);
        e.setBytes(std.mem.sliceAsBytes(&gate_cfg), 3);
        e.dispatchGroups(M.Size.of(if (use_h1) geo.heads else groups(geo), @intCast(rcur), 1), M.Size.of(256, 1, 1));
    }
    e.barrier();
    return true;
}
