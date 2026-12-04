//! DFlash2 Fast Hold decode pipelines and encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
const state = @import("state.zig");
const df2_plan = @import("../dflash2_plan.zig");
pub const Q4Mat = struct { w: mtl.Buffer, sb: mtl.Buffer, n: u32, k: u32, sk: u32 };
const fuse_plan = @import("../dflash2_fuse_plan.zig");

const Ref = state.Ref;

const PrepArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos0: u32,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ring: u32,
    eps: f32,
    theta: f32,
};

const DvecArgs = extern struct {
    rows: u32,
    pos0: u32,
    heads: u32,
    groups: u32,
    blocks: u32,
    first: u32,
    hi: u32,
    window: u32,
    ring: u32,
    scale: f32,
    from: u32,
};

pub const DvecXsumArgs = extern struct {
    rows: u32,
    pos0: u32,
    heads: u32,
    groups: u32,
    blocks: u32,
    first: u32,
    hi: u32,
    window: u32,
    ring: u32,
    scale: f32,
    from: u32,
    xs_stride: u32,
    xs_row0: u32,
    pad: u32 = 0,
};

pub const DvecBatchXsumArgs = extern struct {
    rows: u32,
    heads: u32,
    groups: u32,
    max_blocks: u32,
    window: u32,
    ring: u32,
    n_blocks: u32,
    scale: f32,
    xs_stride: u32,
    pad: u32 = 0,
};

const q4_names = [_][:0]const u8{
    "tf_df2_q4_sk4_r8_4kb",
    "tf_df2_q4_sk8_r8_4kb",
    "tf_df2_q4_head_r8",
    "tf_df2_q4_sk4_pf_r16",
    "tf_df2_q4_sk4_pf_r32",
    "tf_df2_q4_sk4_pf_r64",
    "tf_df2_q4_sk8_8kb_pf_r16",
    "tf_df2_q4_sk8_8kb_pf_r32",
    "tf_df2_q4_sk8_8kb_pf_r64",
    "tf_df2_q4_head_pf_r16",
    "tf_df2_q4_head_pf_r32",
    "tf_df2_q4_head_pf_r64",
};

const Q4Fast = enum {
    sk4_r8_4kb,
    sk8_r8_4kb,
    head_r8,
    sk4_pf_r16,
    sk4_pf_r32,
    sk4_pf_r64,
    sk8_8kb_pf_r16,
    sk8_8kb_pf_r32,
    sk8_8kb_pf_r64,
    head_pf_r16,
    head_pf_r32,
    head_pf_r64,
};

const attn_names = [_][:0]const u8{
    "df_prep_fast",
    "df_prep_batch_fast",
    "df_draft_direct1_xsum",
    "df_draft_direct1_batch_xsum",
    "df_draft_vec_r2",
    "df_draft_vec_batch_r2",
};

const AttnFast = enum {
    prep_fast,
    prep_batch_fast,
    draft_direct1_xsum,
    draft_direct1_batch_xsum,
    draft_vec_r2,
    draft_vec_batch_r2,
};

pub const LinearChoice = struct {
    kind: Q4Fast,
    grid_x: u32,
    grid_y: u32,
    threads: u32,
};

pub const HeadChoice = struct {
    kind: Q4Fast,
    grid_x: u32,
    grid_y: u32,
    threads: u32,
};

/// Chooses the software-prefetched fast Q4 linear kernel for `rows <= 64`.
pub fn selectLinear(n: u32, sk: u32, rows: u32) ?LinearChoice {
    if (rows == 0 or rows > fuse_plan.max_batch_rows or n == 0 or n % fuse_plan.tile_cols != 0) return null;
    const tiles = n / fuse_plan.tile_cols;
    if (sk == 4) {
        if (rows <= 8) return .{ .kind = .sk4_r8_4kb, .grid_x = tiles, .grid_y = 1, .threads = 128 };
        if (rows <= 16) return .{ .kind = .sk4_pf_r16, .grid_x = tiles, .grid_y = 1, .threads = 128 };
        if (rows <= 32 or n < 4096) return .{ .kind = .sk4_pf_r32, .grid_x = tiles, .grid_y = (rows + 31) / 32, .threads = 128 };
        return .{ .kind = .sk4_pf_r64, .grid_x = tiles, .grid_y = 1, .threads = 128 };
    }
    if (sk == 8) {
        if (rows <= 8) return .{ .kind = .sk8_r8_4kb, .grid_x = tiles, .grid_y = 1, .threads = 256 };
        if (rows <= 16) return .{ .kind = .sk8_8kb_pf_r16, .grid_x = tiles, .grid_y = 1, .threads = 256 };
        if (rows <= 32) return .{ .kind = .sk8_8kb_pf_r32, .grid_x = tiles, .grid_y = 1, .threads = 256 };
        return .{ .kind = .sk8_8kb_pf_r64, .grid_x = tiles, .grid_y = 1, .threads = 256 };
    }
    return null;
}

/// Chooses the software-prefetched zero-TG Q4 draft head kernel for `rows <= 64`.
pub fn selectHead(n_pad: u32, rows: u32) ?HeadChoice {
    if (rows == 0 or rows > fuse_plan.max_batch_rows or n_pad == 0 or n_pad % fuse_plan.tile_cols != 0) return null;
    const tiles = n_pad / fuse_plan.tile_cols;
    const groups = (tiles + fuse_plan.head_nsg - 1) / fuse_plan.head_nsg;
    if (rows <= 8) return .{ .kind = .head_r8, .grid_x = groups, .grid_y = 1, .threads = 128 };
    if (rows <= 16) return .{ .kind = .head_pf_r16, .grid_x = groups, .grid_y = 1, .threads = 128 };
    if (rows <= 32) return .{ .kind = .head_pf_r32, .grid_x = groups, .grid_y = 1, .threads = 128 };
    return .{ .kind = .head_pf_r64, .grid_x = groups, .grid_y = 1, .threads = 128 };
}

pub const State = struct {
    attn_pipes: [attn_names.len]mtl.Pipeline,
    q4_pipes: ?[q4_names.len]mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !State {
        const alib = try mtl.Library.fromSource(
            device,
            sources.dflash2_attn_fast,
            .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise },
        );
        defer alib.deinit();
        var attn_pipes: [attn_names.len]mtl.Pipeline = undefined;
        var amade: usize = 0;
        errdefer for (attn_pipes[0..amade]) |p| p.deinit();
        for (attn_names, 0..) |name, i| {
            attn_pipes[i] = try mtl.Pipeline.init(device, alib, name, false);
            amade += 1;
        }
        var q4_pipes: ?[q4_names.len]mtl.Pipeline = null;
        errdefer if (q4_pipes) |qps| for (qps) |p| p.deinit();
        if (device.tensorUnits()) {
            const qlib = try mtl.Library.fromSource(device, sources.dflash2_q4_fast, mtl.CompileOptions.mlx());
            defer qlib.deinit();
            var qps: [q4_names.len]mtl.Pipeline = undefined;
            var qmade: usize = 0;
            errdefer for (qps[0..qmade]) |p| p.deinit();
            for (q4_names, 0..) |name, i| {
                qps[i] = try mtl.Pipeline.init(device, qlib, name, false);
                qmade += 1;
            }
            q4_pipes = qps;
        }
        return .{ .attn_pipes = attn_pipes, .q4_pipes = q4_pipes };
    }

    pub fn deinit(s: *State) void {
        if (s.q4_pipes) |qps| for (qps) |p| p.deinit();
        for (s.attn_pipes) |p| p.deinit();
    }

    fn ap(s: *const State, k: AttnFast) mtl.Pipeline {
        return s.attn_pipes[@backingInt(k)];
    }

    fn qp(s: *const State, k: Q4Fast) mtl.Pipeline {
        return s.q4_pipes.?[@backingInt(k)];
    }

    pub fn encodeQ4Linear(s: *const State, e: mtl.ComputeEncoder, mat: Q4Mat, x: Ref, xs_buf: mtl.Buffer, y: Ref, rows: u32) bool {
        if (s.q4_pipes == null) return false;
        const ch = selectLinear(mat.n, mat.sk, rows) orelse return false;
        e.setPipeline(s.qp(ch.kind));
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(mat.w, 0, 1);
        e.setBuffer(mat.sb, 0, 2);
        e.setBuffer(xs_buf, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(fuse_plan.Q4WideArgs{
            .rows = rows,
            .stride = fuse_plan.xsStride(rows),
            .n = mat.n,
            .k = mat.k,
            .kg = mat.k / fuse_plan.group_size,
        }, 5);
        e.dispatchGroups(mtl.Size.of(ch.grid_x, ch.grid_y, 1), mtl.Size.of(ch.threads, 1, 1));
        return true;
    }

    pub fn encodeQ4Head(s: *const State, e: mtl.ComputeEncoder, mat: Q4Mat, x: Ref, xs_buf: mtl.Buffer, y: Ref, rows: u32) bool {
        if (s.q4_pipes == null) return false;
        const ch = selectHead(mat.n, rows) orelse return false;
        e.setPipeline(s.qp(ch.kind));
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(mat.w, 0, 1);
        e.setBuffer(mat.sb, 0, 2);
        e.setBuffer(xs_buf, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(fuse_plan.Q4WideArgs{
            .rows = rows,
            .stride = fuse_plan.xsStride(rows),
            .n = mat.n,
            .k = mat.k,
            .kg = mat.k / fuse_plan.group_size,
        }, 5);
        e.dispatchGroups(mtl.Size.of(ch.grid_x, ch.grid_y, 1), mtl.Size.of(ch.threads, 1, 1));
        return true;
    }

    /// Single-block fast attention: 2x-fewer-SFU prep + 1-block direct1+xsum or R=2 KV-shared partials + merge_xsum.
    pub fn attendFast(
        s: *const State,
        d: anytype,
        e: mtl.ComputeEncoder,
        k: anytype,
        i: usize,
        row: usize,
        merge_pipe: mtl.Pipeline,
        xs_buf: mtl.Buffer,
        xs_stride: u32,
    ) void {
        const c = &d.config;
        const l = k.lane;
        const L = &d.w.layers[i];
        const n: usize = c.block;
        const qw: usize = c.heads * 128;
        const kvw: usize = c.kv_heads * 128;
        const lo = @max((k.anchor + 1) -| c.window, l.from);
        const hi = k.anchor + n;
        const first = lo / 128;
        const blocks = (hi - 1) / 128 - first + 1;
        const q_off = row * qw * 2;
        e.setPipeline(s.ap(.prep_fast));
        e.setBuffer(d.scratchBuf("qkv"), row * (qw + 2 * kvw) * 2, 0);
        e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 1);
        e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
        e.setValue(PrepArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .pos0 = @intCast(k.anchor),
            .stride = @intCast(qw + 2 * kvw),
            .q_off = 0,
            .k_off = @intCast(qw),
            .v_off = @intCast(qw + kvw),
            .ring = c.ring(),
            .eps = c.eps,
            .theta = c.theta,
        }, 3);
        e.setBuffer(d.scratchBuf("q"), q_off, 4);
        e.setBuffer(l.k[i], 0, 5);
        e.setBuffer(l.v[i], 0, 6);
        e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        if (blocks == 1) {
            e.setPipeline(s.ap(.draft_direct1_xsum));
            e.setBuffer(d.scratchBuf("q"), q_off, 0);
            e.setBuffer(l.k[i], 0, 1);
            e.setBuffer(l.v[i], 0, 2);
            e.setValue(DvecXsumArgs{
                .rows = @intCast(n),
                .pos0 = @intCast(k.anchor),
                .heads = c.heads,
                .groups = c.kv_heads,
                .blocks = 1,
                .first = @intCast(first),
                .hi = @intCast(hi),
                .window = c.window,
                .ring = c.ring(),
                .scale = 1.0 / @sqrt(128.0),
                .from = if (d.from_clamp) @intCast(l.from) else 0,
                .xs_stride = xs_stride,
                .xs_row0 = @intCast(row),
            }, 3);
            e.setBuffer(d.scratchBuf("attn"), q_off, 4);
            e.setBuffer(xs_buf, 0, 5);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, n, 1), mtl.Size.of(32, c.heads / c.kv_heads, 1));
            return;
        }
        e.setPipeline(s.ap(.draft_vec_r2));
        e.setBuffer(d.scratchBuf("q"), q_off, 0);
        e.setBuffer(l.k[i], 0, 1);
        e.setBuffer(l.v[i], 0, 2);
        e.setValue(DvecArgs{
            .rows = @intCast(n),
            .pos0 = @intCast(k.anchor),
            .heads = c.heads,
            .groups = c.kv_heads,
            .blocks = @intCast(blocks),
            .first = @intCast(first),
            .hi = @intCast(hi),
            .window = c.window,
            .ring = c.ring(),
            .scale = 1.0 / @sqrt(128.0),
            .from = if (d.from_clamp) @intCast(l.from) else 0,
        }, 3);
        e.setBuffer(d.scratchBuf("pm"), 0, 4);
        e.setBuffer(d.scratchBuf("pl"), 0, 5);
        e.setBuffer(d.scratchBuf("po"), 0, 6);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, (n + 1) / 2, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        e.barrier();
        e.setPipeline(merge_pipe);
        e.setBuffer(d.scratchBuf("pm"), 0, 0);
        e.setBuffer(d.scratchBuf("pl"), 0, 1);
        e.setBuffer(d.scratchBuf("po"), 0, 2);
        e.setValue(fuse_plan.MvecXsumArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .topk = @intCast(blocks),
            .xs_stride = xs_stride,
            .xs_row0 = @intCast(row),
        }, 3);
        e.setBuffer(d.scratchBuf("attn"), q_off, 4);
        e.setBuffer(xs_buf, 0, 5);
        e.dispatchGroups(mtl.Size.of(c.heads, n, 1), mtl.Size.of(32, 1, 1));
    }

    /// Batched multi-stream fast attention: prep_batch_fast + direct1_batch_xsum (when max_blocks==1) or R=2 + merge.
    pub fn attendBatchFast(
        s: *const State,
        d: anytype,
        e: mtl.ComputeEncoder,
        blocks: anytype,
        i: usize,
        merge_pipe: mtl.Pipeline,
        xs_buf: mtl.Buffer,
        xs_stride: u32,
    ) void {
        const c = &d.config;
        const L = &d.w.layers[i];
        const n: usize = c.block;
        const qw: usize = c.heads * 128;
        const kvw: usize = c.kv_heads * 128;
        var descs: [8]df2_plan.BlkDesc = undefined;
        var ids: [16]mtl.objc.Id = undefined;
        var max_blocks: u32 = 1;
        for (blocks, 0..) |k, bi| {
            const l = k.lane;
            const desc = df2_plan.blkDesc(l.k[i].gpuAddress(), l.v[i].gpuAddress(), k.anchor, l.from, n, c.window, d.from_clamp, bi * n);
            descs[bi] = desc;
            if (desc.blocks > max_blocks) max_blocks = desc.blocks;
            ids[bi * 2] = l.k[i].id;
            ids[bi * 2 + 1] = l.v[i].id;
        }
        const desc_bytes = std.mem.sliceAsBytes(descs[0..blocks.len]);
        e.useResources(ids[0 .. blocks.len * 2], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.setPipeline(s.ap(.prep_batch_fast));
        e.setBuffer(d.scratchBuf("qkv"), 0, 0);
        e.setBuffer(L.q_norm.buffer, L.q_norm.offset, 1);
        e.setBuffer(L.k_norm.buffer, L.k_norm.offset, 2);
        e.setValue(df2_plan.PrepBatchArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .stride = @intCast(qw + 2 * kvw),
            .q_off = 0,
            .k_off = @intCast(qw),
            .v_off = @intCast(qw + kvw),
            .ring = c.ring(),
            .n_blocks = @intCast(blocks.len),
            .eps = c.eps,
            .theta = c.theta,
        }, 3);
        e.setBytes(desc_bytes, 4);
        e.setBuffer(d.scratchBuf("q"), 0, 5);
        e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, n, blocks.len), mtl.Size.of(32, 1, 1));
        e.barrier();
        if (max_blocks == 1) {
            e.setPipeline(s.ap(.draft_direct1_batch_xsum));
            e.setBuffer(d.scratchBuf("q"), 0, 0);
            e.setValue(DvecBatchXsumArgs{
                .rows = @intCast(n),
                .heads = c.heads,
                .groups = c.kv_heads,
                .max_blocks = 1,
                .window = c.window,
                .ring = c.ring(),
                .n_blocks = @intCast(blocks.len),
                .scale = 1.0 / @sqrt(128.0),
                .xs_stride = xs_stride,
            }, 1);
            e.setBytes(desc_bytes, 2);
            e.setBuffer(d.scratchBuf("attn"), 0, 3);
            e.setBuffer(xs_buf, 0, 4);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, n, blocks.len), mtl.Size.of(32, c.heads / c.kv_heads, 1));
            return;
        }
        e.setPipeline(s.ap(.draft_vec_batch_r2));
        e.setBuffer(d.scratchBuf("q"), 0, 0);
        e.setValue(df2_plan.DvecBatchArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .groups = c.kv_heads,
            .max_blocks = max_blocks,
            .window = c.window,
            .ring = c.ring(),
            .n_blocks = @intCast(blocks.len),
            .scale = 1.0 / @sqrt(128.0),
        }, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(d.scratchBuf("pm"), 0, 3);
        e.setBuffer(d.scratchBuf("pl"), 0, 4);
        e.setBuffer(d.scratchBuf("po"), 0, 5);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, (n + 1) / 2, @as(usize, max_blocks) * blocks.len), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        e.barrier();
        e.setPipeline(merge_pipe);
        e.setBuffer(d.scratchBuf("pm"), 0, 0);
        e.setBuffer(d.scratchBuf("pl"), 0, 1);
        e.setBuffer(d.scratchBuf("po"), 0, 2);
        e.setValue(fuse_plan.MvecBatchXsumArgs{
            .rows = @intCast(n),
            .heads = c.heads,
            .max_blocks = max_blocks,
            .n_blocks = @intCast(blocks.len),
            .xs_stride = xs_stride,
        }, 3);
        e.setBytes(desc_bytes, 4);
        e.setBuffer(d.scratchBuf("attn"), 0, 5);
        e.setBuffer(xs_buf, 0, 6);
        e.dispatchGroups(mtl.Size.of(c.heads, n, blocks.len), mtl.Size.of(32, 1, 1));
    }
};

comptime {
    if (@sizeOf(PrepArgs) != 44) @compileError("PrepArgs ABI mismatch");
    if (@sizeOf(DvecArgs) != 44) @compileError("DvecArgs ABI mismatch");
    if (@sizeOf(DvecXsumArgs) != 56) @compileError("DvecXsumArgs ABI mismatch");
    if (@sizeOf(DvecBatchXsumArgs) != 40) @compileError("DvecBatchXsumArgs ABI mismatch");
}
