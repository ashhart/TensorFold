//! Scratch buffers and per-round metadata for Muse Glimmer 1.5 forward passes.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const kernels = @import("kernels.zig");
const tree = @import("dflash2_tree.zig");
const tree_k = @import("tree_kernels.zig");
const State = @import("state.zig").State;

pub const max_splits: u32 = 16;
pub const logits_rows_max: u32 = 128; // up to 8 concurrent lanes * 16-row DFlash-2 verify window
/// Disjoint 1-row staging slot at index `logits_rows_max` for single-row GPU draw (`firstMasked` / `draw`).
pub const draw_staging_row: u32 = logits_rows_max;
pub const logits_rows_alloc: u32 = logits_rows_max + 1;

pub const Segment = struct {
    slot: u32,
    rows: u32,
};

pub const Scratch = struct {
    max_rows: u32,
    logits_stride: u32,
    rows: u32 = 0,
    max_pos: u32 = 0,
    single_slot: bool = true,
    seg_count: u32 = 0,
    segs: [8]Segment = @splat(.{ .slot = 0, .rows = 0 }),
    is_tree: bool = false,
    base_pos: u32 = 0,
    ids: mtl.Buffer,
    mrows: mtl.Buffer,
    tree_meta: mtl.Buffer,
    h: mtl.Buffer,
    x: mtl.Buffer,
    q: mtl.Buffer,
    k: mtl.Buffer,
    v: mtl.Buffer,
    g: mtl.Buffer,
    attn_out: mtl.Buffer,
    o: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    part_o: mtl.Buffer,
    part_m: mtl.Buffer,
    part_l: mtl.Buffer,
    logits: mtl.Buffer,
    tokens: mtl.Buffer,
    grammar_bits: mtl.Buffer,
    sample_ck: mtl.Buffer,
    sample_ci: mtl.Buffer,

    pub fn ref(sc: *const Scratch, comptime field: []const u8) kernels.Ref {
        return .{ .buf = @field(sc, field) };
    }

    pub fn init(device: mtl.Device, c: *const config.Config, max_rows: u32) !Scratch {
        return initWithStride(device, c, max_rows, c.vocab);
    }

    pub fn initWithStride(device: mtl.Device, c: *const config.Config, max_rows: u32, logits_stride: u32) !Scratch {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const R: usize = max_rows;
        const H: usize = c.hidden;
        const I: usize = c.intermediate;
        const Q: usize = c.qDim();
        const KV: usize = c.kvDim();
        const V: usize = @max(c.vocab, logits_stride);

        const ids = try device.buffer(R * 4, opts);
        errdefer ids.deinit();
        const mrows = try device.buffer(R * @sizeOf(kernels.RowMeta), opts);
        errdefer mrows.deinit();
        const tree_meta = try device.buffer(tree.max_width * @sizeOf(tree.TreeRowMeta), opts);
        errdefer tree_meta.deinit();
        const h = try device.buffer(R * H * 2, opts);
        errdefer h.deinit();
        const x = try device.buffer(R * H * 2, opts);
        errdefer x.deinit();
        const q = try device.buffer(R * Q * 2, opts);
        errdefer q.deinit();
        const k = try device.buffer(R * KV * 2, opts);
        errdefer k.deinit();
        const v = try device.buffer(R * KV * 2, opts);
        errdefer v.deinit();
        const g = try device.buffer(R * Q * 2, opts);
        errdefer g.deinit();
        const attn_out = try device.buffer(R * Q * 2, opts);
        errdefer attn_out.deinit();
        const o = try device.buffer(R * H * 2, opts);
        errdefer o.deinit();
        const mlp_gate = try device.buffer(R * I * 2, opts);
        errdefer mlp_gate.deinit();
        const mlp_up = try device.buffer(R * I * 2, opts);
        errdefer mlp_up.deinit();
        const mlp_act = try device.buffer(R * I * 2, opts);
        errdefer mlp_act.deinit();

        const part_rows: usize = logits_rows_max;
        const part_slots: usize = part_rows * c.n_heads * max_splits;
        const part_o = try device.buffer(part_slots * c.head_dim * 4, opts);
        errdefer part_o.deinit();
        const part_m = try device.buffer(part_slots * 4, opts);
        errdefer part_m.deinit();
        const part_l = try device.buffer(part_slots * 4, opts);
        errdefer part_l.deinit();

        const logits = try device.buffer(@as(usize, logits_rows_alloc) * V * 4, opts);
        errdefer logits.deinit();
        const tokens = try device.buffer(@as(usize, logits_rows_alloc) * 4, opts);
        errdefer tokens.deinit();
        const mask_words: usize = (@as(usize, c.vocab) + 31) / 32;
        const grammar_bits = try device.buffer(@as(usize, logits_rows_alloc) * mask_words * 4, opts);
        errdefer grammar_bits.deinit();
        const topk_elems: usize = @as(usize, logits_rows_alloc) * tree_k.sample_topk_pg * tree_k.sample_topk_kmax;
        const sample_ck = try device.buffer(topk_elems * 4, opts);
        errdefer sample_ck.deinit();
        const sample_ci = try device.buffer(topk_elems * 4, opts);
        errdefer sample_ci.deinit();

        return .{
            .max_rows = max_rows,
            .logits_stride = @intCast(V),
            .ids = ids,
            .mrows = mrows,
            .tree_meta = tree_meta,
            .h = h,
            .x = x,
            .q = q,
            .k = k,
            .v = v,
            .g = g,
            .attn_out = attn_out,
            .o = o,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_act = mlp_act,
            .part_o = part_o,
            .part_m = part_m,
            .part_l = part_l,
            .logits = logits,
            .tokens = tokens,
            .grammar_bits = grammar_bits,
            .sample_ck = sample_ck,
            .sample_ci = sample_ci,
        };
    }

    pub fn load(sc: *Scratch, st: *const State, segments: []const Segment, ids_in: []const u32) !void {
        var total: u32 = 0;
        for (segments) |seg| total += seg.rows;
        if (total == 0 or total > sc.max_rows or ids_in.len != total) return error.InvalidBatch;
        if (segments.len > 1 and total > logits_rows_max) return error.InvalidBatch;

        @memcpy(sc.ids.slice(u32, total), ids_in);
        const mr = sc.mrows.slice(kernels.RowMeta, total);
        var idx: u32 = 0;
        var mp: u32 = 0;
        for (segments) |seg| {
            const base_pos = st.streams[seg.slot].pos;
            if (base_pos + seg.rows > st.limits.max_ctx) return error.ContextFull;
            for (0..seg.rows) |r| {
                const pos = base_pos + @as(u32, @intCast(r));
                mr[idx] = .{ .slot = seg.slot, .pos = pos };
                if (pos > mp) mp = pos;
                idx += 1;
            }
        }
        sc.rows = total;
        sc.max_pos = mp;
        sc.single_slot = (segments.len == 1);
        sc.seg_count = @intCast(segments.len);
        for (segments, 0..) |seg, si| sc.segs[si] = seg;
        sc.is_tree = false;
        sc.base_pos = 0;
    }

    pub fn loadTree(sc: *Scratch, st: *const State, slot: u32, ids_in: []const u32, tm: *const tree.TreeMeta) !void {
        const total = tm.rows;
        if (total == 0 or total > tree.max_width or total > sc.max_rows or ids_in.len != total) return error.InvalidBatch;
        if (tm.base_pos + total > st.limits.max_ctx) return error.ContextFull;
        @memcpy(sc.ids.slice(u32, total), ids_in);
        const dst = sc.tree_meta.slice(tree.TreeRowMeta, total);
        for (0..total) |r| {
            dst[r] = .{
                .slot = slot,
                .rope_pos = tm.base_pos + tm.depths[r],
                .cache_pos = tm.base_pos + @as(u32, @intCast(r)),
                .anc_mask = tm.anc_mask[r],
            };
        }
        sc.rows = total;
        sc.max_pos = tm.base_pos + tm.max_depth;
        sc.single_slot = true;
        sc.seg_count = 1;
        sc.segs[0] = .{ .slot = slot, .rows = total };
        sc.is_tree = true;
        sc.base_pos = tm.base_pos;
    }

    pub fn buffers(sc: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, &.{
            sc.ids,       sc.mrows,     sc.tree_meta, sc.h,       sc.x,
            sc.q,         sc.k,         sc.v,         sc.g,       sc.attn_out,
            sc.o,         sc.mlp_gate,  sc.mlp_up,    sc.mlp_act, sc.part_o,
            sc.part_m,    sc.part_l,    sc.logits,    sc.tokens,  sc.grammar_bits,
            sc.sample_ck, sc.sample_ci,
        });
    }

    pub fn deinit(sc: *Scratch) void {
        sc.ids.deinit();
        sc.mrows.deinit();
        sc.tree_meta.deinit();
        sc.h.deinit();
        sc.x.deinit();
        sc.q.deinit();
        sc.k.deinit();
        sc.v.deinit();
        sc.g.deinit();
        sc.attn_out.deinit();
        sc.o.deinit();
        sc.mlp_gate.deinit();
        sc.mlp_up.deinit();
        sc.mlp_act.deinit();
        sc.part_o.deinit();
        sc.part_m.deinit();
        sc.part_l.deinit();
        sc.logits.deinit();
        sc.tokens.deinit();
        sc.grammar_bits.deinit();
        sc.sample_ck.deinit();
        sc.sample_ci.deinit();
    }
};

test "Scratch sizes part_o to logits_rows_max and rejects multi-slot batches over 128" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const c = config.Config{
        .layers = 2,
        .hidden = 128,
        .intermediate = 128,
        .n_heads = 4,
        .n_kv = 2,
        .head_dim = 128,
        .vocab = 128,
        .full_count = 1,
        .sliding_count = 1,
    };
    var sc = try Scratch.init(dev, &c, 2048);
    defer sc.deinit();
    const want_part_o: usize = @as(usize, logits_rows_max) * c.n_heads * max_splits * c.head_dim * 4;
    try std.testing.expectEqual(want_part_o, sc.part_o.length());
    try std.testing.expectEqual(@as(usize, logits_rows_alloc) * c.vocab * 4, sc.logits.length());
    try std.testing.expectEqual(@as(usize, logits_rows_alloc) * 4, sc.tokens.length());

    var st = try State.init(std.testing.allocator, dev, c, .{ .slots = 2, .max_ctx = 256, .ring_size = 256 });
    defer st.deinit();
    var ids: [logits_rows_max + 1]u32 = @splat(0);
    try std.testing.expectError(error.InvalidBatch, sc.load(&st, &.{
        .{ .slot = 0, .rows = 65 },
        .{ .slot = 1, .rows = 64 },
    }, &ids));
}
