//! TF_GLM_GRAPHS' keys on host values alone: what moves a held graph in place and what takes another one.
const std = @import("std");
const t = std.testing;
const fw = @import("cuda_forward.zig");
const weights = @import("cuda_weights.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const wg = @import("cuda_window_graph.zig");
const sparse_mod = @import("cuda_sparse.zig");
const kv_host = @import("cuda_kv_host.zig");
const kg = @import("cuda").keyed_graph;

const dense_limit = 2048;

/// A model of one KDA layer then one latent layer, as `Key.init` reads it.
const Model = struct {
    layers: [2]weights.Layer,
    w: weights.Weights,
    b: fw.Buffers,

    fn init(m: *Model) void {
        var mla: dsa_block.Layer = undefined;
        mla.dense_limit = dense_limit;
        mla.index.own = true;
        mla.index.geom = .{};
        m.layers[0].mixer = .{ .kda = undefined };
        m.layers[1].mixer = .{ .mla = mla };
        m.w = undefined;
        m.w.layers = &m.layers;
        m.b = undefined;
        m.b.nch = 64;
    }
};

/// A sequence at `pos` whose buffers start at `base` (another sequence: another base).
const Seq = struct {
    st: fw.State,
    cur: [1]u1 = .{0},
    caches: [1]dsa_block.Caches,

    fn init(s: *Seq, base: u64, pos: usize) void {
        s.caches = .{.{ .lc = base + 0x100, .ik = base + 0x200, .ig = base + 0x300, .pk = base + 0x400, .pk_rows = 16386 }};
        s.st = undefined;
        s.st.pos = pos;
        s.st.capacity = 32768;
        s.st.base = 0;
        s.st.table = 0;
        inline for (.{ "pos_dev", "conv", "rec", "proj", "save_k", "save_v", "save_g", "save_b" }, 0..) |name, i| @field(s.st, name) = base + 0x10 * (i + 1);
        s.st.cur = &s.cur;
        s.st.caches = &s.caches;
    }
};

fn key(m: *Model, s: *Seq, slot: u32, rows: usize) wg.Key {
    var one: [1]fw.Rank = .{.{ .w = &m.w, .st = &s.st, .b = &m.b }};
    var f: fw.Forward = undefined;
    f.kda_wide = true;
    f.split = true;
    f.ring = false;
    f.exchange = .local;
    f.ranks = &one;
    return .init(&f, slot, rows);
}

fn sameSlot(a: wg.Key, b: wg.Key) bool {
    return std.meta.eql(kg.slotOf(a), kg.slotOf(b));
}

test "GLM graphs: the next tokens replay, a chunk or score grid moves the graph in place" {
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, 100);
    const at100 = key(&m, &s, 0, 3);
    s.st.pos = 101;
    try t.expectEqual(at100, key(&m, &s, 0, 3)); // the same chunk, dense: nothing on the host changed
    s.st.pos = 509; // rows 509-511: one 512-key chunk
    const before = key(&m, &s, 0, 3);
    s.st.pos = 510; // rows 510-512: a second
    const past = key(&m, &s, 0, 3);
    try t.expect(!std.meta.eql(before, past));
    try t.expect(sameSlot(before, past));
    s.st.pos = 9000;
    const sparse = key(&m, &s, 0, 3);
    s.st.pos = 9000 + 256; // another score grid size, the same kernels
    const later = key(&m, &s, 0, 3);
    try t.expect(!std.meta.eql(sparse, later));
    try t.expect(sameSlot(sparse, later));
}

test "GLM graphs: a KDA half, the sparse branch, rows or a stream take another graph" {
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, 100);
    const base = key(&m, &s, 0, 3);
    s.cur[0] = 1;
    try t.expect(!sameSlot(base, key(&m, &s, 0, 3))); // the other state half: other pointers every round
    s.cur[0] = 0;
    s.st.pos = dense_limit - 2; // its last row past the dense limit: the sparse selection launches
    try t.expect(!sameSlot(base, key(&m, &s, 0, 3)));
    s.st.pos = 100;
    try t.expect(!sameSlot(base, key(&m, &s, 0, 4)));
    try t.expect(!sameSlot(base, key(&m, &s, 1, 3)));
    var other: Seq = undefined;
    other.init(0x90000, 100); // the next request in the same slot, on other buffers: moves in place
    const next = key(&m, &other, 0, 3);
    try t.expect(!std.meta.eql(base, next));
    try t.expect(sameSlot(base, next));
}

test "GLM graphs: a shared window's key follows its segments' order and rows" {
    var m: Model = undefined;
    m.init();
    var a: Seq = undefined;
    var b: Seq = undefined;
    a.init(0x10000, 100);
    b.init(0x90000, 700);
    const segs = [_]fw.Seg{ .{ .st = &a.st, .row0 = 0, .rows = 2 }, .{ .st = &b.st, .row0 = 2, .rows = 3 } };
    const swapped = [_]fw.Seg{ .{ .st = &b.st, .row0 = 0, .rows = 3 }, .{ .st = &a.st, .row0 = 3, .rows = 2 } };
    const k = shared(&m, &segs, &.{ 0, 1 });
    try t.expectEqual(k, shared(&m, &segs, &.{ 0, 1 }));
    try t.expect(!std.meta.eql(kg.slotOf(k), kg.slotOf(shared(&m, &swapped, &.{ 1, 0 }))));
    b.st.pos = 1100; // the second stream past a chunk: in place
    const moved = shared(&m, &segs, &.{ 0, 1 });
    try t.expect(!std.meta.eql(k, moved));
    try t.expect(std.meta.eql(kg.slotOf(k), kg.slotOf(moved)));
}

fn shared(m: *Model, segs: []const fw.Seg, slots: []const u32) wg.SharedKey {
    var one: [1]fw.Rank = .{.{ .w = &m.w, .st = segs[0].st, .b = &m.b, .segs = segs }};
    var f: fw.Forward = undefined;
    f.kda_wide = true;
    f.split = true;
    f.ring = false;
    f.exchange = .local;
    f.ranks = &one;
    var rows: usize = 0;
    for (segs) |g| rows += g.rows;
    return .init(&f, slots, rows);
}

test "GLM graphs: eager index geometry determines the pool bucket and score grid" {
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, 5000);
    const pooled = key(&m, &s, 0, 3);
    const np_max = s.caches[0].pk_rows - 2;
    const ix = &m.layers[1].mixer.mla.index;
    try t.expectEqual(@as(usize, 2048), sparse_mod.poolBucket(s.st.pos, 3, np_max, ix.geom));
    ix.geom.pool = 1;
    try t.expectEqual(@as(usize, 8192), sparse_mod.poolBucket(s.st.pos, 3, np_max, ix.geom));
    const unpooled = key(&m, &s, 0, 3);
    try t.expect(!sameSlot(pooled, unpooled));
    ix.geom = .{};
    const bucket = sparse_mod.poolBucket(s.st.pos, 3, np_max, ix.geom);
    try t.expectEqual(@as(usize, 1250), sparse_mod.scoreColumns(s.st.pos, 3, bucket, ix.geom));
    ix.geom.topk = 1536;
    try t.expectEqual(bucket, sparse_mod.poolBucket(s.st.pos, 3, np_max, ix.geom));
    try t.expectEqual(@as(usize, 1536), sparse_mod.scoreColumns(s.st.pos, 3, bucket, ix.geom));
    const wider = key(&m, &s, 0, 3);
    try t.expect(sameSlot(pooled, wider));
    try t.expect(!std.meta.eql(pooled, wider));
}

test "GLM graphs: windows straddling the dense limit by different row counts take different graphs" {
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, dense_limit - 2); // rows dense_limit - 2 .. dense_limit: 2 dense rows, then sparse
    const two = key(&m, &s, 0, 3);
    s.st.pos = dense_limit - 1; // 1 dense row: the same chunks, pool bucket and score grid
    const one = key(&m, &s, 0, 3);
    try t.expect(!sameSlot(two, one));
    s.st.pos = dense_limit - 2;
    try t.expectEqual(two, key(&m, &s, 0, 3));
    var b: Seq = undefined;
    b.init(0x90000, 100);
    const segs = [_]fw.Seg{ .{ .st = &b.st, .row0 = 0, .rows = 1 }, .{ .st = &s.st, .row0 = 1, .rows = 3 } };
    const shared_two = shared(&m, &segs, &.{ 0, 1 });
    s.st.pos = dense_limit - 1;
    try t.expect(!std.meta.eql(kg.slotOf(shared_two), kg.slotOf(shared(&m, &segs, &.{ 0, 1 }))));
}

test "GLM graphs: dense rows are the rows before the dense limit" {
    var l: dsa_block.Layer = undefined;
    l.dense_limit = dense_limit;
    try t.expectEqual(@as(usize, 3), dsa_block.denseRows(l, 100, 3));
    try t.expectEqual(@as(usize, 2), dsa_block.denseRows(l, dense_limit - 2, 3));
    try t.expectEqual(@as(usize, 1), dsa_block.denseRows(l, dense_limit - 1, 3));
    try t.expectEqual(@as(usize, 0), dsa_block.denseRows(l, dense_limit, 3));
    try t.expect(!dsa_block.sparseRows(l, dense_limit - 3, 3) and dsa_block.sparseRows(l, dense_limit - 2, 3));
}

test "GLM graphs: the pooled keys' own table (TF_GLM_KV_SPLIT) is part of the key" {
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, 9000);
    s.caches[0].pt = 0x50000;
    s.caches[0].ps = 512 * 1024;
    s.caches[0].pks = 512 * 256;
    s.caches[0].pkt = 0x60000;
    const split = key(&m, &s, 0, 3);
    s.caches[0].pkt = 0x70000; // another table, the same pt, ps and pks: the same kernels, in place
    const moved = key(&m, &s, 0, 3);
    try t.expect(!std.meta.eql(split, moved));
    try t.expect(sameSlot(split, moved));
    s.caches[0].pkt = 0; // the latent rows' table serves the pooled keys too
    try t.expect(!sameSlot(split, key(&m, &s, 0, 3)));
}

test "GLM graphs: TF_GLM_KV_HOST's gather buffers are part of the key" {
    const was = kv_host.active;
    defer kv_host.active = was;
    var m: Model = undefined;
    m.init();
    var s: Seq = undefined;
    s.init(0x10000, 9000);
    s.caches[0].pt = 0x50000;
    s.caches[0].ps = 512 * 1024;
    s.caches[0].pks = 512 * 256;
    kv_host.active = null;
    const device = key(&m, &s, 0, 3);
    var g: kv_host.Gather = undefined;
    inline for (.{ "slot_of", "list", "slots", "n", "prev_of", "prev_rows", "prev_n", "cache" }, 0..) |name, i| @field(g, name).ptr = 0xA0000 + 0x1000 * i;
    g.over_dev = 0xB0000;
    g.cap = 4096;
    g.row_bytes = 1024;
    kv_host.active = g;
    const host = key(&m, &s, 0, 3);
    try t.expect(!sameSlot(device, host)); // the gather's launches: other kernels
    try t.expectEqual(host, key(&m, &s, 0, 3)); // the same gather: replays
    kv_host.active.?.slots.ptr += 0x100000; // another gather's slots, which the attention reads
    const other = key(&m, &s, 0, 3);
    try t.expect(!std.meta.eql(host, other));
    kv_host.active.?.slots.ptr -= 0x100000;
    kv_host.active.?.cap = 2048;
    try t.expect(!sameSlot(host, key(&m, &s, 0, 3)));
}

test "GLM graphs: shared indexer layers (index.own == false, pk_rows == 0) skip poolBucket past dense_limit" {
    var m: Model = undefined;
    m.init();
    m.layers[1].mixer.mla.index.own = false;
    m.layers[1].mixer.mla.index.geom = .{ .pool = 1, .topk = 2048, .rope = 64, .inv = 0x1000 };
    var s: Seq = undefined;
    s.init(0x10000, 9000);
    s.caches[0].pk = 0;
    s.caches[0].pk_rows = 0;
    const past = key(&m, &s, 0, 3);
    try t.expectEqual(past, key(&m, &s, 0, 3));
    s.st.pos = 100;
    try t.expect(!sameSlot(past, key(&m, &s, 0, 3)));
}
