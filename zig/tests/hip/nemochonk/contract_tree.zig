//! Every node is checked against its own root-to-node sequence, not against another tree implementation.
const std = @import("std");
const nc = @import("nemochonk_ops");
const abi = nc.abi;
const Grid = abi.Grid;
const Check = @import("differential.zig").Check;
const bytes = std.mem.sliceAsBytes;
const rows = abi.log_rows;
const Parents = [rows]i32;
const interleaved = Parents{ -1, 0, 0, 1, 0, 2, 4, 2, 3, 5, 6, 8, 7, 9, 8, 12 };
const fanout = Parents{ -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
const deep = Parents{ -1, 0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13 };

fn walk(parents: *const Parents, buf: *[rows]u32, end: usize) []const u32 {
    var r: i32 = @intCast(end);
    var i: usize = rows;
    while (r >= 0) : (r = parents[@intCast(r)]) {
        i -= 1;
        buf[i] = @intCast(r);
    }
    return buf[i..];
}

fn pack(path: []const u32) u64 {
    var result: u64 = 0;
    for (path, 0..) |r, i| result |= @as(u64, r) << @intCast(i * 4);
    return result;
}

const state_bytes = 24 * 64 * 128 * 4;
const conv_bytes = 24 * 3 * 704 * 2;
const y_bytes = 24 * 64 * 2;

pub fn gdp(d: *Check) !void {
    for ([_]*const Parents{ &interleaved, &fanout, &deep }) |parents| try checkGdp(d, parents);
}

fn checkGdp(d: *Check, parents: *const Parents) !void {
    const rig = d.rig;
    const raw = try d.weights(rows * abi.gdp_stride);
    const y = try rig.scratch(rows * y_bytes);
    const single = try rig.scratch(y_bytes);
    const state = try d.a.alloc(f32, state_bytes / 4);
    for (state) |*x| x.* = d.rand.float(f32) - 0.5;
    const conv = try d.bf16(conv_bytes / 2);
    const weights: abi.GdpWeights = .{
        .conv_q = try d.weights(3072 * 4),
        .conv_k = try d.weights(9216 * 4),
        .conv_v = try d.weights(4608 * 4),
        .A_log = try d.weights(24),
        .dt_bias = try d.weights(24),
        .o_norm = try d.weights(1536),
    };
    const cache: abi.GdpState = .{
        .S = try rig.scratch(state_bytes),
        .conv = try rig.scratch(conv_bytes),
        .log_g = try rig.scratch(rows * 24 * 4),
        .log_k = try rig.scratch(rows * 24 * 3 * 128 * 4),
        .log_u = try rig.scratch(rows * 24 * 3 * 64 * 4),
        .log_x = try rig.scratch(rows * 24 * 704 * 2),
        .tree_S = try rig.scratch((rows - 1) * state_bytes),
        .tree_conv = try rig.scratch((rows - 1) * conv_bytes),
    };
    var seg: abi.GdpSeg = undefined;
    var mr: [rows]abi.DsaRow = undefined;
    _ = try nc.plan.treeRound(&.{.{}}, rows, 0, parents, &seg, &mr);
    const cfg = Grid.gdpDecode(1);
    const tree = try d.input(&[_]abi.GdpSeg{seg});
    try rig.put(cache.S, bytes(state));
    try rig.put(cache.conv, bytes(conv));
    try d.ops.run(.tf_nc_gdp_dec, rig.s, cfg, .{ raw, y, tree, cache, weights, .{} });
    try d.equal(cache.S, bytes(state));
    try d.equal(cache.conv, bytes(conv));
    const verified = try d.snapshot(y, rows * y_bytes);
    seg.flags = abi.seg_commit;
    seg.rows = 1;
    const one = try d.input(&[_]abi.GdpSeg{seg});
    var buf: [rows]u32 = undefined;
    for (0..rows) |r| {
        const path = walk(parents, &buf, r);
        try rig.put(cache.S, bytes(state));
        try rig.put(cache.conv, bytes(conv));
        for (path) |i| {
            const x = raw + i * abi.gdp_stride * 2;
            try d.ops.run(.tf_nc_gdp_dec, rig.s, cfg, .{ x, single, one, cache, weights, .{} });
        }
        try d.equal(single, verified[r * y_bytes ..][0..y_bytes]);
        const want_s = try d.snapshot(cache.S, state_bytes);
        const want_c = try d.snapshot(cache.conv, conv_bytes);
        try rig.put(cache.S, bytes(state));
        try rig.put(cache.conv, bytes(conv));
        seg.rows = 0;
        seg.kept = @intCast(path.len);
        seg.keep_path = pack(path);
        const replay = try d.input(&[_]abi.GdpSeg{seg});
        try d.ops.run(.tf_nc_gdp_dec, rig.s, cfg, .{ raw, single, replay, cache, weights, .{} });
        try d.equal(cache.S, want_s);
        try d.equal(cache.conv, want_c);
        if (r == 2) {
            // Replaying the sibling instead of this branch must change both planes.
            seg.keep_path = abi.chain_keep_path;
            const wrong = try d.input(&[_]abi.GdpSeg{seg});
            try rig.put(cache.S, bytes(state));
            try rig.put(cache.conv, bytes(conv));
            try d.ops.run(.tf_nc_gdp_dec, rig.s, cfg, .{ raw, single, wrong, cache, weights, .{} });
            try d.different(cache.S, want_s);
            try d.different(cache.conv, want_c);
        }
    }
    // A chain uses the preceding sibling for row 2. It must not satisfy the differential.
    seg.rows = rows;
    seg.kept = 0;
    try rig.put(cache.S, bytes(state));
    try rig.put(cache.conv, bytes(conv));
    const chain = try d.input(&[_]abi.GdpSeg{seg});
    try d.ops.run(.tf_nc_gdp_dec, rig.s, cfg, .{ raw, y, chain, cache, weights, .{} });
    try d.different(y + 2 * y_bytes, verified[2 * y_bytes ..][0..y_bytes]);
}

const kv_bytes = 512 * 2;
const ix_bytes = @sizeOf(abi.IndexKey);
const out_bytes = 4096 * 2;

const Attention = struct {
    qkv: u64,
    scale: u64,
    bias: u64,
    partial: u64,
    out: u64,
    layer: abi.DsaState,
    refs: abi.Index.Refs,

    fn run(a: Attention, d: *Check, mr: []const abi.DsaRow, first: u32) !void {
        var refs = a.refs;
        refs.mrows = try d.input(mr);
        refs.q_ix += first * 512 * 2;
        refs.w_ix += first * 4 * 2;
        const active = mr[mr.len - 1].pos + 1;
        const n: u32 = @intCast(mr.len);
        const args: abi.DsaArgs = .{
            .rows = n,
            .slot_keys = a.layer.slot_keys,
            .use_sparse = @intFromBool(active > 2048),
            .splits = abi.max_splits,
        };
        const x = a.qkv + first * abi.dsa_stride * 2;
        const stream = d.rig.s;
        try d.ops.run(.tf_nc_dsa_kv_ix_write, stream, Grid.row(n), .{
            x, a.layer.kv, a.scale, a.bias, a.layer.ix, refs.mrows, args,
        });
        if (args.use_sparse != 0) try d.ops.select(stream, try abi.Index.init(args, active), refs);
        try d.ops.run(.tf_nc_dsa_mqa_attend, stream, Grid.attend(n, args.splits), .{
            x, a.layer.kv, refs.mrows, refs.idx, a.partial, args,
        });
        try d.ops.run(.tf_nc_dsa_mqa_merge, stream, Grid.merge(n), .{ a.partial, a.out, args });
    }
};

fn checkDsa(d: *Check, prefix: u32, parents: *const Parents) !void {
    const rig = d.rig;
    const keys = prefix + rows;
    const kv = try d.bf16(prefix * 512);
    const ix = try d.a.alloc(u16, prefix * 128);
    @memset(ix, 0);
    // Prefix ties and strong tree keys force the selector to exercise its exact ancestor order.
    const raw = try d.bf16(rows * abi.dsa_stride);
    const query = try d.bf16(rows * 512);
    const weights = try d.bf16(rows * 4);
    const scale = try d.bf16(128);
    const bias = try d.bf16(128);
    for (weights) |*v| v.* = 0x3f80;
    for (query, 0..) |*x, j| x.* = if (j % 2 == 0) 0x3f80 else 0xbf80;
    for (0..128) |j| {
        scale[j] = 0x3f80;
        bias[j] = 0;
        for (0..rows) |r| {
            const at = r * abi.dsa_stride + 4608 + j;
            raw[at] = if ((j % 2 == 0) != (j / 2 < r)) 0x3f80 else 0xbf80;
        }
    }
    const layer: abi.DsaState = .{
        .slot_keys = keys,
        .kv = try rig.scratch(keys * kv_bytes),
        .ix = try rig.scratch(keys * ix_bytes),
    };
    try rig.put(layer.kv, bytes(kv));
    try rig.put(layer.ix, bytes(ix));
    const a: Attention = .{
        .qkv = try d.input(raw),
        .scale = try d.input(scale),
        .bias = try d.input(bias),
        .partial = try rig.scratch(rows * 16 * abi.max_splits * 258 * 4),
        .out = try rig.scratch(rows * out_bytes),
        .layer = layer,
        .refs = .{
            .q_ix = try d.input(query),
            .w_ix = try d.input(weights),
            .ix = layer.ix,
            .mrows = 0,
            .scores = try rig.scratch(rows * keys * 4),
            .idx = try rig.scratch(rows * 2048 * 4),
            .scratch = try rig.scratch(rows * abi.topk_scratch),
        },
    };
    var seg: abi.GdpSeg = undefined;
    var mr: [rows]abi.DsaRow = undefined;
    _ = try nc.plan.treeRound(&.{.{ .pos = prefix }}, keys, 0, parents, &seg, &mr);
    try a.run(d, &mr, 0);
    const verified = try d.snapshot(a.out, rows * out_bytes);
    const tree_kv = try d.snapshot(layer.kv + prefix * kv_bytes, rows * kv_bytes);
    const tree_ix = try d.snapshot(layer.ix + prefix * ix_bytes, rows * ix_bytes);
    const indices = try d.snapshot(a.refs.idx, rows * 2048 * 4);

    // MTP sync omits Q. Poison every omitted column and compare both persistent planes before any attention.
    for (0..rows) |i| @memset(raw[i * abi.dsa_stride ..][0..4096], 0x7fc0);
    const args: abi.DsaArgs = .{ .rows = rows, .slot_keys = keys, .use_sparse = 0, .splits = abi.max_splits };
    try d.ops.run(.tf_nc_dsa_kv_ix_write, rig.s, Grid.row(rows), .{
        try d.input(raw), layer.kv, a.scale, a.bias, layer.ix, try d.input(&mr), args,
    });
    try d.equal(layer.kv + prefix * kv_bytes, tree_kv);
    try d.equal(layer.ix + prefix * ix_bytes, tree_ix);
    var buf: [rows]u32 = undefined;
    for (0..rows) |r| {
        const path = walk(parents, &buf, r);
        for (path, 0..) |id, j| try a.run(d, &.{.{ .slot = 0, .pos = prefix + @as(u32, @intCast(j)) }}, id);
        try d.equal(a.out, verified[r * out_bytes ..][0..out_bytes]);
        if (prefix + path.len > 2048) {
            // Map the physical selected tree ids to positions in the serial path and compare the entire list.
            var logical: [2048]u32 = undefined;
            for (&logical, 0..) |*id, j| {
                const key = std.mem.readInt(u32, indices[(r * 2048 + j) * 4 ..][0..4], .little);
                id.* = if (key < prefix) key else prefix + @as(u32, @intCast(
                    std.mem.findScalar(u32, path, key - prefix) orelse return error.SelectedSibling,
                ));
            }
            try d.equal(a.refs.idx, bytes(&logical));
        }
        const accepted_kv = try d.snapshot(layer.kv + prefix * kv_bytes, path.len * kv_bytes);
        const accepted_ix = try d.snapshot(layer.ix + prefix * ix_bytes, path.len * ix_bytes);
        try rig.put(layer.kv + prefix * kv_bytes, tree_kv);
        try rig.put(layer.ix + prefix * ix_bytes, tree_ix);
        if (r == 2) {
            try d.different(layer.kv + prefix * kv_bytes, accepted_kv);
            try d.different(layer.ix + prefix * ix_bytes, accepted_ix);
        }
        try d.ops.compact(rig.s, layer, .{
            .slot = 0,
            .slot_keys = keys,
            .base = prefix,
            .kept = @intCast(path.len),
            .keep_path = pack(path),
        });
        try d.equal(layer.kv + prefix * kv_bytes, accepted_kv);
        try d.equal(layer.ix + prefix * ix_bytes, accepted_ix);
        const end = prefix + path.len;
        try d.equal(layer.kv + end * kv_bytes, tree_kv[path.len * kv_bytes ..]);
        try d.equal(layer.ix + end * ix_bytes, tree_ix[path.len * ix_bytes ..]);
    }
    try d.equal(layer.kv, bytes(kv));
    try d.equal(layer.ix, bytes(ix));
    for (&mr) |*row| row.anc_mask = 0;
    try a.run(d, &mr, 0);
    try d.different(a.out + 2 * out_bytes, verified[2 * out_bytes ..][0..out_bytes]);
}

// Independent reference: the original 32 lanes reduce in descending XOR order, not adjacent pairs.
fn indexScore(q: []const u16, w: []const u16, k: []const u16) f32 {
    const val = @import("trial.zig").val;
    var total: f32 = 0;
    for (w, 0..) |weight, h| {
        var dot: [32]f32 = undefined;
        for (&dot, 0..) |*lane, i| {
            const j = i * 4;
            const x = q[h * 128 + j ..][0..4];
            const y = k[j..][0..4];
            lane.* = val(x[0]) * val(y[0]);
            for (1..4) |t| lane.* += val(x[t]) * val(y[t]);
        }
        var stride: usize = 16;
        while (stride > 0) : (stride /= 2) {
            for (0..stride) |j| dot[j] += dot[j + stride];
        }
        const gain: f32 = val(weight) * 0.04419417382415922;
        if (dot[0] > 0) total = @mulAdd(f32, gain, dot[0], total);
    }
    return total;
}

fn checkScores(d: *Check, parents: *const Parents) !void {
    const prefix = 2103;
    const stride = prefix + rows + 5;
    const first = 2;
    const ix = try d.bf16(2 * stride * 128);
    const queries = try d.bf16((first + rows) * 512);
    const weights = try d.bf16((first + rows) * 4);
    var mr: [first + rows]abi.DsaRow = @splat(.{ .slot = 0, .pos = 0 });
    var seg: abi.GdpSeg = undefined;
    _ = try nc.plan.treeRound(&.{ .{}, .{ .pos = prefix } }, stride, 1, parents, &seg, mr[first..]);
    const args: abi.DsaArgs = .{
        .rows = rows,
        .row_base = first,
        .slot_keys = stride,
        .use_sparse = 1,
        .splits = abi.max_splits,
    };
    var select = try abi.Index.init(args, prefix + rows);
    const got = try d.rig.scratch(rows * stride * 4);
    const expected = try d.a.alloc(f32, rows * stride);
    @memset(expected, -77);
    try d.rig.put(got, bytes(expected));
    try d.ops.run(.tf_nc_dsa_ix_scores, d.rig.s, select.next().?.cfg, .{
        try d.input(queries), try d.input(weights), try d.input(ix), try d.input(&mr), got, args,
    });
    for (0..rows) |r| {
        const q = queries[(first + r) * 512 ..][0..512];
        const w = weights[(first + r) * 4 ..][0..4];
        var buf: [rows]u32 = undefined;
        const path = walk(parents, &buf, r);
        for (0..prefix + r + 1) |j| {
            const visible = j < prefix or std.mem.findScalar(u32, path, @intCast(j - prefix)) != null;
            const key = ix[(stride + j) * 128 ..][0..128];
            expected[r * stride + j] = if (visible) indexScore(q, w, key) else -std.math.inf(f32);
        }
    }
    try d.equal(got, bytes(expected));
}

pub fn dsa(d: *Check) !void {
    // Cross both the sparse threshold and the switch to striped selection.
    for ([_]u32{ 23, 2047, 8191, 8213 }) |prefix| try checkDsa(d, prefix, &interleaved);
    // The physical tail crosses 2048 but a root and one child still fit in direct attention.
    try checkDsa(d, 2040, &fanout);
    try checkDsa(d, 32767, &deep);
    for ([_]*const Parents{ &interleaved, &fanout, &deep }) |parents| try checkScores(d, parents);
}
