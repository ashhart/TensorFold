//! Flash Next n-gram (PLE) layer: single-segment PLE with deferred anchor shift and batched multi-stream BF16 PLE.
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const tables = @import("tables.zig");
const ngram = @import("ngram.zig");
const tree = @import("tree.zig");
const forward = @import("forward.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Kind = hip.ops.Kind;
const take = forward.take;

/// Maps a PLE table scale/bias dtype (`bf16` or `f16`) to the `tf_embed_rows` kernel kind.
pub fn tableKind(dtype: @TypeOf(@as(tables.Rows, undefined).table_dtype)) !Kind {
    return switch (dtype) {
        .bf16 => .bf16,
        .f16 => .f16,
        else => error.UnexpectedNgramTable,
    };
}

fn pleEmbedKv(o: Ops, m: *const model.Model, host: *forward.Host, in: forward.Inputs, row0: usize, rows: usize) !Tensor {
    const d = m.dims;
    const t = host.tables;
    const first = row0 * ngram.heads;
    const emb: Tensor = if (t.isFp8() or (t.rows.raw and m.act == .bf16)) blk: {
        if (m.act != .bf16) return error.UnsupportedActivation;
        break :blk .{ .ptr = in.words + first * t.wordBytes(), .kind = .bf16 };
    } else blk: {
        const out = try take(o, m.act, rows * d.ple_dim);
        // BF16 rows as the source stores them (tables_bf16.zig): the staged rows are the table, read by their order
        if (t.rows.raw) try o.l.tf_embed_dense(
            @ptrFromInt(in.words + first * t.wordBytes()),
            @backingInt(Kind.bf16),
            @ptrFromInt(in.local),
            @intCast(rows * ngram.heads),
            @intCast(t.rows.dims),
            @ptrFromInt(out.ptr),
            @backingInt(m.act),
            o.stream,
        ) else {
            const scale_kind = try tableKind(t.rows.table_dtype);
            try o.l.tf_embed_rows(
                @ptrFromInt(in.words + first * t.wordBytes()),
                @ptrFromInt(in.scales + first * t.tableBytes()),
                @ptrFromInt(in.biases + first * t.tableBytes()),
                @backingInt(scale_kind),
                @ptrFromInt(in.local),
                @intCast(rows * ngram.heads),
                t.rows.bits,
                @intCast(t.rows.group),
                @intCast(t.rows.dims),
                @ptrFromInt(out.ptr),
                @backingInt(m.act),
                o.stream,
            );
        }
        break :blk out;
    };
    return o.project(emb, m.ple.kv, rows, false);
}

/// Batched single-token multi-stream BF16 PLE layer (2 launches, 0 copies, in-place 1-row tail shift).
pub fn pleBatch(o: Ops, m: *const model.Model, host: *forward.Host, h: Tensor, in: forward.Inputs, rows: usize) !void {
    const d = m.dims;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const kv = try pleEmbedKv(o, m, host, in, 0, rows);
    const gated = try take(o, m.act, rows * d.wide());
    const cin_new = try take(o, m.act, rows * d.wide());
    try o.l.fn_ple_gate(
        @ptrFromInt(kv.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(m.ple.key_scale),
        @ptrFromInt(m.ple.query_scale),
        @ptrFromInt(m.ple.conv_scale),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(cin_new.ptr),
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.streams),
        @intCast(d.hidden),
        d.eps,
        o.stream,
    );
    try hip.launches.flashnext_decode.pleConvBatchBf16(
        o.l,
        in.ple_tails,
        @ptrFromInt(cin_new.ptr),
        @ptrFromInt(m.ple.conv),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(h.ptr),
        @intCast(rows),
        @intCast(d.wide()),
        @intCast(d.ple_taps),
        @intCast(d.ngram),
        o.stream,
    );
}

/// The n-gram layer over a segment's rows (from `row0`): h += gated + silu(conv) over `cin`.
pub fn ple(
    o: Ops,
    m: *const model.Model,
    host: *forward.Host,
    c: *cache.Caches,
    h: Tensor,
    call: forward.Call,
    cin: u64,
    in: forward.Inputs,
    row0: usize,
    seg_idx: usize,
) !void {
    const d = m.dims;
    const rows = call.tokens.len;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const kv = try pleEmbedKv(o, m, host, in, row0, rows);
    const gated = try take(o, m.act, rows * d.wide());
    const tail = c.layout.tail_rows * d.wide() * m.act.size();
    if (call.window and in.tree == 0 and m.anchor != null and m.anchor.?.active) {
        const st = m.anchor.?;
        if (c.layout.tail_rows > 0) try o.l.fn_ple_shift(
            cin,
            c.tail(),
            st.devPrevN(),
            st.devPrevIdx(),
            @intCast(seg_idx),
            cache.max_window,
            @intCast(c.layout.tail_rows),
            @intCast(st.ple_row_u32s),
            0,
            o.stream,
        );
    } else {
        try hip.raw.copy(.{ .r = host.d, .ptr = @ptrFromInt(cin), .len = tail }, 0, c.tail(), tail, o.stream);
    }
    const kind = @backingInt(m.act);
    try o.l.fn_ple_gate(
        @ptrFromInt(kv.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(m.ple.key_scale),
        @ptrFromInt(m.ple.query_scale),
        @ptrFromInt(m.ple.conv_scale),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(cin + tail),
        kind,
        @intCast(rows),
        @intCast(d.streams),
        @intCast(d.hidden),
        d.eps,
        o.stream,
    );
    if (in.tree != 0) {
        try o.l.fn_ple_conv_tree(@ptrFromInt(cin), @ptrFromInt(m.ple.conv), @ptrFromInt(gated.ptr), @ptrFromInt(h.ptr), @ptrFromInt(h.ptr), @ptrFromInt(in.tree + row0 * tree.stride * 4), kind, @intCast(rows), @intCast(d.wide()), @intCast(d.ple_taps), @intCast(d.ngram), o.stream);
    } else {
        try o.l.fn_ple_conv(@ptrFromInt(cin), @ptrFromInt(m.ple.conv), @ptrFromInt(gated.ptr), @ptrFromInt(h.ptr), @ptrFromInt(h.ptr), kind, @intCast(rows), @intCast(d.wide()), @intCast(d.ple_taps), @intCast(d.ngram), o.stream);
    }
    if (call.window and in.tree == 0 and m.anchor != null and rows == 1) {
        try hip.raw.copy(.{ .r = host.d, .ptr = @ptrFromInt(c.tail()), .len = tail }, 0, cin + d.wide() * m.act.size(), tail, o.stream);
    }
    if (!call.window) {
        try hip.raw.copy(.{ .r = host.d, .ptr = @ptrFromInt(c.tail()), .len = tail }, 0, cin + rows * d.wide() * m.act.size(), tail, o.stream);
        for (call.marks) |mk| try hip.raw.copy(.{ .r = host.d, .ptr = @ptrFromInt(c.sideTail(mk.side)), .len = tail }, 0, cin + mk.row * d.wide() * m.act.size(), tail, o.stream);
        c.history = ngram.after(c.history, call.tokens);
    }
}

/// Batched multi-row anchored BF16 PLE layer (2 launches across all bucketed slots and rows, 0-ULP bit-exact).
pub fn pleBatchAnchored(
    o: Ops,
    m: *const model.Model,
    host: *forward.Host,
    st: *const @import("anchor.zig").State,
    h: Tensor,
    in: forward.Inputs,
    slots: usize,
    rows: usize,
) !void {
    const d = m.dims;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const kv = try pleEmbedKv(o, m, host, in, 0, rows);
    const gated = try take(o, m.act, rows * d.wide());
    const cin_new = try take(o, m.act, rows * d.wide());
    try o.l.fn_ple_gate(
        @ptrFromInt(kv.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(m.ple.key_scale),
        @ptrFromInt(m.ple.query_scale),
        @ptrFromInt(m.ple.conv_scale),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(cin_new.ptr),
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.streams),
        @intCast(d.hidden),
        d.eps,
        o.stream,
    );
    const rr = st.roundRef();
    try hip.launches.flashnext_decode.pleConvAnchorBatchBf16(
        o.l,
        in.ple_cins,
        in.ple_tails,
        rr.first,
        rr.count,
        rr.prev_n,
        rr.prev_idx,
        @ptrFromInt(cin_new.ptr),
        @ptrFromInt(m.ple.conv),
        @ptrFromInt(gated.ptr),
        @ptrFromInt(h.ptr),
        @ptrFromInt(h.ptr),
        @intCast(slots),
        @intCast(cache.max_window),
        @intCast(d.wide()),
        @intCast(d.ple_taps),
        @intCast(d.ngram),
        o.stream,
    );
}
