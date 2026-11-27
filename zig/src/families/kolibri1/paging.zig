//! Kolibri-1's paged full-layer caches: page geometry, the host pool's layout, the window and tree page views.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const fwd = @import("forward.zig");

const Model = fwd.Model;
const Chain = fwd.Chain;
const elementsFrom = fwd.elementsFrom;
const Pages = cuda.window_attention.Pages;
const page_tokens = fwd.page_tokens;
const round_rows = fwd.round_rows;

/// Table entries a slot: the pages its context takes.
pub fn perSlot(m: *const Model) usize {
    return (m.context + page_tokens - 1) / page_tokens;
}

/// bf16 elements a page id steps in one full layer's K (or V) region: page_tokens rows of its kv heads.
pub fn pageElems(m: *const Model) usize {
    return page_tokens * m.c.kv_heads * m.c.head_dim;
}

/// Full layers with a cache of their own (a layer on another's cache, kv_source_layers, takes none).
pub fn fullLayers(m: *const Model) usize {
    var n: usize = 0;
    for (m.c.full[0..m.c.layers], m.c.kv_from[0..m.c.layers]) |full, from| n += @intFromBool(full and from == null);
    return n;
}

/// Bytes a page holds over every full layer's K and V.
pub fn pageBytes(m: *const Model) u64 {
    return fullLayers(m) * 2 * m.pageElems() * 2;
}

/// What the host's pool plans: a stream's sliding rings and table row fixed, a token its full layers' rows.
pub fn layout(m: *const Model) kv.Layout {
    const c = m.c;
    var fixed: u64 = m.perSlot() * 4;
    for (c.full[0..c.layers]) |full| if (!full) {
        fixed += 2 * m.ring * c.kv_heads * c.head_dim * 2;
    };
    const row: u64 = 2 * c.kv_heads * c.head_dim * 2; // K and V a layer, full and sliding alike
    const n = fullLayers(m);
    var sliding: usize = 0;
    for (c.full[0..c.layers]) |full| sliding += @intFromBool(!full);
    var l = kv.Layout.ofRows(.{ .kind = .full, .row = row, .layers = @intCast(n) }, page_tokens, fixed, 0);
    if (sliding > 0) l.window = .{ .kind = .window, .row = row, .layers = @intCast(sliding) };
    return l;
}

/// Slots a backend holds: the model's, or (paged) as many as a round takes.
pub fn slotCap(m: *const Model) usize {
    return if (m.paged) round_rows else m.slots;
}

/// The full layers' pages as a window reads them (a prompt's slot: its own table row); null: linear caches.
pub fn pagesFor(m: *const Model, prompt_slot: ?usize) ?Pages {
    if (!m.paged) return null;
    return .{ .table = m.table + (prompt_slot orelse 0) * m.perSlot() * 4, .page_elems = m.pageElems(), .tokens = page_tokens, .stride = m.perSlot() };
}

/// Tree attention's pages over `table`: a row of page ids for each stream of the call, in its order.
pub fn treePages(m: *const Model, table: u64) ?cuda.tree_attention.Pages {
    if (!m.paged) return null;
    return .{ .table = table, .page = m.pageElems(), .tok = page_tokens, .stride = m.perSlot() };
}

/// Each full layer's cache offsets a chain, K then V, in bf16 elements from `origin`: [layer][chain][2].
pub fn offsets(m: *Model, s: cuda.Stream, chains: []const Chain, dst: u64) !void {
    const c = m.c;
    const per = m.context * c.kv_heads * c.head_dim * 2;
    const offs = try m.gpa.alloc(i64, c.layers * 2 * chains.len);
    defer m.gpa.free(offs);
    for (0..c.layers) |i| for (chains, 0..) |ch, j| {
        const at = if (m.paged and c.full[i]) 0 else ch.slot * per; // paged: the layer's region, the table's rows
        offs[(i * chains.len + j) * 2] = elementsFrom(m.origin, m.k[i] + at);
        offs[(i * chains.len + j) * 2 + 1] = elementsFrom(m.origin, m.v[i] + at);
    };
    try m.upload(s, dst, std.mem.sliceAsBytes(offs));
}
