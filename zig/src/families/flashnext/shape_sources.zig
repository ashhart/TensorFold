//! Metal sources recorded at the 125B geometry, retargeted to another Flash Next shape by checked constant swaps.
const std = @import("std");
const edit = @import("shape_edit.zig");
const shape_mod = @import("flashnext_memory").shape;
const Shape = shape_mod.Shape;
const Allocator = std.mem.Allocator;

/// The geometry every recorded text was captured at; 125B takes the recorded text itself, every other shape a swap.
const rec = shape_mod.flashnext_125b;

/// Which constants of a recorded role file follow the shape; `independent` files read none and are never rewritten.
pub const Kind = enum {
    embed,
    ple_lookup,
    ple_gate,
    ple_conv,
    hc_norm_none,
    hc_norm_plain,
    hc_norm_grouped,
    hc_down_row,
    hc_down_mma,
    hc_up_row,
    hc_up_mma,
    gdn,
    attn_prep,
    attn_parts,
    attn_merge,
    router,
    expert_gateup,
    expert_down,
    rms_rows,
    independent,
};

const Named = struct { prefix: []const u8, kind: Kind };

const named = [_]Named{
    .{ .prefix = "qa_embed_rows_", .kind = .embed },
    .{ .prefix = "qa_ple_lookup_", .kind = .ple_lookup },
    .{ .prefix = "q4_ple_gate_", .kind = .ple_gate },
    .{ .prefix = "q4_ple_conv_", .kind = .ple_conv },
    .{ .prefix = "q4_hc_norm_none_", .kind = .hc_norm_none },
    .{ .prefix = "q4_hc_norm_plain_", .kind = .hc_norm_plain },
    .{ .prefix = "q4_hc_norm_grouped_", .kind = .hc_norm_grouped },
    .{ .prefix = "qa_hc_down_row_", .kind = .hc_down_row },
    .{ .prefix = "qa_hc_down_mma_", .kind = .hc_down_mma },
    .{ .prefix = "qa_hc_up_row_", .kind = .hc_up_row },
    .{ .prefix = "qa_hc_up_mma_", .kind = .hc_up_mma },
    .{ .prefix = "q4_gdn_", .kind = .gdn },
    .{ .prefix = "q4_attn_prep_", .kind = .attn_prep },
    .{ .prefix = "q4_attn_parts_", .kind = .attn_parts },
    .{ .prefix = "q4_attn_merge_gate_", .kind = .attn_merge },
    .{ .prefix = "q4_router_float_", .kind = .router },
    .{ .prefix = "qa_expert_gateup_", .kind = .expert_gateup },
    .{ .prefix = "qa_expert_down_y_", .kind = .expert_down },
    .{ .prefix = "q4_rms_rows_", .kind = .rms_rows },
    .{ .prefix = "lane_qmm_", .kind = .independent },
    .{ .prefix = "q4_idx_", .kind = .independent },
};

/// The kind of a recorded role file, or null for a file no rule covers.
pub fn roleKind(file: []const u8) ?Kind {
    for (named) |n| if (std.mem.startsWith(u8, file, n.prefix)) return n.kind;
    return null;
}

/// A recorded `constexpr int` by name, its recorded value and the value it takes.
const Const = struct { []const u8, usize, usize };

/// Input values one down tile reads, so the up kernel sums this many split-K partials per output.
const tile_values = 1024;

fn splits(sh: Shape) usize {
    return sh.wide() / tile_values;
}

/// `before` and `after` are one format printed at the recorded and the target values; `before` must occur once.
fn swap(m: Allocator, text: []const u8, comptime fmt: []const u8, from: anytype, to: anytype) ![]u8 {
    return edit.once(m, text, try std.fmt.allocPrint(m, fmt, from), try std.fmt.allocPrint(m, fmt, to));
}

/// `swap` inside the one function `name`: the same text in another function is left for that function's own swap.
fn swapIn(m: Allocator, text: []const u8, name: []const u8, comptime fmt: []const u8, from: anytype, to: anytype) ![]u8 {
    const body = try edit.function(text, name);
    const at = @intFromPtr(body.ptr) - @intFromPtr(text.ptr);
    const patched = try swap(m, body, fmt, from, to);
    return std.mem.concat(m, u8, &.{ text[0..at], patched, text[at + body.len ..] });
}

/// `swap` of one text whose result is the only allocation made from `a`.
fn single(a: Allocator, text: []const u8, comptime fmt: []const u8, from: anytype, to: anytype) ![]const u8 {
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    const m = scratch.allocator();
    return edit.once(a, text, try std.fmt.allocPrint(m, fmt, from), try std.fmt.allocPrint(m, fmt, to));
}

fn constants(m: Allocator, text: []const u8, list: []const Const) ![]const u8 {
    var out = text;
    for (list) |c| out = try swap(m, out, "constexpr int {s} = {d};", .{ c[0], c[1] }, .{ c[0], c[2] });
    return out;
}

/// The down projection's width: attention and MLP hyper-connections add a weight a stream, the final mix has none.
fn downWidth(m: Allocator, text: []const u8, s: Shape) !Const {
    const with_streams = try std.fmt.allocPrint(m, "constexpr int ND = {d};", .{rec.hcDownWidth()});
    if (std.mem.count(u8, text, with_streams) == 1) return .{ "ND", rec.hcDownWidth(), s.hcDownWidth() };
    return .{ "ND", rec.hc_lowrank, s.hc_lowrank };
}

/// The MTP head's norms are one stream wide or all of them: the recorded width says which this file is.
fn rmsRows(m: Allocator, text: []const u8, s: Shape) ![]const u8 {
    const fmt = "constexpr int W = {d};\n  constexpr int G = {d};\n  constexpr int SW = {d};";
    const one = try std.fmt.allocPrint(m, fmt, .{ rec.hidden, rec.hidden, rec.hidden });
    const all = std.mem.count(u8, text, one) == 1;
    const from = if (all) rec.hidden else rec.wide();
    const to = if (all) s.hidden else s.wide();
    return swap(m, text, fmt, .{ from, from, from }, .{ to, to, to });
}

fn retarget(m: Allocator, kind: Kind, s: Shape, t: []const u8) ![]const u8 {
    const hidden: Const = .{ "D", rec.hidden, s.hidden };
    return switch (kind) {
        .embed => constants(m, t, &.{.{ "DIMS", rec.hidden, s.hidden }}),
        .ple_lookup => constants(m, t, &.{.{ "DIMS", rec.ngramRowDim(), s.ngramRowDim() }}),
        .ple_gate, .ple_conv, .hc_norm_none, .hc_norm_plain => constants(m, t, &.{hidden}),
        .hc_norm_grouped => constants(m, t, &.{ hidden, .{ "TOPK", rec.topk, s.topk }, .{ "NL", rec.routerRows(), s.routerRows() } }),
        .hc_down_row, .hc_down_mma => constants(m, t, &.{ hidden, try downWidth(m, t, s) }),
        .hc_up_mma => constants(m, t, &.{ hidden, .{ "LOW", rec.hc_lowrank, s.hc_lowrank }, try downWidth(m, t, s), .{ "KS", splits(rec), splits(s) } }),
        .hc_up_row => blk: {
            const text = try constants(m, t, &.{ hidden, .{ "LOW", rec.hc_lowrank, s.hc_lowrank }, try downWidth(m, t, s), .{ "KS", splits(rec), splits(s) } });
            break :blk swap(m, text, "[[max_total_threads_per_threadgroup({d})]]", .{rec.hc_lowrank}, .{s.hc_lowrank});
        },
        .gdn => constants(m, t, &.{ .{ "NK", rec.key_heads, s.key_heads }, .{ "NV", rec.value_heads, s.value_heads } }),
        .attn_prep => constants(m, t, &.{ .{ "NQ", rec.heads, s.heads }, .{ "PW", rec.attnProjWidth(), s.attnProjWidth() } }),
        .attn_parts => constants(m, t, &.{.{ "H", rec.heads, s.heads }}),
        .attn_merge => constants(m, t, &.{ .{ "H", rec.heads, s.heads }, .{ "PW", rec.attnProjWidth(), s.attnProjWidth() } }),
        .router => constants(m, t, &.{ hidden, .{ "NE", rec.routerRows(), s.routerRows() } }),
        .expert_gateup => constants(m, t, &.{
            .{ "K", rec.hidden, s.hidden },
            .{ "N", rec.expert_width, s.expert_width },
            .{ "TOPK", rec.topk, s.topk },
            .{ "NE", rec.experts, s.experts },
            .{ "NL", rec.routerRows(), s.routerRows() },
        }),
        .expert_down => constants(m, t, &.{ .{ "NI", rec.expert_width, s.expert_width }, hidden, .{ "TOPK", rec.topk, s.topk } }),
        .rms_rows => rmsRows(m, t, s),
        .independent => t,
    };
}

/// A recorded role file at shape `s`: the text itself for 125B or a shape-free file, else its constants swapped.
pub fn decodeRole(a: Allocator, s: Shape, file: []const u8, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    const kind = roleKind(file) orelse return error.UnknownRoleSource;
    if (kind == .independent) return text;
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    return a.dupe(u8, try retarget(scratch.allocator(), kind, s, text));
}

/// Where a layer's value and index keys sit in an attention projection row: after the q/gate pairs and the keys.
fn valueOffset(sh: Shape) usize {
    return 2 * sh.attnWidth() + sh.kvWidth();
}

fn indexOffset(sh: Shape) usize {
    return 2 * sh.attnWidth() + 2 * sh.kvWidth() + sh.index_heads * sh.index_dim;
}

/// The replay glue kernels (KV write, stream broadcast add, MTP row take) at shape `s`.
pub fn glue(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    const m = scratch.allocator();
    const h = rec.hidden;
    var t = try swap(m, text, "// x [R, 4 * {d}] = e [R, {d}] broadcast over the streams + hs [4R, {d}] (MLX's bf16 add)", .{ h, h, h }, .{ s.hidden, s.hidden, s.hidden });
    t = try swap(m, t, "  vals[at] = p[r * {d} + {d} + j];", .{ rec.attnProjWidth(), valueOffset(rec) }, .{ s.attnProjWidth(), valueOffset(s) });
    t = try swap(m, t, "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * {d} + {d} + j];", .{ rec.attnProjWidth(), indexOffset(rec) }, .{ s.attnProjWidth(), indexOffset(s) });
    t = try swap(m, t, "  x[i] = bfloat(float(e[(i / {d}) * {d} + i % {d}]) + float(hs[i]));", .{ rec.wide(), h, h }, .{ s.wide(), s.hidden, s.hidden });
    t = try swap(m, t, "  if (i < {d}) aout[i] = aout[k * {d} + i];", .{ rec.attnWidth(), rec.attnWidth() }, .{ s.attnWidth(), s.attnWidth() });
    t = try swap(m, t, "  h[i] = h[k * {d} + i];", .{rec.wide()}, .{s.wide()});
    return a.dupe(u8, t);
}

/// The decode DeltaNet window step (`fz_gdn`) at shape `s`.
pub fn gdn(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    const fmt = "constant constexpr int GDN_NK = {d}, GDN_NV = {d}, GDN_DK = {d}, GDN_DV = {d}, GDN_TAPS = {d}, GDN_MAXR = 16;";
    return single(a, text, fmt, .{ rec.key_heads, rec.value_heads, rec.key_dim, rec.value_dim, rec.conv }, .{ s.key_heads, s.value_heads, s.key_dim, s.value_dim, s.conv });
}

fn heads(sh: Shape) struct { usize, usize, usize, usize } {
    return .{ sh.key_heads, sh.value_heads, sh.key_dim, sh.value_dim };
}

/// The prompt-chunk kernels (hyper-connection pieces, router rows, expert sort, DeltaNet scans) at shape `s`.
pub fn prompt(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    const m = scratch.allocator();
    const hc = "constexpr int S = 4, D = {d}, W = S * D;";
    var t = try swapIn(m, text, "pf_hc_normed(", hc, .{rec.hidden}, .{s.hidden});
    t = try swapIn(m, t, "pf_hc_act(", "constexpr int S = 4, LOW = {d};", .{rec.hc_lowrank}, .{s.hc_lowrank});
    t = try swapIn(m, t, "pf_hc_mix(", hc, .{rec.hidden}, .{s.hidden});
    t = try swapIn(m, t, "pf_router(", "constexpr int K = {d}, NL = {d};", .{ rec.hidden, rec.routerRows() }, .{ s.hidden, s.routerRows() });
    t = try swapIn(m, t, "pf_route(", "constexpr int TOPK = {d}, NE = {d}, NL = {d};", .{ rec.topk, rec.experts, rec.routerRows() }, .{ s.topk, s.experts, s.routerRows() });
    t = try swapIn(m, t, "pf_offsets(", "threadgroup int counts[{d}];", .{rec.experts}, .{s.experts});
    t = try swapIn(m, t, "pf_gather_rows(", "constexpr int K = {d}, TOPK = {d};", .{ rec.hidden, rec.topk }, .{ s.hidden, s.topk });
    t = try swapIn(m, t, "pf_scatter_y(", "constexpr int D = {d}, TOPK = {d}, SLOTS = TOPK + 1;", .{ rec.hidden, rec.topk }, .{ s.hidden, s.topk });
    const dims = "constexpr int NK = {d}, NV = {d}, DK = {d}, DV = {d}";
    t = try swapIn(m, t, "pf_gdn_pre(", dims ++ ", TAPS = {d};", .{ rec.key_heads, rec.value_heads, rec.key_dim, rec.value_dim, rec.conv }, .{ s.key_heads, s.value_heads, s.key_dim, s.value_dim, s.conv });
    t = try swapIn(m, t, "pf_gdn_scan(", dims ++ ";", heads(rec), heads(s));
    t = try swapIn(m, t, "pf_gdn_scan4(", dims ++ ", NR = 4;", heads(rec), heads(s));
    t = try swapIn(m, t, "pf_gdn_scan8(", dims ++ ", NR = 4;", heads(rec), heads(s));
    t = try swapIn(m, t, "pf_gdn_post(", dims ++ ";", heads(rec), heads(s));
    return a.dupe(u8, t);
}

/// Sparse prompt attention (`tf_sattn_nax`): query heads, their key-head group and the projection row width.
pub fn sattn(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    const fmt = "constexpr int D = {d}, H = {d}, GQA = {d}, BK = 32, KW = 2051, PW = {d}, DS = 64;";
    return single(a, text, fmt, .{ rec.head_dim, rec.heads, rec.heads / rec.kv_heads, rec.attnProjWidth() }, .{ s.head_dim, s.heads, s.heads / s.kv_heads, s.attnProjWidth() });
}

/// Causal prompt attention (`tf_attn256_nax`): query heads, their key-head group and the projection row width.
pub fn attn256(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    const fmt = "constexpr int BQ = 64, BK = 32, D = {d}, H = {d}, GQA = {d}, PW = {d};";
    return single(a, text, fmt, .{ rec.head_dim, rec.heads, rec.heads / rec.kv_heads, rec.attnProjWidth() }, .{ s.head_dim, s.heads, s.heads / s.kv_heads, s.attnProjWidth() });
}

/// Multimodal attention prep (`fn_attn_prep_mrope`): query heads and attention projection width.
pub fn mrope(a: Allocator, s: Shape, text: []const u8) ![]const u8 {
    if (s.id == .flashnext_125b) return text;
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    return a.dupe(u8, try constants(scratch.allocator(), text, &.{
        .{ "NQ", rec.heads, s.heads },
        .{ "PW", rec.attnProjWidth(), s.attnProjWidth() },
    }));
}
