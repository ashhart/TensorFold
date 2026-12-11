//! Retargeted 35B Metal texts and role grids are exact; 125B passes through untouched; moved boundaries are refused.
const std = @import("std");
const ks = @import("kernel_sources");
const shape = @import("flashnext_memory").shape;
const roles_gen = @import("roles_gen.zig");
const sources = @import("shape_sources.zig");
const roles = @import("shape_roles.zig");
const variants = @import("variants.zig");
const glue_text = @import("replay_glue_source.zig").text;

const big = shape.flashnext_125b;
const small = shape.qwen4_35b;
const Entry = roles_gen.Entry;

fn starts(text: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, text, prefix);
}

fn same(want: []const u8, got: []const u8) !void {
    try std.testing.expectEqual(@intFromPtr(want.ptr), @intFromPtr(got.ptr));
    try std.testing.expectEqual(want.len, got.len);
}

fn rawOf(file: []const u8) ![]const u8 {
    for (ks.flashnext_gen.sources) |s| if (std.mem.eql(u8, s.name, file)) return s.text;
    return error.NoSource;
}

fn firstWith(prefix: []const u8) !ks.flashnext_gen.Source {
    for (ks.flashnext_gen.sources) |s| if (starts(s.name, prefix)) return s;
    return error.NoSource;
}

/// One recorded text and the text it becomes; `times` is how often the recorded text occurs.
const Swap = struct { from: []const u8, to: []const u8, times: usize = 1 };

fn decl(comptime name: []const u8, comptime from: usize, comptime to: usize) Swap {
    const fmt = "constexpr int {s} = {d};";
    return .{ .from = std.fmt.comptimePrint(fmt, .{ name, from }), .to = std.fmt.comptimePrint(fmt, .{ name, to }) };
}

fn widths(comptime from: usize, comptime to: usize) Swap {
    const fmt = "constexpr int W = {d};\n  constexpr int G = {d};\n  constexpr int SW = {d};";
    return .{ .from = std.fmt.comptimePrint(fmt, .{ from, from, from }), .to = std.fmt.comptimePrint(fmt, .{ to, to, to }) };
}

/// `text` with every swap applied, after checking each `from` occurs exactly as often as its row says.
fn swapped(a: std.mem.Allocator, text: []const u8, list: []const Swap) ![]const u8 {
    var out = text;
    for (list) |w| {
        try std.testing.expectEqual(w.times, std.mem.count(u8, out, w.from));
        out = try std.mem.replaceOwned(u8, a, out, w.from, w.to);
    }
    return out;
}

test "shape sources: 125B texts come back as the same bytes and nothing is allocated" {
    var none = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const a = none.allocator();
    for (ks.flashnext_gen.sources) |src| try same(src.text, try sources.decodeRole(a, big, src.name, src.text));
    try same(glue_text, try sources.glue(a, big, glue_text));
    try same(ks.flashnext_gdn, try sources.gdn(a, big, ks.flashnext_gdn));
    try same(ks.flashnext_prompt, try sources.prompt(a, big, ks.flashnext_prompt));
    try same(ks.flashnext_attn, try sources.sattn(a, big, ks.flashnext_attn));
    try same(ks.flashnext_qmm6, try sources.attn256(a, big, ks.flashnext_qmm6));
}

const d = decl("D", 2560, 2048);
const topk = decl("TOPK", 10, 8);
const nl = decl("NL", 513, 257);
const low = decl("LOW", 320, 256);
const splits = decl("KS", 10, 8);
const threads: Swap = .{ .from = "[[max_total_threads_per_threadgroup(320)]]", .to = "[[max_total_threads_per_threadgroup(256)]]" };

/// Recorded files by name prefix (and the declaration that tells variants apart): the constants they must swap.
const Rule = struct { file: []const u8, when: []const u8 = "", swaps: []const Swap };

const rules = [_]Rule{
    .{ .file = "qa_embed_rows_", .swaps = &.{decl("DIMS", 2560, 2048)} },
    .{ .file = "qa_ple_lookup_", .swaps = &.{decl("DIMS", 160, 128)} },
    .{ .file = "q4_ple_gate_", .swaps = &.{d} },
    .{ .file = "q4_ple_conv_", .swaps = &.{d} },
    .{ .file = "q4_hc_norm_none_", .swaps = &.{d} },
    .{ .file = "q4_hc_norm_plain_", .swaps = &.{d} },
    .{ .file = "q4_hc_norm_grouped_", .swaps = &.{ d, topk, nl } },
    .{ .file = "qa_hc_down_row_", .when = "ND = 324;", .swaps = &.{ d, decl("ND", 324, 260) } },
    .{ .file = "qa_hc_down_row_", .when = "ND = 320;", .swaps = &.{ d, decl("ND", 320, 256) } },
    .{ .file = "qa_hc_down_mma_", .when = "ND = 324;", .swaps = &.{ d, decl("ND", 324, 260) } },
    .{ .file = "qa_hc_down_mma_", .when = "ND = 320;", .swaps = &.{ d, decl("ND", 320, 256) } },
    .{ .file = "qa_hc_up_row_", .when = "ND = 324;", .swaps = &.{ d, low, splits, decl("ND", 324, 260), threads } },
    .{ .file = "qa_hc_up_row_", .when = "ND = 320;", .swaps = &.{ d, low, splits, decl("ND", 320, 256), threads } },
    .{ .file = "qa_hc_up_mma_", .when = "ND = 324;", .swaps = &.{ d, low, splits, decl("ND", 324, 260) } },
    .{ .file = "qa_hc_up_mma_", .when = "ND = 320;", .swaps = &.{ d, low, splits, decl("ND", 320, 256) } },
    .{ .file = "q4_gdn_", .swaps = &.{decl("NV", 48, 32)} },
    .{ .file = "q4_attn_prep_", .swaps = &.{ decl("NQ", 24, 16), decl("PW", 13952, 9856) } },
    .{ .file = "q4_attn_parts_", .swaps = &.{decl("H", 24, 16)} },
    .{ .file = "q4_attn_merge_gate_", .swaps = &.{ decl("H", 24, 16), decl("PW", 13952, 9856) } },
    .{ .file = "q4_router_float_", .swaps = &.{ d, decl("NE", 513, 257) } },
    .{ .file = "qa_expert_gateup_", .swaps = &.{ decl("K", 2560, 2048), decl("N", 640, 512), topk, decl("NE", 512, 256), nl } },
    .{ .file = "qa_expert_down_y_", .swaps = &.{ decl("NI", 640, 512), d, topk } },
    .{ .file = "q4_rms_rows_", .when = "constexpr int W = 2560;", .swaps = &.{widths(2560, 2048)} },
    .{ .file = "q4_rms_rows_", .when = "constexpr int W = 10240;", .swaps = &.{widths(10240, 8192)} },
};

fn independent(name: []const u8) bool {
    return starts(name, "lane_qmm_") or starts(name, "q4_idx_");
}

test "shape sources: each 35B decode file is its recorded text with exactly the listed constants swapped" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var adapted: usize = 0;
    var untouched: usize = 0;
    for (ks.flashnext_gen.sources) |src| {
        const out = try sources.decodeRole(a, small, src.name, src.text);
        if (independent(src.name)) {
            try same(src.text, out);
            untouched += 1;
            continue;
        }
        var hits: usize = 0;
        for (rules) |rule| {
            if (!starts(src.name, rule.file) or std.mem.indexOf(u8, src.text, rule.when) == null) continue;
            hits += 1;
            try std.testing.expectEqualStrings(try swapped(a, src.text, rule.swaps), out);
        }
        try std.testing.expectEqual(@as(usize, 1), hits); // a file no rule covers, or two rules cover, is a gap here
        adapted += 1;
    }
    try std.testing.expectEqual(@as(usize, 28), adapted);
    try std.testing.expectEqual(@as(usize, 21), untouched);
}

const hc_widths = [_]Swap{ decl("BITS", 6, 8), decl("GS", 32, 64) };
const expert_widths = [_]Swap{ decl("WB", 6, 8), decl("WG", 32, 64), decl("SWB", 6, 8), decl("SWG", 32, 64) };
const hc_consts = [_]variants.Const{ .{ .name = "BITS", .value = 8 }, .{ .name = "GS", .value = 64 } };
const expert_consts = [_]variants.Const{ .{ .name = "WB", .value = 8 }, .{ .name = "WG", .value = 64 }, .{ .name = "SWB", .value = 8 }, .{ .name = "SWG", .value = 64 } };

test "shape sources: variants patch 8-bit group-64 widths onto the adapted sources and change nothing else" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var patched: usize = 0;
    for (ks.flashnext_gen.sources) |src| {
        const experts = starts(src.name, "qa_expert_");
        const dense = starts(src.name, "qa_embed_rows_") or starts(src.name, "qa_ple_lookup_") or starts(src.name, "qa_hc_");
        if (!experts and !dense) continue;
        const text = try sources.decodeRole(a, small, src.name, src.text);
        const consts: []const variants.Const = if (experts) &expert_consts else &hc_consts;
        const out = try variants.source(a, text, consts, false, false, std.mem.indexOf(u8, src.name, "gateup") != null, false);
        try std.testing.expectEqualStrings(try swapped(a, text, if (experts) &expert_widths else &hc_widths), out);
        patched += 1;
    }
    try std.testing.expectEqual(@as(usize, 15), patched);
}

const glue_swaps = [_]Swap{
    .{ .from = "// x [R, 4 * 2560] = e [R, 2560] broadcast over the streams + hs [4R, 2560] (MLX's bf16 add)", .to = "// x [R, 4 * 2048] = e [R, 2048] broadcast over the streams + hs [4R, 2048] (MLX's bf16 add)" },
    .{ .from = "  vals[at] = p[r * 13952 + 12800 + j];", .to = "  vals[at] = p[r * 9856 + 8704 + j];" },
    .{ .from = "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * 13952 + 13824 + j];", .to = "  if (j < 128) raw[(pos + r) * 128 + j] = p[r * 9856 + 9728 + j];" },
    .{ .from = "  x[i] = bfloat(float(e[(i / 10240) * 2560 + i % 2560]) + float(hs[i]));", .to = "  x[i] = bfloat(float(e[(i / 8192) * 2048 + i % 2048]) + float(hs[i]));" },
    .{ .from = "  if (i < 6144) aout[i] = aout[k * 6144 + i];", .to = "  if (i < 4096) aout[i] = aout[k * 4096 + i];" },
    .{ .from = "  h[i] = h[k * 10240 + i];", .to = "  h[i] = h[k * 8192 + i];" },
};

const gdn_swaps = [_]Swap{.{
    .from = "constant constexpr int GDN_NK = 16, GDN_NV = 48, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;",
    .to = "constant constexpr int GDN_NK = 16, GDN_NV = 32, GDN_DK = 128, GDN_DV = 128, GDN_TAPS = 4, GDN_MAXR = 16;",
}};

const prompt_swaps = [_]Swap{
    .{ .from = "constexpr int S = 4, D = 2560, W = S * D;", .to = "constexpr int S = 4, D = 2048, W = S * D;", .times = 2 },
    .{ .from = "constexpr int S = 4, LOW = 320;", .to = "constexpr int S = 4, LOW = 256;" },
    .{ .from = "constexpr int K = 2560, NL = 513;", .to = "constexpr int K = 2048, NL = 257;" },
    .{ .from = "constexpr int TOPK = 10, NE = 512, NL = 513;", .to = "constexpr int TOPK = 8, NE = 256, NL = 257;" },
    .{ .from = "threadgroup int counts[512];", .to = "threadgroup int counts[256];" },
    .{ .from = "constexpr int K = 2560, TOPK = 10;", .to = "constexpr int K = 2048, TOPK = 8;" },
    .{ .from = "constexpr int D = 2560, TOPK = 10, SLOTS = TOPK + 1;", .to = "constexpr int D = 2048, TOPK = 8, SLOTS = TOPK + 1;" },
    .{ .from = "constexpr int NK = 16, NV = 48, DK = 128, DV = 128, TAPS = 4;", .to = "constexpr int NK = 16, NV = 32, DK = 128, DV = 128, TAPS = 4;" },
    .{ .from = "constexpr int NK = 16, NV = 48, DK = 128, DV = 128;", .to = "constexpr int NK = 16, NV = 32, DK = 128, DV = 128;", .times = 2 },
    .{ .from = "constexpr int NK = 16, NV = 48, DK = 128, DV = 128, NR = 4;", .to = "constexpr int NK = 16, NV = 32, DK = 128, DV = 128, NR = 4;", .times = 2 },
};

const sattn_swaps = [_]Swap{.{
    .from = "constexpr int D = 256, H = 24, GQA = 12, BK = 32, KW = 2051, PW = 13952, DS = 64;",
    .to = "constexpr int D = 256, H = 16, GQA = 8, BK = 32, KW = 2051, PW = 9856, DS = 64;",
}};

const attn256_swaps = [_]Swap{.{
    .from = "constexpr int BQ = 64, BK = 32, D = 256, H = 24, GQA = 12, PW = 13952;",
    .to = "constexpr int BQ = 64, BK = 32, D = 256, H = 16, GQA = 8, PW = 9856;",
}};

const mrope_swaps = [_]Swap{
    .{ .from = "constexpr int NQ = 24;", .to = "constexpr int NQ = 16;" },
    .{ .from = "constexpr int PW = 13952;", .to = "constexpr int PW = 9856;" },
};

test "shape sources: the 35B glue, GDN, prompt, attention and mrope texts swap exactly the shape constants" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const glue = try sources.glue(a, small, glue_text);
    try std.testing.expectEqualStrings(try swapped(a, glue_text, &glue_swaps), glue);
    for ([_][]const u8{ "13952", "12800", "13824", "10240", "6144", "2560" }) |stale| try std.testing.expect(std.mem.indexOf(u8, glue, stale) == null);
    try std.testing.expectEqualStrings(try swapped(a, ks.flashnext_gdn, &gdn_swaps), try sources.gdn(a, small, ks.flashnext_gdn));
    try std.testing.expectEqualStrings(try swapped(a, ks.flashnext_prompt, &prompt_swaps), try sources.prompt(a, small, ks.flashnext_prompt));
    try std.testing.expectEqualStrings(try swapped(a, ks.flashnext_attn, &sattn_swaps), try sources.sattn(a, small, ks.flashnext_attn));
    try std.testing.expectEqualStrings(try swapped(a, ks.flashnext_qmm6, &attn256_swaps), try sources.attn256(a, small, ks.flashnext_qmm6));
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const big_mrope = try sources.mrope(failing.allocator(), big, ks.flashnext_mrope);
    try std.testing.expectEqual(ks.flashnext_mrope.ptr, big_mrope.ptr);
    try std.testing.expect(!failing.has_induced_failure);
    const small_mrope = try sources.mrope(a, small, ks.flashnext_mrope);
    try std.testing.expectEqualStrings(try swapped(a, ks.flashnext_mrope, &mrope_swaps), small_mrope);
    for ([_][]const u8{ "NQ = 24;", "PW = 13952;" }) |stale| try std.testing.expect(std.mem.indexOf(u8, small_mrope, stale) == null);
    const cached_mrope = try @import("rotary_cache.zig").source(a, small_mrope, true);
    try std.testing.expect(std.mem.indexOf(u8, cached_mrope, "TF_ROPE_ENABLE") != null);
    try std.testing.expect(std.mem.indexOf(u8, cached_mrope, "constexpr int NQ = 16;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cached_mrope, "constexpr int PW = 9856;") != null);
}

fn refused(a: std.mem.Allocator, adapter: anytype, text: []const u8, boundary: []const u8) !void {
    const moved = try std.mem.replaceOwned(u8, a, text, boundary, "constexpr int moved = 0;");
    try std.testing.expectError(error.HybridGeometrySourceChanged, adapter(a, small, moved));
    const doubled = try std.mem.concat(a, u8, &.{ text, "\n", boundary, "\n" });
    try std.testing.expectError(error.HybridGeometrySourceChanged, adapter(a, small, doubled));
}

test "shape sources: a moved, doubled or already adapted boundary is refused, never compiled around" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const row = try firstWith("qa_hc_up_row_");
    const moved = try std.mem.replaceOwned(u8, a, row.text, "constexpr int LOW = 320;", "constexpr int LOW = 321;");
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.decodeRole(a, small, row.name, moved));
    const doubled = try std.mem.concat(a, u8, &.{ row.text, "\nconstexpr int LOW = 320;\n" });
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.decodeRole(a, small, row.name, doubled));
    const once = try sources.decodeRole(a, small, row.name, row.text);
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.decodeRole(a, small, row.name, once));
    try std.testing.expectError(error.UnknownRoleSource, sources.decodeRole(a, small, "mystery_0123456789abcdef.metal", row.text));
    try refused(a, sources.glue, glue_text, glue_swaps[1].from);
    try refused(a, sources.gdn, ks.flashnext_gdn, gdn_swaps[0].from);
    try refused(a, sources.sattn, ks.flashnext_attn, sattn_swaps[0].from);
    try refused(a, sources.attn256, ks.flashnext_qmm6, attn256_swaps[0].from);
    try refused(a, sources.mrope, ks.flashnext_mrope, mrope_swaps[0].from);
    try refused(a, sources.mrope, ks.flashnext_mrope, mrope_swaps[1].from);
    const mrope_once = try sources.mrope(a, small, ks.flashnext_mrope);
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.mrope(a, small, mrope_once));
    const counts = try std.mem.replaceOwned(u8, a, ks.flashnext_prompt, "threadgroup int counts[512];", "threadgroup int counts[511];");
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.prompt(a, small, counts));
    const twice = try std.mem.concat(a, u8, &.{ ks.flashnext_prompt, "\n// pf_offsets(\n" });
    try std.testing.expectError(error.HybridGeometrySourceChanged, sources.prompt(a, small, twice));
}

fn rowsOf(site: []const u8) !usize {
    const bar = std.mem.lastIndexOfScalar(u8, site, '|') orelse return error.NoRows;
    return std.fmt.parseInt(usize, site[bar + 1 ..], 10);
}

/// The 35B grid and threadgroup of a role by the shape formulas, null for the roles that read no shape.
fn want35(e: Entry) !?[2][3]u32 {
    const f = e.file;
    const r: u32 = @intCast(try rowsOf(e.site));
    const mix = std.mem.endsWith(u8, e.site[0..std.mem.lastIndexOfScalar(u8, e.site, '|').?], "mix");
    if (starts(f, "qa_embed_rows_") or starts(f, "q4_hc_norm_")) return .{ .{ 2048, r, 1 }, .{ 256, 1, 1 } };
    if (starts(f, "qa_ple_lookup_")) return .{ .{ 128, 16, r }, .{ 128, 1, 1 } };
    if (starts(f, "q4_ple_gate_")) return .{ .{ 1024, r, 1 }, .{ 256, 1, 1 } };
    if (starts(f, "q4_ple_conv_")) return .{ .{ 8192, r, 1 }, .{ 256, 1, 1 } };
    if (starts(f, "qa_hc_down_row_")) return .{ .{ if (mix) 8 * 1024 else 9 * 1024, 8, r }, .{ 1024, 1, 1 } };
    if (starts(f, "qa_hc_down_mma_")) return .{ .{ if (mix) 32 * 256 else 33 * 256, 8, (r + 7) / 8 }, .{ 256, 1, 1 } };
    if (starts(f, "qa_hc_up_row_")) return .{ .{ 65536, 1, r }, .{ 256, 1, 1 } };
    if (starts(f, "qa_hc_up_mma_")) return .{ .{ if (r <= 4) 256 * 128 else 128 * 128, (r + 7) / 8, 1 }, .{ 128, 1, 1 } };
    if (starts(f, "q4_gdn_")) return .{ .{ 32768, 1, 1 }, .{ 1024, 1, 1 } };
    if (starts(f, "q4_attn_prep_")) return .{ .{ 256, 22, r }, .{ 256, 1, 1 } };
    if (starts(f, "q4_attn_parts_")) return .{ .{ 4096, r, 16 }, .{ 256, 1, 1 } };
    if (starts(f, "q4_attn_merge_gate_")) return .{ .{ 256, 16, r }, .{ 256, 1, 1 } };
    if (starts(f, "q4_router_float_")) return .{ .{ 8448, 1, 1 }, .{ 256, 1, 1 } };
    if (starts(f, "qa_expert_gateup_")) return .{ .{ 64, 64, r * 9 }, .{ 64, 1, 1 } };
    if (starts(f, "qa_expert_down_y_")) return .{ .{ 64, 256, (r * 9 + 1) / 2 }, .{ 64, 1, 1 } };
    return null;
}

test "shape roles: 125B entries are the recorded ones and the formulas reproduce every recorded grid" {
    for (&roles_gen.entries) |e| {
        try std.testing.expect(std.meta.eql(e, roles.entryFor(big, e)));
        const rebuilt = roles.derived(big, e);
        try std.testing.expectEqual(e.grid, rebuilt.grid);
        try std.testing.expectEqual(e.tg, rebuilt.tg);
    }
}

test "shape roles: every 35B grid and threadgroup is the exact formula and no other field moves" {
    var specialized: usize = 0;
    for (&roles_gen.entries) |e| {
        const got = roles.entryFor(small, e);
        try std.testing.expect(std.mem.eql(u8, e.site, got.site) and std.mem.eql(u8, e.function, got.function) and std.mem.eql(u8, e.file, got.file));
        try std.testing.expect(e.inputs.ptr == got.inputs.ptr and e.outputs.ptr == got.outputs.ptr and e.meta.ptr == got.meta.ptr);
        if (try want35(e)) |want| {
            try std.testing.expectEqual(want[0], got.grid);
            try std.testing.expectEqual(want[1], got.tg);
            specialized += 1;
        } else {
            // an unclassified role would land here
            try std.testing.expect(independent(e.file) or starts(e.file, "q4_rms_rows_"));
            try std.testing.expectEqual(e.grid, got.grid);
            try std.testing.expectEqual(e.tg, got.tg);
        }
    }
    try std.testing.expectEqual(@as(usize, 576), specialized);
}

fn declared(text: []const u8, name: []const u8) !usize {
    var buf: [48]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "constexpr int {s} = ", .{name});
    const at = (std.mem.indexOf(u8, text, key) orelse return error.NoConstant) + key.len;
    var end = at;
    while (std.ascii.isDigit(text[end])) end += 1;
    return std.fmt.parseInt(usize, text[at..end], 10);
}

test "shape roles: grids tile exactly what the adapted kernels declare and the down and up kernels agree" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cache: std.StringHashMapUnmanaged([]const u8) = .empty;
    const up_row = try firstWith("qa_hc_up_row_");
    const up = try sources.decodeRole(a, small, up_row.name, up_row.text);
    try std.testing.expectEqual(small.hidden, try declared(up, "D"));
    try std.testing.expectEqual(small.hidden / 256, 8); // the norm's partial sums per stream
    for (&roles_gen.entries) |e| {
        const f = e.file;
        if (independent(f) or starts(f, "q4_rms_rows_")) continue;
        const slot = try cache.getOrPut(a, f);
        if (!slot.found_existing) slot.value_ptr.* = try sources.decodeRole(a, small, f, try rawOf(f));
        const text = slot.value_ptr.*;
        const got = roles.entryFor(small, e);
        const g = got.grid;
        const t = got.tg;
        const r = try rowsOf(e.site);
        if (starts(f, "qa_hc_down_")) {
            const per: usize = if (starts(f, "qa_hc_down_row_")) 32 else 8;
            try std.testing.expectEqual((try declared(text, "ND") + per - 1) / per, g[0] / t[0]);
            try std.testing.expectEqual(try declared(up, "KS"), g[1]);
            try std.testing.expectEqual(try declared(text, "S") * try declared(text, "D") / 1024, g[1]);
            try std.testing.expectEqual(try declared(text, "D"), try declared(up, "D"));
        } else if (starts(f, "qa_hc_up_row_")) {
            try std.testing.expectEqual(try declared(text, "LOW"), t[0]);
            try std.testing.expectEqual(try declared(text, "D") / 8, g[0] / t[0]);
        } else if (starts(f, "qa_hc_up_mma_")) {
            try std.testing.expectEqual(try declared(text, "D") / try declared(text, "DT"), g[0] / t[0]);
            try std.testing.expectEqual(32 * try declared(text, "S"), t[0]);
        } else if (starts(f, "q4_gdn_")) {
            try std.testing.expectEqual(try declared(text, "NV"), g[0] / t[0]);
        } else if (starts(f, "q4_attn_prep_")) {
            try std.testing.expectEqual(try declared(text, "NQ") + try declared(text, "NKV") + try declared(text, "NI"), g[1]);
        } else if (starts(f, "q4_attn_parts_")) {
            try std.testing.expectEqual(try declared(text, "H") * try declared(text, "D"), g[0]);
        } else if (starts(f, "q4_attn_merge_gate_")) {
            try std.testing.expectEqual(try declared(text, "H"), g[1]);
        } else if (starts(f, "q4_router_float_")) {
            try std.testing.expectEqual((try declared(text, "NE") + 7) / 8, g[0] / t[0]);
            try std.testing.expectEqual(try declared(text, "T"), t[0]);
        } else if (starts(f, "qa_expert_gateup_")) {
            try std.testing.expectEqual(try declared(text, "N"), 8 * g[1]);
            try std.testing.expectEqual(r * (try declared(text, "TOPK") + try declared(text, "SHARED")), g[2]);
        } else if (starts(f, "qa_expert_down_y_")) {
            try std.testing.expectEqual(try declared(text, "D"), 8 * g[1]);
            try std.testing.expectEqual((r * (try declared(text, "TOPK") + 1) + 1) / try declared(text, "SG"), g[2]);
        } else if (starts(f, "qa_embed_rows_")) {
            try std.testing.expectEqual(try declared(text, "DIMS"), g[0]);
        } else if (starts(f, "qa_ple_lookup_")) {
            try std.testing.expectEqual(try declared(text, "DIMS"), g[0]);
            try std.testing.expectEqual(try declared(text, "DIMS"), t[0]);
            try std.testing.expectEqual(try declared(text, "H"), g[1]);
        } else if (starts(f, "q4_hc_norm_")) {
            try std.testing.expectEqual(try declared(text, "D"), g[0]);
        }
    }
}
