//! Frozen approved-main source and one tile-order control for exact one-row attention.
const std = @import("std");
pub const baseline = @embedFile("baselines/inkling2_prompt_c13f43e3df.metal.txt");
pub const baseline_sha256 = "d0bd224cebdb888fdb52d29677c5559071328b7d3759c4c798e25a5f435d633a";
const changes = [_][2][]const u8{ .{ "  const uint kvh = tg.y, c = a.c0 + tg.z, b_lo = c * a.chunk;", "  const uint kvh = BY_HEAD ? tg.y / group : tg.y, selected = tg.y % group;\n  const uint c = a.c0 + tg.z, b_lo = c * a.chunk;" }, .{ "home, row_a < total, row_b < total);", "home, row_a < total && (!BY_HEAD || row_a % group == selected),\n            row_b < total && (!BY_HEAD || row_b % group == selected));" }, .{ "const bool row_live = row < total;", "const bool row_live = row < total && (!BY_HEAD || row % group == selected);" }, .{ "    if (row >= total) continue;", "    if (row >= total || (BY_HEAD && row % group != selected)) continue;" }, .{ "    if (row >= total || b_lo > uint(s.p0) + row / group) continue;", "    if (row >= total || (BY_HEAD && row % group != selected) || b_lo > uint(s.p0) + row / group) continue;" } };
pub fn body(text: []const u8) []const u8 {
    const start = std.mem.indexOf(u8, text, "  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];").?;
    const end = std.mem.indexOfPos(u8, text, start, "\n}").?;
    return text[start..end];
}
/// Remove only integer head ownership and row-live predicates; no floating operation is normalized.
pub fn canonical(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var owned = try a.dupe(u8, body(text));
    errdefer a.free(owned);
    for (changes) |change| {
        if (std.mem.count(u8, owned, change[1]) != 1) return error.DecodeSourceChanged;
        const next = try std.mem.replaceOwned(u8, a, owned, change[1], change[0]);
        a.free(owned);
        owned = next;
    }
    return owned;
}
/// Swap the second and third 64-key tiles inside the first subchunk, leaving every key present.
pub fn reorder(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const needle = "  for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {";
    const at = std.mem.indexOf(u8, text, needle) orelse return error.DecodeSourceChanged;
    const bad =
        \\  for (uint step = b_lo; step <= k_hi; step += KEYS) {
        \\    const uint delta = step - b_lo;
        \\    const uint kt = (k_hi - b_lo >= 2 * KEYS && delta == KEYS) ? step + KEYS
        \\        : (k_hi - b_lo >= 2 * KEYS && delta == 2 * KEYS) ? step - KEYS : step;
    ;
    return std.mem.concat(a, u8, &.{ text[0..at], bad, text[at + needle.len ..] });
}

/// Gate 1 requests five fixture rows; one decode row has 24 heads in which to plant every nonfinite class.
pub fn gateRows(requested: usize, nonfinite: bool) ?usize {
    return if (requested == 1 or (nonfinite and requested == 5)) 1 else null;
}
