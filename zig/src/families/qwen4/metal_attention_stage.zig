//! Opt-in row-parallel verifier prep: QK RMSNorm, RoPE and the KV cache rows written by one dispatch.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const generation = @import("metal_attention_source.zig");

/// TF_Q4_ROWPAR_QKN=1 loads the staged prep on queues without the cache-write pipeline (default off; on for UTQ).
pub const env_name = "TF_Q4_ROWPAR_QKN";
pub const name = "qwen4_attn_prep_stage";
pub const threads: usize = 256;

/// Whether the switch is set; malformed values are refused rather than read as off.
pub fn chosen() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// `chosen` for a UTQ session, which has no cache-write pipeline: on unless set to 0.
pub fn chosenUtq() !bool {
    return @import("sys").environment.read(bool, env_name, true);
}

/// Threadgroups of a row past the prep's heads: one copies each value head, the last the index key.
pub fn extraGroups(g: qsa.Geometry) usize {
    return g.kv + 1;
}

/// Staged only where it writes what the blits would: no cache-write pipeline, text positions, no trace of the keys.
pub fn applies(loaded: bool, cache_pipe: bool, mrope: bool, need_scores: bool) bool {
    return loaded and !cache_pipe and !mrope and !need_scores;
}

const params_after = "  device bfloat16_t* IQ [[buffer(9)]],\n";
const params_added = "  device bfloat16_t* Vout [[buffer(10)]],\n  device bfloat16_t* Iout [[buffer(11)]],\n";
const row_line = "  const int r = int(threadgroup_position_in_grid.z);\n";
const copies =
    \\  if (head >= NQ + NKV + NI) {
    \\    const int ex = head - (NQ + NKV + NI);
    \\    if (ex < NKV) Vout[(size_t(r) * NKV + ex) * HD + d] = P[size_t(r) * PW + (2 * NQ + NKV + ex) * HD + d];
    \\    else for (int i = d; i < IHD; i += HD) Iout[size_t(r) * IHD + i] = P[size_t(r) * PW + 2 * (NQ + NKV) * HD + NI * IHD + i];
    \\    return;
    \\  }
    \\
;

/// The two raw stores in `copies` (destination, projection source): planted faults and contract tests edit these.
pub const copies_stored = [2][2][]const u8{
    .{ "Vout[(size_t(r) * NKV + ex) * HD + d]", "P[size_t(r) * PW + (2 * NQ + NKV + ex) * HD + d]" },
    .{ "Iout[size_t(r) * IHD + i]", "P[size_t(r) * PW + 2 * (NQ + NKV) * HD + NI * IHD + i]" },
};

/// The prep's text with its norm and RoPE lines unchanged, plus extra groups copying V and the index key raw.
pub fn fromPrep(a: std.mem.Allocator, prep: []const u8) ![]u8 {
    return fromPrepWith(@import("flashnext_sources"), a, prep);
}

pub fn fromPrepWith(comptime sources: type, a: std.mem.Allocator, prep: []const u8) ![]u8 {
    const edit = sources.geometry;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var text = try edit.once(mem, prep, "void qwen4_attn_prep(", "void " ++ name ++ "(");
    text = try edit.once(mem, text, params_after, params_after ++ params_added);
    text = try edit.once(mem, text, row_line, row_line ++ copies);
    return a.dupe(u8, text);
}

/// The library holding only the staged kernel for geometry `g`.
pub fn source(a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, g);
}

pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    const edit = sources.geometry;
    const base = try generation.sourceWith(sources, a, g);
    defer a.free(base);
    const stage = try fromPrepWith(sources, a, try edit.function(base, "void qwen4_attn_prep("));
    defer a.free(stage);
    return std.mem.concat(a, u8, &.{
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\nstruct TF_RotaryScalar { float frequency, angle, cosine, sine, co, si; };\n",
        try edit.function(base, "inline TF_RotaryScalar tf_rotary_scalar("),
        "\n",
        stage,
        "\n",
    });
}

const t = std.testing;
fn geometry() qsa.Geometry {
    return .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
}

test "Qwen4 rowpar QK-norm: the staged kernel keeps the prep's norm and RoPE text byte for byte" {
    const geometry_source = @import("flashnext_sources").geometry;
    const base = try generation.source(t.allocator, geometry());
    defer t.allocator.free(base);
    const prep = try geometry_source.function(base, "void qwen4_attn_prep(");
    const text = try source(t.allocator, geometry());
    defer t.allocator.free(text);
    const stage = try geometry_source.function(text, "void " ++ name ++ "(");
    const body_at = std.mem.indexOf(u8, prep, row_line).? + row_line.len;
    const stage_at = std.mem.indexOf(u8, stage, row_line ++ copies).? + row_line.len + copies.len;
    try t.expectEqualStrings(prep[body_at..], stage[stage_at..]);
    const head_end = std.mem.indexOf(u8, prep, params_after).?;
    const prep_open = std.mem.indexOf(u8, prep, "void qwen4_attn_prep(").? + "void qwen4_attn_prep(".len;
    const stage_open = std.mem.indexOf(u8, stage, "void " ++ name ++ "(").? + ("void " ++ name ++ "(").len;
    try t.expectEqualStrings(prep[prep_open..head_end], stage[stage_open..std.mem.indexOf(u8, stage, params_after).?]);
    try t.expectEqualStrings(prep[0..std.mem.indexOf(u8, prep, "void ").?], stage[0..std.mem.indexOf(u8, stage, "void ").?]);
    try @import("metal_control.zig").audit(text);
    try t.expect(std.mem.indexOf(u8, text, "constexpr int NKV = 4;") != null);
    try t.expectEqual(@as(usize, 5), extraGroups(geometry()));
}

test "Qwen4 rowpar QK-norm: only the blit fallback is replaced, and the switch is off unless set" {
    try t.expect(applies(true, false, false, false));
    for ([_][4]bool{ .{ false, false, false, false }, .{ true, true, false, false }, .{ true, false, true, false }, .{ true, false, false, true } }) |c| {
        try t.expect(!applies(c[0], c[1], c[2], c[3]));
    }
    const e = @import("sys").environment;
    try t.expectEqual(false, try e.value(bool, env_name, null, false));
    try t.expectEqual(true, try e.value(bool, env_name, "1", false));
    try t.expectEqual(false, try e.value(bool, env_name, "0", false));
    try t.expectError(error.InvalidEnvironment, e.value(bool, env_name, "yes", false));
}
