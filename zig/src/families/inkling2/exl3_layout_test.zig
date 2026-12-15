//! The two published Inkling 2 Small EXL3 packs, pinned: their config.json and header facts through admission.
const std = @import("std");
const st = @import("core").safetensors;
const config = @import("config.zig");
const shape = @import("shape.zig");
const exl3 = @import("exl3.zig");
const layout = @import("exl3_layout.zig");

const t = std.testing;
// ajensenwaud/inkspark-2dgx and Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw; each census names its repo and revision
const mul1_config = @embedFile("fixtures/pack_mul1_config.json");
const mul1_census = @embedFile("fixtures/pack_mul1_census.txt");
const mcg_config = @embedFile("fixtures/pack_mcg_config.json");
const mcg_census = @embedFile("fixtures/pack_mcg_census.txt");

/// A census fixture's lines (pattern, dtype, count) through `Census.add`; an unedited one's count is checked too.
fn census(text: []const u8) !layout.Census {
    return count(text, false);
}

fn count(text: []const u8, edited: bool) !layout.Census {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var head = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
    _ = head.next().?;
    const total = try std.fmt.parseInt(usize, head.next().?, 10);
    var c: layout.Census = .{};
    var seen: usize = 0;
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const pat = f.next().?;
        const dtype = st.DType.parse(f.next().?) orelse return error.BadFixture;
        const n = try std.fmt.parseInt(usize, f.next().?, 10);
        const a = try std.mem.replaceOwned(u8, t.allocator, pat, "{L}", "0");
        defer t.allocator.free(a);
        const name = try std.mem.replaceOwned(u8, t.allocator, a, "{E}", "0");
        defer t.allocator.free(name);
        for (0..n) |_| c.add(name, dtype);
        seen += n;
    }
    if (!edited) try t.expectEqual(total, seen);
    return c;
}

fn edit(text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.count(u8, text, from) != 1) return error.EditAnchor;
    return std.mem.replaceOwned(u8, t.allocator, text, from, to);
}

fn refused(book: exl3.Codebook, c: layout.Census, says: []const u8) !void {
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedExl3, layout.decide(book, c, &why));
    if (std.mem.indexOf(u8, why.text(), says) == null) {
        std.log.warn("refusal reads \"{s}\", expected \"{s}\"", .{ why.text(), says });
        return error.WrongRefusal;
    }
}

test "exl3 layout: both published packs' config.json parse and admit, and their headers hold their layouts" {
    const packs = [_]struct { cfg: []const u8, census: []const u8, book: exl3.Codebook, layout: layout.Layout }{
        .{ .cfg = mul1_config, .census = mul1_census, .book = .mul1, .layout = .mul1 },
        .{ .cfg = mcg_config, .census = mcg_census, .book = .mcg, .layout = .mcg_bf16 },
    };
    for (packs) |p| {
        var why: config.Why = .{};
        try t.expectEqual(config.Quant.exl3, (try config.parse(t.allocator, p.cfg, &why)).quant);
        _ = try shape.parse(t.allocator, p.cfg);
        try t.expectEqual(p.book, try exl3.admit(t.allocator, p.cfg));
        try t.expectEqual(p.layout, try layout.decide(p.book, try census(p.census), &why));
    }
    const a = try census(mul1_census);
    try t.expectEqual(layout.Census{ .groups = 55_585, .marks = .{ 55_585, 0 }, .dense_exl3 = 289, .dense_bf16 = 0 }, a);
    const b = try census(mcg_census);
    try t.expectEqual(layout.Census{ .groups = 55_296, .marks = .{ 0, 55_296 }, .dense_exl3 = 0, .dense_bf16 = 289 }, b);
}

test "exl3 layout: a published pack relabelled to the other codebook is refused, by the config or by its header" {
    const to_mcg = try edit(mul1_config, "\"codebook\": \"mul1\"", "\"codebook\": \"mcg\"");
    defer t.allocator.free(to_mcg);
    try t.expectEqual(exl3.Codebook.mcg, try exl3.admit(t.allocator, to_mcg));
    try refused(.mcg, try census(mul1_census), "declares mcg, but 55585 EXL3 groups carry mul1 markers");
    // mul1 needs a released exllamav3 version, which the mcg pack's config does not carry
    const to_mul1 = try edit(mcg_config, "\"codebook\": \"mcg\"", "\"codebook\": \"mul1\"");
    defer t.allocator.free(to_mul1);
    try t.expectError(error.UnsupportedExl3, exl3.admit(t.allocator, to_mul1));
    const versioned = try edit(mcg_config, "\"codebook\": \"mcg\"", "\"codebook\": \"mul1\", \"version\": \"1.6.6\"");
    defer t.allocator.free(versioned);
    try t.expectEqual(exl3.Codebook.mul1, try exl3.admit(t.allocator, versioned));
    try refused(.mul1, try census(mcg_census), "declares mul1, but 55296 EXL3 groups carry mcg markers");
}

test "exl3 layout: a published header with one group unmarked or a mixed dense layout is refused by name" {
    const unmarked = try edit(mcg_census, "experts.{E}.up_proj.mcg I32 18432", "experts.{E}.up_proj.mcg I32 18431");
    defer t.allocator.free(unmarked);
    try refused(.mcg, try count(unmarked, true), "55295 of 55296 EXL3 groups carry the declared mcg marker");
    const exl3_head = try edit(mcg_census, "model.llm.unembed.weight BF16 1\n",
        \\model.llm.unembed.mcg I32 1
        \\model.llm.unembed.suh F16 1
        \\model.llm.unembed.svh F16 1
        \\model.llm.unembed.trellis I16 1
        \\
    );
    defer t.allocator.free(exl3_head);
    try refused(.mcg, try count(exl3_head, true), "mcg packs keep their attention projections and head BF16; this one has 1 of them EXL3 and 288 BF16");
    const bf16_q = try edit(mul1_census, "model.llm.layers.{L}.attn.wq_du.mul1 I32 48\n", "model.llm.layers.{L}.attn.wq_du.weight BF16 48\n");
    defer t.allocator.free(bf16_q);
    const bf16_q_only = try edit(bf16_q, "model.llm.layers.{L}.attn.wq_du.trellis I16 48\n", "");
    defer t.allocator.free(bf16_q_only);
    try refused(.mul1, try count(bf16_q_only, true), "mul1 packs store their attention projections and head EXL3; this one has 241 of them EXL3 and 48 BF16");
}
