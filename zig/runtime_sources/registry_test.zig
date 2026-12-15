//! Exact production variants and compile options required in the runtime source inventory.
const std = @import("std");
const mtl = @import("metal");
const inventory = @import("root.zig");
const ks = @import("kernel_sources");
const Set = @import("set.zig").Set;
const t = std.testing;

fn expectSource(set: Set, text: []const u8, options: mtl.CompileOptions) !void {
    for (set.entries.items) |entry| {
        if (std.meta.eql(entry.options, options) and std.mem.eql(u8, entry.text, text)) return;
    }
    return error.MissingExactRuntimeSource;
}

fn expectEvery(set: Set, text: []const u8) !void {
    try expectSource(set, text, mtl.mlx());
}

test "Metal runtime source registry: pre-M5 Qwen27 joined attention is exact" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const set = try inventory.generate(a, false, 13);
    const attention = @import("../src/families/qwen27/simd_attention.zig");
    for ([_]bool{ false, true }) |paged| for ([_][2]u32{ .{ 6, 4 }, .{ 4, 4 }, .{ 8, 4 } }) |g| {
        try expectEvery(set, try attention.joined(a, false, false, g[0], g[1], paged));
    };
}

test "Metal runtime source registry: H3 and Ling standalone libraries preserve options" {
    const precise = mtl.CompileOptions{ .language = mtl.mlx().language, .math_functions = .precise };
    const encoder = @import("../kernels/metal/h3/image_encoder.zig").source;
    const prompt = @import("../kernels/metal/h3/prompt_kernels.zig").source;
    const decoder = @import("../kernels/metal/h3/image_decoder.zig").source;
    const ling = @import("../kernels/metal/ling/sources.zig");
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectSource(set, encoder, precise);
        try expectEvery(set, prompt);
        try expectEvery(set, decoder);
        try expectEvery(set, ling.route);
        try expectEvery(set, ling.mla);
        try expectEvery(set, ks.lfm3);
    }
}

test "Metal runtime source registry: Flash Next scale-index variants match both loaders" {
    const experts4 = @import("../src/families/flashnext/experts4.zig");
    const mb2 = @import("../src/families/flashnext/gx_mb2.zig");
    const prompt_index = @import("../src/families/flashnext/prompt_index_source.zig");
    const qmmw = @import("../src/core/qmmw_source.zig");
    const precision = @import("../src/core/attention_precision.zig");
    const fsr = @import("../src/families/flashnext/fsr_prompt_source.zig");
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const set = try inventory.generate(a, units, if (units) 17 else 13);
        const grouped = try experts4.indexedGrouped(a, ks.flashnext_gx);
        try expectEvery(set, grouped);
        try expectEvery(set, try mb2.text(a, grouped, true));
        for ([_]bool{ false, true }) |ssd| {
            const body = if (ssd) try fsr.patch(a, ks.flashnext_qmmw, true) else ks.flashnext_qmmw;
            const indexed = try prompt_index.patch(a, body);
            const specialized = try qmmw.source(a, indexed, 4, 32);
            try expectEvery(set, try precision.source(a, units, specialized, ks.nax, false));
        }
    }
}

test "Metal runtime source registry: raw Hy4 elementwise is present on pre-M5 and tensor units" {
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        try expectEvery(set, ks.elementwise);
    }
}

test "Metal runtime source registry: both TP synchronization libraries retain identical arithmetic" {
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        const tp = @import("../src/families/flashnext/tp_source.zig");
        try expectEvery(set, tp.source);
        try expectEvery(set, tp.host_source);
    }
}

test "Metal runtime source registry: Dory prompt attention has a sliding ring for every RAM tier" {
    const dm = @import("../src/families/dory/metal_model.zig");
    const st = @import("../src/families/dory/metal_state.zig");
    const c = @import("models.zig").dory_config;
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const device = mtl.Device{ .units = units, .gen = if (units) 17 else 13 };
        const set = try inventory.generate(a, units, device.gen);
        try expectEvery(set, try dm.attentionSource(device, a, c, 0, false));
        for (st.prompt_row_tiers) |rows| try expectEvery(set, try dm.attentionSource(device, a, c, st.slidingRing(c.window, rows), true));
    }
}

test "Metal runtime source registry: the Qwen4 deferred DeltaNet replay library is emitted as its loader compiles it" {
    const replay = @import("../src/families/qwen4/metal_gdn_replay.zig");
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var want: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(replay.source, &want, .{});
    for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const set = try inventory.generate(arena.allocator(), units, if (units) 17 else 13);
        var hits: usize = 0;
        for (set.entries.items) |e| {
            if (!std.mem.eql(u8, e.family, "qwen4") or !std.mem.eql(u8, e.name, "gdn-fast-replay")) continue;
            hits += 1;
            try t.expect(std.meta.eql(e.options, mtl.mlx()));
            var got: [Sha256.digest_length]u8 = undefined;
            Sha256.hash(e.text, &got, .{});
            try t.expectEqualSlices(u8, &want, &got);
            for ([_][]const u8{ "qwen4_gdn_step_split_deferred(", "qwen4_gdn_norm_gate(", "qwen4_gdn_replay_rows(" }) |name| {
                try t.expectEqual(@as(usize, 1), std.mem.count(u8, e.text, try std.mem.concat(arena.allocator(), u8, &.{ "]] void ", name })));
            }
        }
        try t.expectEqual(@as(usize, 1), hits);
    }
}
