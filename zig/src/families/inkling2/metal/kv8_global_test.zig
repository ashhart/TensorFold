//! Host contract for the opt-in Inkling 2 Mini Metal 8-bit global KV layout, budget, codec and admission.
const std = @import("std");
const st = @import("state.zig");
const ap = @import("attention_plan.zig");
const depth = @import("decode_depth.zig");
const config = @import("../config.zig");
const plan = @import("../plan.zig");
const kv8 = @import("../cuda_kv8.zig");
const g = @import("kv8_global.zig");

const t = std.testing;
const capacities = [_]usize{ 1, 63, 64, 65, 1024, 2047, 2048, 60_000, 90_000, 131_072, 262_144, depth.max_context };

fn mini() !plan.Plan {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("../config_test.zig").mini, &why);
    var prec: [24]plan.Precision = @splat(.nvfp4);
    return plan.build(&c.text, &prec);
}

/// state.Cache.init's offset walk, restated: each slot's K ring then V ring, BF16 rows of kv_width values.
fn servedOffsets(capacity: usize, p: *const plan.Plan, key_at: *[st.visit_slots]usize, value_at: *[st.visit_slots]usize) usize {
    var at: usize = 0;
    for (0..st.visit_slots) |slot| {
        const global = p.at(p.visit(@intCast(slot)).layer).kind == .global;
        const ring_size = if (global) st.globalSlots(capacity) else st.sliding_ring;
        key_at[slot] = at;
        at += ring_size * st.kv_width * 2;
        value_at[slot] = at;
        at += ring_size * st.kv_width * 2;
    }
    return at;
}

test "inkling2 metal kv8: the BF16 layout is state.Cache.init's offsets and state.kvBytes, slot for slot" {
    const p = try mini();
    try t.expectEqual(@as(u32, st.visit_slots), p.n_visits);
    try t.expectEqual(@as(u32, 40), p.visitCount(.local));
    try t.expectEqual(@as(u32, 8), p.visitCount(.global));
    for (capacities) |cap| {
        var key_at: [st.visit_slots]usize = undefined;
        var value_at: [st.visit_slots]usize = undefined;
        const served = servedOffsets(cap, &p, &key_at, &value_at);
        const l = try g.layout(cap, &p, .bf16);
        try t.expectEqual(st.kvBytes(cap), served);
        try t.expectEqual(served, l.bytes);
        try t.expectEqual(@as(u64, served), try g.kvBytes(cap, .bf16));
        try t.expectEqual(@as(u64, st.cacheBytes(cap)), try g.cacheBytes(cap, .bf16));
        for (l.slots, key_at, value_at) |s, k, v| {
            try t.expectEqual(k, s.key_at);
            try t.expectEqual(v, s.value_at);
            try t.expect(s.key_scale_at == null and s.value_scale_at == null);
            try t.expectEqual(@as(u32, @intCast(if (s.global) st.globalSlots(cap) else st.sliding_ring)), s.ring);
            try t.expectEqual(k + 5 * st.kv_width * 2, s.rowAt(5, false, .bf16));
        }
    }
}

test "inkling2 metal kv8: global8 narrows only the 8 global slots; regions tile the buffer, disjoint and aligned" {
    const p = try mini();
    for (capacities) |cap| {
        const wide = try g.layout(cap, &p, .bf16);
        const l = try g.layout(cap, &p, .global8);
        try t.expectEqual(@as(u64, l.bytes), try g.kvBytes(cap, .global8));
        try t.expect(l.bytes < wide.bytes);
        var at: usize = 0;
        var globals: usize = 0;
        for (l.slots, wide.slots) |s, w| {
            try t.expectEqual(w.global, s.global);
            try t.expectEqual(w.ring, s.ring);
            const row: usize = if (s.global) g.code_row_bytes else g.bf16_row_bytes;
            try t.expectEqual(at, s.key_at);
            try t.expectEqual(at + s.ring * row, s.value_at);
            at += 2 * s.ring * row;
            if (!s.global) {
                try t.expect(s.key_scale_at == null and s.value_scale_at == null);
                try t.expectEqual(@as(usize, 2 * st.sliding_ring * g.bf16_row_bytes), w.value_at + w.ring * g.bf16_row_bytes - w.key_at);
                continue;
            }
            globals += 1;
            try t.expectEqual(at, s.key_scale_at.?);
            try t.expectEqual(at + s.ring * g.scale_row_bytes, s.value_scale_at.?);
            at += 2 * s.ring * g.scale_row_bytes;
            for ([_]usize{ s.key_at, s.value_at, s.key_scale_at.?, s.value_scale_at.? }) |x| try t.expect(x % 16 == 0);
            try t.expectEqual(s.scaleAt(0, true).? + 3 * g.scale_row_bytes, s.scaleAt(3, true).?);
        }
        try t.expectEqual(@as(usize, 8), globals);
        try t.expectEqual(l.bytes, at);
        try t.expectEqual(@as(u64, wide.bytes - l.bytes), 8 * 2 * @as(u64, st.globalSlots(cap)) * (g.bf16_row_bytes - g.eight_row_bytes));
    }
}

test "inkling2 metal kv8: 320 MiB of sliding rings stay BF16; 60K and 90K global caches shrink by exact bytes" {
    const sliding: u64 = 40 * 2 * st.sliding_ring * g.bf16_row_bytes;
    try t.expectEqual(@as(u64, 320 << 20), sliding);
    try t.expectEqual(@as(u64, 2_302_672_896), try g.kvBytes(60_000, .bf16));
    try t.expectEqual(@as(u64, 1_349_844_992), try g.kvBytes(60_000, .global8));
    try t.expectEqual(@as(u64, 3_286_237_184), try g.kvBytes(90_000, .bf16));
    try t.expectEqual(@as(u64, 1_856_995_328), try g.kvBytes(90_000, .global8));
    for ([_]u64{ 60_000, 90_000 }) |n| {
        const codes = sliding + 8 * 2 * @as(u64, st.globalSlots(n)) * g.code_row_bytes;
        const scales = 8 * 2 * @as(u64, st.globalSlots(n)) * g.scale_row_bytes;
        try t.expectEqual(codes + scales, try g.kvBytes(n, .global8));
    }
    try t.expectEqual(@as(u64, 1_319_108_608), sliding + 8 * 2 * 60_032 * g.code_row_bytes);
    try t.expectEqual(@as(u64, 1_810_890_752), sliding + 8 * 2 * 90_048 * g.code_row_bytes);
    try t.expectError(error.Inkling2CacheShape, g.kvBytes(0, .global8));
    try t.expectError(error.Inkling2CacheShape, g.kvBytes(depth.max_context + 1, .bf16));
    try t.expectError(error.Inkling2CacheShape, g.layout(depth.max_context + 1, &(try mini()), .global8));
}

test "inkling2 metal kv8: the same room holds a longer 8-bit window, searched to the byte" {
    const room = try g.cacheBytes(60_000, .bf16);
    const plain = try g.largestCapacity(room, .bf16);
    const narrow = try g.largestCapacity(room, .global8);
    try t.expectEqual(@as(u32, 60_032), plain);
    try t.expect(try g.cacheBytes(plain, .bf16) <= room and try g.cacheBytes(plain + 1, .bf16) > room);
    try t.expect(try g.cacheBytes(narrow, .global8) <= room and try g.cacheBytes(narrow + 1, .global8) > room);
    try t.expectEqual(@as(u32, 116_416), narrow);
    try t.expectEqual(@as(u32, 0), try g.largestCapacity(try g.cacheBytes(1, .global8) - 1, .global8));
    try t.expectEqual(depth.max_context, try g.largestCapacity(std.math.maxInt(u64), .global8));
}

test "inkling2 metal kv8: a token row quantizes head by head as cuda_kv8 does and dequantizes to scaled codes" {
    var rng = std.Random.DefaultPrng.init(0x8b17);
    var row: [st.kv_width]f32 = undefined;
    var codes: [st.kv_width]u8 = undefined;
    var scales: [g.kv_heads]f32 = undefined;
    var back: [st.kv_width]f32 = undefined;
    var head_codes: [ap.head_dim]u8 = undefined;
    for (0..32) |trial| {
        for (&row, 0..) |*x, i| x.* = (rng.random().float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), @as(i32, @intCast((i / ap.head_dim + trial) % 40)) - 20);
        try g.quantToken(&row, &codes, &scales);
        try g.dequantToken(&codes, &scales, &back);
        for (0..g.kv_heads) |h| {
            const span = h * ap.head_dim;
            try t.expectEqual(try kv8.quantRow(row[span..][0..ap.head_dim], &head_codes), scales[h]);
            try t.expectEqualSlices(u8, &head_codes, codes[span..][0..ap.head_dim]);
            for (codes[span..][0..ap.head_dim], back[span..][0..ap.head_dim]) |c, y| try t.expectEqual((try kv8.decode(c)) * scales[h], y);
        }
        const before = codes;
        const kept = scales;
        for (row[3 * ap.head_dim ..][0..ap.head_dim]) |*x| x.* *= 4;
        try g.quantToken(&row, &codes, &scales);
        for (0..g.kv_heads) |h| {
            if (h == 3) continue;
            try t.expectEqual(kept[h], scales[h]);
            try t.expectEqualSlices(u8, before[h * ap.head_dim ..][0..ap.head_dim], codes[h * ap.head_dim ..][0..ap.head_dim]);
        }
    }
}

test "inkling2 metal kv8: nonfinite rows, NaN codes, bad scales and widths refuse; zero rows keep scale 1" {
    var row: [st.kv_width]f32 = @splat(0);
    var codes: [st.kv_width]u8 = undefined;
    var scales: [g.kv_heads]f32 = undefined;
    var out: [st.kv_width]f32 = undefined;
    try g.quantToken(&row, &codes, &scales);
    for (scales) |s| try t.expectEqual(@as(f32, 1), s);
    for (codes) |c| try t.expectEqual(@as(u8, 0), c);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        row[777] = bad;
        try t.expectError(error.NonFiniteKvRow, g.quantToken(&row, &codes, &scales));
    }
    row[777] = 0;
    try t.expectError(error.UnsupportedKvWidth, g.quantToken(row[0 .. st.kv_width - 1], codes[0 .. st.kv_width - 1], &scales));
    try t.expectError(error.UnsupportedKvWidth, g.quantToken(&row, &codes, scales[0 .. g.kv_heads - 1]));
    try t.expectError(error.UnsupportedKvWidth, g.dequantToken(&codes, &scales, out[0..64]));
    codes[200] = 0x7f;
    try t.expectError(error.InvalidKvCode, g.dequantToken(&codes, &scales, &out));
    codes[200] = 0;
    scales[5] = 0;
    try t.expectError(error.InvalidKvScale, g.dequantToken(&codes, &scales, &out));
}

test "inkling2 metal kv8: a global slot's ring image writes each byte once and returns every position's codes and scales" {
    const p = try mini();
    const cap = 192;
    const l = try g.layout(cap, &p, .global8);
    var rng = std.Random.DefaultPrng.init(0x61ab);
    for (l.slots) |s| {
        if (!s.global) continue;
        const base = s.key_at;
        const image = try t.allocator.alloc(u8, s.value_scale_at.? + s.ring * g.scale_row_bytes - base);
        defer t.allocator.free(image);
        const writes = try t.allocator.alloc(u8, image.len);
        defer t.allocator.free(writes);
        @memset(writes, 0);
        var rows: [cap][2][st.kv_width]f32 = undefined;
        for (0..cap) |pos| for (0..2) |kind| {
            for (&rows[pos][kind]) |*x| x.* = rng.random().floatNorm(f32);
            const value = kind == 1;
            const code_at = s.rowAt(pos, value, .global8) - base;
            const scale_at = s.scaleAt(pos, value).? - base;
            for (writes[code_at..][0..st.kv_width]) |*w| w.* += 1;
            for (writes[scale_at..][0..g.scale_row_bytes]) |*w| w.* += 1;
            const sc: *[g.kv_heads]f32 = @ptrCast(@alignCast(image[scale_at..][0..g.scale_row_bytes]));
            try g.quantToken(&rows[pos][kind], image[code_at..][0..st.kv_width], sc);
        };
        for (writes) |w| try t.expectEqual(@as(u8, 1), w);
        var want_codes: [st.kv_width]u8 = undefined;
        var want_scales: [g.kv_heads]f32 = undefined;
        for (0..cap) |pos| for (0..2) |kind| {
            const value = kind == 1;
            try g.quantToken(&rows[pos][kind], &want_codes, &want_scales);
            try t.expectEqualSlices(u8, &want_codes, image[s.rowAt(pos, value, .global8) - base ..][0..st.kv_width]);
            const sc: *const [g.kv_heads]f32 = @ptrCast(@alignCast(image[s.scaleAt(pos, value).? - base ..][0..g.scale_row_bytes]));
            try t.expectEqualSlices(f32, &want_scales, sc);
        };
        break;
    }
}

test "inkling2 metal kv8: unserved 8-bit refuses by name before shape or budget; BF16 admission is unchanged" {
    try t.expect(!g.served);
    try t.expectEqualStrings(g.refused, g.refusal(.{ .kv8 = true }).?);
    try t.expect(g.refusal(.{ .kv8 = false }) == null);
    try t.expect(std.mem.startsWith(u8, g.refused, "--kv-cache fp8"));
    try t.expectError(error.Inkling2MetalKv8Unserved, g.admit(.global8, 4096, 0, std.math.maxInt(u64)));
    try t.expectError(error.Inkling2MetalKv8Unserved, g.admit(.global8, 0, std.math.maxInt(u64), 0));
    const need = st.cacheBytes(4096);
    try t.expectEqual(@as(u64, need), try g.admit(.bf16, 4096, 0, need));
    try t.expectEqual(@as(u64, need), try g.admit(.bf16, 4096, 7, need + 7));
    try t.expectError(error.InklingStateFull, g.admit(.bf16, 4096, 8, need + 7));
    try t.expectError(error.InklingStateFull, g.admit(.bf16, 4096, std.math.maxInt(u64), std.math.maxInt(u64)));
    try t.expectError(error.Inkling2CacheShape, g.admit(.bf16, 0, 0, std.math.maxInt(u64)));
    try t.expectError(error.Inkling2CacheShape, g.admit(.bf16, depth.max_context + 1, 0, std.math.maxInt(u64)));
}
