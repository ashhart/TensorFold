// The decode routing-boundary gates: tiled and single-dispatch outputs byte-identical, probs and served tokens equal.
const std = @import("std");
const vk = @import("vulkan");
const fx = @import("stage3_fixture.zig");
const main = @import("contract_attention_main.zig");
const contract = @import("contract");
const cx = contract.spec;
// Each path decodes one row over `keys` keys; outputs byte-identical. Uniform data shows order differences.
pub fn routeGate(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, attn: *vk.Attention, keys: u64, seed: u64, timeout: u64, comptime wide: bool, uniform: bool) !bool {
    const El = if (wide) u32 else u16;
    const arm: []const u8 = if (wide) "f32" else "bf16";
    const row_elems: usize = @intCast(fx.heads * fx.head_dim);
    const cache_elems: usize = @intCast(fx.kv_heads * keys * fx.head_dim);
    const q_bits = try a.alloc(u16, row_elems);
    defer a.free(q_bits);
    const k_bits = try a.alloc(u16, cache_elems);
    defer a.free(k_bits);
    const v_bits = try a.alloc(u16, cache_elems);
    defer a.free(v_bits);
    var prng = std.Random.DefaultPrng.init(seed ^ keys);
    const rng = prng.random();
    for ([_][]u16{ q_bits, k_bits, v_bits }) |bits| {
        for (bits) |*x| x.* = if (uniform) cx.toBf16(rng.float(f32) * 2 - 1) else fx.sampleDyadic(rng, -5, 3);
    }
    var kbuf = try main.upload16(dev, cmds, staging, k_bits, timeout);
    defer kbuf.deinit();
    var vbuf = try main.upload16(dev, cmds, staging, v_bits, timeout);
    defer vbuf.deinit();
    var q = if (wide) wq: {
        const words = try a.alloc(u32, row_elems);
        defer a.free(words);
        for (q_bits, 0..) |bits, i| words[i] = @bitCast(@as(f32, @floatCast(cx.fromBf16(bits))));
        break :wq try main.upload32(dev, cmds, staging, words, timeout);
    } else try main.upload16(dev, cmds, staging, q_bits, timeout);
    defer q.deinit();
    const kind: vk.tensor.Kind = if (wide) .f32 else .bf16;
    const q_view = try vk.tensor.View.init(&q, kind, 0, @intCast(row_elems));
    const keys_view = try vk.tensor.View.init(&kbuf, .bf16, 0, @intCast(k_bits.len));
    const values_view = try vk.tensor.View.init(&vbuf, .bf16, 0, @intCast(v_bits.len));
    var got: [2][]El = undefined;
    for ([_]vk.Attention.Path{ .single, .tiled }, 0..) |path, i| {
        got[i] = try a.alloc(El, row_elems);
        const shell = try a.alloc(El, row_elems + fx.tail);
        defer a.free(shell);
        @memset(shell, if (wide) 0x7fc00000 else fx.poison16);
        var out = try main.uploadWords(El, dev, cmds, staging, shell, timeout);
        defer out.deinit();
        const y_view = try vk.tensor.View.init(&out, kind, 0, @intCast(row_elems));
        try vk.orExit(attn.attendOn(path, cmds, y_view, q_view, keys_view, values_view, null, keys - 1, 1, keys, timeout));
        try main.fetch(cmds, staging, out, std.mem.sliceAsBytes(got[i]), timeout);
    }
    defer a.free(got[0]);
    defer a.free(got[1]);
    var mismatched: usize = 0;
    var first: usize = 0;
    var max_abs: f64 = 0;
    for (got[0], got[1], 0..) |s, t, i| {
        if (s == t) continue;
        if (mismatched == 0) first = i;
        mismatched += 1;
        const sv: f64 = if (wide) @as(f32, @bitCast(s)) else cx.fromBf16(s);
        const tv: f64 = if (wide) @as(f32, @bitCast(t)) else cx.fromBf16(t);
        max_abs = @max(max_abs, @abs(sv - tv));
    }
    const ok = mismatched == 0;
    std.debug.print("{s} route keys={d} {s} data={s}: single vs tiled mismatched={d} of {d} first={d} max_abs={e}\n", .{
        if (ok) "MILESTONE" else "FAIL", keys, arm, if (uniform) "uniform" else "dyadic", mismatched, row_elems, first, max_abs,
    });
    return ok;
}

// Byte-compare both paths' probabilities past the shared stream: prob diffs convict scores, output diffs convict PV.
pub fn probsGate(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, attn: *vk.Attention, keys: u64, seed: u64, timeout: u64, comptime wide: bool, uniform: bool) !bool {
    const El = if (wide) u32 else u16;
    const arm: []const u8 = if (wide) "f32" else "bf16";
    const row_elems: usize = @intCast(fx.heads * fx.head_dim);
    const cache_elems: usize = @intCast(fx.kv_heads * keys * fx.head_dim);
    const stream_words: usize = @intCast(fx.heads * keys);
    const q_bits = try a.alloc(u16, row_elems);
    defer a.free(q_bits);
    const k_bits = try a.alloc(u16, cache_elems);
    defer a.free(k_bits);
    const v_bits = try a.alloc(u16, cache_elems);
    defer a.free(v_bits);
    var prng = std.Random.DefaultPrng.init(seed ^ keys);
    const rng = prng.random();
    for ([_][]u16{ q_bits, k_bits, v_bits }) |bits| {
        for (bits) |*x| x.* = if (uniform) cx.toBf16(rng.float(f32) * 2 - 1) else fx.sampleDyadic(rng, -5, 3);
    }
    var kbuf = try main.upload16(dev, cmds, staging, k_bits, timeout);
    defer kbuf.deinit();
    var vbuf = try main.upload16(dev, cmds, staging, v_bits, timeout);
    defer vbuf.deinit();
    var q = if (wide) wq: {
        const words = try a.alloc(u32, row_elems);
        defer a.free(words);
        for (q_bits, 0..) |bits, i| words[i] = @bitCast(@as(f32, @floatCast(cx.fromBf16(bits))));
        break :wq try main.upload32(dev, cmds, staging, words, timeout);
    } else try main.upload16(dev, cmds, staging, q_bits, timeout);
    defer q.deinit();
    const zeros = try a.alloc(u32, stream_words);
    defer a.free(zeros);
    @memset(zeros, 0);
    var stream_buf = try main.upload32(dev, cmds, staging, zeros, timeout);
    defer stream_buf.deinit();
    const kind: vk.tensor.Kind = if (wide) .f32 else .bf16;
    const q_view = try vk.tensor.View.init(&q, kind, 0, @intCast(row_elems));
    const keys_view = try vk.tensor.View.init(&kbuf, .bf16, 0, @intCast(k_bits.len));
    const values_view = try vk.tensor.View.init(&vbuf, .bf16, 0, @intCast(v_bits.len));
    const stream_view = try vk.tensor.View.init(&stream_buf, .f32, 0, @intCast(stream_words));
    var got: [2][]El = .{ &.{}, &.{} };
    defer a.free(got[0]);
    defer a.free(got[1]);
    var probs: [2][]u32 = .{ &[_]u32{}, &[_]u32{} };
    defer a.free(probs[0]);
    defer a.free(probs[1]);
    for ([_]vk.Attention.Path{ .single, .tiled }, 0..) |path, i| {
        got[i] = try a.alloc(El, row_elems);
        const shell = try a.alloc(El, row_elems + fx.tail);
        defer a.free(shell);
        @memset(shell, if (wide) 0x7fc00000 else fx.poison16);
        var out = try main.uploadWords(El, dev, cmds, staging, shell, timeout);
        defer out.deinit();
        const y_view = try vk.tensor.View.init(&out, kind, 0, @intCast(row_elems));
        // attendPlan demands the stream past shared_stream_keys even for the tiled path; pass it unconditionally.
        try vk.orExit(attn.attendOn(path, cmds, y_view, q_view, keys_view, values_view, stream_view, keys - 1, 1, keys, timeout));
        try main.fetch(cmds, staging, out, std.mem.sliceAsBytes(got[i]), timeout);
        if (i == 0) {
            probs[i] = try a.alloc(u32, stream_words);
            try main.fetch(cmds, staging, stream_buf, std.mem.sliceAsBytes(probs[i]), timeout);
        } else {
            // The API chunks downloads through staging: fetch the whole scratch, find each head's strip.
            probs[i] = try a.alloc(u32, @intCast(vk.Attention.score_scratch_words));
            try main.fetch(cmds, staging, attn.score_scratch, std.mem.sliceAsBytes(probs[i]), timeout);
        }
    }
    const nk: usize = @intCast(keys);
    var head_at: [fx.heads]usize = undefined;
    var located: usize = 0;
    for (0..@intCast(fx.heads)) |h| {
        head_at[h] = std.math.maxInt(usize);
        if (std.mem.indexOf(u32, probs[1], probs[0][h * nk .. (h + 1) * nk])) |o| {
            head_at[h] = o;
            located += 1;
        }
    }
    var pmis: usize = 0;
    var pfirst_h: usize = 0;
    var pfirst_k: usize = 0;
    var pmag: f64 = 0;
    for (0..@intCast(fx.heads)) |h| {
        if (head_at[h] == std.math.maxInt(usize)) continue;
        for (0..nk) |k| {
            const s = probs[0][h * nk + k];
            const t = probs[1][head_at[h] + k];
            if (s == t) continue;
            if (pmis == 0) {
                pfirst_h = h;
                pfirst_k = k;
            }
            pmis += 1;
            pmag = @max(pmag, @abs(@as(f64, @as(f32, @bitCast(s))) - @as(f64, @as(f32, @bitCast(t)))));
        }
    }
    var omis: usize = 0;
    var ofirst: usize = 0;
    var omag: f64 = 0;
    for (got[0], got[1], 0..) |s, t, i| {
        if (s == t) continue;
        if (omis == 0) ofirst = i;
        omis += 1;
        const sv: f64 = if (wide) @as(f32, @bitCast(s)) else cx.fromBf16(s);
        const tv: f64 = if (wide) @as(f32, @bitCast(t)) else cx.fromBf16(t);
        omag = @max(omag, @abs(sv - tv));
    }
    // Served greedy draw: largest wins, ties keep the lowest index, non-finite cannot win; assert the tokens.
    var token: [2]usize = .{ 0, 0 };
    for (0..2) |i| {
        var best_v: f64 = -std.math.inf(f64);
        for (got[i], 0..) |bits, j| {
            const v: f64 = if (wide) @as(f32, @bitCast(bits)) else cx.fromBf16(bits);
            if (!(v > best_v)) continue;
            best_v = v;
            token[i] = j;
        }
    }
    const tokens_ok = token[0] == token[1];
    const ok = located == fx.heads and pmis == 0 and omis == 0 and tokens_ok;
    const strides = struct {
        fn f(ws: []const usize) void {
            for (ws, 0..) |v, h| std.debug.print("{s}{d}={d}", .{ if (h == 0) "" else " ", h, v });
        }
    };
    strides.f(&head_at);
    std.debug.print("\n{s} probs keys={d} {s} data={s}: located={d} prob_mismatched={d} of {d} first=(head {d}, key {d}) prob_max_abs={e} | out_mismatched={d} of {d} first={d} max_abs={e} | tokens single={d} tiled={d}\n", .{
        if (ok) "MILESTONE" else "FAIL", keys, arm, if (uniform) "uniform" else "dyadic", located, pmis, @as(usize, @intCast(fx.heads * keys)), pfirst_h, pfirst_k, pmag, omis, row_elems, ofirst, omag, token[0], token[1],
    });
    return ok;
}
