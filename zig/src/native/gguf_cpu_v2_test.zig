//! Error ownership and multi-token FP64 reference checks for dense GGUF CPU execution.
const std = @import("std");
const core = @import("core");
const gguf = core.gguf;
const cpu = @import("gguf_cpu.zig");
const fwd = @import("gguf_cpu_forward.zig");
const fixture = @import("gguf_cpu_test.zig");
const t = std.testing;

test "GGUF CPU V2: context diagnostic OOM releases the loaded model exactly once" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeTestModel(a, t.io, tmp.dir, "small.gguf", "llama", 32, .q8_0, false, false);
    const path = try tmp.dir.realPathFileAlloc(t.io, "small.gguf", a);
    defer a.free(path);
    var empty: [0]u8 = .{};
    var diagnostics = std.heap.FixedBufferAllocator.init(&empty);
    var problem: []const u8 = "unchanged";
    try t.expectError(error.OutOfMemory, cpu.open(diagnostics.allocator(), a, t.io, .{
        .dir = path,
        .model_type = "llama",
        .context = 128,
    }, &problem));
    try t.expectEqualStrings("unchanged", problem);
}

fn rotate(x: []f64, heads: usize, pos: usize, split: bool) void {
    const dimensions = x.len / heads;
    for (0..heads) |head| for (0..dimensions / 2) |pair| {
        const angle = @as(f64, @floatFromInt(pos)) / std.math.pow(f64, 10000, @as(f64, @floatFromInt(pair * 2)) / @as(f64, @floatFromInt(dimensions)));
        const i = head * dimensions + if (split) pair else pair * 2;
        const j = head * dimensions + if (split) pair + dimensions / 2 else pair * 2 + 1;
        const first = x[i];
        const second = x[j];
        x[i] = first * @cos(angle) - second * @sin(angle);
        x[j] = first * @sin(angle) + second * @cos(angle);
    };
}

fn matrix(a: std.mem.Allocator, doc: *const gguf.Document, layer: usize, suffix: []const u8, x: []const f64) ![]f64 {
    const name = try std.fmt.allocPrint(a, "blk.{d}.{s}.weight", .{ layer, suffix });
    return fixture.refMatVec(a, doc, name, x);
}

fn norm(a: std.mem.Allocator, doc: *const gguf.Document, layer: ?usize, suffix: []const u8, x: []const f64) ![]f64 {
    const name = if (layer) |l| try std.fmt.allocPrint(a, "blk.{d}.{s}.weight", .{ l, suffix }) else "output_norm.weight";
    const weights = try a.alloc(f32, x.len);
    try gguf.dequant.dequantizeSlice(.f32, doc.getTensor(name).?.bytes, weights);
    const out = try a.alloc(f64, x.len);
    fixture.refRmsNorm(x, weights, 1e-5, out);
    return out;
}

test "GGUF CPU V2: positions zero one two match independent FP64 RoPE and causal attention" {
    const a = t.allocator;
    for ([_][]const u8{ "llama", "qwen2" }) |arch| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const scratch_a = arena.allocator();
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try fixture.writeTestModel(a, t.io, tmp.dir, "multi.gguf", arch, 32, .q8_0, false, false);
        const path = try tmp.dir.realPathFileAlloc(t.io, "multi.gguf", scratch_a);
        var problem: []const u8 = "";
        const model = try fwd.Model.open(a, t.io, path, scratch_a, &problem);
        defer model.deinit();
        var cache = try fwd.KvCache.init(a, model.info(), 8);
        defer cache.deinit();
        var scratch = try fwd.Scratch.init(a, model.info(), 8);
        defer scratch.deinit();
        var raw = try gguf.File.open(a, t.io, path, .{});
        defer raw.close(t.io);
        const doc = &raw.document;
        const embedding = doc.getTensor("token_embd.weight").?;
        const words = try scratch_a.alloc(f32, 12 * 32);
        try gguf.dequant.dequantizeSlice(embedding.kind, embedding.bytes, words);
        var keys: [2][3][16]f64 = undefined;
        var values: [2][3][16]f64 = undefined;
        const split = std.mem.eql(u8, arch, "qwen2");
        const tokens = [_]u32{ 4, 7, 2 };
        for (tokens, 0..) |token, pos| {
            const x = try scratch_a.alloc(f64, 32);
            for (x, words[token * 32 ..][0..32]) |*v, weight| v.* = weight;
            for (0..2) |layer| {
                const xn = try norm(scratch_a, doc, layer, "attn_norm", x);
                const q = try matrix(scratch_a, doc, layer, "attn_q", xn);
                const k = try matrix(scratch_a, doc, layer, "attn_k", xn);
                const v = try matrix(scratch_a, doc, layer, "attn_v", xn);
                const before = k[0];
                rotate(q, 4, pos, split);
                rotate(k, 2, pos, split);
                if (pos > 0) try t.expect(@abs(before - k[0]) > 1e-8);
                @memcpy(&keys[layer][pos], k);
                @memcpy(&values[layer][pos], v);
                const attention = try scratch_a.alloc(f64, 32);
                for (0..4) |head| {
                    const kv_head = head / 2;
                    var probabilities: [3]f64 = undefined;
                    var maximum = -std.math.inf(f64);
                    for (0..pos + 1) |key| {
                        var score: f64 = 0;
                        for (0..8) |d| score += q[head * 8 + d] * keys[layer][key][kv_head * 8 + d];
                        probabilities[key] = score / @sqrt(@as(f64, 8));
                        maximum = @max(maximum, probabilities[key]);
                    }
                    var total: f64 = 0;
                    for (probabilities[0 .. pos + 1]) |*probability| {
                        probability.* = @exp(probability.* - maximum);
                        total += probability.*;
                    }
                    for (0..8) |d| {
                        var sum: f64 = 0;
                        for (0..pos + 1) |key| {
                            try t.expect(probabilities[key] / total > 0);
                            sum += probabilities[key] / total * values[layer][key][kv_head * 8 + d];
                        }
                        attention[head * 8 + d] = sum;
                    }
                }
                const projected = try matrix(scratch_a, doc, layer, "attn_output", attention);
                for (x, projected) |*to, from| to.* += from;
                const fnorm = try norm(scratch_a, doc, layer, "ffn_norm", x);
                const gate = try matrix(scratch_a, doc, layer, "ffn_gate", fnorm);
                const up = try matrix(scratch_a, doc, layer, "ffn_up", fnorm);
                for (gate, up) |*g, u| g.* = g.* / (1 + @exp(-g.*)) * u;
                const down = try matrix(scratch_a, doc, layer, "ffn_down", gate);
                for (x, down) |*to, from| to.* += from;
            }
            const normalized = try norm(scratch_a, doc, null, "", x);
            const logits = try fixture.refMatVec(scratch_a, doc, "output.weight", normalized);
            try fwd.stepToken(model, &cache, &scratch, token, true);
            var best: usize = 0;
            var actual_best: usize = 0;
            for (logits, cache.logits, 0..) |expected, got, id| {
                try t.expectApproxEqAbs(expected, @as(f64, got), 1e-5);
                if (expected > logits[best]) best = id;
                if (got > cache.logits[actual_best]) actual_best = id;
            }
            try t.expectEqual(best, actual_best);
            for (0..2) |layer| {
                const start = (layer * cache.capacity + pos) * cache.kv_dim;
                for (keys[layer][pos], values[layer][pos], cache.k[start..][0..16], cache.v[start..][0..16]) |rk, rv, got_k, got_v| {
                    try t.expectApproxEqAbs(rk, @as(f64, got_k), 1e-5);
                    try t.expectApproxEqAbs(rv, @as(f64, got_v), 1e-5);
                }
            }
        }
    }
}
