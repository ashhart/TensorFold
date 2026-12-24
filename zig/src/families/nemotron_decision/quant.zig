//! ModelOpt checkpoint projection formats: per-tensor FP8 (W8A8, static input scale) or NVFP4 (W4A4, group 16).
const std = @import("std");

pub const Algo = enum(u8) { bf16, fp8, nvfp4 };
pub const max_layers = 128;
/// The projections of a layer in checkpoint order.
pub const projections = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" };

pub const Plan = struct {
    algos: [max_layers][projections.len]Algo = @splat(@splat(.bf16)),

    pub fn quantized(p: *const Plan, layers: usize) bool {
        for (p.algos[0..layers]) |l| for (l) |x| if (x != .bf16) return true;
        return false;
    }
};

fn algoOf(v: ?std.json.Value) ?Algo {
    const x = v orelse return null;
    if (x != .string) return null;
    if (std.mem.eql(u8, x.string, "FP8")) return .fp8;
    if (std.mem.eql(u8, x.string, "NVFP4")) return .nvfp4;
    return null;
}

/// The plan `quantization_config` asks for, or null with `why` naming what this family cannot read.
pub fn plan(q: std.json.ObjectMap, layers: usize, why: *[]const u8) ?Plan {
    var p: Plan = .{};
    if (layers > max_layers) return refuse(why, "more layers than a quantized plan holds");
    const method = q.get("quant_method") orelse return refuse(why, "a quantization_config without quant_method");
    if (method != .string or !std.mem.eql(u8, method.string, "modelopt")) return refuse(why, "a quantization method other than ModelOpt");
    if (q.get("kv_cache_quant_algo")) |kv| if (kv != .null) return refuse(why, "a quantized KV cache (kv_cache_quant_algo)");
    const ignore = q.get("ignore");
    if (ignore == null or ignore.? != .array or !names(ignore.?, &.{ "lm_head", "model.embed_tokens" })) return refuse(why, "a quantized embedding or head");
    const top = q.get("quant_algo") orelse return refuse(why, "a quantization_config without quant_algo");
    if (algoOf(top)) |all| {
        if (all == .nvfp4) if (q.get("group_size")) |g| if (g != .integer or g.integer != 16) return refuse(why, "an NVFP4 group size other than 16");
        if (!onlyNames(ignore.?, &.{ "lm_head", "model.embed_tokens" })) return refuse(why, "an ignore entry past lm_head and model.embed_tokens");
        for (p.algos[0..layers]) |*l| l.* = @splat(all);
        return p;
    }
    if (top != .string or !std.mem.eql(u8, top.string, "MIXED_PRECISION")) return refuse(why, "a quant_algo other than FP8, NVFP4 or MIXED_PRECISION");
    const listed = q.get("quantized_layers") orelse return refuse(why, "MIXED_PRECISION without quantized_layers");
    if (listed != .object or listed.object.count() == 0) return refuse(why, "MIXED_PRECISION without quantized_layers");
    for (listed.object.keys(), listed.object.values()) |name, v| {
        const where = locate(name) orelse return refuse(why, "a quantized tensor outside the decoder's projections");
        if (where[0] >= layers or v != .object) return refuse(why, "a quantized layer past the model's layers");
        const algo = algoOf(v.object.get("quant_algo")) orelse return refuse(why, "a layer quantized other than FP8 or NVFP4");
        if (algo == .nvfp4) if (v.object.get("group_size")) |g| if (g != .integer or g.integer != 16) return refuse(why, "an NVFP4 group size other than 16");
        p.algos[where[0]][where[1]] = algo;
    }
    return p;
}

fn refuse(why: *[]const u8, text: []const u8) ?Plan {
    why.* = text;
    return null;
}

fn names(v: std.json.Value, want: []const []const u8) bool {
    for (want) |w| {
        const has = for (v.array.items) |x| {
            if (x == .string and std.mem.eql(u8, x.string, w)) break true;
        } else false;
        if (!has) return false;
    }
    return true;
}

fn onlyNames(v: std.json.Value, allow: []const []const u8) bool {
    for (v.array.items) |x| {
        if (x != .string) return false;
        const ok = for (allow) |w| {
            if (std.mem.eql(u8, x.string, w)) break true;
        } else false;
        if (!ok) return false;
    }
    return true;
}

/// "model.layers.N.<projection>" as (N, projection index).
fn locate(name: []const u8) ?[2]usize {
    const pre = "model.layers.";
    if (!std.mem.startsWith(u8, name, pre)) return null;
    const rest = name[pre.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    for (projections, 0..) |p, i| if (std.mem.eql(u8, rest[dot + 1 ..], p)) return .{ layer, i };
    return null;
}

test "quant plan: the release's mixed layers read; another method or a quantized head refused" {
    const t = std.testing;
    const text =
        \\{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","ignore":["lm_head","model.embed_tokens"],
        \\"quantized_layers":{"model.layers.0.self_attn.q_proj":{"quant_algo":"FP8"},
        \\"model.layers.1.mlp.down_proj":{"quant_algo":"NVFP4","group_size":16}}}
    ;
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
    defer doc.deinit();
    var why: []const u8 = "";
    const p = plan(doc.value.object, 2, &why).?;
    try t.expectEqual(Algo.fp8, p.algos[0][0]);
    try t.expectEqual(Algo.nvfp4, p.algos[1][6]);
    try t.expectEqual(Algo.bf16, p.algos[1][0]);
    try t.expect(p.quantized(2));
    const bad = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"ignore\":[]}", .{});
    defer bad.deinit();
    try t.expect(plan(bad.value.object, 2, &why) == null);
    const bad_kv = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\",\"kv_cache_quant_algo\":\"FP8\",\"ignore\":[\"lm_head\",\"model.embed_tokens\"]}", .{});
    defer bad_kv.deinit();
    try t.expect(plan(bad_kv.value.object, 2, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "kv_cache_quant_algo") != null);
    const bad_gs = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"group_size\":32,\"ignore\":[\"lm_head\",\"model.embed_tokens\"]}", .{});
    defer bad_gs.deinit();
    try t.expect(plan(bad_gs.value.object, 2, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "group size") != null);
    const bad_ign = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\",\"ignore\":[\"lm_head\",\"model.embed_tokens\",\"model.layers.0.self_attn.q_proj\"]}", .{});
    defer bad_ign.deinit();
    try t.expect(plan(bad_ign.value.object, 2, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "ignore entry") != null);
    const bad_empty = try std.json.parseFromSlice(std.json.Value, t.allocator, "{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"ignore\":[\"lm_head\",\"model.embed_tokens\"],\"quantized_layers\":{}}", .{});
    defer bad_empty.deinit();
    try t.expect(plan(bad_empty.value.object, 2, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "quantized_layers") != null);
}
