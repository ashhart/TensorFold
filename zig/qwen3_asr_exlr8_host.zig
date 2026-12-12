//! Qwen3-ASR EXLR8 (Kindling AI's release): every real header placed on a BF16 slot, refusals by name, the K4 book.
const std = @import("std");
const cfg = @import("src/families/qwen3_asr/config.zig");
const names = @import("src/families/qwen3_asr/names.zig");
const plan = @import("src/families/qwen3_asr/exlr8_plan.zig");
const ex = @import("asr_exlr8_core");
const inputs = @import("qwen3_asr_exlr8_inputs");
const Problem = @import("asr_qwen_exlr8").plan.Problem;
const a = std.testing.allocator;
const io = std.testing.io;
const V = std.json.Value;

const Real = struct {
    arena: std.heap.ArenaAllocator,
    headers: std.json.ObjectMap,
    c: cfg.Config,
    fn open() !Real {
        if (inputs.headers.len == 0 or inputs.config.len == 0) return error.SkipZigTest;
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const al = arena.allocator();
        const h = try std.Io.Dir.cwd().readFileAlloc(io, inputs.headers, al, .limited(8 << 20));
        const c = try std.Io.Dir.cwd().readFileAlloc(io, inputs.config, al, .limited(1 << 20));
        const v = try std.json.parseFromSliceLeaky(V, al, h, .{});
        return .{ .arena = arena, .headers = v.object, .c = try cfg.parse(al, c) };
    }
    fn inspect(r: *Real, why: *Problem) !plan.Plan {
        return plan.inspect(r.arena.allocator(), r.headers, r.c, why);
    }
    fn file(r: *Real, name: []const u8) *std.json.ObjectMap {
        return &r.headers.getPtr(name).?.object;
    }
};

test "qwen3-asr EXLR8 real headers: all 708 slots bound from 54 files, every stored tensor used once" {
    var r = try Real.open();
    defer r.arena.deinit();
    var why: Problem = .{};
    const p = r.inspect(&why) catch |e| {
        std.debug.print("{s}\n", .{why.text()});
        return e;
    };
    try std.testing.expectEqual(@as(usize, 708), p.entries.len);
    try std.testing.expectEqual(@as(usize, 345), p.matrices);
    try std.testing.expectEqual(@as(usize, 363), p.plain);
    try std.testing.expectEqual(@as(usize, 1683), p.pads);
    try std.testing.expectEqual(@as(usize, 54), p.files);
    var forms = std.EnumArray(plan.Form, usize).initFill(0);
    for (p.entries) |e| {
        forms.getPtr(e.form).* += 1;
        if (e.form == .trellis) try std.testing.expectEqual(@as(u8, 8), e.halves);
    }
    try std.testing.expectEqual(@as(usize, 341), forms.get(.trellis));
    try std.testing.expectEqual(@as(usize, 2), forms.get(.int4));
    try std.testing.expectEqual(@as(usize, 2), forms.get(.fp8));
    const k0 = p.find(names.tower ++ "layers.0.self_attn.k_proj.weight").?;
    try std.testing.expectEqual(plan.Form.int4, k0.form);
    const down2 = p.find(names.lm ++ "layers.2.mlp.down_proj.weight").?;
    try std.testing.expectEqual(plan.Form.int4, down2.form);
    try std.testing.expectEqual(plan.Side.input, down2.side);
    try std.testing.expectEqual(plan.Side.input, p.find(names.lm ++ "layers.3.mlp.down_proj.weight").?.side);
    try std.testing.expectEqual(plan.Side.input, p.find(names.tower ++ "layers.5.fc2.weight").?.side);
    const conv_out = p.find(names.tower ++ "conv_out.weight").?;
    try std.testing.expectEqual(plan.Side.output, conv_out.side);
    try std.testing.expectEqualSlices(usize, &.{ 1024, 7680 }, conv_out.shape);
    const head = p.find(names.head).?;
    try std.testing.expectEqualStrings("lm_head", head.stored);
    try std.testing.expectEqual(plan.Form.fp8, head.form);
    try std.testing.expectEqualStrings("thinker.model.norm.weight", p.find(names.lm ++ "norm.weight").?.name);
    try std.testing.expectEqual(plan.Form.plain, p.find(names.tower ++ "conv2d2.weight").?.form);
}

fn refused(r: *Real, err: anyerror, needle: []const u8) !void {
    var why: Problem = .{};
    try std.testing.expectError(err, r.inspect(&why));
    if (std.mem.indexOf(u8, why.text(), needle) == null) {
        std.debug.print("expected {s} in: {s}\n", .{ needle, why.text() });
        return error.TestUnexpectedResult;
    }
}

test "qwen3-asr EXLR8 real headers: version, profile, shape, extra, missing and unnamed tensors refuse by name" {
    var r = try Real.open();
    defer r.arena.deinit();
    const al = r.arena.allocator();
    const f = r.file("exlr8-dense-text-005.safetensors");
    const meta = &f.getPtr("__metadata__").?.object;
    const old = meta.get("format").?;
    try meta.put(al, "format", .{ .string = "exlr8-v4" });
    try refused(&r, error.Qwen3AsrExlr8Metadata, "dense-text-005");
    try meta.put(al, "format", old);
    try meta.put(al, "hf_prefix", .{ .string = "thinker.model.layers.6." });
    try refused(&r, error.Qwen3AsrExlr8Metadata, "dense-text-005");
    try meta.put(al, "hf_prefix", .{ .string = "thinker.model.layers.5." });
    const norm = f.get("input_layernorm.weight").?;
    var wrong = try norm.object.clone(al);
    try wrong.put(al, "dtype", .{ .string = "F16" });
    try f.put(al, "input_layernorm.weight", .{ .object = wrong });
    try refused(&r, error.Qwen3AsrExlr8Shape, "input_layernorm.weight");
    try f.put(al, "input_layernorm.weight", norm);
    try f.put(al, "unexpected.weight", norm);
    try refused(&r, error.Qwen3AsrExlr8UnknownTensor, "unexpected.weight");
    _ = f.orderedRemove("unexpected.weight");
    const svh = f.get("self_attn.o_proj.svh").?;
    _ = f.orderedRemove("self_attn.o_proj.svh");
    try refused(&r, error.Qwen3AsrExlr8Shape, "self_attn.o_proj");
    try f.put(al, "self_attn.o_proj.svh", svh);
    const q = f.get("self_attn.q_norm.weight").?;
    _ = f.orderedRemove("self_attn.q_norm.weight");
    try refused(&r, error.Qwen3AsrExlr8MissingTensor, "layers.5.self_attn.q_norm.weight");
    try f.put(al, "self_attn.q_norm.weight", q);
    const vocab = &r.file(plan.vocab_file).getPtr("__metadata__").?.object;
    try vocab.put(al, "hf_names", .{ .string = "{\"embed_tokens\": \"thinker.model.embed_tokens\", \"norm.weight\": \"thinker.model.norm.weight\"}" });
    try refused(&r, error.Qwen3AsrExlr8UnknownTensor, "lm_head");
    const text = r.headers.get("exlr8-dense-text-027.safetensors").?;
    try r.headers.put(al, "exlr8-dense-text-028.safetensors", text);
    try refused(&r, error.Qwen3AsrExlr8Metadata, "dense-text-028");
    _ = r.headers.orderedRemove("exlr8-dense-text-028.safetensors");
    try r.headers.put(al, "exlr8-manifest-k4.safetensors", text);
    try refused(&r, error.Qwen3AsrExlr8File, "exlr8-manifest-k4");
}

test "qwen3-asr EXLR8: the plain trellis book at K4 decodes FORMAT.md's test tile" {
    const t = try ex.codec.Trellis.init(8, .mcg);
    var tile: [128]u8 = undefined;
    for (&tile, 0..) |*b, j| b.* = @intCast((37 * j + 11) % 256);
    var out: [256]f32 = undefined;
    try t.decode(&tile, &out, 16);
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&out), &sum, .{});
    var hex: [16]u8 = undefined;
    _ = try std.fmt.bufPrint(&hex, "{x}", .{sum[0..8]});
    try std.testing.expectEqualStrings("43b9bff37b64f579", &hex);
}
