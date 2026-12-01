const std = @import("std");
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const t = std.testing;

const sidecar =
    \\{"version":2,"loop_config":{"core_start":24,"core_end":40,"num_passes":4,"mode":"gated_workspace",
    \\ "mixer_rank":128,"entry_rank":128,"lora_rank":16,"lora_alpha":32.0,"lora_targets":"routing_and_out",
    \\ "coda_lora_rank":16,"coda_lora_layers":12,"per_pass_conditioning":true,"fp32_lora_eval":false,
    \\ "enable_dflash_bridges":false,"deep_supervision":true,"grad_checkpoint":true,"max_passes":8},
    \\ "step":200,"T_max":4}
;

fn parse(a: std.mem.Allocator, text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, a, text, .{});
}

fn expectRefusal(want: anyerror, from: []const u8, to: []const u8) !void {
    const text = try std.mem.replaceOwned(u8, t.allocator, sidecar, from, to);
    defer t.allocator.free(text);
    try t.expect(!std.mem.eql(u8, text, sidecar));
    const p = try parse(t.allocator, text);
    defer p.deinit();
    try t.expectError(want, config.parseAdapter(p.value));
}

test "looped adapter config: the published checkpoint's settings" {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    const a = try config.parseAdapter(p.value);
    try t.expectEqual(@as(usize, 16), a.coreLen());
    try t.expectEqual(@as(usize, 128), a.mixer_rank);
    try t.expectEqual(@as(f32, 2.0), a.loraScale());
    // 64, 80, 96, 112 logical layers for T = 1..4.
    for ([_]usize{ 64, 80, 96, 112 }, 1..) |want, n| try t.expectEqual(want, a.logicalLayers(n));
}

test "looped adapter config: loop count is checked against the checkpoint" {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    const a = try config.parseAdapter(p.value);
    for (1..5) |n| try t.expectEqual(n, try config.passes(a, n));
    try t.expectError(error.BadLoopCount, config.passes(a, 0));
    try t.expectError(error.BadLoopCount, config.passes(a, 5));
}

test "looped adapter config: layouts and modes this slice does not run are refused" {
    try expectRefusal(error.UnsupportedAdapterLayout, "\"version\":2", "\"version\":1");
    try expectRefusal(error.UnsupportedAdapterMode, "gated_workspace", "plain_workspace");
    try expectRefusal(error.UnsupportedAdapterMode, "routing_and_out", "all_linear");
    try expectRefusal(error.UnsupportedAdapterMode, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false");
    try expectRefusal(error.UnsupportedAdapterMode, "\"fp32_lora_eval\":false", "\"fp32_lora_eval\":true");
    try expectRefusal(error.UnsupportedAdapterMode, "\"enable_dflash_bridges\":false", "\"enable_dflash_bridges\":true");
    try expectRefusal(error.UnsupportedAdapterLayout, "\"core_start\":24", "\"core_start\":20");
    try expectRefusal(error.UnsupportedAdapterLayout, "\"core_end\":40", "\"core_end\":36");
    try expectRefusal(error.UnsupportedAdapterLayout, "\"coda_lora_layers\":12", "\"coda_lora_layers\":25");
    try expectRefusal(error.UnsupportedAdapterLayout, "\"T_max\":4", "\"T_max\":5");
    try expectRefusal(error.UnsupportedAdapterLayout, "\"T_max\":4", "\"T_max\":0");
    try expectRefusal(error.BadAdapterConfig, "\"lora_rank\":16", "\"lora_rank\":0");
    try expectRefusal(error.BadAdapterConfig, "\"lora_alpha\":32.0", "\"lora_alpha\":-1.0");
    try expectRefusal(error.BadAdapterConfig, "\"mixer_rank\":128", "\"mixer_rank\":\"128\"");
    try expectRefusal(error.BadAdapterConfig, "\"T_max\":4", "\"T_max\":null");
}

test "looped adapter config: a missing field and a non-object are refused" {
    for ([_][]const u8{ "[]", "{}", "{\"version\":2}", "{\"version\":2,\"loop_config\":[],\"T_max\":4}" }) |text| {
        const p = try parse(t.allocator, text);
        defer p.deinit();
        try t.expectError(error.BadAdapterConfig, config.parseAdapter(p.value));
    }
}

// A stand-in for a parsed safetensors header: the same `get` and `count` the real one has.
const Entry = struct { dtype: enum { f32, bf16 }, rank: u8, shape: [5]usize };
const Fake = struct {
    map: std.StringHashMapUnmanaged(Entry) = .empty,

    pub fn get(f: *const Fake, name: []const u8) ?Entry {
        return f.map.get(name);
    }
    pub fn count(f: *const Fake) usize {
        return f.map.count();
    }
    pub fn visit(f: *Fake, name: []const u8, shape: []const usize) !void {
        var e: Entry = .{ .dtype = .f32, .rank = @intCast(shape.len), .shape = @splat(1) };
        @memcpy(e.shape[0..shape.len], shape);
        try f.map.put(t.allocator, try t.allocator.dupe(u8, name), e);
    }
    fn deinit(f: *Fake) void {
        var it = f.map.keyIterator();
        while (it.next()) |k| t.allocator.free(k.*);
        f.map.deinit(t.allocator);
    }
};

fn published() !config.Adapter {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    return config.parseAdapter(p.value);
}

test "looped adapter tensors: the published checkpoint's 682 names and shapes pass" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    try t.expectEqual(@as(usize, 682), f.count());
    try adapter.check(a, .{}, &f);
}

test "looped adapter tensors: a missing, mis-shaped, mistyped or extra tensor is refused" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);

    const name = "core_steps.3.layer.self_attn.q_proj.lora_b";
    const original = f.map.get(name).?;
    t.allocator.free(f.map.fetchRemove(name).?.key);
    try t.expectError(error.MissingAdapterTensor, adapter.check(a, .{}, &f));
    var wrong = original;
    wrong.shape[0] = 12287;
    try f.map.put(t.allocator, try t.allocator.dupe(u8, name), wrong);
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, .{}, &f));
    wrong = original;
    wrong.dtype = .bf16;
    f.map.getPtr(name).?.* = wrong;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, .{}, &f));
    wrong = original;
    wrong.rank = 1;
    f.map.getPtr(name).?.* = wrong;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, .{}, &f));
    f.map.getPtr(name).?.* = original;
    try adapter.check(a, .{}, &f);
    try f.map.put(t.allocator, try t.allocator.dupe(u8, "core_steps.16.mixer.gamma"), original);
    try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, .{}, &f));
}

test "looped adapter tensors: the layer kinds follow Qwen's 3 linear to 1 full-attention cadence" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    // Layers 27, 31, 35, 39 are full attention: core steps 3, 7, 11, 15 carry q/k/v/o and no linear_attn.
    for (0..16) |i| {
        var buf: [96]u8 = undefined;
        const attn = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.self_attn.q_proj.lora_a", .{i});
        try t.expectEqual(i % 4 == 3, f.get(attn) != null);
        const lin = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.linear_attn.in_proj_qkv.lora_a", .{i});
        try t.expectEqual(i % 4 != 3, f.get(lin) != null);
    }
    try t.expect(f.get("coda.11.self_attn.o_proj.lora_a") != null);
    try t.expect(f.get("coda.12.mlp.up_proj.lora_a") == null);
}

// The real checkpoint's header (sliderforthewin/Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors): name, dtype, shape.
const real = @embedFile("looped_adapter_tensors.txt");

test "looped adapter tensors: the real checkpoint's header matches exactly" {
    var f: Fake = .{};
    defer f.deinit();
    var lines = std.mem.tokenizeScalar(u8, real, '\n');
    while (lines.next()) |line| {
        var it = std.mem.tokenizeScalar(u8, line, ' ');
        const name = it.next().?;
        var e: Entry = .{ .dtype = if (std.mem.eql(u8, it.next().?, "F32")) .f32 else .bf16, .rank = 0, .shape = @splat(1) };
        while (it.next()) |d| : (e.rank += 1) e.shape[e.rank] = try std.fmt.parseInt(usize, d, 10);
        try f.map.put(t.allocator, try t.allocator.dupe(u8, name), e);
    }
    try t.expectEqual(@as(usize, 682), f.count());
    try adapter.check(try published(), .{}, &f);
}
