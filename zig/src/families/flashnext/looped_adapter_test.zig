const std = @import("std");
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const safetensors = @import("core").safetensors;
const t = std.testing;

const sidecar =
    \\{"version":3,"step":24,"sha256":"43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81",
    \\ "T_max":9,"num_tensors":863,"num_parameters":70222976,
    \\ "loop_config":{"mode":"gated_workspace","core_start":16,"core_end":32,"num_passes":2,
    \\ "max_passes":8,"max_trained_passes":9,"hc_count":4,"hidden_size":2560,
    \\ "entry_rank":128,"mixer_rank":128,"lora_rank":16,"lora_alpha":32.0,
    \\ "coda_lora_rank":16,"coda_lora_layers":8,"lora_moe_router":true,
    \\ "router_lora_rank":16,"coda_router_lora_rank":16,"per_pass_conditioning":true,
    \\ "loop_cd_omega":0.0,"loop_cd_ref":"prev"}}
;

fn parse(a: std.mem.Allocator, text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, a, text, .{});
}

var logged: [256]u8 = undefined;
var logged_len: usize = 0;

fn capture(msg: []const u8) void {
    logged_len = @min(msg.len, logged.len);
    @memcpy(logged[0..logged_len], msg[0..logged_len]);
}

fn expectRefusal(want: anyerror, from: []const u8, to: []const u8, says: []const u8) !void {
    const text = try std.mem.replaceOwned(u8, t.allocator, sidecar, from, to);
    defer t.allocator.free(text);
    try t.expect(!std.mem.eql(u8, text, sidecar));
    const p = try parse(t.allocator, text);
    defer p.deinit();
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    logged_len = 0;
    try t.expectError(want, config.parseAdapter(p.value));
    try t.expectEqualStrings(says, logged[0..logged_len]);
}

fn published() !config.Adapter {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    return config.parseAdapter(p.value);
}

test "looped Flash Next config: published settings, logical states and clamped slots" {
    const a = try published();
    try t.expectEqual(@as(f32, 2.0), a.loraScale());
    try t.expectEqual(@as(usize, 7), a.maxTrainedSlot());
    try t.expectEqual(@as(usize, 0), a.slot(0));
    try t.expectEqual(@as(usize, 6), a.slot(7));
    for ([_]usize{ 48, 64, 80, 96, 112, 128, 144, 160 }, 1..) |want, n| {
        try t.expectEqual(want, a.logicalLayers(n));
        try t.expectEqual(@as(usize, 36 + (n - 1) * 12), a.logicalLinear(n));
        try t.expectEqual(@as(usize, 12 + (n - 1) * 4), a.logicalAttention(n));
    }
}

test "looped Flash Next config: zero selects the default and explicit passes are bounded" {
    const a = try published();
    try t.expectEqual(@as(usize, 2), try config.passes(a, 0));
    for (1..9) |n| try t.expectEqual(n, try config.passes(a, n));
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    try t.expectError(error.BadLoopCount, config.passes(a, 9));
    try t.expectEqualStrings("the loop count is 9; this checkpoint runs 1 to 8", logged[0..logged_len]);
}

test "looped Flash Next config: unsupported modes and layouts are refused" {
    const L = error.UnsupportedAdapterLayout;
    const M = error.UnsupportedAdapterMode;
    const B = error.BadAdapterConfig;
    try expectRefusal(L, "\"version\":3", "\"version\":2", "version is 2; this engine runs 3");
    try expectRefusal(M, "gated_workspace", "plain_workspace", "loop_config.mode is \"plain_workspace\"; this engine runs \"gated_workspace\"");
    try expectRefusal(M, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false", "loop_config.per_pass_conditioning is false; this engine runs true");
    try expectRefusal(M, "\"lora_moe_router\":true", "\"lora_moe_router\":false", "loop_config.lora_moe_router is false; this engine runs true");
    try expectRefusal(M, "\"loop_cd_omega\":0.0", "\"loop_cd_omega\":0.15", "loop_config.loop_cd_omega must be 0 in the first slice");
    try expectRefusal(L, "\"core_start\":16", "\"core_start\":20", "loop_config.core_start must be 16");
    try expectRefusal(L, "\"core_end\":32", "\"core_end\":36", "loop_config.core_end must be 32");
    try expectRefusal(L, "\"coda_lora_layers\":8", "\"coda_lora_layers\":17", "loop_config.coda_lora_layers is 17; at most 16 is supported");
    try expectRefusal(L, "\"max_passes\":8", "\"max_passes\":9", "loop_config.max_passes is 9; this engine allows at most 8");
    try expectRefusal(L, "\"max_trained_passes\":9", "\"max_trained_passes\":2", "T_max must equal max_trained_passes and be at least 2");
    try expectRefusal(L, "\"num_passes\":2", "\"num_passes\":0", "loop_config.num_passes is 0; it must be 1 to 8");
    try expectRefusal(B, "\"router_lora_rank\":16", "\"router_lora_rank\":0", "loop_config.router_lora_rank is 0; it must be at least 1");
    try expectRefusal(B, "\"num_tensors\":863", "\"num_tensors\":0", "num_tensors and num_parameters must be above 0");
}

test "looped Flash Next config: lora_alpha must be a normal positive f32" {
    const B = error.BadAdapterConfig;
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":-1.0", "loop_config.lora_alpha is -1; it has the wrong sign");
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e-100", "loop_config.lora_alpha is 1e-100; it must be a normal f32");
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e39", "loop_config.lora_alpha is 1e39; it must be a normal f32");
}

test "looped Flash Next config: missing fields, bad digest and non-objects are refused" {
    const B = error.BadAdapterConfig;
    try expectRefusal(B, "\"mode\":\"gated_workspace\",", "", "loop_config.mode is missing; the sidecar must carry it");
    try expectRefusal(B, "\"router_lora_rank\":16,", "", "loop_config.router_lora_rank is missing; the sidecar must carry it");
    try expectRefusal(B, "43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81", "xyz", "sha256 must contain 64 lowercase hexadecimal characters");
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    for ([_][]const u8{ "[]", "{}", "{\"version\":3}", "{\"version\":3,\"loop_config\":[],\"T_max\":9}" }) |text| {
        const p = try parse(t.allocator, text);
        defer p.deinit();
        try t.expectError(B, config.parseAdapter(p.value));
    }
}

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

test "looped Flash Next tensors: all 863 names, shapes and parameter counts pass" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    try t.expectEqual(@as(usize, 863), f.count());
    try t.expectEqual(@as(usize, 70222976), try adapter.parameterCount(a, .{}));
    try adapter.check(a, .{}, &f);
}

test "looped Flash Next tensors: missing, mis-shaped, mistyped and extra entries are refused" {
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

test "looped Flash Next tensors: layer cadence, router LoRA and bridge layouts" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    for (0..16) |i| {
        var buf: [160]u8 = undefined;
        const attn = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.self_attn.q_proj.lora_a", .{i});
        try t.expectEqual(i % 4 == 3, f.get(attn) != null);
        const lin = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.linear_attn.in_proj_qkv.lora_a", .{i});
        try t.expectEqual(i % 4 != 3, f.get(lin) != null);
        const router = try std.fmt.bufPrint(&buf, "core_steps.{d}.layer.mlp.gate.pass_delta", .{i});
        try t.expectEqualSlices(usize, &.{ 7, 16 }, f.get(router).?.shape[0..2]);
    }
    try t.expect(f.get("coda.7.self_attn.o_proj.lora_a") != null);
    try t.expect(f.get("coda.8.mlp.gate.lora_a") == null);
    var bridge_count: usize = 0;
    for ([_]usize{ 25, 35, 45 }) |layer| {
        var buf: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "dflash_bridges.layer_{d}.proj_a", .{layer});
        try t.expectEqualSlices(usize, &.{ 64, 2560 }, f.get(name).?.shape[0..2]);
        bridge_count += 3;
    }
    try t.expectEqual(@as(usize, 9), bridge_count);
}

// Published adapter's public header: 863 tensor names, dtypes and shapes; no weight bytes.
const real = @embedFile("looped_adapter_tensors.txt");

test "looped Flash Next tensors: the real checkpoint header matches exactly" {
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
    try t.expectEqual(@as(usize, 863), f.count());
    try adapter.check(try published(), .{}, &f);
}

fn headerJson(w: *std.Io.Writer, f: *const Fake, stray: bool) !usize {
    var at: usize = 0;
    try w.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    var it = f.map.iterator();
    while (it.next()) |kv| {
        var n: usize = 4;
        try w.print(",\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{kv.key_ptr.*});
        for (kv.value_ptr.shape[0..kv.value_ptr.rank], 0..) |d, i| {
            try w.print("{s}{d}", .{ if (i == 0) "" else ",", d });
            n *= d;
        }
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + n });
        at += n;
    }
    if (stray) {
        try w.print(",\"stray\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ at, at + 4 });
        at += 4;
    }
    try w.writeAll("}");
    return at;
}

test "looped Flash Next tensors: check runs on core's parsed safetensors header" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    var json: std.Io.Writer.Allocating = .init(t.allocator);
    defer json.deinit();
    const data_len = try headerJson(&json.writer, &f, false);
    const header = try safetensors.parseHeader(arena.allocator(), json.written(), data_len);
    try t.expectEqual(@as(usize, 863), header.count());
    try adapter.check(a, .{}, &header);
    json.clearRetainingCapacity();
    const stray_len = try headerJson(&json.writer, &f, true);
    const with_stray = try safetensors.parseHeader(arena.allocator(), json.written(), stray_len);
    try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, .{}, &with_stray));
    const small = try safetensors.parseHeader(arena.allocator(), "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8);
    try t.expectError(error.MissingAdapterTensor, adapter.check(a, .{}, &small));
}

test {
    _ = @import("looped_file.zig");
    _ = @import("looped_pairs.zig");
}
