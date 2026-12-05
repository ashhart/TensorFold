const std = @import("std");
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const safetensors = @import("core").safetensors;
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

var logged: [256]u8 = undefined;
var logged_len: usize = 0;

fn capture(msg: []const u8) void {
    logged_len = @min(msg.len, logged.len);
    @memcpy(logged[0..logged_len], msg[0..logged_len]);
}

// Each refusal is logged with its key and the refused value; the message must carry `says`.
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
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    try t.expectError(error.BadLoopCount, config.passes(a, 0));
    try t.expectError(error.BadLoopCount, config.passes(a, 5));
    try t.expectEqualStrings("the loop count is 5; this checkpoint runs 1 to 4", logged[0..logged_len]);
}

test "looped adapter config: layouts and modes this slice does not run are refused" {
    const L = error.UnsupportedAdapterLayout;
    const M = error.UnsupportedAdapterMode;
    const B = error.BadAdapterConfig;
    try expectRefusal(L, "\"version\":2", "\"version\":1", "version is 1; this engine runs 2");
    try expectRefusal(M, "gated_workspace", "plain_workspace", "loop_config.mode is \"plain_workspace\"; this engine runs \"gated_workspace\"");
    try expectRefusal(M, "routing_and_out", "all_linear", "loop_config.lora_targets is \"all_linear\"; this engine runs \"routing_and_out\"");
    try expectRefusal(M, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false", "loop_config.per_pass_conditioning is false; this engine runs true");
    try expectRefusal(M, "\"fp32_lora_eval\":false", "\"fp32_lora_eval\":true", "loop_config.fp32_lora_eval is true; this engine runs false");
    try expectRefusal(M, "\"enable_dflash_bridges\":false", "\"enable_dflash_bridges\":true", "loop_config.enable_dflash_bridges is true; this engine runs false");
    try expectRefusal(L, "\"core_start\":24", "\"core_start\":20", "loop_config.core_start is 20; this engine runs 24");
    try expectRefusal(L, "\"core_end\":40", "\"core_end\":36", "loop_config.core_end is 36; this engine runs 40");
    try expectRefusal(L, "\"coda_lora_layers\":12", "\"coda_lora_layers\":25", "loop_config.coda_lora_layers is 25; this engine runs at most 24");
    try expectRefusal(L, "\"T_max\":4", "\"T_max\":5", "T_max is 5; this engine runs 1 to 4");
    try expectRefusal(L, "\"T_max\":4", "\"T_max\":0", "T_max is 0; this engine runs 1 to 4");
    try expectRefusal(B, "\"lora_rank\":16", "\"lora_rank\":0", "loop_config.lora_rank is 0; it must be at least 1");
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":-1.0", "loop_config.lora_alpha is -1; it must be above 0");
    try expectRefusal(B, "\"mixer_rank\":128", "\"mixer_rank\":\"128\"", "loop_config.mixer_rank is \"128\"; it must be a non-negative integer");
    try expectRefusal(B, "\"T_max\":4", "\"T_max\":null", "T_max is null; it must be a non-negative integer");
}

test "looped adapter config: each of the five mode keys is required" {
    const B = error.BadAdapterConfig;
    try expectRefusal(B, "\"mode\":\"gated_workspace\",", "", "loop_config.mode is missing; the sidecar must carry it");
    try expectRefusal(B, "\"lora_targets\":\"routing_and_out\",", "", "loop_config.lora_targets is missing; the sidecar must carry it");
    try expectRefusal(B, "\"per_pass_conditioning\":true,", "", "loop_config.per_pass_conditioning is missing; the sidecar must carry it");
    try expectRefusal(B, "\"fp32_lora_eval\":false,", "", "loop_config.fp32_lora_eval is missing; the sidecar must carry it");
    try expectRefusal(B, "\"enable_dflash_bridges\":false,", "", "loop_config.enable_dflash_bridges is missing; the sidecar must carry it");
}

test "looped adapter config: a lora_alpha above 0 as an f64 but not a normal f32 is refused" {
    const B = error.BadAdapterConfig;
    const range = "; it must be a normal f32, 1.1754944e-38 to 3.4028235e38";
    // 1e-100 narrows to 0, 1e39 to infinity and 1e-40 to a subnormal: each would scale every pass's LoRA wrongly
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e-100", "loop_config.lora_alpha is 1e-100" ++ range);
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e39", "loop_config.lora_alpha is 1e39" ++ range);
    try expectRefusal(B, "\"lora_alpha\":32.0", "\"lora_alpha\":1e-40", "loop_config.lora_alpha is 1e-40" ++ range);
}

test "looped adapter config: a missing field and a non-object are refused" {
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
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

// Every tensor `expected` lists as F32 with real offsets, plus a stray one if asked; returns the data length.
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

test "looped adapter tensors: check runs on core's parsed safetensors header" {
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
    try t.expectEqual(@as(usize, 682), header.count());
    try adapter.check(a, .{}, &header);

    // A stray tensor in the parsed header is counted; a tiny header lacks the workspace entry.
    json.clearRetainingCapacity();
    const stray_len = try headerJson(&json.writer, &f, true);
    const with_stray = try safetensors.parseHeader(arena.allocator(), json.written(), stray_len);
    try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, .{}, &with_stray));
    const small = try safetensors.parseHeader(arena.allocator(), "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8);
    try t.expectError(error.MissingAdapterTensor, adapter.check(a, .{}, &small));
}

test "looped adapter pass index: head, core passes and tail steps" {
    const a = try published(); // core 24..40 of 64, so logical 24 + loops*16 + 24
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 0 }, config.passIndex(a, 3, 0));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 23 }, config.passIndex(a, 3, 23));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 0 }, config.passIndex(a, 3, 24));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 15 }, config.passIndex(a, 3, 39));
    try t.expectEqual(config.PassIndex{ .pass = 2, .rem = 0 }, config.passIndex(a, 3, 40));
    try t.expectEqual(config.PassIndex{ .pass = 2, .rem = 15 }, config.passIndex(a, 3, 55));
    try t.expectEqual(config.PassIndex{ .pass = 3, .rem = 0 }, config.passIndex(a, 3, 56));
    try t.expectEqual(config.PassIndex{ .pass = 3, .rem = 15 }, config.passIndex(a, 3, 71));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 0 }, config.passIndex(a, 3, 72));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 23 }, config.passIndex(a, 3, 95));
    // loops 1 is plain Qwen: the core runs once on pass 1 and the tail follows at step 40.
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 0 }, config.passIndex(a, 1, 24));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 0 }, config.passIndex(a, 1, 40));
    try t.expectEqual(config.PassIndex{ .pass = 1, .rem = 23 }, config.passIndex(a, 1, 63));
}

const file = @import("looped_file.zig");

/// A real v3.1/ckpt_200.safetensors for `f`'s expected tensors: u64 header length, the JSON header,
/// then enough data bytes for the offsets headerJson emitted.
fn tensorsFile(w: *std.Io.Writer, f: *Fake, stray: bool) !void {
    var json: std.Io.Writer.Allocating = .init(t.allocator);
    defer json.deinit();
    const data_len = try headerJson(&json.writer, f, stray);
    const hdr = json.written();
    try w.writeInt(u64, hdr.len, .little);
    try w.writeAll(hdr);
    try w.splatByteAll(0, data_len);
}

test "looped adapter files: the published layout opens; each missing or bad file is refused" {
    const io = t.io;
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, .{}, &f);
    var st_bytes: std.Io.Writer.Allocating = .init(t.allocator);
    defer st_bytes.deinit();
    try tensorsFile(&st_bytes.writer, &f, false);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fs.path.join(t.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer t.allocator.free(dir);

    try t.expectError(error.MissingSidecar, file.open(t.allocator, io, dir));
    try tmp.dir.createDirPath(io, "v3.1");
    try tmp.dir.writeFile(io, .{ .sub_path = "v3.1/ckpt_200.json", .data = sidecar });
    try t.expectError(error.MissingTensors, file.open(t.allocator, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "v3.1/ckpt_200.safetensors", .data = st_bytes.written() });
    var o = try file.open(t.allocator, io, dir);
    defer o.close(io);
    try t.expectEqual(@as(usize, 24), o.adapter.core_start);
    try t.expectEqual(@as(usize, 40), o.adapter.core_end);
    try t.expectEqual(@as(usize, 16), o.adapter.lora_rank);
    try t.expectEqual(@as(usize, 4), o.adapter.t_max);

    var bad = t.tmpDir(.{});
    defer bad.cleanup();
    const bad_dir = try std.fs.path.join(t.allocator, &.{ ".zig-cache", "tmp", &bad.sub_path });
    defer t.allocator.free(bad_dir);
    try bad.dir.createDirPath(io, "v3.1");
    try bad.dir.writeFile(io, .{ .sub_path = "v3.1/ckpt_200.json", .data = "{\"version\":" });
    try t.expectError(error.BadSidecarJson, file.open(t.allocator, io, bad_dir));

    st_bytes.clearRetainingCapacity();
    try tensorsFile(&st_bytes.writer, &f, true);
    var stray = t.tmpDir(.{});
    defer stray.cleanup();
    const stray_dir = try std.fs.path.join(t.allocator, &.{ ".zig-cache", "tmp", &stray.sub_path });
    defer t.allocator.free(stray_dir);
    try stray.dir.createDirPath(io, "v3.1");
    try stray.dir.writeFile(io, .{ .sub_path = "v3.1/ckpt_200.json", .data = sidecar });
    try stray.dir.writeFile(io, .{ .sub_path = "v3.1/ckpt_200.safetensors", .data = st_bytes.written() });
    try t.expectError(error.UnexpectedAdapterTensor, file.open(t.allocator, io, stray_dir));
}

test "the adapter's engine loop config is its locked layout with mhc off" {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    const a = try config.parseAdapter(p.value);
    const lc = config.loopConfig(a);
    try t.expectEqual(@as(usize, 24), lc.start);
    try t.expectEqual(@as(usize, 40), lc.end);
    try t.expectEqual(@as(usize, 1), lc.count);
    try t.expect(lc.mhc == null);
}
