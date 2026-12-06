const std = @import("std");
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const looped_dims = @import("looped_dims.zig");
const safetensors = @import("core").safetensors;
const t = std.testing;

const sidecar =
    \\{"version":2,"loop_config":{"core_start":24,"core_end":40,"num_passes":4,"mode":"gated_workspace",
    \\ "mixer_rank":128,"entry_rank":128,"lora_rank":16,"lora_alpha":32.0,"lora_targets":"routing_and_out",
    \\ "coda_lora_rank":16,"coda_lora_layers":12,"per_pass_conditioning":true,"fp32_lora_eval":false,
    \\ "enable_dflash_bridges":false,"deep_supervision":true,"grad_checkpoint":true,"max_passes":8},
    \\ "step":200,"T_max":4}
;

// Qwen/Qwen3.8-27B config.json at 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 (Apache-2.0), byte for byte.
const base_config = @embedFile("looped_base_config.json");
const base_config_sha256 = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab";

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

fn dimsOf(text: []const u8) !adapter.Dims {
    const p = try parse(t.allocator, text);
    defer p.deinit();
    return looped_dims.fromConfig(p.value);
}

fn base() !adapter.Dims {
    try pinnedBase();
    return dimsOf(base_config);
}

fn pinnedBase() !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(base_config, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    try t.expectEqualStrings(base_config_sha256, &hex);
}

// The real base with exactly one field changed; `from` must occur once, so no other field moves.
fn vary(from: []const u8, to: []const u8) ![]u8 {
    try pinnedBase();
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, base_config, from));
    return std.mem.replaceOwned(u8, t.allocator, base_config, from, to);
}

fn published() !config.Adapter {
    const p = try parse(t.allocator, sidecar);
    defer p.deinit();
    return config.parseAdapter(p.value);
}

test "looped adapter tensors: the published checkpoint's 682 names and shapes pass" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, try base(), &f);
    try t.expectEqual(@as(usize, 682), f.count());
    try adapter.check(a, try base(), &f);
}

test "looped adapter tensors: a missing, mis-shaped, mistyped or extra tensor is refused" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, try base(), &f);
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;

    const name = "core_steps.3.layer.self_attn.q_proj.lora_b";
    const original = f.map.get(name).?;
    t.allocator.free(f.map.fetchRemove(name).?.key);
    try t.expectError(error.MissingAdapterTensor, adapter.check(a, try base(), &f));
    var wrong = original;
    wrong.shape[0] = 12287;
    try f.map.put(t.allocator, try t.allocator.dupe(u8, name), wrong);
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try base(), &f));
    wrong = original;
    wrong.dtype = .bf16;
    f.map.getPtr(name).?.* = wrong;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try base(), &f));
    wrong = original;
    wrong.rank = 1;
    f.map.getPtr(name).?.* = wrong;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try base(), &f));
    f.map.getPtr(name).?.* = original;
    try adapter.check(a, try base(), &f);
    try f.map.put(t.allocator, try t.allocator.dupe(u8, "core_steps.16.mixer.gamma"), original);
    try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, try base(), &f));
}

test "looped adapter tensors: the layer kinds follow Qwen's 3 linear to 1 full-attention cadence" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try adapter.expected(a, try base(), &f);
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

// The real checkpoint's header, sliderforthewin/Looped-Qwen3.8-27B v3.1: name, dtype, shape, `@begin end` offsets.
const real = @embedFile("looped_adapter_tensors.txt");

const Row = struct { name: []const u8, entry: Entry, begin: usize, end: usize };

fn row(line: []const u8) !Row {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    const name = it.next().?;
    const dtype: @FieldType(Entry, "dtype") = if (std.mem.eql(u8, it.next().?, "F32")) .f32 else .bf16;
    var r: Row = .{ .name = name, .entry = .{ .dtype = dtype, .rank = 0, .shape = @splat(1) }, .begin = 0, .end = 0 };
    while (it.next()) |d| {
        if (d[0] == '@') {
            r.begin = try std.fmt.parseInt(usize, d[1..], 10);
            r.end = try std.fmt.parseInt(usize, it.next().?, 10);
            break;
        }
        r.entry.shape[r.entry.rank] = try std.fmt.parseInt(usize, d, 10);
        r.entry.rank += 1;
    }
    return r;
}

fn fixtureHeader(f: *Fake, text: []const u8) !void {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const r = try row(line);
        try f.map.put(t.allocator, try t.allocator.dupe(u8, r.name), r.entry);
    }
}

test "looped adapter tensors: the published adapter header is accepted against the real base config" {
    var f: Fake = .{};
    defer f.deinit();
    try fixtureHeader(&f, real);
    try t.expectEqual(@as(usize, 682), f.count());
    try adapter.check(try published(), try base(), &f);
}

// The published file's 8-byte length and JSON at 8ffad8cf, rebuilt from the fixture; only length and SHA-256 are kept.
const pinned_json_len = 75350;
const pinned_sha256 = "83611076664772384d92bf592bd529b038eca03f078d2011534018c55189b824";

const HeaderError = error{ HeaderTruncated, HeaderChanged };

fn pin(bytes: []const u8) HeaderError!void {
    if (bytes.len < 8) return error.HeaderTruncated;
    const declared = std.mem.readInt(u64, bytes[0..8], .little);
    if (declared > bytes.len - 8) return error.HeaderTruncated;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    if (declared != pinned_json_len or bytes.len != 8 + pinned_json_len or !std.mem.eql(u8, &hex, pinned_sha256)) return error.HeaderChanged;
}

fn rebuilt(text: []const u8) ![]u8 {
    var json: std.Io.Writer.Allocating = .init(t.allocator);
    errdefer json.deinit();
    try json.writer.writeAll("\x00\x00\x00\x00\x00\x00\x00\x00{\"__metadata__\":null");
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const r = try row(line);
        try json.writer.print(",\"{s}\":{{\"data_offsets\":[{d},{d}],\"dtype\":\"F32\",\"shape\":[", .{ r.name, r.begin, r.end });
        for (r.entry.shape[0..r.entry.rank], 0..) |d, i| try json.writer.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try json.writer.writeAll("]}");
    }
    try json.writer.writeAll("}");
    const bytes = try json.toOwnedSlice();
    std.mem.writeInt(u64, bytes[0..8], bytes.len - 8, .little);
    return bytes;
}

test "looped adapter tensors: the fixture rebuilds the published header's length and SHA-256" {
    const bytes = try rebuilt(real);
    defer t.allocator.free(bytes);
    try t.expectEqual(@as(usize, 8 + pinned_json_len), bytes.len);
    try pin(bytes);
}

test "looped adapter tensors: a changed header is refused" {
    const bytes = try rebuilt(real);
    defer t.allocator.free(bytes);
    // one byte of the JSON flipped: the length still agrees, the digest does not
    bytes[8 + 5000] ^= 1;
    try t.expectError(error.HeaderChanged, pin(bytes));
    bytes[8 + 5000] ^= 1;
    try pin(bytes);
    // a length that disagrees with the published one
    std.mem.writeInt(u64, bytes[0..8], pinned_json_len - 1, .little);
    try t.expectError(error.HeaderChanged, pin(bytes));
    // the fixture itself drifting: one dimension of one tensor
    const drift = try std.mem.replaceOwned(u8, t.allocator, real, "coda.0.mlp.up_proj.lora_a F32 16 5120", "coda.0.mlp.up_proj.lora_a F32 16 5121");
    defer t.allocator.free(drift);
    const other = try rebuilt(drift);
    defer t.allocator.free(other);
    try t.expectError(error.HeaderChanged, pin(other));
}

test "looped adapter tensors: a truncated header is refused" {
    const bytes = try rebuilt(real);
    defer t.allocator.free(bytes);
    try t.expectError(error.HeaderTruncated, pin(bytes[0 .. bytes.len - 1]));
    try t.expectError(error.HeaderTruncated, pin(bytes[0 .. bytes.len / 2]));
    try t.expectError(error.HeaderTruncated, pin(bytes[0..8]));
    try t.expectError(error.HeaderTruncated, pin(bytes[0..3]));
    try t.expectError(error.HeaderTruncated, pin(""));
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
    try adapter.expected(a, try base(), &f);
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;

    var json: std.Io.Writer.Allocating = .init(t.allocator);
    defer json.deinit();
    const data_len = try headerJson(&json.writer, &f, false);
    const header = try safetensors.parseHeader(arena.allocator(), json.written(), data_len);
    try t.expectEqual(@as(usize, 682), header.count());
    try adapter.check(a, try base(), &header);

    // A stray tensor in the parsed header is counted; a tiny header lacks the workspace entry.
    json.clearRetainingCapacity();
    const stray_len = try headerJson(&json.writer, &f, true);
    const with_stray = try safetensors.parseHeader(arena.allocator(), json.written(), stray_len);
    try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, try base(), &with_stray));
    const small = try safetensors.parseHeader(arena.allocator(), "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8);
    try t.expectError(error.MissingAdapterTensor, adapter.check(a, try base(), &small));
}

test "looped adapter config: the loop count is accepted up to T_max and refused one past it" {
    // T_max is a required sidecar key; the family's max_passes caps what it may claim
    for (1..config.max_passes + 1) |t_max| {
        var text: [32]u8 = undefined;
        const to = try std.fmt.bufPrint(&text, "\"T_max\":{d}", .{t_max});
        const sidecar_text = try std.mem.replaceOwned(u8, t.allocator, sidecar, "\"T_max\":4", to);
        defer t.allocator.free(sidecar_text);
        const p = try parse(t.allocator, sidecar_text);
        defer p.deinit();
        const a = try config.parseAdapter(p.value);
        try t.expectEqual(t_max, a.t_max);
        try t.expectEqual(t_max, try config.passes(a, t_max));
        const sink = config.report;
        config.report = capture;
        defer config.report = sink;
        try t.expectError(error.BadLoopCount, config.passes(a, t_max + 1));
        var want: [64]u8 = undefined;
        try t.expectEqualStrings(try std.fmt.bufPrint(&want, "the loop count is {d}; this checkpoint runs 1 to {d}", .{ t_max + 1, t_max }), logged[0..logged_len]);
    }
}

test "looped adapter config: a sidecar T_max past the family's max_passes is refused" {
    try expectRefusal(error.UnsupportedAdapterLayout, "\"T_max\":4", "\"T_max\":5", "T_max is 5; this engine runs 1 to 4");
    try expectRefusal(error.BadAdapterConfig, ",\"T_max\":4", "", "T_max is missing; the sidecar must carry it");
}

test "looped adapter dims: the published base config gives the widths the adapter was built for" {
    const d = try base();
    try t.expectEqual(@as(usize, 5120), d.hidden);
    try t.expectEqual(@as(usize, 17408), d.intermediate);
    try t.expectEqual(@as(usize, 12288), d.q_out);
    try t.expectEqual(@as(usize, 1024), d.kv_out);
    try t.expectEqual(@as(usize, 6144), d.attn_in);
    try t.expectEqual(@as(usize, 6144), d.lin_in);
    try t.expectEqual(@as(usize, 10240), d.qkv_out);
    try t.expectEqual(@as(usize, 48), d.gate_out);
}

test "looped adapter dims: a base config that is missing a width or not 64 layers is refused" {
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    const cases = [_]struct { from: []const u8, to: []const u8, err: anyerror, says: []const u8 }{
        .{ .from = "\"hidden_size\": 5120", .to = "\"hidden_size_\": 5120", .err = error.BadBaseConfig, .says = "the base config.json text_config.hidden_size is missing" },
        .{ .from = "\"head_dim\": 256", .to = "\"head_dim\": 0", .err = error.BadBaseConfig, .says = "the base config.json text_config.head_dim is 0; it must be a positive integer" },
        .{ .from = "\"num_hidden_layers\": 64", .to = "\"num_hidden_layers\": 40", .err = error.UnsupportedAdapterLayout, .says = "the base config.json has 40 layers; the adapter's 24..40 core is for 64" },
        .{ .from = "\"text_config\"", .to = "\"other\"", .err = error.BadBaseConfig, .says = "the base config.json has no text_config object" },
    };
    for (cases) |c| {
        const text = try vary(c.from, c.to);
        defer t.allocator.free(text);
        logged_len = 0;
        try t.expectError(c.err, dimsOf(text));
        try t.expectEqualStrings(c.says, logged[0..logged_len]);
    }
}

// The real base with one width raised until a derived width overflows: refused by name, not trapped.
fn expectOverflow(from: []const u8, to: []const u8, says: []const u8) !void {
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    const text = try vary(from, to);
    defer t.allocator.free(text);
    logged_len = 0;
    try t.expectError(error.BadBaseConfig, dimsOf(text));
    try t.expectEqualStrings(says, logged[0..logged_len]);
}

test "looped adapter dims: a head_dim whose product overflows is refused" {
    try expectOverflow("\"head_dim\": 256", "\"head_dim\": 9223372036854775807", "the base config.json text_config num_attention_heads * head_dim overflows");
}

test "looped adapter dims: a linear_value_head_dim whose product overflows is refused" {
    try expectOverflow("\"linear_value_head_dim\": 128", "\"linear_value_head_dim\": 9223372036854775807", "the base config.json text_config linear_num_value_heads * linear_value_head_dim overflows");
}

test "looped adapter dims: a linear_value_head_dim whose product fits but whose qkv sum overflows is refused" {
    // 48 * 384307168202282325 = 18446744073709551600 fits in 64 bits; adding the key term 2 * 16 * 128 = 4096 does not
    try expectOverflow("\"linear_value_head_dim\": 128", "\"linear_value_head_dim\": 384307168202282325", "the base config.json text_config 2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim overflows");
}

test "looped adapter tensors: a base of another width refuses the published adapter, naming the tensor and both shapes" {
    const a = try published();
    var f: Fake = .{};
    defer f.deinit();
    try fixtureHeader(&f, real);
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;

    // a 4096-wide base: the workspace entry is the first tensor the check reaches
    const narrow = try vary("\"hidden_size\": 5120", "\"hidden_size\": 4096");
    defer t.allocator.free(narrow);
    logged_len = 0;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try dimsOf(narrow), &f));
    try t.expectEqualStrings("adapter tensor workspace_entry.entry_a has shape [128, 10240]; the base checkpoint needs [128, 8192]", logged[0..logged_len]);

    // only the MLP width differs: the first layer projection to disagree is the one it multiplies
    const slim = try vary("\"intermediate_size\": 17408", "\"intermediate_size\": 12288");
    defer t.allocator.free(slim);
    logged_len = 0;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try dimsOf(slim), &f));
    try t.expectEqualStrings("adapter tensor core_steps.0.layer.mlp.up_proj.lora_b has shape [17408, 16]; the base checkpoint needs [12288, 16]", logged[0..logged_len]);

    // fewer value heads: the linear mixer's projections change first
    const heads = try vary("\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 32");
    defer t.allocator.free(heads);
    logged_len = 0;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, try dimsOf(heads), &f));
    try t.expectEqualStrings("adapter tensor core_steps.0.layer.linear_attn.in_proj_qkv.lora_b has shape [10240, 16]; the base checkpoint needs [8192, 16]", logged[0..logged_len]);
}
