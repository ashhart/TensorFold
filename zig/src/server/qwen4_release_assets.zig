//! Pinned release text assets for Qwen4 Ultra and V2b snapshots with only tiktoken ranks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The SHA-256 each file must have: the published Ultra snapshot's; the asset tests inject their own.
pub const Pins = struct {
    config: []const u8 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    tokenizer_config: []const u8 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    ranks: []const u8 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    fp8_ranks: []const u8 = "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
    tokenizer: []const u8 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    template: []const u8 = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
};

/// The file a load stopped at and the SHA-256 it must have; empty when no pinned file was being read.
pub const Why = struct { path: []const u8 = "", pin: []const u8 = "" };

pub const Bundle = struct {
    json: []const u8,
    jinja: []const u8,
};

pub fn family(probe: std.json.Value) bool {
    if (probe != .object) return false;
    const kind = probe.object.get("model_type") orelse return false;
    return kind == .string and (std.mem.eql(u8, kind.string, "qwen4_moe") or std.mem.eql(u8, kind.string, "qwen4_moe_text"));
}

fn isQwen4Moe35b(a: Allocator, raw: []const u8) bool {
    const doc = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return false;
    defer doc.deinit();
    if (!family(doc.value)) return false;
    const text = doc.value.object.get("text_config") orelse doc.value;
    if (text != .object) return false;
    const vocab = text.object.get("vocab_size") orelse return false;
    const hidden = text.object.get("hidden_size") orelse return false;
    return vocab == .integer and vocab.integer == 248320 and hidden == .integer and hidden.integer == 2048;
}

const Paths = struct {
    tokenizer_config: []const u8,
    ranks: []const u8,
    json: []const u8,
    jinja: []const u8,
    own_compat: bool,
};

fn present(io: std.Io, path: []const u8) !bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |e| return if (e == error.FileNotFound) false else e;
    return true;
}

fn matches(bytes: []const u8, hex: []const u8) bool {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), hex);
}

fn checked(a: Allocator, io: std.Io, path: []const u8, expected: []const u8, limit: usize, why: *Why) ![]u8 {
    return checkedAny(a, io, path, expected, "", limit, why);
}

fn checkedAny(a: Allocator, io: std.Io, path: []const u8, expected: []const u8, alt: []const u8, limit: usize, why: *Why) ![]u8 {
    why.* = .{ .path = path, .pin = expected };
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
    errdefer a.free(bytes);
    if (!matches(bytes, expected) and !(alt.len > 0 and matches(bytes, alt))) return error.Qwen4TokenizerDigest;
    why.* = .{};
    return bytes;
}

/// Paths for the pinned config with no ordinary tokenizer; a tokenizer-compat/ copy stands for a bundled file.
fn paths(a: Allocator, io: std.Io, model_dir: []const u8, exe: ?[]const u8, config_pin: []const u8) !?Paths {
    const config = try std.fs.path.join(a, &.{ model_dir, "config.json" });
    defer a.free(config);
    const raw_config = std.Io.Dir.cwd().readFileAlloc(io, config, a, .limited(64 << 20)) catch |e| switch (e) {
        error.FileNotFound, error.StreamTooLong => return null,
        else => return e,
    };
    defer a.free(raw_config);
    if (!matches(raw_config, config_pin) and !@import("qwen4_release").v2b(raw_config) and !isQwen4Moe35b(a, raw_config)) return null;
    for ([_][]const u8{ "tokenizer.json", "tokenizer/tokenizer.json" }) |candidate| {
        const path = try std.fs.path.join(a, &.{ model_dir, candidate });
        defer a.free(path);
        if (try present(io, path)) return null;
    }
    const executable = exe orelse try std.process.executablePathAlloc(io, a);
    defer if (exe == null) a.free(executable);
    const bin = std.fs.path.dirname(executable) orelse return error.MissingReleaseLocation;
    const root = std.fs.path.dirname(bin) orelse return error.MissingReleaseLocation;
    const own_json = try std.fs.path.join(a, &.{ model_dir, "tokenizer-compat", "tokenizer.json" });
    const own_jinja = try std.fs.path.join(a, &.{ model_dir, "tokenizer-compat", "chat_template.jinja" });
    const has_json = try present(io, own_json);
    const has_jinja = try present(io, own_jinja);
    return .{
        .tokenizer_config = try std.fs.path.join(a, &.{ model_dir, "tokenizer_config.json" }),
        .ranks = try std.fs.path.join(a, &.{ model_dir, "tiktoken.model" }),
        .json = if (has_json) own_json else try std.fs.path.join(a, &.{ root, "share", "tensorfold", "tokenizers", "qwen4-ultra", "tokenizer.json" }),
        .jinja = if (has_jinja) own_jinja else try std.fs.path.join(a, &.{ root, "share", "tensorfold", "tokenizers", "qwen4-ultra", "chat_template.jinja" }),
        .own_compat = has_json and has_jinja,
    };
}

/// The allocator is the caller's text arena. The executable path and the pins are injectable in the asset tests.
pub fn loadAt(a: Allocator, io: std.Io, model_dir: []const u8, exe: ?[]const u8, pins: Pins, why: *Why) !?Bundle {
    const p = (try paths(a, io, model_dir, exe, pins.config)) orelse return null;
    const head_path = try std.fs.path.join(a, &.{ model_dir, "joint_head_config.json" });
    defer a.free(head_path);
    const clef_pin = if (try present(io, head_path)) "530726b89874b5718007a8d85e36a05616c370ce236a90dc5c6fcf7d3d7fb589" else "";
    a.free(try checkedAny(a, io, p.tokenizer_config, pins.tokenizer_config, clef_pin, 64 << 10, why));
    const alt_ranks = if (p.own_compat) pins.fp8_ranks else "";
    a.free(try checkedAny(a, io, p.ranks, pins.ranks, alt_ranks, 8 << 20, why));
    return .{
        .json = try checked(a, io, p.json, pins.tokenizer, 24 << 20, why),
        .jinja = try checked(a, io, p.jinja, pins.template, 64 << 10, why),
    };
}

pub fn load(a: Allocator, io: std.Io, model_dir: []const u8, why: *Why) !?Bundle {
    return loadAt(a, io, model_dir, null, .{}, why);
}

/// The startup refusal: the error, and the file being read with the SHA-256 it must have.
pub fn refusal(pa: Allocator, err: anyerror, why: Why) ![]const u8 {
    const head = "cannot load pinned Qwen4 Ultra release tokenizer assets";
    if (why.path.len == 0) return std.fmt.allocPrint(pa, head ++ " ({s})", .{@errorName(err)});
    return std.fmt.allocPrint(pa, head ++ " ({s}): {s} must have SHA-256 {s}", .{ @errorName(err), why.path, why.pin });
}

pub const WitnessFiles = struct {
    labels: [3][]const u8 = .{ "tiktoken.model", "release-qwen4-tokenizer.json", "release-qwen4-chat-template.jinja" },
    paths: [3][]const u8,
};

pub fn witnessFiles(a: Allocator, io: std.Io, model_dir: []const u8) !?WitnessFiles {
    const p = (try paths(a, io, model_dir, null, (Pins{}).config)) orelse return null;
    return .{ .paths = .{ p.ranks, p.json, p.jinja } };
}

test "Qwen4 release assets: old Ultra and V2b select the same digest-checked bundle" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const want_json = try std.fs.path.join(mem, &.{ "release", "share", "tensorfold", "tokenizers", "qwen4-ultra", "tokenizer.json" });
    const want_jinja = try std.fs.path.join(mem, &.{ "release", "share", "tensorfold", "tokenizers", "qwen4-ultra", "chat_template.jinja" });
    for ([_][]const u8{
        @embedFile("fixtures/qwen4-tfq-ultra-config.json"),
        @embedFile("fixtures/qwen4-tfq-v2b-config.json"),
    }) |config| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
        const selected = (try paths(mem, io, dir, "release/bin/tensorfold-native", (Pins{}).config)).?;
        try std.testing.expectEqualStrings(want_json, selected.json);
        try std.testing.expectEqualStrings(want_jinja, selected.jinja);
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
        var why: Why = .{};
        try std.testing.expectError(error.Qwen4TokenizerDigest, loadAt(mem, io, dir, "release/bin/tensorfold-native", .{}, &why));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try std.testing.expect((try paths(mem, io, dir, "release/bin/tensorfold-native", (Pins{}).config)) == null);
    try tmp.dir.deleteFile(io, "tokenizer.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try std.testing.expect((try paths(mem, io, dir, "release/bin/tensorfold-native", (Pins{}).config)) == null);
    // Quantized 35B qwen4_moe configs (e.g. NVFP4, Block-FP8) still select the digest-checked bundle; 125B does not.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\"},\"text_config\":{\"vocab_size\":248320,\"hidden_size\":2048}}" });
    const quant_selected = (try paths(mem, io, dir, "release/bin/tensorfold-native", (Pins{}).config)).?;
    try std.testing.expectEqualStrings(want_json, quant_selected.json);
    try std.testing.expectEqualStrings(want_jinja, quant_selected.jinja);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"vocab_size\":248320,\"hidden_size\":2560}}" });
    try std.testing.expect((try paths(mem, io, dir, "release/bin/tensorfold-native", (Pins{}).config)) == null);
    // Official Qwen4-35B-A3B-FP8 ships pinned tokenizer-compat/ files beside its alternate tiktoken.model digest.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"vocab_size\":248320,\"hidden_size\":2048}}" });
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    var d_tc: [32]u8 = undefined;
    var d_alt: [32]u8 = undefined;
    var d_json: [32]u8 = undefined;
    var d_jinja: [32]u8 = undefined;
    Sha256.hash("tc", &d_tc, .{});
    Sha256.hash("fp8-ranks", &d_alt, .{});
    Sha256.hash("tok-json", &d_json, .{});
    Sha256.hash("tpl-jinja", &d_jinja, .{});
    const p_tc = std.fmt.bytesToHex(d_tc, .lower);
    const p_alt = std.fmt.bytesToHex(d_alt, .lower);
    const p_json = std.fmt.bytesToHex(d_json, .lower);
    const p_jinja = std.fmt.bytesToHex(d_jinja, .lower);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "tc" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = "fp8-ranks" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "tok-json" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/chat_template.jinja", .data = "tpl-jinja" });
    var why: Why = .{};
    const custom: Pins = .{ .tokenizer_config = &p_tc, .fp8_ranks = &p_alt, .tokenizer = &p_json, .template = &p_jinja };
    const bundle = (try loadAt(mem, io, dir, "release/bin/tensorfold-native", custom, &why)).?;
    try std.testing.expectEqualStrings("tok-json", bundle.json);
    try std.testing.expectEqualStrings("tpl-jinja", bundle.jinja);
    // Without tokenizer-compat/, the alternate FP8 ranks digest is not accepted.
    try tmp.dir.deleteFile(io, "tokenizer-compat/tokenizer.json");
    try std.testing.expectError(error.Qwen4TokenizerDigest, loadAt(mem, io, dir, "release/bin/tensorfold-native", custom, &why));
}
