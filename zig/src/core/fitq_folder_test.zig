//! FITQ folder discovery, `meta.source_files` checks, and standalone `drafter.fitq` pairing refusal tests.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const fitq = @import("fitq.zig");
const folder = @import("fitq_folder.zig");
const fixture = @import("fitq_fixture.zig");

const model_cfg = "{\"model_type\":\"test_model\",\"hidden_size\":32}";
const changed_cfg = "{\"model_type\":\"test_model\",\"hidden_size\":64}";
const tokenizer_body = "{\"version\":\"1.0\"}";

fn shaHex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    Sha256.hash(data, &d, .{});
    var out: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&out, "{x}", .{&d}) catch unreachable;
    return out;
}

fn setMeta(f: *fixture.Fixture, key: []const u8, text: []const u8) !void {
    for (f.meta.items) |*m| if (std.mem.eql(u8, m.key, key)) {
        m.text = text;
        return;
    };
    try f.meta.append(f.a, .{ .key = key, .text = text });
}

fn modelFixture(a: std.mem.Allocator, cfg_text: []const u8, with_source_files: bool) !fixture.Fixture {
    var f = try fixture.standard(a);
    const cfg_hex = shaHex(cfg_text);
    const tok_hex = shaHex(tokenizer_body);
    try setMeta(&f, "model", try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"test_model\"}}", .{cfg_hex}));
    try setMeta(&f, "code", "{\"name\":\"t4\"}");
    if (with_source_files) {
        try setMeta(&f, "source_files", try std.fmt.allocPrint(
            a,
            "{{\"config.json\":{{\"bytes\":{d},\"sha256\":\"{s}\"}},\"tokenizer.json\":{{\"bytes\":{d},\"sha256\":\"{s}\"}}}}",
            .{ cfg_text.len, cfg_hex, tokenizer_body.len, tok_hex },
        ));
    }
    return f;
}

fn drafterFixture(a: std.mem.Allocator, target_type: []const u8, cfg_hex: []const u8, weights_hex: ?[]const u8) !fixture.Fixture {
    var f = try fixture.standard(a);
    for (f.meta.items, 0..) |m, i| if (std.mem.eql(u8, m.key, "model")) {
        _ = f.meta.orderedRemove(i);
        break;
    };
    const target_json = if (weights_hex) |w|
        try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"{s}\",\"weights_sha256\":\"{s}\"}}", .{ cfg_hex, target_type, w })
    else
        try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"{s}\"}}", .{ cfg_hex, target_type });
    try setMeta(&f, "drafter", try std.fmt.allocPrint(
        a,
        "{{\"linear\":\"plain8\",\"source\":{{\"prefix\":\"draft.\"}},\"target\":{s}}}",
        .{target_json},
    ));
    return f;
}

fn writeModelDir(a: std.mem.Allocator, io: std.Io, tmp: std.testing.TmpDir, sub: []const u8, with_sf: bool) !struct { dir: []const u8, weights_hex: [64]u8 } {
    try tmp.dir.createDirPath(io, sub);
    var d = try tmp.dir.openDir(io, sub, .{});
    defer d.close(io);
    var f = try modelFixture(a, model_cfg, with_sf);
    const bytes = try f.image(.{});
    try d.writeFile(io, .{ .sub_path = "model.fitq", .data = bytes });
    try d.writeFile(io, .{ .sub_path = "config.json", .data = model_cfg });
    try d.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer_body });
    try d.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "{{ messages }}" });
    const dir = try d.realPathFileAlloc(io, ".", a);
    var hdr = try fitq.Header.read(std.testing.allocator, io, try std.fs.path.join(a, &.{ dir, "model.fitq" }), null);
    defer hdr.deinit();
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{&hdr.weights_sha256}) catch unreachable;
    return .{ .dir = dir, .weights_hex = whex };
}

test "FITQ folder: valid model folder discovers metadata, verifies source_files, and passes full mode" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const built = try writeModelDir(a, io, tmp, "ok", true);

    var why: fitq.Why = .{};
    var info = (try folder.detectModel(std.testing.allocator, io, built.dir, .{ .why = &why })).?;
    defer info.deinit();
    try std.testing.expectEqualStrings("test_model", info.model_type);
    try std.testing.expectEqualStrings("t4", info.default_code.?);
    try std.testing.expectEqualStrings("1.0", info.snapshot.?);
    try std.testing.expectEqual(@as(usize, 2), info.source_files_verified);
    try std.testing.expect(info.has_chat_template);
    try std.testing.expectEqual(@as(usize, 13), info.record_count);

    var full = (try folder.detectModel(std.testing.allocator, io, built.dir, .{ .mode = .full, .why = &why })).?;
    defer full.deinit();
    try std.testing.expectEqualSlices(u8, &info.weights_sha256, &full.weights_sha256);
    try std.testing.expectEqualSlices(u8, &info.config_sha256, &full.config_sha256);
}

test "FITQ folder: non-FITQ folders return null untouched" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "st");
    try tmp.dir.writeFile(io, .{ .sub_path = "st/config.json", .data = model_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "st/model.safetensors", .data = "safetensors" });
    try tmp.dir.createDirPath(io, "empty");

    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var why: fitq.Why = .{};
    try std.testing.expect((try folder.detectModel(std.testing.allocator, io, try std.fs.path.join(a, &.{ root, "st" }), .{ .why = &why })) == null);
    try std.testing.expect((try folder.detectModel(std.testing.allocator, io, try std.fs.path.join(a, &.{ root, "empty" }), .{ .why = &why })) == null);
    try std.testing.expect((try folder.detectModel(std.testing.allocator, io, try std.fs.path.join(a, &.{ root, "missing" }), .{ .why = &why })) == null);
    try std.testing.expectEqualStrings("", why.text());
}

test "FITQ folder: refuses corrupt model.fitq, missing config/tokenizer, ambiguous dual-format, and tampered source_files" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var why: fitq.Why = .{};

    // Planted control 1: corrupt model.fitq magic
    const bad_magic = try writeModelDir(a, io, tmp, "bad_magic", false);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_magic/model.fitq", .data = "NOPE0000000000000000" });
    try std.testing.expectError(error.BadMagic, folder.detectModel(std.testing.allocator, io, bad_magic.dir, .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "magic") != null);

    // Planted control 2: corrupt payload byte caught in full mode
    const bad_pay = try writeModelDir(a, io, tmp, "bad_pay", false);
    var bad_f = try modelFixture(a, model_cfg, false);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_pay/model.fitq", .data = try bad_f.image(.{ .flip = .{ "m.t3", "streams", 5 } }) });
    try std.testing.expectError(error.TensorHashMismatch, folder.detectModel(std.testing.allocator, io, bad_pay.dir, .{ .mode = .full, .why = &why }));

    // Planted control 3: missing config.json
    const no_cfg = try writeModelDir(a, io, tmp, "no_cfg", false);
    try tmp.dir.deleteFile(io, "no_cfg/config.json");
    try std.testing.expectError(error.MissingConfig, folder.detectModel(std.testing.allocator, io, no_cfg.dir, .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "config.json") != null);

    // Planted control 4: missing tokenizer
    const no_tok = try writeModelDir(a, io, tmp, "no_tok", false);
    try tmp.dir.deleteFile(io, "no_tok/tokenizer.json");
    try std.testing.expectError(error.MissingTokenizer, folder.detectModel(std.testing.allocator, io, no_tok.dir, .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "tokenizer") != null);

    // Planted control 5: ambiguous dual-format folder (model.fitq + model.safetensors, index, gguf, extra .fitq)
    for ([_][]const u8{ "model.safetensors", "model.safetensors.index.json", "weights.gguf", "extra.fitq" }, 0..) |extra, idx| {
        const sub = try std.fmt.allocPrint(a, "ambig_{d}", .{idx});
        const built = try writeModelDir(a, io, tmp, sub, false);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ sub, extra }), .data = "x" });
        try std.testing.expectError(error.AmbiguousFolder, folder.detectModel(std.testing.allocator, io, built.dir, .{ .why = &why }));
        try std.testing.expect(std.mem.indexOf(u8, why.text(), extra) != null);
    }

    // Planted control 6: tampered sibling file covered by meta.source_files
    const bad_sf = try writeModelDir(a, io, tmp, "bad_sf", true);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_sf/tokenizer.json", .data = "{\"version\":\"9.9\"}" });
    try std.testing.expectError(error.SourceFileMismatch, folder.detectModel(std.testing.allocator, io, bad_sf.dir, .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "tokenizer.json") != null);

    // Planted control 7: partial model refused unless allow_partial=true
    const partial = try writeModelDir(a, io, tmp, "partial", false);
    var pf = try modelFixture(a, model_cfg, false);
    try setMeta(&pf, "partial", "{\"layers\":[0]}");
    try tmp.dir.writeFile(io, .{ .sub_path = "partial/model.fitq", .data = try pf.image(.{}) });
    try std.testing.expectError(error.PartialModel, folder.detectModel(std.testing.allocator, io, partial.dir, .{ .why = &why }));
    var ok_partial = (try folder.detectModel(std.testing.allocator, io, partial.dir, .{ .allow_partial = true, .why = &why })).?;
    ok_partial.deinit();

    // Planted control 8: drafter file masquerading as model.fitq refused
    const as_model = try writeModelDir(a, io, tmp, "as_model", false);
    var df = try drafterFixture(a, "test_model", &shaHex(model_cfg), null);
    try tmp.dir.writeFile(io, .{ .sub_path = "as_model/model.fitq", .data = try df.image(.{}) });
    try std.testing.expectError(error.DrafterNotModel, folder.detectModel(std.testing.allocator, io, as_model.dir, .{ .why = &why }));
}

test "FITQ folder: meta.source_files refuses path traversal, .fitq entries, and malformed objects" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const h = shaHex("abc");
    const bad_sfs = [_][]const u8{
        "[]",
        try std.fmt.allocPrint(a, "{{\"../escape\":{{\"bytes\":3,\"sha256\":\"{s}\"}}}}", .{h}),
        try std.fmt.allocPrint(a, "{{\"model.fitq\":{{\"bytes\":3,\"sha256\":\"{s}\"}}}}", .{h}),
        "{\"config.json\":{\"bytes\":3,\"sha256\":\"ABCDEF\"}}",
        "{\"config.json\":{\"bytes\":3}}",
    };
    for (bad_sfs, 0..) |sf_json, idx| {
        const sub = try std.fmt.allocPrint(a, "badsf_{d}", .{idx});
        const built = try writeModelDir(a, io, tmp, sub, false);
        var f = try modelFixture(a, model_cfg, false);
        try setMeta(&f, "source_files", sf_json);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/model.fitq", .{sub}), .data = try f.image(.{}) });
        var why: fitq.Why = .{};
        try std.testing.expectError(error.BadSourceFiles, folder.detectModel(std.testing.allocator, io, built.dir, .{ .why = &why }));
        try std.testing.expect(std.mem.indexOf(u8, why.text(), "meta.source_files") != null);
    }
}

test "FITQ drafter: pairs pinned, generic, and bundled drafters and refuses corrupt or mismatched ones" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const built = try writeModelDir(a, io, tmp, "target", true);
    var target = (try folder.detectModel(std.testing.allocator, io, built.dir, .{})).?;
    defer target.deinit();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const cfg_hex = shaHex(model_cfg);
    var why: fitq.Why = .{};

    // Unbundled target returns null cleanly
    try std.testing.expect((try folder.discoverDrafter(std.testing.allocator, io, &target, null, .{ .why = &why })) == null);

    // Pinned standalone drafter file passes both header and full modes
    var pinned_f = try drafterFixture(a, "test_model", &cfg_hex, &built.weights_hex);
    try tmp.dir.writeFile(io, .{ .sub_path = "pinned.fitq", .data = try pinned_f.image(.{}) });
    const pinned_path = try std.fs.path.join(a, &.{ root, "pinned.fitq" });
    var pinned = (try folder.discoverDrafter(std.testing.allocator, io, &target, pinned_path, .{ .mode = .full, .why = &why })).?;
    defer pinned.deinit();
    try std.testing.expectEqual(folder.PairingKind.pinned, pinned.pairing);
    try std.testing.expect(!pinned.bundled);
    try std.testing.expectEqualStrings("plain8", pinned.info.linear.?);
    try std.testing.expectEqualStrings("draft.", pinned.info.source_prefix.?);

    // Generic standalone drafter directory with drafter.fitq passes
    try tmp.dir.createDirPath(io, "generic_dir");
    var generic_f = try drafterFixture(a, "test_model", &cfg_hex, null);
    try tmp.dir.writeFile(io, .{ .sub_path = "generic_dir/drafter.fitq", .data = try generic_f.image(.{}) });
    var generic = (try folder.discoverDrafter(std.testing.allocator, io, &target, try std.fs.path.join(a, &.{ root, "generic_dir" }), .{ .why = &why })).?;
    defer generic.deinit();
    try std.testing.expectEqual(folder.PairingKind.generic, generic.pairing);
    try std.testing.expect(!generic.bundled);

    // Bundled sibling drafter.fitq beside model.fitq auto-discovers and pairs
    try tmp.dir.writeFile(io, .{ .sub_path = "target/drafter.fitq", .data = try pinned_f.image(.{}) });
    var bundled = (try folder.discoverDrafter(std.testing.allocator, io, &target, null, .{ .why = &why })).?;
    defer bundled.deinit();
    try std.testing.expect(bundled.bundled);
    try std.testing.expectEqual(folder.PairingKind.pinned, bundled.pairing);

    // Planted control: both drafter.fitq and drafter/drafter.fitq is ambiguous
    try tmp.dir.createDirPath(io, "target/drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "target/drafter/drafter.fitq", .data = try pinned_f.image(.{}) });
    try std.testing.expectError(error.DrafterAmbiguous, folder.discoverDrafter(std.testing.allocator, io, &target, null, .{ .why = &why }));
    try tmp.dir.deleteTree(io, "target/drafter");
    try tmp.dir.deleteFile(io, "target/drafter.fitq");

    // Planted control: mismatched weights_sha256 refused
    const wrong_w: [64]u8 = @splat('0');
    var bad_w = try drafterFixture(a, "test_model", &cfg_hex, &wrong_w);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_w.fitq", .data = try bad_w.image(.{}) });
    try std.testing.expectError(error.DrafterTargetMismatch, folder.discoverDrafter(std.testing.allocator, io, &target, try std.fs.path.join(a, &.{ root, "bad_w.fitq" }), .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "weights_sha256") != null);

    // Planted control: mismatched config_sha256 refused
    var bad_c = try drafterFixture(a, "test_model", &shaHex(changed_cfg), null);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_c.fitq", .data = try bad_c.image(.{}) });
    try std.testing.expectError(error.DrafterTargetMismatch, folder.discoverDrafter(std.testing.allocator, io, &target, try std.fs.path.join(a, &.{ root, "bad_c.fitq" }), .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "config_sha256") != null);

    // Planted control: mismatched model_type refused
    var bad_t = try drafterFixture(a, "other_model", &cfg_hex, null);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_t.fitq", .data = try bad_t.image(.{}) });
    try std.testing.expectError(error.DrafterTargetMismatch, folder.discoverDrafter(std.testing.allocator, io, &target, try std.fs.path.join(a, &.{ root, "bad_t.fitq" }), .{ .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "model_type") != null);

    // Planted control: corrupt drafter container refused
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt.fitq", .data = try pinned_f.image(.{ .flip = .{ "m.t3", "streams", 3 } }) });
    try std.testing.expectError(error.TensorHashMismatch, folder.discoverDrafter(std.testing.allocator, io, &target, try std.fs.path.join(a, &.{ root, "corrupt.fitq" }), .{ .mode = .full, .why = &why }));

    // Planted control: regular model.fitq (no meta.drafter) passed as --drafter refused
    try std.testing.expectError(error.NotDrafter, folder.discoverDrafter(std.testing.allocator, io, &target, target.weights_path, .{ .why = &why }));

    // Planted control: ambiguous drafter folder (two *.fitq files without drafter.fitq, or mixed safetensors)
    try tmp.dir.createDirPath(io, "two_fitq");
    try tmp.dir.writeFile(io, .{ .sub_path = "two_fitq/a.fitq", .data = try generic_f.image(.{}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "two_fitq/b.fitq", .data = try generic_f.image(.{}) });
    try std.testing.expectError(error.DrafterAmbiguous, folder.resolveDrafterPath(std.testing.allocator, io, try std.fs.path.join(a, &.{ root, "two_fitq" }), &why));

    try tmp.dir.createDirPath(io, "mixed_drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed_drafter/drafter.fitq", .data = try generic_f.image(.{}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed_drafter/model.safetensors", .data = "st" });
    try std.testing.expectError(error.DrafterAmbiguous, folder.resolveDrafterPath(std.testing.allocator, io, try std.fs.path.join(a, &.{ root, "mixed_drafter" }), &why));
}

test "FITQ drafter: golden fixture drafter.fitq passes container and metadata inspection" {
    const io = std.testing.io;
    var why: fitq.Why = .{};
    var info = try folder.inspectDrafter(std.testing.allocator, io, "zig/tests/fixtures/fitq_golden/drafter.fitq", .{ .mode = .full, .why = &why });
    defer info.deinit();
    try std.testing.expectEqualStrings("golden", info.target_model_type);
    try std.testing.expectEqualStrings("plain8", info.linear.?);
    try std.testing.expectEqualStrings("mtp_drafter.", info.source_prefix.?);
    try std.testing.expect(info.target_weights_sha256 == null);
}

fn inspectGrowthDrafter(allocator: std.mem.Allocator, path: []const u8, model_type: []const u8, prefix: []const u8) !void {
    var info = try folder.inspectDrafter(allocator, std.testing.io, path, .{});
    defer info.deinit();
    try std.testing.expectEqualStrings(model_type, info.target_model_type);
    try std.testing.expectEqualStrings(prefix, info.source_prefix.?);
    try std.testing.expectEqualStrings(path, info.path);
}

test "FITQ drafter: returned arena owns metadata after growth and cleans up allocation failures" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const model_type = try a.alloc(u8, 4096);
    @memset(model_type, 'm');
    const prefix = try a.alloc(u8, 512);
    @memset(prefix, 'p');
    const hash = shaHex(model_cfg);
    var f = try drafterFixture(a, model_type, &hash, null);
    try setMeta(&f, "drafter", try std.fmt.allocPrint(a, "{{\"linear\":\"plain8\",\"source\":{{\"prefix\":\"{s}\"}},\"target\":{{\"config_sha256\":\"{s}\",\"model_type\":\"{s}\"}}}}", .{ prefix, hash, model_type }));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "growth.fitq", .data = try f.image(.{}) });
    const path = try tmp.dir.realPathFileAlloc(t.io, "growth.fitq", a);
    try t.checkAllAllocationFailures(t.allocator, inspectGrowthDrafter, .{ path, model_type, prefix });
}

test "FITQ 1.0 folder: an annotation cannot substitute for the recorded config" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const original =
        \\{
        \\  "model_type": "test_model"
        \\}
    ;
    const annotated =
        \\{"model_type":"test_model","quantization_config":{"manifest":"fitq_manifest.json","quant_method":"fitq"}}
    ;
    var f = try modelFixture(arena.allocator(), original, false);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.fitq", .data = try f.image(.{}) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = annotated });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tokenizer_body });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    var why: fitq.Why = .{};
    try t.expectError(error.SourceFileMismatch, folder.detectModel(t.allocator, t.io, dir, .{ .why = &why }));
}

pub fn unpinnedConfig(writeSynthV2: anytype) !void {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const original =
        \\{
        \\  "label": "caf\u00e9",
        \\  "model_type": "test_v2",
        \\  "text_config": {
        \\    "eps": 1e-06
        \\  }
        \\}
    ;
    const annotated =
        \\{"label":"café","model_type":"test_v2","quantization_config":{"manifest":"fitq_manifest.json","quant_method":"fitq"},"text_config":{"eps":1e-06}}
    ;
    var why: fitq.Why = .{};
    const changed = try std.mem.replaceOwned(u8, arena.allocator(), annotated, "1e-06", "2e-06");
    const open: [256]u8 = @splat('[');
    const close: [256]u8 = @splat(']');
    const deep = try std.mem.replaceOwned(u8, arena.allocator(), annotated, "1e-06", open ++ "0" ++ close);
    inline for (.{ "legacy", "transformers" }, .{ original, original ++ "\n" }) |sub, source| {
        const built = try writeSynthV2(arena.allocator(), t.io, tmp, sub, .{ .source_config = source, .pin_config = false });
        const path = sub ++ "/config.json";
        try tmp.dir.writeFile(t.io, .{ .sub_path = path, .data = annotated });
        var info = (try folder.detectModel(t.allocator, t.io, built.dir, .{ .why = &why })).?;
        defer info.deinit();
        try t.expectEqualStrings(&shaHex(source), &std.fmt.bytesToHex(info.config_sha256, .lower));
        try t.expectEqual(0, info.source_files_verified);

        for ([_][]const u8{ changed, deep }) |invalid| {
            try tmp.dir.writeFile(t.io, .{ .sub_path = path, .data = invalid });
            try t.expectError(error.SourceFileMismatch, folder.detectModel(t.allocator, t.io, built.dir, .{ .why = &why }));
        }
        try tmp.dir.writeFile(t.io, .{ .sub_path = path, .data = source });
        try t.expectError(error.BadQuantConfig, folder.detectModel(t.allocator, t.io, built.dir, .{ .why = &why }));
    }

    const extra = try writeSynthV2(arena.allocator(), t.io, tmp, "extra", .{ .source_config = original ++ "\n\n", .pin_config = false });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "extra/config.json", .data = annotated });
    try t.expectError(error.SourceFileMismatch, folder.detectModel(t.allocator, t.io, extra.dir, .{ .why = &why }));

    const pinned = try writeSynthV2(arena.allocator(), t.io, tmp, "pinned", .{ .source_config = original });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pinned/config.json", .data = annotated });
    for ([_]bool{ true, false }) |check|
        try t.expectError(error.SourceFileMismatch, folder.detectModel(t.allocator, t.io, pinned.dir, .{ .check_source_files = check, .why = &why }));

    const raw = try writeSynthV2(arena.allocator(), t.io, tmp, "raw", .{ .source_config = annotated, .pin_config = false });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "raw/config.json", .data = annotated });
    var direct = (try folder.detectModel(t.allocator, t.io, raw.dir, .{ .why = &why })).?;
    defer direct.deinit();
    try t.expectEqualStrings(&shaHex(annotated), &std.fmt.bytesToHex(direct.config_sha256, .lower));
}
