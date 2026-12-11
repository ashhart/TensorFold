//! Server-level FITQ model folder validation and standalone `drafter.fitq` selection and refusal tests.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const core = @import("core");
const fitq = core.fitq;
const drafter = @import("drafter.zig");
const t = std.testing;

const model_cfg = "{\"model_type\":\"qwen4_exp\",\"hidden_size\":32}";
const tokenizer_body = "{\"version\":\"1.0\"}";

fn shaHex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    Sha256.hash(data, &d, .{});
    var out: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&out, "{x}", .{&d}) catch unreachable;
    return out;
}

fn setMeta(f: *fitq.fixture.Fixture, key: []const u8, text: []const u8) !void {
    for (f.meta.items) |*m| if (std.mem.eql(u8, m.key, key)) {
        m.text = text;
        return;
    };
    try f.meta.append(f.a, .{ .key = key, .text = text });
}

fn writeFitqModel(a: std.mem.Allocator, io: std.Io, tmp: std.testing.TmpDir, sub: []const u8) !struct { dir: []const u8, weights_hex: [64]u8 } {
    try tmp.dir.createDirPath(io, sub);
    var d = try tmp.dir.openDir(io, sub, .{});
    defer d.close(io);
    var f = try fitq.fixture.standard(a);
    const cfg_hex = shaHex(model_cfg);
    try setMeta(&f, "model", try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"qwen4_exp\"}}", .{cfg_hex}));
    try setMeta(&f, "code", "{\"name\":\"t4\"}");
    try d.writeFile(io, .{ .sub_path = "model.fitq", .data = try f.image(.{}) });
    try d.writeFile(io, .{ .sub_path = "config.json", .data = model_cfg });
    try d.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer_body });
    const dir = try d.realPathFileAlloc(io, ".", a);
    var hdr = try fitq.Header.read(t.allocator, io, try std.fs.path.join(a, &.{ dir, "model.fitq" }), null);
    defer hdr.deinit();
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{&hdr.weights_sha256}) catch unreachable;
    return .{ .dir = dir, .weights_hex = whex };
}

fn drafterImage(a: std.mem.Allocator, target_type: []const u8, cfg_hex: []const u8, weights_hex: ?[]const u8) ![]u8 {
    var f = try fitq.fixture.standard(a);
    for (f.meta.items, 0..) |m, i| if (std.mem.eql(u8, m.key, "model")) {
        _ = f.meta.orderedRemove(i);
        break;
    };
    const tgt = if (weights_hex) |w|
        try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"{s}\",\"weights_sha256\":\"{s}\"}}", .{ cfg_hex, target_type, w })
    else
        try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"{s}\"}}", .{ cfg_hex, target_type });
    try setMeta(&f, "drafter", try std.fmt.allocPrint(a, "{{\"linear\":\"plain8\",\"target\":{s}}}", .{tgt}));
    return f.image(.{});
}

test "serve drafter: FITQ model folder validation accepts valid folders, skips non-FITQ, and refuses bad folders" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";

    // Non-FITQ folder passes untouched
    try tmp.dir.createDirPath(io, "st");
    try tmp.dir.writeFile(io, .{ .sub_path = "st/config.json", .data = model_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "st/model.safetensors", .data = "weights" });
    try t.expect(try drafter.validateFitqModel(a, io, try std.fs.path.join(a, &.{ root, "st" }), &problem));
    try t.expectEqualStrings("", problem);

    // Valid FITQ folder passes
    const ok = try writeFitqModel(a, io, tmp, "ok");
    try t.expect(try drafter.validateFitqModel(a, io, ok.dir, &problem));
    try t.expectEqualStrings("", problem);

    // Planted control: corrupt model.fitq refused
    const bad = try writeFitqModel(a, io, tmp, "bad_magic");
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_magic/model.fitq", .data = "BAD!0000000000000000" });
    try t.expect(!try drafter.validateFitqModel(a, io, bad.dir, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "magic") != null);

    // Planted control: missing config.json refused
    problem = "";
    const no_cfg = try writeFitqModel(a, io, tmp, "no_cfg");
    try tmp.dir.deleteFile(io, "no_cfg/config.json");
    try t.expect(!try drafter.validateFitqModel(a, io, no_cfg.dir, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "config.json") != null);

    // Planted control: ambiguous dual-format folder refused
    problem = "";
    const ambig = try writeFitqModel(a, io, tmp, "ambig");
    try tmp.dir.writeFile(io, .{ .sub_path = "ambig/model.safetensors", .data = "st" });
    try t.expect(!try drafter.validateFitqModel(a, io, ambig.dir, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "model.safetensors") != null);
}

test "serve drafter: FITQ drafter pairs direct file, folder, and bundled sibling and refuses mismatches" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var env: std.process.Environ.Map = .init(a);
    const built = try writeFitqModel(a, io, tmp, "model");
    const cfg_hex = shaHex(model_cfg);
    var problem: []const u8 = "";

    // Direct .fitq drafter file pairs cleanly
    const pinned_bytes = try drafterImage(a, "qwen4_exp", &cfg_hex, &built.weights_hex);
    try tmp.dir.writeFile(io, .{ .sub_path = "pinned.fitq", .data = pinned_bytes });
    const pinned_path = try std.fs.path.join(a, &.{ root, "pinned.fitq" });
    const sel_file = (try drafter.select(a, io, &env, built.dir, pinned_path, false, "cuda", &problem)).?;
    try t.expect(!sel_file.automatic);
    try t.expectEqualStrings(pinned_path, sel_file.dir.?);
    try t.expectEqualStrings("", problem);

    // Drafter directory containing drafter.fitq resolves to drafter.fitq
    try tmp.dir.createDirPath(io, "ddir");
    try tmp.dir.writeFile(io, .{ .sub_path = "ddir/drafter.fitq", .data = try drafterImage(a, "qwen4_exp", &cfg_hex, null) });
    const ddir = try std.fs.path.join(a, &.{ root, "ddir" });
    const sel_dir = (try drafter.select(a, io, &env, built.dir, ddir, false, "cuda", &problem)).?;
    try t.expect(!sel_dir.automatic);
    try t.expectEqualStrings(try std.fs.path.join(a, &.{ ddir, "drafter.fitq" }), sel_dir.dir.?);

    // Bundled sibling drafter.fitq auto-discovers and respects --drafter none and --no-drafts
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter.fitq", .data = pinned_bytes });
    const auto = (try drafter.select(a, io, &env, built.dir, null, false, "cuda", &problem)).?;
    try t.expect(auto.automatic);
    try t.expectEqualStrings(try std.fs.path.join(a, &.{ built.dir, "drafter.fitq" }), auto.dir.?);
    try t.expect((try drafter.select(a, io, &env, built.dir, "none", false, "cuda", &problem)).?.dir == null);
    try t.expect((try drafter.select(a, io, &env, built.dir, null, true, "cuda", &problem)).?.dir == null);

    // Planted control: mismatched bundled drafter.fitq refuses hard (never silent fallback)
    const wrong_w: [64]u8 = @splat('0');
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter.fitq", .data = try drafterImage(a, "qwen4_exp", &cfg_hex, &wrong_w) });
    try t.expect((try drafter.select(a, io, &env, built.dir, null, false, "cuda", &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "weights_sha256") != null);
    try tmp.dir.deleteFile(io, "model/drafter.fitq");

    // Planted control: corrupt explicit drafter.fitq refuses hard
    problem = "";
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt.fitq", .data = "NOPE0000000000000000" });
    try t.expect((try drafter.select(a, io, &env, built.dir, try std.fs.path.join(a, &.{ root, "corrupt.fitq" }), false, "cuda", &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "magic") != null);

    // Planted control: FITQ drafter against non-FITQ target refuses hard
    problem = "";
    try tmp.dir.createDirPath(io, "st_target");
    try tmp.dir.writeFile(io, .{ .sub_path = "st_target/config.json", .data = model_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "st_target/model.safetensors", .data = "st" });
    try t.expect((try drafter.select(a, io, &env, try std.fs.path.join(a, &.{ root, "st_target" }), pinned_path, false, "cuda", &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "model.fitq") != null);
}
