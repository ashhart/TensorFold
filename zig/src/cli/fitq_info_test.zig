//! CLI `info` tests for FITQ model folder format reporting, bundled drafter display, and refusals.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const core = @import("core");
const fitq = core.fitq;
const info = @import("info.zig");

const cfg_body = "{\"model_type\":\"qwen4_exp\",\"max_position_embeddings\":65536}";
const tok_body = "{\"version\":\"1.0\"}";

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

test "info prints family: FITQ model folder and drafter discovery and refusals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    // Valid FITQ model folder with bundled drafter.fitq
    try tmp.dir.createDirPath(io, "q4");
    const dir = try std.fs.path.join(a, &.{ root, "q4" });
    const cfg_hex = shaHex(cfg_body);
    var mf = try fitq.fixture.standard(a);
    try setMeta(&mf, "model", try std.fmt.allocPrint(a, "{{\"config_sha256\":\"{s}\",\"model_type\":\"qwen4_exp\"}}", .{cfg_hex}));
    try setMeta(&mf, "code", "{\"name\":\"t4\"}");
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/model.fitq", .data = try mf.image(.{}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/config.json", .data = cfg_body });
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/tokenizer.json", .data = tok_body });

    var hdr = try fitq.Header.read(std.testing.allocator, io, try std.fs.path.join(a, &.{ dir, "model.fitq" }), null);
    defer hdr.deinit();
    var whex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&whex, "{x}", .{&hdr.weights_sha256}) catch unreachable;

    var df = try fitq.fixture.standard(a);
    for (df.meta.items, 0..) |m, i| if (std.mem.eql(u8, m.key, "model")) {
        _ = df.meta.orderedRemove(i);
        break;
    };
    try setMeta(&df, "drafter", try std.fmt.allocPrint(
        a,
        "{{\"linear\":\"plain8\",\"target\":{{\"config_sha256\":\"{s}\",\"model_type\":\"qwen4_exp\",\"weights_sha256\":\"{s}\"}}}}",
        .{ cfg_hex, whex },
    ));
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/drafter.fitq", .data = try df.image(.{}) });

    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "family: Qwen3.8 Flash Next (qwen4_exp)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "format: FITQ (t4)") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "drafter: FITQ (plain8, pinned)") != null);

    // Planted control: ambiguous dual-format folder refused by info with nonzero exit
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/model.safetensors", .data = "st" });
    var bad_out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &bad_out.writer, null, null, dir));
    try std.testing.expect(std.mem.indexOf(u8, bad_out.written(), "model.safetensors") != null);
}
