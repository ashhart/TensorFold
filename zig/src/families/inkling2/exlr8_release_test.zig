//! Kindling AI's EXLR8 releases of Inkling 2 Mini: every non-expert tensor, the routing and the drafter refusal.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const names = @import("names.zig");
const unfold = @import("names_test.zig").unfold;
const release = @import("exlr8_release.zig");
const fixture = @import("exlr8_fixture.zig");
const a = t.allocator;

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(a, @import("config_test.zig").mini, &why);
}

test "Inkling 2 EXLR8: both releases' non-expert file is the ModelOpt Mini checkpoint less its experts, all in the BF16 map" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const c = try mini();
    const text = @embedFile("fixtures/exlr8_nonexperts_header.txt");
    const header = try unfold(mem, text, "inkling2-exlr8-nonexperts");
    try t.expectEqual(@as(usize, 1068), header.count());
    var r = try names.check(mem, &c, header, .nonexperts);
    try t.expect(r.clean());
    // 994 BF16 and 74 F32 tensors; the F32 ones are the attn_res queries and the cross-pass queries.
    var counts = [2]usize{ 0, 0 };
    for (header.values()) |e| counts[@intFromBool(e.dtype == .f32)] += 1;
    try t.expectEqual([2]usize{ 994, 74 }, counts);
    try t.expectEqualSlices(usize, &.{ 3, 2304 }, header.get("model.llm.attn_res.attn_queries.4").?.shape[0..2]);
    // The ModelOpt NVFP4 checkpoint's own header, less its 176 expert tensors, is the same names, dtypes and shapes.
    const modelopt = try unfold(mem, @embedFile("fixtures/mini_model_header.txt"), "inkling2-mini-model");
    var rest: usize = 0;
    for (modelopt.keys(), modelopt.values()) |name, e| {
        if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) continue;
        rest += 1;
        const got = header.get(name) orelse return error.TestUnexpectedResult;
        try t.expect(got.dtype == e.dtype and std.mem.eql(usize, got.shape[0..got.rank], e.shape[0..e.rank]));
    }
    try t.expectEqual(header.count(), rest);
    // mtp.safetensors: the releases' header digest is main's upstream MTP fixture's, which the draft map takes whole.
    const mtp_text = @embedFile("fixtures/mini_mtp_header.txt");
    var fields = std.mem.tokenizeScalar(u8, mtp_text[0..std.mem.indexOfScalar(u8, mtp_text, '\n').?], ' ');
    _ = fields.next();
    _ = fields.next();
    const digest = try std.fmt.allocPrint(mem, " mtp={s}\n", .{fields.next().?});
    try t.expect(std.mem.endsWith(u8, text[0 .. std.mem.indexOfScalar(u8, text, '\n').? + 1], digest));
    r = try names.check(mem, &c, try unfold(mem, mtp_text, "inkling2-mini-mtp"), .mtp);
    try t.expect(r.clean());
}

test "Inkling 2 EXLR8: a release folder is routed by its own files, never by its inherited ModelOpt quantization_config" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, try fixture.configText(mem), &why);
    try t.expectEqual(config.Quant.modelopt_nvfp4, c.quant);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c);
    try t.expectEqual(release.Route.exlr8, release.route(t.io, f.release, &c));
    try t.expectEqual(release.Route.modelopt_nvfp4, release.route(t.io, f.plain, &c));
    // Both files are needed: the non-expert file without a manifest is no release.
    try tmp.dir.deleteFile(t.io, "release/manifests/exlr8-manifest-bit325.json");
    try tmp.dir.deleteFile(t.io, "release/manifests/exlr8-manifest-k2.json");
    try t.expectEqual(release.Route.modelopt_nvfp4, release.route(t.io, f.release, &c));
    var exl3 = c;
    exl3.quant = .exl3_mini_v1;
    try t.expectEqual(release.Route.exl3_mini_v1, release.route(t.io, f.plain, &exl3));
}

test "Inkling 2 EXLR8: the ModelOpt NVFP4 and EXL3 folders' file names, as main knows them, meet no new route or refusal" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const c = try mini();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // ModelOpt: shards under the weight index and mtp.safetensors; EXL3: the markers its opener looks for.
    const modelopt = [_][]const u8{ "config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "mtp.safetensors" };
    const exl3 = [_][]const u8{ "config.json", "checkpoint.json", "exl3-layer-00.safetensors", "dense-00001.safetensors", "mtp.safetensors" };
    for ([_][]const []const u8{ &modelopt, &exl3 }, [_][]const u8{ "modelopt", "exl3" }) |files, sub| {
        try tmp.dir.createDirPath(t.io, sub);
        for (files) |n| try fixture.write(tmp, try std.fmt.allocPrint(mem, "{s}/{s}", .{ sub, n }), "{}");
        const dir = try std.fmt.allocPrint(mem, "{s}/{s}", .{ try tmp.dir.realPathFileAlloc(t.io, ".", mem), sub });
        try t.expect(!release.is(t.io, dir));
        try t.expectEqual(release.Route.modelopt_nvfp4, release.route(t.io, dir, &c));
        try t.expectEqual(@as(?[]const u8, null), release.drafterRefusal(t.io, dir));
    }
}

test "Inkling 2 EXLR8: --drafter on dflash2-melded.safetensors is refused by name; the release's MTP folder is not" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "melded");
    try tmp.dir.createDirPath(t.io, "release");
    try fixture.write(tmp, "melded/dflash2-melded.safetensors", "");
    try fixture.write(tmp, "release/dflash2-melded.safetensors", "");
    try fixture.write(tmp, "release/mtp.safetensors", "");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    const want = "--drafter dflash2-melded.safetensors: the release's Q4_0 DFlash2 drafter is not read by this build; serve without --drafter";
    for ([_][]const u8{ "release/dflash2-melded.safetensors", "melded", "melded/dflash2-melded.safetensors" }) |p| {
        try t.expectEqualStrings(want, release.drafterRefusal(t.io, try std.fmt.allocPrint(mem, "{s}/{s}", .{ root, p })) orelse return error.TestUnexpectedResult);
    }
    try t.expectEqual(@as(?[]const u8, null), release.drafterRefusal(t.io, try std.fmt.allocPrint(mem, "{s}/release", .{root})));
    try t.expectEqual(@as(?[]const u8, null), release.drafterRefusal(t.io, root));
}
