//! Kindling AI's EXLR8 manifests of Inkling 2 Mini: all eight parse, the variant choice, and named refusals.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const manifest = @import("exlr8_manifest.zig");
const fixture = @import("exlr8_fixture.zig");
const a = t.allocator;

fn mini() !config.Config {
    var why: config.Why = .{};
    return config.parse(a, @import("config_test.zig").mini, &why);
}

/// One compact fixture line as the manifest JSON it stands for, with its declared summaries.
fn expand(mem: std.mem.Allocator, line: []const u8) !struct { file: []const u8, json: []const u8, digits: []const u8 } {
    var f = std.mem.tokenizeScalar(u8, line, ' ');
    const file = f.next().?;
    const name = f.next().?;
    const set_id = f.next().?;
    const avg = f.next().?;
    const core = f.next().?;
    const coda = f.next().?;
    var counts = std.mem.tokenizeScalar(u8, f.next().?, ',');
    const extra = try std.fmt.allocPrint(mem, ",\"set_id\":\"{s}\",\"avg_routed_bpw\":{s},\"loop_core_bpw\":{s},\"prelude_coda_bpw\":{s},\"counts\":{{\"k2\":{s},\"k3\":{s},\"k4\":{s}}}", .{ set_id, avg, core, coda, counts.next().?, counts.next().?, counts.next().? });
    const digits = f.next().?;
    return .{ .file = file, .json = try fixture.manifest(mem, name, extra, 128, 9, digits), .digits = digits };
}

test "Inkling 2 EXLR8: every manifest of both releases parses for Mini's geometry; widths, not summaries, are authoritative" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const c = try mini();
    var lines = std.mem.tokenizeScalar(u8, @embedFile("fixtures/exlr8_manifests.txt"), '\n');
    var n: usize = 0;
    while (lines.next()) |line| : (n += 1) {
        const x = try expand(mem, line);
        var why: config.Why = .{};
        var m = try manifest.parseManifest(a, x.json, &c.text, x.file, &why);
        defer m.deinit();
        try t.expect(m.layers == 24 and m.experts == 128 and m.units == 9);
        for (x.digits, 0..) |d, i| for ([_]usize{ 0, 1, 2 }) |p| for (0..9) |u| {
            try t.expectEqual(2 * (d - '0'), m.at(i / 128, i % 128, p, u));
        };
        const core = m.bpw(6, 18);
        const outer = (m.bpw(0, 6) + m.bpw(18, 24)) / 2;
        try t.expectApproxEqAbs(m.declared[0].?, m.bpw(0, 24), 1e-9);
        if (std.mem.eql(u8, x.file, "bit225/bit225")) {
            // The bit225 release's own allocation: its manifest's loop_core and prelude_coda copy the other release's.
            try t.expectEqualStrings("bit225_kl_k23", m.name);
            try t.expectApproxEqAbs(@as(f64, 2.2865), core, 5e-5);
            try t.expectApproxEqAbs(@as(f64, 2.2135), outer, 5e-5);
            try t.expect(m.declared[1].? == 2.5 and m.declared[2].? == 2.0);
            // Its card's K3 files: layers 1-4, 6-18 and 20-23 select K3, layers 0, 5 and 19 only K2.
            for (0..24) |l| {
                var k3 = false;
                for (x.digits[l * 128 ..][0..128]) |d| k3 = k3 or d == '3';
                try t.expectEqual(!(l == 0 or l == 5 or l == 19), k3);
            }
        } else {
            try t.expectApproxEqAbs(m.declared[1].?, core, 5e-5);
            try t.expectApproxEqAbs(m.declared[2].?, outer, 5e-5);
        }
    }
    try t.expectEqual(@as(usize, 8), n);
}

test "Inkling 2 EXLR8: the variant is --variant's, else the only manifest, else the card's default bit325" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "seven/manifests");
    try tmp.dir.createDirPath(t.io, "one/manifests");
    try tmp.dir.createDirPath(t.io, "two/manifests");
    for ([_][]const u8{ "k4", "bit325", "bit225", "bit250", "k3", "bit300", "k2" }) |v| try fixture.write(tmp, try std.fmt.allocPrint(mem, "seven/manifests/exlr8-manifest-{s}.json", .{v}), "{}");
    try fixture.write(tmp, "seven/manifests/exlr8-manifest-qh225.safetensors", "");
    try fixture.write(tmp, "one/manifests/exlr8-manifest-bit225.json", "{}");
    try fixture.write(tmp, "two/manifests/exlr8-manifest-k2.json", "{}");
    try fixture.write(tmp, "two/manifests/exlr8-manifest-k4.json", "{}");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    var buf: [64]u8 = undefined;
    var why: config.Why = .{};
    const seven = try std.fmt.allocPrint(mem, "{s}/seven", .{root});
    try t.expectEqualStrings("bit325", try manifest.choose(t.io, seven, null, &buf, &why));
    try t.expectEqualStrings("k4", try manifest.choose(t.io, seven, "k4", &buf, &why));
    try t.expectEqualStrings("bit225", try manifest.choose(t.io, try std.fmt.allocPrint(mem, "{s}/one", .{root}), null, &buf, &why));
    for ([_][]const u8{ "k5", "../one/manifests/exlr8-manifest-bit225", "qh225", "" }) |v| {
        try t.expectError(error.Exlr8Variant, manifest.choose(t.io, seven, v, &buf, &why));
        try t.expect(std.mem.startsWith(u8, why.text(), "--variant "));
    }
    try t.expectError(error.Exlr8Variant, manifest.choose(t.io, try std.fmt.allocPrint(mem, "{s}/two", .{root}), null, &buf, &why));
    try t.expectEqualStrings("the release holds 2 manifests and none is the card's default bit325: pick one with --variant", why.text());
}

test "Inkling 2 EXLR8: manifest content no document defines, or this build does not serve, is refused by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const c = try mini();
    var lines = std.mem.tokenizeScalar(u8, @embedFile("fixtures/exlr8_manifests.txt"), '\n');
    const good = (try expand(mem, lines.next().?)).json;
    const f = "exlr8-manifest-bit225.json";
    const cases = [_][3][]const u8{
        .{ "\"version\":\"1\"", "\"version\":\"1\",\"kmix\":0", "exlr8-manifest-bit225.json: key kmix is in neither FORMAT.md's manifest table nor the release's manifests" },
        .{ "\"version\":\"1\"", "\"version\":\"1\",\"requires\":{}", "exlr8-manifest-bit225.json: requires is FORMAT.md's v4 manifest feature, not served here" },
        .{ "\"version\":\"1\"", "\"version\":\"1\",\"dense\":{}", "exlr8-manifest-bit225.json: dense is FORMAT.md's v4 manifest feature, not served here" },
        .{ "exlr8-v2-manifest", "exlr8-v4-manifest", "exlr8-manifest-bit225.json: format exlr8-v4-manifest: only exlr8-v2-manifest is read here" },
        .{ "\"0\":{\"gate\"", "\"0\":{\"shared\":{},\"gate\"", "exlr8-manifest-bit225.json: layer 0 key shared: Inkling 2 Mini has no shared expert and FORMAT.md no such key" },
        .{ "\"down\":[2,", "\"down\":[\"mxfp4\",", "exlr8-manifest-bit225.json: layer 0 names native store mxfp4 (FORMAT.md, native stores), not served for Inkling 2 Mini" },
        .{ "\"down\":[2,", "\"down\":[0.25,", "exlr8-manifest-bit225.json: layer 0 down expert 0: a width FORMAT.md does not define" },
        .{ "\"23\":{", "\"24\":{", "exlr8-manifest-bit225.json: no layer 23" },
        .{ "Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "exlr8-manifest-bit225.json: model is not Inkling2LoopForConditionalGeneration" },
    };
    for (cases) |x| {
        var why: config.Why = .{};
        const bad = try std.mem.replaceOwned(u8, mem, good, x[0], x[1]);
        try t.expect(!std.mem.eql(u8, bad, good));
        try t.expectError(error.Exlr8Manifest, manifest.parseManifest(a, bad, &c.text, f, &why));
        try t.expectEqualStrings(x[2], why.text());
    }
    // K4.5 is a width FORMAT.md defines: the manifest takes it, and the expert files must then hold a pair codebook.
    var why: config.Why = .{};
    var m = try manifest.parseManifest(a, try std.mem.replaceOwned(u8, mem, good, "\"down\":[2,", "\"down\":[4.5,"), &c.text, f, &why);
    defer m.deinit();
    try t.expectEqual(@as(u8, 9), m.at(0, 0, 2, 8));
}

test "Inkling 2 EXLR8: the inputs' own manifests parse (TF_INK2_EXLR8_INPUTS; skipped when unset)" {
    const dir = @import("sys").environment.rawText("TF_INK2_EXLR8_INPUTS") orelse return error.SkipZigTest;
    const c = try mini();
    var d = try std.Io.Dir.cwd().openDir(t.io, dir, .{ .iterate = true });
    defer d.close(t.io);
    var it = d.iterate();
    var n: usize = 0;
    while (try it.next(t.io)) |e| {
        if (std.mem.indexOf(u8, e.name, "-exlr8-manifest-") == null) continue;
        const text = try d.readFileAlloc(t.io, e.name, a, .limited(64 << 20));
        defer a.free(text);
        var why: config.Why = .{};
        var m = manifest.parseManifest(a, text, &c.text, e.name, &why) catch |err| {
            std.debug.print("{s}: {s}\n", .{ e.name, why.text() });
            return err;
        };
        m.deinit();
        n += 1;
    }
    try t.expectEqual(@as(usize, 8), n);
}
