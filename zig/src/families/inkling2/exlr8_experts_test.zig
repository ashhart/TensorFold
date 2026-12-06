//! The EXLR8 expert interface on release folders: every unit and file resolved from headers, then the named refusal.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const manifest = @import("exlr8_manifest.zig");
const experts = @import("exlr8_experts.zig");
const fixture = @import("exlr8_fixture.zig");
const a = t.allocator;

const Setup = struct { arena: std.heap.ArenaAllocator, tmp: t.TmpDir, c: config.Config, f: fixture.Folders };

fn setup(s: *Setup) !void {
    s.arena = .init(a);
    s.tmp = t.tmpDir(.{});
    var why: config.Why = .{};
    s.c = try config.parse(a, try fixture.configText(s.arena.allocator()), &why);
    s.f = try fixture.folders(s.tmp, s.arena.allocator(), &s.c);
}

fn teardown(s: *Setup) void {
    s.tmp.cleanup();
    s.arena.deinit();
}

test "Inkling 2 EXLR8: the expert interface gives each unit's width and file, then names the decode this build lacks" {
    var s: Setup = undefined;
    try setup(&s);
    defer teardown(&s);
    var why: config.Why = .{};
    var src = try experts.resolve(a, t.io, s.f.release, null, &s.c, &why);
    defer src.deinit();
    try t.expectEqualStrings("bit325", src.variant);
    try t.expectEqual(@as(usize, 18), src.layers.len);
    // Expert e of layer l is K2 when l + e is even, K3 otherwise, on every projection and unit.
    try t.expectEqual(@as(u8, 4), src.unit(0, 0, .gate, 1));
    try t.expectEqual(@as(u8, 6), src.unit(0, 1, .down, 0));
    try t.expectEqual(@as(u8, 6), src.unit(7, 0, .up, 1));
    const w = src.width(7, 6) orelse return error.TestUnexpectedResult;
    try t.expectEqualStrings("experts/exlr8-layer-007.k3.safetensors", w.file);
    try t.expectEqualStrings("pmcgx", w.codebook);
    try t.expectEqual(@as(usize, 256 * 16 * 3), w.stride);
    try t.expectEqual(@as(?*const experts.Width, null), src.width(7, 8));
    try t.expectEqualStrings("experts/exlr8-layer-017.index.safetensors", src.layers[17].index);
    // 18 layers, 16 experts, 3 projections of 2 units; half the experts at 256 * 16 * 2 bytes, half at * 3.
    try t.expectEqual(@as(usize, 18 * 16 * 3 * 2 / 2 * 256 * 16 * 5), src.bytes());
    var k2 = try experts.resolve(a, t.io, s.f.release, "k2", &s.c, &why);
    defer k2.deinit();
    try t.expectEqual(@as(usize, 1), k2.layers[5].widths.len);
    for ([_]?[]const u8{ null, "k2" }) |v| {
        try t.expectError(error.Exlr8ExpertDecode, experts.open(a, t.io, s.f.release, v, &s.c, &why));
        try t.expectEqualStrings("EXLR8 pmcgx expert decode is not in this build", why.text());
        try t.expectError(error.Exlr8ExpertDecode, experts.load(a, t.io, s.f.release, v, &s.c, &why));
        try t.expectEqualStrings("EXLR8 pmcgx expert decode is not in this build", why.text());
    }
    const text = try experts.refusal(s.arena.allocator(), a, t.io, s.f.release, null);
    try t.expectEqualStrings("inkling2_loop EXLR8 release: EXLR8 pmcgx expert decode is not in this build", text);
}

test "Inkling 2 EXLR8: layer 000 of the K2/K3/K4 release, at its real shapes, resolves with K2, K3 and K4 units" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "experts");
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    var files: [4]std.ArrayList(fixture.Item) = @splat(.empty);
    var lines = std.mem.tokenizeScalar(u8, @embedFile("fixtures/exlr8_layer000_header.txt"), '\n');
    _ = lines.next();
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const which: usize = switch (f.next().?[1]) {
            'n' => 0,
            else => |k| k - '0' - 1,
        };
        const name = f.next().?;
        const dtype = f.next().?;
        var shape: std.ArrayList(usize) = .empty;
        var dims = std.mem.tokenizeScalar(u8, f.next().?, 'x');
        while (dims.next()) |d| try shape.append(mem, try std.fmt.parseInt(usize, d, 10));
        try files[which].append(mem, .{ .name = name, .dtype = dtype, .shape = shape.items });
    }
    try fixture.sparse(tmp, mem, "experts/exlr8-layer-000.index.safetensors", files[0].items, null);
    for (1..4) |k| try fixture.sparse(tmp, mem, try std.fmt.allocPrint(mem, "experts/exlr8-layer-000.k{d}.safetensors", .{k + 1}), files[k].items, try std.fmt.allocPrint(mem, fixture.trellis_meta, .{k + 1}));
    const digits = try mem.alloc(u8, 24 * 128);
    for (digits, 0..) |*d, i| d.* = '2' + @as(u8, @intCast(i % 3));
    var m = try manifest.parseManifest(a, try fixture.manifest(mem, "mixed", "", 128, 9, digits), &c.text, "mixed", &why);
    defer m.deinit();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    const l = try experts.layer(mem, t.io, root, 0, &m, 2304, &why);
    try t.expectEqual(@as(usize, 3), l.widths.len);
    // B = H * 16 * K: 73,728 bytes a unit at K2 and 147,456 at K4, 128 * 9 units a projection.
    for (l.widths, [_]u8{ 4, 6, 8 }) |w, twice| {
        try t.expect(w.twice_k == twice and std.mem.eql(u8, w.codebook, "pmcgx"));
        try t.expectEqual(@as(usize, 2304 * 8) * twice, w.stride);
    }
    try t.expectEqual(@as(usize, 84934656), 128 * 9 * l.widths[0].stride);
}

fn refused(s: *Setup, want: []const u8) !void {
    var why: config.Why = .{};
    const r = experts.load(a, t.io, s.f.release, null, &s.c, &why);
    if (r) |src| {
        var x = src;
        x.deinit();
        return error.TestUnexpectedResult;
    } else |_| {}
    try t.expectEqualStrings(want, why.text());
}

test "Inkling 2 EXLR8: expert and folder content no card or FORMAT.md defines is refused by name before any weight is read" {
    var s: Setup = undefined;
    try setup(&s);
    defer teardown(&s);
    const mem = s.arena.allocator();
    const tmp = s.tmp;
    const k3 = "release/experts/exlr8-layer-003.k3.safetensors";
    const one = [_]fixture.Item{.{ .name = "trellis.gate.pmcgx", .dtype = "U8", .shape = &.{4} }};
    const cases = [_]struct { []const u8, []const fixture.Item, ?[]const u8, []const u8 }{
        .{ k3, &one, try std.fmt.allocPrint(mem, fixture.trellis_meta, .{3}), "experts/exlr8-layer-003.k3.safetensors: trellis.gate.pmcgx is not 32 units of 12288 bytes" },
        .{ k3, &.{.{ .name = "trellis.gate.mix", .dtype = "U8", .shape = &.{4} }}, "{\"format\":\"exlr8-v2\"}", "experts/exlr8-layer-003.k3.safetensors: mixed codebooks (FORMAT.md) are not served here" },
        .{ k3, &.{.{ .name = "trellis.gate.qux", .dtype = "U8", .shape = &.{4} }}, "{\"format\":\"exlr8-v2\"}", "experts/exlr8-layer-003.k3.safetensors: trellis.gate.qux: a codebook FORMAT.md does not define" },
        .{ k3, &.{.{ .name = "scales.gate", .dtype = "U8", .shape = &.{4} }}, "{\"format\":\"exlr8-v2\"}", "experts/exlr8-layer-003.k3.safetensors: scales.gate is not in FORMAT.md's width file table" },
        .{ k3, &one, "{\"format\":\"exlr8-v4\"}", "experts/exlr8-layer-003.k3.safetensors: format exlr8-v4; this reader takes exlr8-v2 files" },
        .{ k3, &one, null, "experts/exlr8-layer-003.k3.safetensors: no __metadata__ (FORMAT.md: every file has format)" },
        .{ k3, &one, "{\"format\":\"exlr8-v2\",\"k\":\"4\"}", "experts/exlr8-layer-003.k3.safetensors: metadata k does not match its name" },
        .{ "release/experts/exlr8-layer-003.index.safetensors", &.{.{ .name = "k3.extra", .dtype = "U8", .shape = &.{4} }}, null, "experts/exlr8-layer-003.index.safetensors: k3.extra is not in FORMAT.md's index table" },
        .{ "release/experts/exlr8-layer-003.index.safetensors", &.{.{ .name = "shared.k3.index", .dtype = "I64", .shape = &.{4} }}, null, "experts/exlr8-layer-003.index.safetensors: shared.k3.index: Inkling 2 Mini has no shared expert" },
        .{ "release/experts/exlr8-layer-003.index.safetensors", &.{}, null, "experts/exlr8-layer-003.index.safetensors: no signs.in" },
        .{ "release/extra.safetensors", &.{}, null, "extra.safetensors: a root safetensors file neither the card nor FORMAT.md's release layout lists" },
        .{ "release/experts/notes.safetensors", &.{}, null, "experts/notes.safetensors: not a FORMAT.md expert file name for layers 0-17" },
        .{ "release/experts/exlr8-layer-018.k2.safetensors", &.{}, null, "experts/exlr8-layer-018.k2.safetensors: not a FORMAT.md expert file name for layers 0-17" },
        .{ "release/manifests/readme.txt", &.{}, null, "manifests/readme.txt: not a FORMAT.md manifest name" },
    };
    for (cases) |x| {
        const saved = tmp.dir.readFileAlloc(t.io, x[0], mem, .limited(64 << 20)) catch null;
        try fixture.write(tmp, x[0], try fixture.image(mem, x[1], x[2]));
        try refused(&s, x[3]);
        if (saved) |b| try fixture.write(tmp, x[0], b) else try tmp.dir.deleteFile(t.io, x[0]);
    }
    try tmp.dir.deleteFile(t.io, "release/experts/exlr8-layer-004.index.safetensors");
    try refused(&s, "experts/exlr8-layer-004.index.safetensors: missing");
}

test "Inkling 2 EXLR8: the BF16 files must hold exactly the BF16 map, and the weight index only the non-expert file" {
    var s: Setup = undefined;
    try setup(&s);
    defer teardown(&s);
    const mem = s.arena.allocator();
    const items = try fixture.nonexperts(mem, &s.c);
    const file = "release/model-nonexperts.safetensors";
    var more: std.ArrayList(fixture.Item) = .empty;
    try more.appendSlice(mem, items);
    try more.append(mem, .{ .name = "model.llm.layers.0.mlp.experts.w13_weight", .dtype = "U8", .shape = &.{4} });
    try fixture.write(s.tmp, file, try fixture.image(mem, more.items, null));
    try refused(&s, "model-nonexperts.safetensors: model.llm.layers.0.mlp.experts.w13_weight is not in Inkling 2 Mini's BF16 map, and neither the card nor FORMAT.md defines it");
    try fixture.write(s.tmp, file, try fixture.image(mem, items[1..], null));
    try refused(&s, "model-nonexperts.safetensors: no model.llm.embed.weight");
    var retyped = try mem.dupe(fixture.Item, items);
    retyped[0].dtype = "F32";
    retyped[0].bytes = null;
    try fixture.write(s.tmp, file, try fixture.image(mem, retyped, null));
    try refused(&s, "model-nonexperts.safetensors: model.llm.embed.weight has another dtype or shape than the BF16 map's");
    try fixture.write(s.tmp, file, try fixture.image(mem, items, null));
    try fixture.write(s.tmp, "release/model.safetensors.index.json", "{\"weight_map\":{\"model.llm.embed.weight\":\"model-00001-of-00002.safetensors\"}}");
    try refused(&s, "model-00001-of-00002.safetensors: the weight index names a file the card does not list (its non-expert tensors are in model-nonexperts.safetensors)");
    try s.tmp.dir.deleteFile(t.io, "release/model.safetensors.index.json");
    try fixture.write(s.tmp, "release/mtp.safetensors", try fixture.image(mem, &.{}, null));
    try refused(&s, "mtp.safetensors: config.json has no mtp_config to read it by");
    try s.tmp.dir.deleteFile(t.io, "release/mtp.safetensors");
    try refused(&s, "EXLR8 pmcgx expert decode is not in this build");
}
