//! Supplied profile tables, core-decoded synthetic units and the exact GPU integer template builder.
const std = @import("std");
const ex = @import("core").exlr8;
const source = @import("exlr8_experts.zig");
const pack = @import("exlr8_pack.zig");
const t = std.testing;
const a = t.allocator;
extern fn qwen4_exlr8_jobs_host([*]const pack.Descriptor, [*]const i32, [*]pack.Job, [*]pack.Job, [*]u32, [*]u32, [*]u32, u32) void;
const profiles = [_][]const u8{
    @embedFile("fixtures/exlr8/q4k4-manifest-k4.json"),       @embedFile("fixtures/exlr8/q4k234-manifest-k2.json"),
    @embedFile("fixtures/exlr8/q4k234-manifest-k3.json"),     @embedFile("fixtures/exlr8/q4k234-manifest-k4.json"),
    @embedFile("fixtures/exlr8/q4k234-manifest-bit250.json"),
};
test "Qwen4 EXLR8 experts: supplied five manifests cover every layer, expert, projection and unit" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var problem: @import("config.zig").Problem = .{};
    var config = try @import("config.zig").parse(a, @embedFile("fixtures/exlr8/q4-config.json"), &problem);
    defer config.deinit();
    for (profiles, 0..) |text, profile| {
        const doc = try ex.manifest.Document.parse(arena.allocator(), text);
        try source.validateProfile(doc, &config);
        try t.expectEqual(@as(usize, 40), doc.layers.count());
        var counts: [3][13]usize = @splat(@splat(0));
        for (0..40) |l| {
            const mask = try source.selectedStores(doc, l, 256, 4);
            for (0..256) |e| for ([_]source.Proj{ .gate, .up, .down }, 0..) |proj, p| for (0..4) |u| {
                const got = try doc.selected(l, e, switch (proj) {
                    .gate => .gate,
                    .up => .up,
                    .down => .down,
                }, u);
                try t.expect(mask[got.trellis]);
                counts[p][got.trellis] += 1;
                if (profile < 4) try t.expectEqual(@as(u8, if (profile == 0) 8 else @intCast((profile + 1) * 2)), got.trellis);
                if (proj == .down) try t.expectEqualDeep(try doc.selected(l, e, .down, 0), got);
            };
        }
        if (profile == 4) {
            for (0..2) |p| {
                try t.expectEqual(@as(usize, 30720), counts[p][4]);
                try t.expectEqual(@as(usize, 10240), counts[p][6]);
            }
            try t.expectEqual(@as(usize, 40960), counts[2][6]);
        }
    }
}
pub const Synthetic = struct {
    experts: usize = 1,
    h: [3][4]ex.experts.Half,
    input: []const i8,
    output: []const i8,
    pub fn half(s: *const Synthetic, _: usize, _: usize, p: source.Proj, u: usize) ex.experts.Half {
        return s.h[@backingInt(p)][u];
    }
    pub fn signs(s: *const Synthetic, _: usize) struct { input: []const i8, output: []const i8 } {
        return .{ .input = s.input, .output = s.output };
    }
    pub fn init(mem: std.mem.Allocator, book: ex.codec.Trellis.Book) !Synthetic {
        const si = try mem.alloc(i8, 2048);
        const so = try mem.alloc(i8, 2048);
        for (si, so, 0..) |*x, *y, i| {
            x.* = if (i % 3 == 0) -1 else 1;
            y.* = if (i % 5 == 0) -1 else 1;
        }
        var s: Synthetic = .{ .h = undefined, .input = si, .output = so };
        for (0..3) |p| for (0..4) |u| {
            const width: u8 = if (p == 2) 6 else @intCast(4 + 2 * ((p + u) % 3));
            const bytes = try mem.alloc(u8, try (ex.metadata.Store{ .trellis = width }).unitBytes(2048));
            for (bytes, 0..) |*b, i| b.* = @truncate(i * 37 + 11 + u * 19 + p * 7);
            const chan = try mem.alloc(f16, 128);
            const block = try mem.alloc(f16, 16);
            for (chan, 0..) |*v, i| v.* = if (i % 2 == 0) 0.5 else 1;
            for (block, 0..) |*v, i| v.* = if (i % 2 == 0) 1 else 2;
            var hash = ex.xxhash64.Hasher.init(0);
            hash.update(bytes);
            hash.update(std.mem.sliceAsBytes(chan));
            hash.update(std.mem.sliceAsBytes(block));
            s.h[p][u] = .{ .k = width / 2, .half_width = width, .book = book, .dims = 2048, .proj = @fromBackingInt(@intCast(p)), .trellis = bytes, .chan = chan, .block = block, .signs = if (p == 2) so else si, .checksum = hash.final() };
        };
        return s;
    }
};
test "Qwen4 EXLR8 experts: core pack retains mul1 and pmcgx units, mixed widths and side vectors exactly" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    for ([_]ex.codec.Trellis.Book{ .mul1, .pmcgx }) |book| {
        const s = try Synthetic.init(mem, book);
        var p = try pack.Layer.init(a, &s, 0);
        defer p.deinit(a);
        for (0..3) |projection| for (0..4) |u| {
            const h = s.h[projection][u];
            const job = if (projection == 2) p.descriptors[0].down[0] else p.descriptors[0].gu[projection * 4 + u];
            const spec = try h.spec();
            try t.expectEqual(spec.gpuTag(), job.k);
            const at = p.pack.bases.items[job.base + if (projection == 2) u else 0];
            try t.expectEqualSlices(u8, h.trellis, p.pack.bytes.items[at..][0..h.trellis.len]);
            if (projection != 2) {
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(h.chan), std.mem.sliceAsBytes(p.pack.halves.items[job.out_scale..][0..128]));
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(h.block), std.mem.sliceAsBytes(p.pack.halves.items[job.in_scale..][0..16]));
            }
            const decoded = try mem.alloc(f32, 2048 * 128);
            try ex.experts.decodeUnit(a, .{ .trellis = h }, decoded);
            var from_pack = h;
            from_pack.trellis = p.pack.bytes.items[at..][0..h.trellis.len];
            const reference = try mem.alloc(f32, decoded.len);
            try ex.experts.decodeUnit(a, .{ .trellis = from_pack }, reference);
            try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(decoded)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(reference)));
        };
        try t.expectEqualSlices(i8, s.input, p.pack.signs.items[0..2048]);
        try t.expectEqualSlices(i8, s.output, p.pack.signs.items[2048..4096]);
    }
}
test "Qwen4 EXLR8 experts: actual shared GPU template builder matches host selection at 1, 4 and 128 rows" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var desc: [256]pack.Descriptor = undefined;
    for (&desc, 0..) |*d, e| {
        d.suh = @intCast(e * 512);
        d.sv = @intCast(e * 16);
        for (&d.gu, 0..) |*j, i| j.* = .{ .k = @intCast(4 + 2 * (i % 3)), .blocks = 16, .base = @intCast(e * 192 + i * 16), .y_col = @intCast(i % 4 * 128) };
        for (&d.down, 0..) |*j, i| j.* = .{ .k = 6, .blocks = 4, .base = @intCast(e * 192 + 128 + i * 4), .raw = 1, .y_col = @intCast(i * 128) };
    }
    for ([_]usize{ 1, 4, 128 }) |rows| {
        var start: usize = 0;
        while (start < rows) : (start += @min(16, rows - start)) {
            const n: usize = @min(16, rows - start);
            const slots: usize = n * 8;
            const picks = try mem.alloc(i32, slots);
            for (picks, 0..) |*id, i| id.* = @intCast((start * 8 + i * 31 + 7) % 256);
            const gu = try mem.alloc(pack.Job, slots * 8);
            const down = try mem.alloc(pack.Job, slots * 16);
            const members = try mem.alloc(u32, slots * 2);
            const suh = try mem.alloc(u32, slots);
            const sv = try mem.alloc(u32, slots);
            try pack.jobs(&desc, picks, n, gu, down, members, suh, sv);
            const guarded_gu = try mem.alloc(pack.Job, gu.len + 2);
            const guarded_down = try mem.alloc(pack.Job, down.len + 2);
            const cg = guarded_gu[1..][0..gu.len];
            const cd = guarded_down[1..][0..down.len];
            const cm = try mem.alloc(u32, members.len);
            const cs = try mem.alloc(u32, slots);
            const cv = try mem.alloc(u32, slots);
            const snapshot = try mem.dupe(u8, std.mem.asBytes(&desc));
            for (0..5) |_| {
                @memset(std.mem.sliceAsBytes(guarded_gu), 0x5a);
                @memset(std.mem.sliceAsBytes(guarded_down), 0x5a);
                qwen4_exlr8_jobs_host(&desc, picks.ptr, cg.ptr, cd.ptr, cm.ptr, cs.ptr, cv.ptr, @intCast(slots));
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(gu), std.mem.sliceAsBytes(cg));
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(down), std.mem.sliceAsBytes(cd));
                try t.expectEqualSlices(u32, members, cm);
                try t.expectEqualSlices(u32, suh, cs);
                try t.expectEqualSlices(u32, sv, cv);
                const guard: [@sizeOf(pack.Job)]u8 = @splat(0x5a);
                try t.expectEqualSlices(u8, &guard, std.mem.asBytes(&guarded_gu[0]));
                try t.expectEqualSlices(u8, &guard, std.mem.asBytes(&guarded_gu[guarded_gu.len - 1]));
                try t.expectEqualSlices(u8, &guard, std.mem.asBytes(&guarded_down[0]));
                try t.expectEqualSlices(u8, &guard, std.mem.asBytes(&guarded_down[guarded_down.len - 1]));
                try t.expectEqualSlices(u8, snapshot, std.mem.asBytes(&desc));
            }
            for (picks, 0..) |id, i| {
                const e: @TypeOf(slots) = @intCast(id);
                try t.expectEqual(@as(u32, @intCast(((i / 8) << 16) | i)), members[i]);
                try t.expectEqual(desc[e].gu[0].base, gu[i * 8].base);
                try t.expectEqual(@as(u32, @intCast(slots * 512)), gu[i * 8 + 4].y_col);
                try t.expectEqual(desc[e].sv, sv[i]);
            }
            picks[0] = -1;
            try t.expectError(error.Qwen4Exlr8Expert, pack.jobs(&desc, picks, n, gu, down, members, suh, sv));
        }
    }
}

test {
    _ = @import("exlr8_corruption_test.zig");
}

test {
    _ = @import("exlr8_routing_test.zig");
}

test "Qwen4 EXLR8 experts: variant default is sole manifest, mixed release requires a choice and legacy folders keep dispatch" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var p: @import("config.zig").Problem = .{};
    try tmp.dir.createDirPath(t.io, "manifests");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try t.expect(!@import("exlr8_release.zig").matches(t.io, root, "qwen4_exp"));
    try tmp.dir.createDirPath(t.io, "dense");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "dense/exlr8-vocab.safetensors", .data = "marker" });
    try t.expect(@import("exlr8_release.zig").matches(t.io, root, "qwen4_exp"));
    try t.expect(!@import("exlr8_release.zig").matches(t.io, root, "qwen3_5"));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k4.json", .data = profiles[0] });
    const sole = try source.profile(a, t.io, root, null, &p);
    defer a.free(sole);
    try t.expectEqualStrings("k4", sole);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k2.json", .data = profiles[1] });
    try t.expectError(error.UnsupportedQwen4, source.profile(a, t.io, root, null, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "--variant") != null);
    const chosen = try source.profile(a, t.io, root, "k2", &p);
    defer a.free(chosen);
    try t.expectEqualStrings("k2", chosen);
}

test "Qwen4 EXLR8 experts: manifest geometry rejects excess experts, units and conflicting declared shape" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, @embedFile("fixtures/exlr8/q4-config.json"), &problem);
    defer c.deinit();
    const bad = try std.mem.replaceOwned(u8, mem, profiles[1], "\"hidden_size\":2048", "\"hidden_size\":4096");
    try t.expectError(error.BadExlr8Geometry, source.validateProfile(try ex.manifest.Document.parse(mem, bad), &c));
    var doc = try ex.manifest.Document.parse(mem, profiles[1]);
    const layer = doc.layers.getPtr("0").?;
    try layer.object.getPtr("down").?.array.append(.{ .integer = 2 });
    // The already-parsed view still must reject an excess expert before any layer file opens.
    try t.expectError(error.BadExlr8Expert, source.validateProfile(doc, &c));
    doc = try ex.manifest.Document.parse(mem, profiles[1]);
    try doc.layers.getPtr("0").?.object.getPtr("gate").?.array.items[0].array.append(.{ .integer = 2 });
    try t.expectError(error.BadExlr8Unit, source.validateProfile(doc, &c));
}

test "Qwen4 EXLR8 experts: snapshot keys bind resolved widths, preserving legacy null keys" {
    var table: [12]source.Unit = @splat(.{ .twice_k = 4, .codebook = "mul1" });
    table[1].twice_k = 6;
    const first = source.selectionIdentity(&table);
    table[0].twice_k = 6;
    table[1].twice_k = 4;
    const second = source.selectionIdentity(&table);
    try t.expect(!std.mem.eql(u8, &first, &second));
    const key = @import("lanes_adapter.zig").modelKey;
    try t.expect(!std.mem.eql(u8, &key("same-config", first), &key("same-config", second)));
    var old = std.crypto.hash.sha2.Sha256.init(.{});
    old.update("qwen4-bf16-hf-v1\x00");
    old.update("same-config");
    try t.expectEqualDeep(old.finalResult(), key("same-config", null));
}

test {
    _ = @import("exlr8_runtime_test.zig");
}

test {
    _ = @import("exlr8_contract_test.zig");
}

test {
    _ = @import("exlr8_inventory_test.zig");
}

test {
    _ = @import("exlr8_selection_test.zig");
}
