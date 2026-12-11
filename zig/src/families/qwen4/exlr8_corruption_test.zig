//! Real index offsets and published file hashes exercise failure diagnostics before any device upload.
const std = @import("std");
const ex = @import("core").exlr8;
const source = @import("exlr8_experts.zig");
const cfg = @import("config.zig");
const t = std.testing;
const a = t.allocator;
const io = t.io;
const index_path = "experts/exlr8-layer-000.index.safetensors";
const width_path = "experts/exlr8-layer-000.k4.safetensors";
const Builder = struct {
    a: std.mem.Allocator,
    header: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,
    fn init(mem: std.mem.Allocator, metadata: []const u8) !Builder {
        var b: Builder = .{ .a = mem };
        try b.header.print(mem, "{{\"__metadata__\":{s}", .{metadata});
        return b;
    }
    fn add(b: *Builder, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !usize {
        const at = b.data.items.len;
        const text = try std.json.Stringify.valueAlloc(b.a, .{ .dtype = dtype, .shape = shape, .data_offsets = .{ at, at + bytes.len } }, .{});
        try b.header.print(b.a, ",\"{s}\":{s}", .{ name, text });
        try b.data.appendSlice(b.a, bytes);
        return 65536 + at;
    }
    fn write(b: *Builder, dir: std.Io.Dir, path: []const u8) !void {
        try b.header.append(b.a, '}');
        const out = try b.a.alloc(u8, 65536 + b.data.items.len);
        @memset(out[0..65536], ' ');
        std.mem.writeInt(u64, out[0..8], 65528, .little);
        @memcpy(out[8..][0..b.header.items.len], b.header.items);
        @memcpy(out[65536..], b.data.items);
        try dir.writeFile(io, .{ .sub_path = path, .data = out });
    }
};
fn publish(mem: std.mem.Allocator, dir: std.Io.Dir, rel: []const u8) !void {
    const bytes = try dir.readFileAlloc(io, rel, mem, .limited(16 << 20));
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    var buf: [256]u8 = undefined;
    const target = try ex.release.hashPath(&buf, rel);
    try dir.writeFile(io, .{ .sub_path = target, .data = try std.fmt.allocPrint(mem, "{s} {d}\n", .{ std.fmt.bytesToHex(digest, .lower), bytes.len }) });
}
fn fixture(mem: std.mem.Allocator, dir: std.Io.Dir) !struct { pair: usize, checksum: usize } {
    try dir.createDirPath(io, "experts");
    try dir.createDirPath(io, "hashes");
    const syn = try @import("exlr8_test.zig").Synthetic.init(mem, .mul1);
    var index = try Builder.init(mem, "{\"format\":\"exlr8-v2\",\"contents\":\"index\",\"widths\":\"2,3,4\",\"shared_widths\":\"\"}");
    _ = try index.add("signs.in", "I8", &.{2048}, std.mem.sliceAsBytes(syn.input));
    _ = try index.add("signs.out", "I8", &.{2048}, std.mem.sliceAsBytes(syn.output));
    var pair_at: usize = undefined;
    var sum_at: usize = undefined;
    for ([_]u8{ 4, 6, 8 }) |width| {
        var weights = try Builder.init(mem, "{\"format\":\"exlr8-v2\",\"contents\":\"trellis\",\"codebook\":\"mul1 0x83DCD12D, E4M3 rounding\"}");
        const n = try (ex.metadata.Store{ .trellis = width }).unitBytes(2048);
        const bytes = try mem.alloc(u8, n);
        for (bytes, 0..) |*v, i| v.* = @truncate(i * 37 + 11);
        var pairs: [12][2]i64 = undefined;
        var sums: [12]u64 = undefined;
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
            const joined = try mem.alloc(u8, 4 * n);
            for (0..4) |u| @memcpy(joined[u * n ..][0..n], bytes);
            const offset = try weights.add(try std.fmt.allocPrint(mem, "trellis.{s}.mul1", .{proj}), "U8", &.{joined.len}, joined);
            for (0..4) |u| {
                const h = syn.h[p][u];
                var hash = ex.xxhash64.Hasher.init(0);
                hash.update(bytes);
                hash.update(std.mem.sliceAsBytes(h.chan));
                hash.update(std.mem.sliceAsBytes(h.block));
                sums[p * 4 + u] = hash.final();
                pairs[p * 4 + u] = .{ @intCast(offset + u * n), @intCast(n) };
            }
        }
        var key: [16]u8 = undefined;
        const prefix = try (ex.metadata.Store{ .trellis = width }).name(&key);
        const pa = try index.add(try std.fmt.allocPrint(mem, "{s}.index", .{prefix}), "I64", &.{ 1, 3, 4, 2 }, std.mem.asBytes(&pairs));
        const sa = try index.add(try std.fmt.allocPrint(mem, "{s}.checksum", .{prefix}), "U64", &.{ 1, 3, 4 }, std.mem.asBytes(&sums));
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
            var chan: [512]f16 = undefined;
            for (0..4) |u| @memcpy(chan[u * 128 ..][0..128], syn.h[p][u].chan);
            _ = try index.add(try std.fmt.allocPrint(mem, "{s}.{s}.{s}", .{ prefix, proj, if (p == 2) "suh" else "svh" }), "F16", &.{ 1, 512 }, std.mem.asBytes(&chan));
            _ = try index.add(try std.fmt.allocPrint(mem, "{s}.{s}.{s}", .{ prefix, proj, if (p == 2) "sv_block" else "su_block" }), "F16", &.{ 1, 16 }, std.mem.sliceAsBytes(syn.h[p][0].block));
        }
        if (width == 8) {
            try weights.write(dir, width_path);
            pair_at = pa;
            sum_at = sa;
        }
    }
    try dir.writeFile(io, .{ .sub_path = "experts/exlr8-layer-000.k2.safetensors", .data = "unselected invalid file must remain unopened" });
    try index.write(dir, index_path);
    try publish(mem, dir, index_path);
    try publish(mem, dir, width_path);
    return .{ .pair = pair_at, .checksum = sum_at };
}
fn config() !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    c.hidden = 2048;
    c.intermediate = 512;
    c.experts = 1;
    return c;
}
test "Qwen4 EXLR8 experts: selected width only, exact records/checksums/digests and named failures" {
    var mem = std.heap.ArenaAllocator.init(a);
    defer mem.deinit();
    const arena = mem.allocator();
    var c = try config();
    defer c.deinit();
    const doc = try ex.manifest.Document.parse(arena, "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}");
    const mask = try source.selectedStores(doc, 0, 1, 4);
    for (0..4) |fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const pos = try fixture(arena, tmp.dir);
        const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
        var p: cfg.Problem = .{};
        if (fault == 1) {
            const f = try tmp.dir.openFile(io, index_path, .{ .mode = .read_write });
            defer f.close(io);
            try f.writePositionalAll(io, &@as([8]u8, @splat(255)), pos.pair);
            try publish(arena, tmp.dir, index_path);
        }
        if (fault == 2) {
            const f = try tmp.dir.openFile(io, index_path, .{ .mode = .read_write });
            defer f.close(io);
            try f.writePositionalAll(io, &.{0}, pos.checksum);
            try publish(arena, tmp.dir, index_path);
        }
        if (fault == 3) {
            const f = try tmp.dir.openFile(io, width_path, .{ .mode = .read_write });
            defer f.close(io);
            try f.writePositionalAll(io, &.{0}, 65536);
        }
        if (fault == 3) {
            try t.expectError(error.UnsupportedQwen4, source.openLayer(a, io, root, 0, &c, &p, mask));
            try t.expect(std.mem.indexOf(u8, p.name(), width_path) != null);
            try t.expect(std.mem.indexOf(u8, p.name(), "Exlr8FileDigestMismatch") != null);
            continue;
        }
        var l = source.openLayer(a, io, root, 0, &c, &p, mask) catch |err| {
            std.debug.print("QWEN4_EXLR8_PREFLIGHT {s}\n", .{p.name()});
            return err;
        };
        defer l.close(io);
        try t.expect(l.files[4] == null and l.files[6] == null and l.files[8] != null);
        if (fault == 0) {
            for ([_]source.Proj{ .gate, .up, .down }) |proj| {
                for (0..4) |u| {
                    const h = try source.checkedUnit(&l, doc, 0, 0, proj, u, &p);
                    try t.expect(h.verify());
                }
            }
            const conflict = try ex.manifest.Document.parse(arena, "{\"format\":\"exlr8-v4-manifest\",\"name\":\"x\",\"requires\":{\"trellis\":[\"k4 pmcgx\"],\"stores\":[],\"mixing\":\"none\"},\"layers\":{\"0\":{\"gate\":[[4,4,4,4]],\"up\":[[4,4,4,4]],\"down\":[4]}}}");
            try t.expectError(error.UnsupportedQwen4, source.checkedUnit(&l, conflict, 0, 0, .gate, 0, &p));
            try t.expect(std.mem.indexOf(u8, p.name(), "Exlr8RequirementMismatch") != null);
        } else {
            try t.expectError(error.UnsupportedQwen4, source.checkedUnit(&l, doc, 0, 0, .gate, 0, &p));
            try t.expect(std.mem.indexOf(u8, p.name(), "expert 0 gate unit 0") != null);
            try t.expect(std.mem.indexOf(u8, p.name(), if (fault == 1) "BadExlr8Offset" else "Exlr8ChecksumMismatch") != null);
        }
    }
}
