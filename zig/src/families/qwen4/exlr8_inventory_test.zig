//! Kindling AI's pinned release headers exercise every shipped profile, tensor and projection placement.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const ex = core.exlr8;
const st = core.safetensors;
const source = @import("exlr8_experts.zig");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const a = t.allocator;

fn json(mem: std.mem.Allocator, text: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, mem, text, .{});
}
fn encode(mem: std.mem.Allocator, value: std.json.Value) ![]const u8 {
    return std.json.Stringify.valueAlloc(mem, value, .{});
}
fn header(mem: std.mem.Allocator, value: std.json.Value) !st.Header {
    var end: usize = 0;
    var it = value.object.iterator();
    while (it.next()) |item| {
        if (std.mem.eql(u8, item.key_ptr.*, "__metadata__")) continue;
        end = @max(end, @as(usize, @intCast(item.value_ptr.object.get("data_offsets").?.array.items[1].integer)));
    }
    return st.parseHeader(mem, try encode(mem, value), end);
}
const Placement = struct {
    names: st.Header,
    count: usize = 0,
    pub fn take(s: *Placement, name: []const u8, want: schema.Want) !void {
        var buf: [384]u8 = undefined;
        const key = if (want.role == .matrix or want.role == .embedding) try std.fmt.bufPrint(&buf, "{s}.weight", .{name}) else name;
        const got = s.names.get(key) orelse return error.UnboundPublishedTensor;
        try t.expectEqual(want.shape.rank, got.rank);
        try t.expectEqualSlices(usize, want.shape.dims[0..got.rank], got.shape[0..got.rank]);
        try t.expectEqual(if (want.role == .integer_vector) st.DType.i64 else st.DType.bf16, got.dtype);
        s.count += 1;
    }
};

test "Qwen4 EXLR8 experts: pinned full inventory binds text and audits every shipped width" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const packet = try json(mem, @embedFile("fixtures/exlr8/pinned-release.json"));
    try t.expectEqualStrings("96d0fd418bbcb9b3a84a22d8645e3d5c99da18f6", packet.object.get("rev").?.string);
    const headers = packet.object.get("headers").?.object;
    const small = packet.object.get("small").?.object;
    try t.expectEqual(@as(usize, 438), packet.object.get("files").?.object.count());
    try t.expectEqual(@as(usize, 206), headers.count());
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, small.get("config.json").?.string, &problem);
    defer c.deinit();
    var text: st.Header = .empty;
    var indexed: std.StringArrayHashMapUnmanaged(st.Header) = .empty;
    var inventory = headers.iterator();
    var tensors: usize = 0;
    while (inventory.next()) |file| {
        const h = try header(mem, file.value_ptr.*);
        try indexed.put(mem, file.key_ptr.*, h);
        for (h.keys(), h.values()) |name, entry| {
            if (std.mem.startsWith(u8, name, "__pad.")) {
                try t.expect(entry.dtype == .u8 and entry.rank == 1);
                continue;
            }
            tensors += 1;
            if (!std.mem.startsWith(u8, file.key_ptr.*, "dense/") or std.mem.eql(u8, file.key_ptr.*, "dense/exlr8-extra-vision.safetensors")) continue;
            try t.expect(!text.contains(name));
            try text.put(mem, name, entry);
        }
    }
    const ple = (try json(mem, small.get("ple/exlr8-ple-L001.json").?.string)).object;
    for (ple.get("shard_rows").?.array.items, 0..) |row, i| {
        var shape: [st.max_rank]usize = @splat(1);
        shape[0] = @intCast(row.integer);
        shape[1] = @intCast(ple.get("dim").?.integer);
        const name = try std.fmt.allocPrint(mem, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{i});
        try text.put(mem, name, .{ .dtype = .bf16, .rank = 2, .shape = shape, .begin = 0, .end = shape[0] * shape[1] * 2 });
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "manifests");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    var release_files = packet.object.get("files").?.object.iterator();
    while (release_files.next()) |item| {
        if (!std.mem.startsWith(u8, item.key_ptr.*, "manifests/")) continue;
        try tmp.dir.writeFile(t.io, .{ .sub_path = item.key_ptr.*, .data = "" });
    }
    const selected = try source.profile(a, t.io, root, null, &problem);
    defer a.free(selected);
    try t.expectEqualStrings("k3", selected);
    const selected_text = small.get("manifests/exlr8-manifest-k3.json").?.string;
    try source.validateProfile(try ex.manifest.Document.parse(mem, selected_text), &c);
    const stats = try schema.admit(a, &c, .conditional, text, &problem);
    try t.expectEqual(@as(usize, 1022), stats.tensors);
    var placed: Placement = .{ .names = text };
    try schema.walkPacked(&c, .conditional, .bf16, &placed, &problem);
    try t.expectEqual(stats.tensors, placed.count);
    for ([_][]const u8{ "k2", "bit250", "k3", "k4", "k4.5" }, 0..) |name, profile| {
        const rel = try std.fmt.allocPrint(mem, "manifests/exlr8-manifest-{s}.{s}", .{ name, if (profile < 3) "json" else "safetensors" });
        const serialized = if (profile < 3) small.get(rel).?.string else headers.get(rel).?.object.get("__metadata__").?.object.get("manifest").?.string;
        var normalized = try json(mem, serialized);
        if (profile >= 3) {
            try t.expectError(error.BadExlr8Metadata, ex.manifest.Document.parse(mem, serialized));
            var matrices: usize = 0;
            var vectors: usize = 0;
            var channels: usize = 0;
            const payload = indexed.get(rel).?;
            for (payload.keys(), payload.values()) |target, entry| {
                const dense = std.mem.startsWith(u8, target, "dense.");
                const prefix: usize = if (dense) 5 else 7;
                try t.expect(dense or std.mem.startsWith(u8, target, "experts."));
                const layer = try std.fmt.parseInt(usize, target[prefix + 2 .. prefix + 5], 10);
                const base_file = if (dense) "dense/exlr8-dense.safetensors" else try std.fmt.allocPrint(mem, "experts/exlr8-layer-{d:0>3}.index.safetensors", .{layer});
                const base_name = if (dense) try std.fmt.allocPrint(mem, "model.language_model.layers.{d}.{s}", .{ layer, target[prefix + 6 ..] }) else target[prefix + 6 ..];
                const base = indexed.get(base_file).?.get(base_name) orelse return error.MissingPublishedOverlayTarget;
                try t.expectEqual(base.dtype, entry.dtype);
                try t.expectEqual(base.rank, entry.rank);
                try t.expectEqualSlices(usize, &base.shape, &entry.shape);
                if (dense and entry.rank > 1) matrices += 1 else if (dense) vectors += 1 else channels += 1;
            }
            try t.expectEqual(@as(usize, 120), matrices);
            try t.expectEqual(@as(usize, 80), vectors);
            try t.expectEqual(@as(usize, 240), channels);
            // Inspect the same numeric selections with the defined v2 scalar schema; this does not serve the v4 file.
            normalized.object.getPtr("format").?.* = .{ .string = "exlr8-v2-manifest" };
        }
        const doc = try ex.manifest.Document.parse(mem, try encode(mem, normalized));
        try source.validateProfile(doc, &c);
        var counts: [3][15]usize = @splat(@splat(0));
        var raw: usize = 0;
        for (0..40) |l| {
            const mask = try source.selectedStores(doc, l, 256, 4);
            const index = try header(mem, headers.get(try std.fmt.allocPrint(mem, "experts/exlr8-layer-{d:0>3}.index.safetensors", .{l})).?);
            for (0..256) |e| for ([_]source.Proj{ .gate, .up, .down }, 0..) |proj, p| for (0..4) |u| {
                const store = try doc.selected(l, e, switch (proj) {
                    .gate => .gate,
                    .up => .up,
                    .down => .down,
                }, u);
                try t.expect(mask[store.trellis]);
                counts[p][store.trellis] += 1;
                raw += try store.unitBytes(2048);
            };
            for (1..15) |slot| if (mask[slot]) {
                var buf: [16]u8 = undefined;
                const key = try (ex.metadata.Store{ .trellis = @intCast(slot) }).name(&buf);
                const sum = index.get(try std.fmt.allocPrint(mem, "{s}.checksum", .{key})).?;
                try t.expect(sum.dtype == .u64 and sum.rank == 3 and std.mem.eql(usize, sum.shape[0..3], &.{ 256, 3, 4 }));
                const pairs = index.get(try std.fmt.allocPrint(mem, "{s}.index", .{key})).?;
                try t.expect(pairs.dtype == .i64 and pairs.rank == 4 and std.mem.eql(usize, pairs.shape[0..4], &.{ 256, 3, 4, 2 }));
                for ([_][]const u8{ "gate", "up", "down" }, 0..) |projection, p| {
                    const chan = index.get(try std.fmt.allocPrint(mem, "{s}.{s}.{s}", .{ key, projection, if (p == 2) "suh" else "svh" })).?;
                    const block = index.get(try std.fmt.allocPrint(mem, "{s}.{s}.{s}", .{ key, projection, if (p == 2) "sv_block" else "su_block" })).?;
                    try t.expect(chan.dtype == .f16 and chan.rank == 2 and std.mem.eql(usize, chan.shape[0..2], &.{ 256, 512 }));
                    try t.expect(block.dtype == .f16 and block.rank == 2 and std.mem.eql(usize, block.shape[0..2], &.{ 256, 16 }));
                }
                const rel_width = try std.fmt.allocPrint(mem, "experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ l, key });
                const file = headers.get(rel_width).?;
                const meta = file.object.get("__metadata__").?.object;
                const book = try ex.metadata.definitionBook(meta.get("codebook").?.string);
                const spec = try ex.codec.Trellis.init(@intCast(slot), book);
                try t.expectEqual(if (profile < 3) ex.codec.Trellis.Book.mul1 else .pmul1x_f16, spec.book);
                const h = try header(mem, file);
                for ([_][]const u8{ "gate", "up", "down" }) |proj| {
                    const tensor = h.get(try std.fmt.allocPrint(mem, "trellis.{s}.{s}", .{ proj, book.name() })).?;
                    try t.expect(tensor.dtype == .u8 and tensor.rank == 1);
                    try t.expectEqual(256 * 4 * try (ex.metadata.Store{ .trellis = @intCast(slot) }).unitBytes(2048), tensor.shape[0]);
                }
            };
        }
        if (profile == 1) {
            for (0..2) |p| {
                try t.expectEqual(@as(usize, 30720), counts[p][4]);
                try t.expectEqual(@as(usize, 10240), counts[p][6]);
            }
            try t.expectEqual(@as(usize, 40960), counts[2][6]);
        } else for (counts) |projection| try t.expectEqual(@as(usize, 40960), projection[([_]usize{ 4, 0, 6, 8, 9 })[profile]]);
        std.debug.print("QWEN4_PINNED profile={s} manifest_defined={} text={d} matrices={d} selected_units=122880 routed_bytes={d} inventory_tensors={d}\n", .{ name, profile < 3, placed.count, stats.matrices, raw, tensors });
    }
}
