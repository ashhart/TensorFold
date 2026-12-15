//! Both Slice 2 libraries must reach the compiler inventory and the actual manifest writer as complete texts.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const inventory = @import("root.zig");
const family = @import("../src/families/qwen4/metal_source_inventory.zig");
const tfq6 = @import("../src/families/qwen4/metal_tfq6_sources.zig");
const cases = .{
    .{ "tfq6-slice2-nax", tfq6.slice2_source, "tfq6_mr_down_reduce_mix_wb_norm_k4" },
    .{ "tfq6-slice2-group", tfq6.slice2_group_source, "q4_router_bucket_fused_nax16_m16_bf16" },
};

fn digest(text: []const u8) [32]u8 {
    var result: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &result, .{});
    return result;
}

test "Metal runtime source coverage: Qwen4 Slice 2 complete compiler libraries require Metal 4" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const entries = try family.generate(arena.allocator());
    inline for (cases) |case| {
        var count: usize = 0;
        for (entries) |entry| if (std.mem.eql(u8, entry.name, case[0])) {
            count += 1;
            try t.expectEqualStrings(case[1], entry.text);
            try t.expectEqualStrings("metal4.0", entry.std.?);
            try t.expectEqual(digest(case[1]), digest(entry.text));
            try t.expect(std.mem.indexOf(u8, entry.text, case[2]) != null);
        };
        try t.expectEqual(@as(usize, 1), count);
    }
}

test "Metal runtime source coverage: Qwen4 Slice 2 emitted manifest paths preserve digests, entrypoints and options" {
    for ([_]bool{ false, true }) |units| for ([_]u32{ 26, 27 }) |major| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const set = try inventory.generateForOs(a, units, if (units) 17 else 15, major);
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try @import("manifest.zig").write(a, t.io, tmp.dir, set);
        const manifest = try tmp.dir.readFileAlloc(t.io, "manifest.tsv", a, .limited(1 << 20));
        const hashes = try tmp.dir.readFileAlloc(t.io, "manifest-sha256.tsv", a, .limited(1 << 20));
        try t.expectEqual(set.entries.items.len, std.mem.count(u8, hashes, "\n"));
        const eligible = units and mtl.mlx().language >= mtl.types.languageVersion(4, 0);
        inline for (cases) |case| {
            var rows = std.mem.tokenizeScalar(u8, manifest, '\n');
            var count: usize = 0;
            while (rows.next()) |row| {
                var columns = std.mem.splitScalar(u8, row, '\t');
                const file = columns.next().?;
                const group = columns.next().?;
                const name = columns.next().?;
                if (!std.mem.eql(u8, group, "qwen4") or !std.mem.eql(u8, name, case[0])) continue;
                count += 1;
                try t.expectEqualStrings("safe", columns.next().?);
                try t.expectEqualStrings("fast", columns.next().?);
                try t.expectEqual(mtl.mlx().language, try std.fmt.parseUnsigned(usize, columns.next().?, 10));
                try t.expect(columns.next() == null);
                const emitted = try tmp.dir.readFileAlloc(t.io, file, a, .limited(2 << 20));
                try t.expectEqual(digest(case[1]), digest(emitted));
                const hash_row = try std.fmt.allocPrint(a, "{s}\tqwen4\t{s}\t{s}\n", .{ file, name, std.fmt.bytesToHex(digest(case[1]), .lower) });
                try t.expect(std.mem.indexOf(u8, hashes, hash_row) != null);
                try t.expectEqualStrings(case[1], emitted);
                try t.expect(std.mem.indexOf(u8, emitted, case[2]) != null);
            }
            try t.expectEqual(@as(usize, @intFromBool(eligible)), count);
        }
    };
}
