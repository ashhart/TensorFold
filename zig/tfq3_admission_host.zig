//! Production Metal loader admission with buffer calls recorded, without a Metal device.
const std = @import("std");
const t = std.testing;
const metal = @import("metal");
const glm = @import("src/families/glm/tfq3.zig");
const flash = @import("src/families/flashnext/tfq3.zig");
const ink = @import("src/families/inkling2/metal/tfq3.zig");
const data = @import("tfq3_scope_data.zig");

test "TFQ3 row signs: only GLM nonmoe is refused; other Metal table loaders admit unmarked large records" {
    for ([_]u32{ 8192, 8320, 16384, 16512 }) |rows| {
        for ([_]bool{ false, true }) |marked| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
            defer t.allocator.free(dir);
            const tables = data.table(marked);
            const bytes = try data.shard(t.allocator, rows, 128, "lm_head");
            defer t.allocator.free(bytes);
            try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
            try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = bytes });
            var buffers: std.ArrayList(metal.Buffer) = .empty;
            defer buffers.deinit(t.allocator);
            var gm: std.ArrayList(glm.MappedShard) = .empty;
            defer {
                for (gm.items) |m| std.posix.munmap(m.bytes);
                gm.deinit(t.allocator);
            }
            var fm: std.ArrayList(flash.MappedShard) = .empty;
            defer {
                for (fm.items) |m| std.posix.munmap(m.bytes);
                fm.deinit(t.allocator);
            }
            var im: std.ArrayList(ink.MappedShard) = .empty;
            defer {
                for (im.items) |m| std.posix.munmap(m.bytes);
                im.deinit(t.allocator);
            }
            var size: usize = 0;
            metal.allocations = 0;
            if (!marked and rows > 16384) {
                try t.expectError(error.AmbiguousTfq3RowSigns, glm.loadV3Tables(t.allocator, .{}, &buffers, &gm, &size, dir, false));
                try t.expectError(error.AmbiguousTfq3RowSigns, glm.loadNonMoe(t.allocator, t.allocator, .{}, &buffers, &gm, &size, dir, null, false));
                try t.expectEqual(@as(usize, 0), metal.allocations);
            } else {
                const tb = try glm.loadV3Tables(t.allocator, .{}, &buffers, &gm, &size, dir, false);
                const nm = (try glm.loadNonMoe(t.allocator, t.allocator, .{}, &buffers, &gm, &size, dir, tb, false)).?;
                defer t.allocator.free(nm.metas);
                try t.expectEqual(rows, nm.metas[0].R);
                try t.expectEqual(@as(usize, 3), metal.allocations);
            }
            const before = metal.allocations;
            _ = try flash.loadV3Tables(t.allocator, .{}, &buffers, &fm, &size, dir);
            _ = try ink.loadTables(t.allocator, .{}, &buffers, &im, &size, dir);
            try t.expectEqual(before + 2, metal.allocations);
        }
    }
}
