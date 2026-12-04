const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A training pass's kept read-out (Pass.readoutKeep) against hc_part, and Engine.reserve's sizes without a trainer.
        const std = @import("std");
        const sizes = @import("cuda_scratch_sizes.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const pack_rows = @import("cuda_train_buf.zig").NS(S).pack_rows;

        /// Pass.readoutKeep's refusal (UnexpectedTensor): hc_sk slices of n rows, (low + 4) floats a row, past hc_part's bytes.
        fn keptRefused(hc_part_bytes: usize, n: usize) bool {
            return wt.hc_sk * n * (wt.low + 4) * 4 > hc_part_bytes;
        }

        /// hc_part's rows as main sized them for serving (since the scratch was sized by use).
        fn servedRows(cap: usize) usize {
            return @max(cap, @max(wt.hc_sk * @min(cap, 63), @as(usize, 8) * @min(cap, 255)));
        }

        test "Flash Next kept read-out: a trainer's scratch takes a full pack of rows at every cap it reserves" {
            // the trainer reserves pack_rows; a served prompt may have grown the scratch first (3,072 or 8,192 rows)
            for ([_]usize{ pack_rows, 3072, 8192 }) |cap| {
                const have = sizes.hcPartBytes(cap, pack_rows);
                for ([_]usize{ 1, 63, 64, 256, 257, pack_rows }) |n| try std.testing.expect(!keptRefused(have, n));
            }
        }

        test "Flash Next kept read-out: without a trainer, hc_part keeps its served size at every cap" {
            var cap: usize = 1;
            while (cap <= 9000) : (cap += 1) try std.testing.expectEqual(servedRows(cap) * (wt.low + 4) * 4, sizes.hcPartBytes(cap, 0));
        }

        test "Flash Next kept read-out control: sized for serving only, a 64-row training pass at the trainer's cap is refused" {
            // main's trainer scratch: 2,040 rows of hc_part at pack_rows, so a target pass past 63 rows stopped
            try std.testing.expect(keptRefused(sizes.hcPartBytes(pack_rows, 0), 64));
            try std.testing.expect(!keptRefused(sizes.hcPartBytes(pack_rows, 0), 63));
        }

        /// The text of Engine's method `head` in cuda_prompt.zig, up to the next method.
        fn method(comptime head: []const u8) []const u8 {
            const src = @embedFile("cuda_prompt.zig");
            const at = std.mem.indexOf(u8, src, head).?;
            return src[at..std.mem.indexOfPos(u8, src, at + head.len, "pub fn ").?];
        }

        test "Flash Next init: initRank sets every defaulted Engine field (gpa.create skips defaults; a pass reads them)" {
            // keep_rows sized hc_part from garbage (reserve); taught_rows reached the pocket's kernels as row scales
            const init = method("pub fn initRank(");
            const info = @typeInfo(@import("cuda_prompt.zig").NS(S).Engine).@"struct";
            inline for (info.field_names, info.field_attrs) |name, attrs| {
                if (attrs.default_value_ptr != null) {
                    if (std.mem.indexOf(u8, init, "e." ++ name ++ " = ") == null) std.debug.print("initRank leaves e.{s} unset\n", .{name});
                    try std.testing.expect(std.mem.indexOf(u8, init, "e." ++ name ++ " = ") != null);
                }
            }
        }

        test "Flash Next reserve: without a trainer, repeated reserves allocate where and what main's did" {
            // main kept its scratch while cap >= rows and otherwise allocated `rows`; its hc_part held the served size
            var cap: usize = 0;
            var hc: usize = 0;
            var main_cap: usize = 0;
            var allocs: usize = 0;
            var main_allocs: usize = 0;
            for ([_]usize{ 64, 64, 32, 1, 256, 128, 256, 63, 1024, 1024, 3072, 2048, 8192, 8192, 512 }) |rows| {
                if (cap == 0 or !sizes.fits(cap, hc, rows, 0)) {
                    cap = @max(rows, cap); // Engine.reserve's grow rule
                    hc = sizes.hcPartBytes(cap, 0);
                    allocs += 1;
                }
                if (main_cap < rows) {
                    main_cap = rows;
                    main_allocs += 1;
                }
                try std.testing.expectEqual(main_cap, cap);
                try std.testing.expectEqual(servedRows(main_cap) * (wt.low + 4) * 4, hc);
            }
            try std.testing.expectEqual(main_allocs, allocs);
            try std.testing.expectEqual(@as(usize, 5), allocs);
        }

        test "Flash Next reserve control: a stale keep_rows reallocates a served scratch and asks GiBs for hc_part" {
            const served = sizes.hcPartBytes(pack_rows, 0);
            try std.testing.expect(!sizes.fits(pack_rows, served, 64, 1 << 16));
            try std.testing.expect(sizes.hcPartBytes(pack_rows, 1 << 16) > 2 << 30);
        }
    };
}

comptime {
    _ = NS(flashnext_geom.flashnext);
}
