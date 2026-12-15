//! Final-only Qwen4 GDN. The original prompt handles other geometries and short or unaligned views.
const std = @import("std");
const Range = @import("core").weight_only.Range;
const gdn = @import("cuda_gdn.zig");

pub const strip = 1024;
pub const words = 16 * 2 * 128 + 32 * 128 / 2 + 32 * 2; // FP32 Q/K, BF16 V, FP32 gate pairs

pub fn stripRows(p: gdn.Params) usize {
    if (!p.final_only or p.keys != 16 or p.values != 32 or p.rows < 8 or p.rows % 8 != 0 or
        p.rows > @import("cuda_prompt_state.zig").max_rows) return 0;
    return @min(strip, p.rows);
}

pub fn Kernels(comptime C: type) type {
    return struct {
        const Self = @This();
        prepare: C.Function,
        recur: C.Function,
        finish: C.Function,

        /// Null off sm_121 or for an image without the three symbols; the prompt kernel then runs alone.
        pub fn load(ctx: anytype, module: *C.Module) !?Self {
            if (try ctx.attribute(.compute_capability_major) != 12 or
                try ctx.attribute(.compute_capability_minor) != 1) return null;
            var f: Self = undefined;
            inline for (.{ "prepare", "recur", "finish" }) |name| {
                const symbol = "qwen4_gdn_" ++ name;
                const got: ?C.Function = if (comptime @hasDecl(C.Module, "optionalFunction"))
                    try module.optionalFunction(symbol)
                else
                    try module.function(symbol);
                @field(f, name) = got orelse return null;
            }
            if (try f.prepare.occupancy(128, 0) == 0 or try f.recur.occupancy(64, 0) == 0 or
                try f.finish.occupancy(128, 0) == 0) return error.Qwen4PromptResources;
            return f;
        }

        /// A false return always precedes the first launch. Never retry a partially advanced state.
        pub fn encode(f: Self, stream: C.Stream, p: gdn.Params, a: [10]Range, tmp: Range) !bool {
            const cap = stripRows(p);
            if (cap == 0) return false;
            try gdn.validate(p, a);
            if (tmp.len < cap * words * 4 or tmp.address == 0 or tmp.address % 16 != 0) return false;
            _ = try std.math.add(usize, tmp.address, tmp.len);
            for (a) |r| if (gdn.overlaps(tmp, r)) return error.Qwen4GdnAlias;
            for ([_]usize{ 0, 1, 7 }) |i| if (a[i].address % 8 != 0) return false;
            for ([_]usize{ 3, 9 }) |i| if (a[i].address % 16 != 0) return false;

            var first: usize = 0;
            while (first < p.rows) : (first += cap) {
                const n = @min(cap, p.rows - first);
                const start: c_int = @intCast(first);
                const rows: c_int = @intCast(n);
                const flags: c_int = p.weight_flags;
                const y = a[7].address + first * 4096 * 2;
                var args: C.Args = .{};
                for ([_]usize{ 0, 1, 2, 4, 5 }) |i| args.add(@as(u64, a[i].address));
                args.add(@as(u64, tmp.address));
                args.add(rows);
                args.add(flags);
                args.add(start);
                try C.launch.launch(f.prepare, .{ .grid = .{ .x = @intCast(n * 9 / 4) }, .block = .{ .x = 128 } }, stream, &args);

                args = .{};
                args.add(@as(u64, tmp.address));
                args.add(@as(u64, if (first == 0) a[3].address else a[9].address));
                args.add(@as(u64, a[9].address));
                args.add(@as(u64, y));
                args.add(rows);
                try C.launch.launch(f.recur, .{ .grid = .{ .x = 512 }, .block = .{ .x = 64 } }, stream, &args);

                args = .{};
                args.add(@as(u64, a[0].address));
                args.add(@as(u64, a[6].address));
                args.add(@as(u64, y));
                args.add(@as(u64, a[8].address + first * 128 * 4));
                args.add(p.eps);
                args.add(rows);
                args.add(@as(c_int, @backingInt(p.gate)));
                args.add(flags);
                args.add(start);
                try C.launch.launch(f.finish, .{ .grid = .{ .x = @intCast(n * 32) }, .block = .{ .x = 128 } }, stream, &args);
            }
            return true;
        }
    };
}
