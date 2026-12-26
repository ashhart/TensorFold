//! Final-state Qwen4 GDN prompts with the chain's FP32 order; the chain keeps every other geometry or view.
const std = @import("std");
const Range = @import("core").weight_only.Range;
const gdn = @import("cuda_gdn.zig");

pub const strip = 1024;
pub const words = 16 * 2 * 128 + 32 * 128 / 2 + 32 * 2; // FP32 Q/K, BF16 V, FP32 gate pairs

/// Rows one strip holds, or 0 where the chain runs.
pub fn stripRows(rows: usize, keys: usize, values: usize) usize {
    if (keys != 16 or values != 32 or rows < 8 or rows > 8192) return 0;
    return @min(strip, rows);
}

/// Borrows one strip of free inference scratch; without room the chain runs.
pub fn takeStrip(scratch: anytype, last_only: bool, keys: usize, values: usize, rows: usize) !?@TypeOf(scratch.*).Tensor {
    const cap = if (last_only) stripRows(rows, keys, values) else 0;
    if (cap == 0) return null;
    return scratch.take(cap, words, .f32) catch |err| if (err == error.Qwen4ScratchFull) null else err;
}

pub fn Kernels(comptime C: type) type {
    return struct {
        const Self = @This();
        prepare: C.Function,
        recur: C.Function,
        recur_fast: ?C.Function = null,
        finish: C.Function,

        /// Null when an image lacks a kernel or the device cannot hold its block.
        pub fn load(module: *const C.Module) ?Self {
            return .{
                .prepare = find(module, "qwen4_gdn_prepare", 128) orelse return null,
                .recur = find(module, "qwen4_gdn_recur", 64) orelse return null,
                .recur_fast = find(module, "qwen4_gdn_recur_fast", 128),
                .finish = find(module, "qwen4_gdn_finish", 128) orelse return null,
            };
        }

        fn find(module: *const C.Module, name: [:0]const u8, threads: c_int) ?C.Function {
            const found: ?C.Function = if (comptime @hasDecl(C.Module, "optionalFunction")) module.optionalFunction(name) catch null else module.function(name) catch null;
            const f = found orelse return null;
            return if ((f.attribute(.max_threads_per_block) catch 0) >= threads) f else null;
        }

        /// A false return always precedes the first launch. Never retry a partially advanced state.
        pub fn encode(f: Self, stream: C.Stream, p: gdn.Params, a: [10]Range, tmp: Range) !bool {
            const cap = stripRows(p.rows, p.keys, p.values);
            if (cap == 0) return false;
            try gdn.validateMode(p, a, true);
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
                const qkv_jobs = ((n + 7) / 8) * 64;
                try C.launch.launch(f.prepare, .{ .grid = .{ .x = @intCast((qkv_jobs + n + 3) / 4) }, .block = .{ .x = 128 } }, stream, &args);

                args = .{};
                args.add(@as(u64, tmp.address));
                args.add(@as(u64, if (first == 0) a[3].address else a[9].address));
                args.add(@as(u64, a[9].address));
                args.add(@as(u64, y));
                args.add(rows);
                if (f.recur_fast) |rf| {
                    try C.launch.launch(rf, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, stream, &args);
                } else {
                    try C.launch.launch(f.recur, .{ .grid = .{ .x = 512 }, .block = .{ .x = 64 } }, stream, &args);
                }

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
