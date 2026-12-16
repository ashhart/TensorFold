//! ERNIE 5.5 split prefill on GB10. Borrow the ordinary lane module without enabling other prompt tiles.
const std = @import("std");
const cuda = @import("cuda");
const q = cuda.qmmf;

fn symbol(comptime wide: bool, comptime fused: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf10ernie_bulkILb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{
        @intFromBool(wide), @intFromBool(fused),
    });
}

pub const Bulk = struct {
    pub const symbols = [_][:0]const u8{ symbol(false, false), symbol(false, true), symbol(true, true) };
    pub const threads = 256;
    fns: [symbols.len]cuda.Function,

    pub fn shared(id: usize) u32 {
        // Three X/W/scale stages, optional slice totals, then the aligned barrier area.
        const ring = 3 * (128 * q.group * 3 + 128 * 4);
        return ring + @as(u32, if (id == 0) 0 else 24 * threads * 4) + 128;
    }

    pub fn load(lane: *const q.Lane, ctx: *const cuda.Context) !Bulk {
        if (try ctx.capability() != 121 or try ctx.attribute(.multiprocessor_count) != 48)
            return error.UnmeasuredDevice;
        var set: Bulk = undefined;
        for (&set.fns, symbols, 0..) |*f, sym, id| {
            f.* = try lane.mod.function(sym);
            try f.allowDynamicShared(shared(id));
        }
        return set;
    }

    pub fn serving(lane: *const q.Lane, ctx: *const cuda.Context) ?Bulk {
        const set = load(lane, ctx) catch |err| {
            std.log.warn("ernie5_5: FP8G bulk disabled, lane fallback ({t})", .{err});
            return null;
        };
        std.log.info("ernie5_5: FP8G bulk loaded 3 kernels, TP2 prompt sm_121/48, " ++
            "M=1024 shapes={d}, M=2048 shapes={d}, other M lane", .{ rows1024.len, rows2048.len });
        return set;
    }

    pub fn index(w: q.Weight, out: q.Out) ?usize {
        if (w.mode != .fp8g) return null;
        if (q.slices(w) == 1) return if (out == .bf16) 0 else null;
        return if (out == .bf16) 1 else 2;
    }

    const Shape = struct { n: u32, k: u32, sk: u32, out: q.Out, ldx: usize };
    const common = [_]Shape{
        .{ .n = 16384, .k = 1024, .sk = 1, .out = .bf16, .ldx = 1024 },
        .{ .n = 4096, .k = 1024, .sk = 2, .out = .bf16, .ldx = 1024 },
        .{ .n = 8192, .k = 1024, .sk = 2, .out = .bf16, .ldx = 1024 },
        .{ .n = 7168, .k = 4096, .sk = 1, .out = .bf16, .ldx = 4096 },
        .{ .n = 4096, .k = 2048, .sk = 4, .out = .bf16, .ldx = 2048 },
        .{ .n = 4096, .k = 4096, .sk = 4, .out = .f32, .ldx = 4096 },
        .{ .n = 4096, .k = 7168, .sk = 4, .out = .f32, .ldx = 7168 },
        .{ .n = 4096, .k = 8192, .sk = 4, .out = .f32, .ldx = 8192 },
    };
    const rows1024 = common ++ [_]Shape{
        .{ .n = 512, .k = 4096, .sk = 8, .out = .bf16, .ldx = 4096 },
        .{ .n = 576, .k = 4096, .sk = 8, .out = .bf16, .ldx = 4096 },
        .{ .n = 2048, .k = 4096, .sk = 8, .out = .bf16, .ldx = 4096 },
    };
    const rows2048 = common ++ [_]Shape{
        .{ .n = 1024, .k = 4096, .sk = 8, .out = .bf16, .ldx = 4096 },
        .{ .n = 1024, .k = 4096, .sk = 8, .out = .bf16, .ldx = 16384 },
        .{ .n = 8192, .k = 1024, .sk = 1, .out = .bf16, .ldx = 1024 },
    };

    /// Both forced and selected timings beat the lane twice for every projection sharing the tuple.
    pub fn uses(m: usize, w: q.Weight, out: q.Out, ldx: usize) bool {
        if (w.mode != .fp8g or w.npad < w.n or w.npad % 128 != 0) return false;
        const shapes: []const Shape = switch (m) {
            1024 => &rows1024,
            2048 => &rows2048,
            else => return false,
        };
        const sk = q.slices(w);
        for (shapes) |h| {
            if (w.n == h.n and w.k == h.k and sk == h.sk and out == h.out and ldx == h.ldx) return true;
        }
        return false;
    }

    pub fn matmulOut(
        self: *const Bulk,
        lane: *const q.Lane,
        s: cuda.Stream,
        x: u64,
        ldx: usize,
        m: usize,
        w: q.Weight,
        y: u64,
        out: q.Out,
        part: u64,
    ) !void {
        if (uses(m, w, out, ldx)) return self.tile(s, x, ldx, m, w, y, out);
        try lane.matmulOut(s, x, ldx, m, w, y, out, part);
    }

    /// The contract and the timing runner also force this launch below the selection boundary.
    pub fn tile(self: *const Bulk, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out) !void {
        const id = index(w, out) orelse return error.UnsupportedTile;
        const stride = if (m == 1) w.k else ldx;
        if (m == 0 or w.n == 0 or w.npad < w.n or w.npad % 128 != 0 or w.k == 0 or w.k % q.group != 0 or
            stride < w.k or stride % 8 != 0 or x % 16 != 0 or w.codes % 16 != 0 or w.scales % 16 != 0 or
            w.codes == 0 or w.scales == 0 or x == 0 or y == 0 or y % 4 != 0) return error.InvalidTile;
        const sk = q.slices(w);
        _ = try q.pinned(w, sk);
        const band = @max(1, @min((m + 127) / 128, (12 << 20) / (128 * @as(usize, w.k) * 2)));
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w.codes);
        a.add(w.scales);
        a.add(w.scale);
        a.add(y);
        a.add(@as(u64, 0));
        inline for (.{ m, w.n, w.k, sk, w.npad, stride, band }) |v| a.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(self.fns[id], .{
            .grid = .{ .x = @intCast(q.promptBlocks(m, w.n)) },
            .block = .{ .x = threads },
            .shared = shared(id),
            .pdl = false,
        }, s, &a);
    }
};

test "split projection selection depends on rows, stride, output and the effective K partition" {
    const expect = std.testing.expect;
    const w: q.Weight = .{ .mode = .fp8g, .n = 8192, .npad = 8192, .k = 1024, .codes = 16, .scales = 32 };
    const pinned = try q.pinned(w, 1);
    try expect(Bulk.uses(1024, w, .bf16, 1024));
    try expect(!Bulk.uses(1024, pinned, .bf16, 1024));
    try expect(Bulk.uses(2048, pinned, .bf16, 1024));
    try expect(!Bulk.uses(2048, w, .bf16, 2048));
    try expect(!Bulk.uses(2048, w, .f32, 1024));
    try expect(Bulk.index(pinned, .f32) == null);
    for ([_]usize{ 1, 8, 256, 512, 1023, 1025, 1280, 1856, 2000, 2047, 2049 }) |m|
        try expect(!Bulk.uses(m, w, .bf16, 1024));
    var h = w;
    h.k = 4096;
    h.n = 1024;
    h.npad = 1024;
    try expect(!Bulk.uses(1024, h, .bf16, 4096));
    try expect(Bulk.uses(2048, h, .bf16, 16384));
    try expect(!Bulk.uses(2048, h, .bf16, 8192));
    h.n = 576;
    h.npad = 640;
    try expect(Bulk.uses(1024, h, .bf16, 4096));
    try expect(!Bulk.uses(2048, h, .bf16, 4096));
    h.mode = .bf16;
    try expect(!Bulk.uses(1024, h, .bf16, 4096));
}

test "FP8G launch records cover all three bulk entries" {
    const registry = @import("core").contract.registry;
    for (Bulk.symbols, 0..) |sym, i| {
        const launch = for (registry.all_cuda) |r| {
            if (std.mem.eql(u8, r.launch.symbol, sym)) break r.launch;
        } else return error.MissingBulkRecord;
        try std.testing.expect(launch.opt_in and launch.min_sm == 121);
        try std.testing.expectEqual(Bulk.shared(i), launch.dynamic);
        try std.testing.expectEqual(Bulk.threads, launch.threads);
    }
}

test "bulk counts unique shape keys at each measured prompt length" {
    for ([_]usize{ 1024, 2048 }) |m| {
        const keys: []const Bulk.Shape = if (m == 1024) &Bulk.rows1024 else &Bulk.rows2048;
        try std.testing.expectEqual(@as(usize, 11), keys.len);
        for (keys, 0..) |key, i| {
            for (keys[0..i]) |prior| try std.testing.expect(!std.meta.eql(prior, key));
            const w = try q.pinned(cuda.fp8.weight(16, 32, key.n, key.k), key.sk);
            try std.testing.expect(Bulk.uses(m, w, key.out, key.ldx));
            try std.testing.expect(!Bulk.uses(m, w, key.out, key.ldx + 8));
        }
    }
}
