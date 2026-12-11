//! Vocabulary-parallel projection gathered into the original logits layout before unchanged proposal selection.
const std = @import("std");
const q = @import("qwen27.zig");
const ze = @import("ze");
const plan = @import("draft_head_plan.zig");
const max_rows = 128;
const Rank = struct {
    geometry: plan.Shard,
    head: q.Proj,
    input: *anyopaque,
    hi: *anyopaque,
    lo: *anyopaque,
    scratch: *anyopaque,
    logits: *anyopaque,
};

pub const Head = struct {
    ranks: [4]Rank = undefined,

    pub fn init(r: *q.Runner, source: q.Proj, vocab: u32) !Head {
        var h: Head = .{};
        errdefer r.settleAll();
        try r.d.sync();
        for (0..r.tp) |rank| {
            const d = r.devAt(rank);
            const s = try plan.shard(vocab, r.tp, @intCast(rank));
            var w = source;
            w.n = s.padded;
            w.w = try d.alloc_(@as(usize, w.k / 8) * w.n * 4);
            w.s = try d.alloc_(@as(usize, w.k / w.gs) * w.n * 2);
            w.bg = try d.alloc_(@as(usize, w.k / w.gs) * w.n * 2);
            try d.fill(w.w, @as(u32, 0), @as(usize, w.k / 8) * w.n * 4);
            try d.fill(w.s, @as(u16, 0), @as(usize, w.k / w.gs) * w.n * 2);
            try d.fill(w.bg, @as(u16, 0), @as(usize, w.k / w.gs) * w.n * 2);
            if (rank != 0) {
                try d.g.makeResident(source.w, @as(usize, source.k / 8) * source.n * 4);
                try d.g.makeResident(source.s, @as(usize, source.k / source.gs) * source.n * 2);
                try d.g.makeResident(source.bg, @as(usize, source.k / source.gs) * source.n * 2);
            }
            try columns(d, w.w, source.w, source.k / 8, source.n, s, 4);
            try columns(d, w.s, source.s, source.k / source.gs, source.n, s, 2);
            try columns(d, w.bg, source.bg, source.k / source.gs, source.n, s, 2);
            h.ranks[rank] = .{
                .geometry = s,
                .head = w,
                .input = try d.alloc_(max_rows * source.k * 2),
                .hi = try d.alloc_(max_rows * (source.k / source.gs) * 2),
                .lo = try d.alloc_(max_rows * (source.k / source.gs) * 2),
                .scratch = try d.alloc_(max_rows * source.k * 4),
                .logits = try d.alloc_(max_rows * s.padded * 2),
            };
            try d.sync();
        }
        return h;
    }

    fn columns(d: *q.Dev, dst: *anyopaque, src: *anyopaque, rows: u32, stride: u32, s: plan.Shard, bytes: usize) !void {
        for (0..rows) |row| try ze.check(d.g.api.zeCommandListAppendMemoryCopy(
            d.list,
            q.off(dst, row * s.padded * bytes),
            q.off(src, (row * stride + s.first) * bytes),
            s.count * bytes,
            null,
            0,
            null,
        ));
    }

    pub fn deinit(_: *Head, r: *q.Runner) void {
        r.settleAll();
    }

    pub fn run(h: *Head, r: *q.Runner, input: *anyopaque, hi: *anyopaque, lo: *anyopaque, rows: u32, output: *anyopaque, stride: u32) !void {
        if (rows == 0 or rows > max_rows) return error.TooManyRows;
        try r.d.sync();
        errdefer r.settleAll();
        for (0..r.tp) |rank| {
            const d = r.devAt(rank);
            const s = &h.ranks[rank];
            const width = s.head.k;
            const groups = width / s.head.gs;
            if (rank != 0) {
                try d.g.makeResident(input, rows * width * 2);
                try d.g.makeResident(hi, rows * groups * 2);
                try d.g.makeResident(lo, rows * groups * 2);
            }
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, s.input, input, rows * width * 2, null, 0, null));
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, s.hi, hi, rows * groups * 2, null, 0, null));
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, s.lo, lo, rows * groups * 2, null, 0, null));
            try q.gemm(d, s.scratch, s.input, s.hi, s.lo, s.head, s.logits, rows);
        }
        for (0..r.tp) |rank| try r.devAt(rank).sync();
        for (0..r.tp) |rank| {
            const s = &h.ranks[rank];
            if (rank != 0) try r.d.g.makeResident(s.logits, rows * s.head.n * 2);
            for (0..rows) |row| {
                const c = plan.gather(s.geometry, row, stride, 2);
                try ze.check(r.d.g.api.zeCommandListAppendMemoryCopy(r.d.list, q.off(output, c.dst), q.off(s.logits, c.src), c.bytes, null, 0, null));
            }
        }
    }
};

const Fake = struct {
    var launched: [4]u32 = @splat(0);
    var settled: [4]u32 = @splat(0);
    var fail_rank: ?usize = null;
    var copied: [4]usize = @splat(0);
    fn copy(list: ze.H, _: ?*anyopaque, _: ?*const anyopaque, bytes: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        copied[@intFromPtr(list.?) - 16] += bytes;
        return 0;
    }
    fn arg(_: ze.H, _: u32, _: usize, _: ?*const anyopaque) callconv(.c) u32 {
        return 0;
    }
    fn launch(list: ze.H, kernel: ze.H, _: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        const rank = @intFromPtr(list.?) - 16;
        if (fail_rank == rank) return 1;
        if (@intFromPtr(kernel.?) == 512 + rank) launched[rank] += 1;
        return 0;
    }
    fn sync(list: ze.H, _: u64) callconv(.c) u32 {
        settled[@intFromPtr(list.?) - 16] += 1;
        return 0;
    }
    fn resident(_: ze.H, _: ze.H, _: ?*anyopaque, _: usize) callconv(.c) u32 {
        return 0;
    }
    fn setup(r: *q.Runner, head: *Head) !void {
        launched = @splat(0);
        settled = @splat(0);
        copied = @splat(0);
        fail_rank = null;
        r.tp = 4;
        var api: ze.Api = undefined;
        api.zeCommandListAppendMemoryCopy = copy;
        api.zeKernelSetArgumentValue = arg;
        api.zeCommandListAppendLaunchKernel = launch;
        api.zeCommandListHostSynchronize = sync;
        api.zeContextMakeMemoryResident = resident;
        for (0..r.tp) |rank| {
            const d = r.devAt(rank);
            d.* = .{ .g = .{ .lib = undefined, .api = api, .driver = null, .device = null, .context = null, .props = undefined }, .list = @ptrFromInt(16 + rank), .k = std.mem.zeroes(@TypeOf(d.k)) };
            d.k.dec_wide64 = @ptrFromInt(512 + rank);
            const ptr: *anyopaque = @ptrFromInt(4096);
            const geometry = try plan.shard(98592, r.tp, @intCast(rank));
            head.ranks[rank] = .{
                .geometry = geometry,
                .head = .{ .w = ptr, .s = ptr, .bg = ptr, .n = geometry.padded, .k = q.D, .wide = true },
                .input = ptr,
                .hi = ptr,
                .lo = ptr,
                .scratch = ptr,
                .logits = ptr,
            };
        }
    }
};

test "draft head launch: every rank projects with wide-64 and drains before the original logits are gathered" {
    var r: q.Runner = undefined;
    var h: Head = .{};
    try Fake.setup(&r, &h);
    const ptr: *anyopaque = @ptrFromInt(8192);
    try h.run(&r, ptr, ptr, ptr, 8, ptr, 98816);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &Fake.launched);
    try std.testing.expectEqualSlices(u32, &.{ 2, 1, 1, 1 }, &Fake.settled);
    for (Fake.copied, 0..) |bytes, rank| {
        const expected: usize = 8 * (q.D * 2 + (q.D / 64) * 4) + (if (rank == 0) @as(usize, 8 * 98592 * 2) else 0);
        try std.testing.expectEqual(expected, bytes);
    }
    try Fake.setup(&r, &h);
    Fake.fail_rank = 1;
    try std.testing.expectError(error.ZeFailed, h.run(&r, ptr, ptr, ptr, 8, ptr, 98816));
    try std.testing.expectEqualSlices(u32, &.{ 2, 1, 1, 1 }, &Fake.settled);
}
