//! A rank's EXL3 bytes read into host images the device buffers copy as is: group parts and ragged routed experts.

const std = @import("std");
const core = @import("core");
const exl3 = core.exl3_layout;
const plan = @import("plan.zig");
const Pack = @import("pack.zig").Pack;
const reads = @import("pack_read.zig");
const Io = std.Io;

/// One group's part: trellis int16 [kt, nt, words], suh fp16 [K part], svh fp16 [N part] (16-aligned for zero-copy).
pub const GroupImage = struct {
    trellis: []align(16) u8,
    suh: []align(16) u8,
    svh: []align(16) u8,

    pub fn deinit(g: *GroupImage, gpa: std.mem.Allocator) void {
        gpa.free(g.trellis);
        gpa.free(g.suh);
        gpa.free(g.svh);
        g.* = undefined;
    }
};

pub fn group(gpa: std.mem.Allocator, io: Io, pack: *const Pack, g: plan.GroupPlan) !GroupImage {
    var out: GroupImage = .{ .trellis = &.{}, .suh = &.{}, .svh = &.{} };
    errdefer out.deinit(gpa);
    var scratch: reads.Scratch = .{};
    defer scratch.deinit(gpa);
    var buf: [256]u8 = undefined;
    out.trellis = try gpa.alignedAlloc(u8, .@"16", @intCast(g.form.exl3.part.trellis.bytes()));
    const tr = try pack.need(try std.fmt.bufPrint(&buf, "{s}.trellis", .{g.prefix}));
    try pack.readScratch(io, tr, g.form.exl3.part.trellis, out.trellis, &scratch, gpa);
    out.suh = try gpa.alignedAlloc(u8, .@"16", @intCast(g.form.exl3.part.suh.bytes()));
    const suh = try pack.need(try std.fmt.bufPrint(&buf, "{s}.suh", .{g.prefix}));
    try pack.readScratch(io, suh, g.form.exl3.part.suh, out.suh, &scratch, gpa);
    out.svh = try gpa.alignedAlloc(u8, .@"16", @intCast(g.form.exl3.part.svh.bytes()));
    const svh = try pack.need(try std.fmt.bufPrint(&buf, "{s}.svh", .{g.prefix}));
    try pack.readScratch(io, svh, g.form.exl3.part.svh, out.svh, &scratch, gpa);
    return out;
}

/// A routed projection: experts' trellises back to back, suh [E, K part] and svh [E, N part] stacked, K2 per expert.
pub const ExpertsImage = struct {
    trellis: []align(16) u8,
    suh: []align(16) u8,
    svh: []align(16) u8,
    /// the kernels' int32 K2 table
    k2: []i32,
    /// byte offset of each expert's trellis in `trellis` (the int64 address table is the device base plus these)
    offsets: []u64,

    pub fn deinit(e: *ExpertsImage, gpa: std.mem.Allocator) void {
        gpa.free(e.trellis);
        gpa.free(e.suh);
        gpa.free(e.svh);
        gpa.free(e.k2);
        gpa.free(e.offsets);
        e.* = undefined;
    }
};

fn readOneExpert(
    io: Io,
    pack: *const Pack,
    x: *const plan.ExpertsPlan,
    out: *ExpertsImage,
    e: usize,
    kpart: u64,
    npart: u64,
    scratch: *reads.Scratch,
    scratch_gpa: std.mem.Allocator,
) !void {
    var buf: [256]u8 = undefined;
    const p = x.form.exl3.parts[e];
    const pre = x.form.exl3.prefixes[e];
    const at = x.form.exl3.layout.byteOffset(e);
    out.offsets[e] = at;
    out.k2[e] = @intCast(p.group.k2());
    if (out.trellis.len != 0) {
        const t = out.trellis[@intCast(at)..][0..@intCast(p.trellis.bytes())];
        const tr = try pack.need(try std.fmt.bufPrint(&buf, "{s}.trellis", .{pre}));
        try pack.readScratch(io, tr, p.trellis, t, scratch, scratch_gpa);
    }
    const suh = try pack.need(try std.fmt.bufPrint(&buf, "{s}.suh", .{pre}));
    try pack.readScratch(io, suh, p.suh, out.suh[@intCast(e * kpart)..][0..@intCast(kpart)], scratch, scratch_gpa);
    const svh = try pack.need(try std.fmt.bufPrint(&buf, "{s}.svh", .{pre}));
    try pack.readScratch(io, svh, p.svh, out.svh[@intCast(e * npart)..][0..@intCast(npart)], scratch, scratch_gpa);
}

pub fn experts(gpa: std.mem.Allocator, io: Io, pack: *const Pack, x: *const plan.ExpertsPlan) !ExpertsImage {
    return expertsWithThreads(gpa, io, pack, x, 1);
}

/// Stages all routed experts, optionally parallelizing positional pread across up to 8 worker threads.
pub fn expertsWithThreads(
    gpa: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    x: *const plan.ExpertsPlan,
    max_threads: usize,
) !ExpertsImage {
    return expertsWithThreadsMode(gpa, io, pack, x, max_threads, true);
}

/// Stages only routed-expert scales (`.suh`/`.svh`) and metadata, skipping `.trellis` reads for SSD residency.
pub fn expertsScalesWithThreads(
    gpa: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    x: *const plan.ExpertsPlan,
    max_threads: usize,
) !ExpertsImage {
    return expertsWithThreadsMode(gpa, io, pack, x, max_threads, false);
}

fn expertsWithThreadsMode(
    gpa: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    x: *const plan.ExpertsPlan,
    max_threads: usize,
    load_trellis: bool,
) !ExpertsImage {
    const n = x.form.exl3.layout.count();
    const kpart = 2 * @as(u64, x.form.exl3.layout.k_tiles) * 16;
    const npart = 2 * @as(u64, x.form.exl3.layout.n_tiles) * 16;
    var out: ExpertsImage = .{ .trellis = &.{}, .suh = &.{}, .svh = &.{}, .k2 = &.{}, .offsets = &.{} };
    errdefer out.deinit(gpa);
    if (load_trellis) out.trellis = try gpa.alignedAlloc(u8, .@"16", @intCast(x.form.exl3.layout.trellisBytes()));
    out.suh = try gpa.alignedAlloc(u8, .@"16", @intCast(n * kpart));
    out.svh = try gpa.alignedAlloc(u8, .@"16", @intCast(n * npart));
    out.k2 = try gpa.alloc(i32, n);
    out.offsets = try gpa.alloc(u64, n);
    const parallel = max_threads > 1 and n >= 8 and pack.bound == null and pack.handles.items.len > 0;
    if (!parallel) {
        var scratch: reads.Scratch = .{};
        defer scratch.deinit(gpa);
        for (0..n) |e| try readOneExpert(io, pack, x, &out, e, kpart, npart, &scratch, gpa);
        return out;
    }
    const max_workers = 8;
    const nw: usize = @min(max_workers, @min(max_threads, n));
    const Ctx = struct {
        io: Io,
        pack: *const Pack,
        x: *const plan.ExpertsPlan,
        out: *ExpertsImage,
        n: usize,
        kpart: u64,
        npart: u64,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        err_lock: std.atomic.Mutex = .unlocked,
        first_err: ?anyerror = null,

        fn record(self: *@This(), err: anyerror) void {
            self.failed.store(true, .release);
            while (!self.err_lock.tryLock()) std.atomic.spinLoopHint();
            defer self.err_lock.unlock();
            if (self.first_err == null) self.first_err = err;
        }

        fn run(self: *@This()) void {
            var scratch: reads.Scratch = .{};
            defer scratch.deinit(std.heap.page_allocator);
            while (!self.failed.load(.acquire)) {
                const e = self.next.fetchAdd(1, .monotonic);
                if (e >= self.n) break;
                readOneExpert(
                    self.io,
                    self.pack,
                    self.x,
                    self.out,
                    e,
                    self.kpart,
                    self.npart,
                    &scratch,
                    std.heap.page_allocator,
                ) catch |err| {
                    self.record(err);
                    return;
                };
            }
        }
    };
    var ctx: Ctx = .{ .io = io, .pack = pack, .x = x, .out = &out, .n = n, .kpart = kpart, .npart = npart };
    var threads: [max_workers]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |thr| thr.join();
    for (0..nw) |i| {
        threads[i] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch |err| {
            ctx.record(err);
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |thr| thr.join();
    spawned = 0;
    if (ctx.first_err) |err| return err;
    return out;
}

const testing = std.testing;
const image = @import("pack.zig").image;

test "staged images: a column part's runs, ragged experts back to back, stacked scales" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // three experts of a gate projection (K 32, N 256): expert 1 at 3 bits, the others at 2
    const words = [_]usize{ 32, 48, 32 };
    var specs: [12]@import("pack.zig").Spec = undefined;
    var nb: [12][48]u8 = undefined;
    const shapes = [3][3]usize{ .{ 2, 16, words[0] }, .{ 2, 16, words[1] }, .{ 2, 16, words[2] } };
    for (0..3) |e| {
        const base = e * 4;
        specs[base] = .{ .name = try std.fmt.bufPrint(&nb[base], "layers.0.ffn.experts.{d}.w1.trellis", .{e}), .dtype = "I16", .shape = &shapes[e] };
        specs[base + 1] = .{ .name = try std.fmt.bufPrint(&nb[base + 1], "layers.0.ffn.experts.{d}.w1.suh", .{e}), .dtype = "F16", .shape = &.{32} };
        specs[base + 2] = .{ .name = try std.fmt.bufPrint(&nb[base + 2], "layers.0.ffn.experts.{d}.w1.svh", .{e}), .dtype = "F16", .shape = &.{256} };
        specs[base + 3] = .{ .name = try std.fmt.bufPrint(&nb[base + 3], "layers.0.ffn.experts.{d}.w1.mul1", .{e}), .dtype = "I32", .shape = &.{} };
    }
    const file = try image(a, &specs);
    defer a.free(file);
    // every byte of expert e's tensors: trellis tile (kt, nt) = 64 e + 16 kt + nt; svh element j's low byte = j
    const hl = std.mem.readInt(u64, file[0..8], .little);
    var pos: usize = 8 + hl;
    for (0..3) |e| {
        const tile = 2 * words[e];
        for (0..2) |kt| for (0..16) |nt| @memset(file[pos + (kt * 16 + nt) * tile ..][0..tile], @intCast(64 * e + 16 * kt + nt));
        pos += 2 * 16 * tile;
        @memset(file[pos..][0..64], @intCast(200 + e));
        pos += 64;
        for (0..256) |j| file[pos + 2 * j] = @intCast(j);
        pos += 512 + 4;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "x.safetensors", .data = file });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var pack = try Pack.open(a, io, dir);
    defer pack.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var parts: [3]exl3.Part = undefined;
    var prefixes: [3][]const u8 = undefined;
    for (0..3) |e| {
        var buf: [128]u8 = undefined;
        prefixes[e] = try std.fmt.bufPrint(&nb[e], "layers.0.ffn.experts.{d}.w1", .{e});
        parts[e] = try (try pack.group(prefixes[e], &buf)).part(.col, 1, 2);
    }
    const x: plan.ExpertsPlan = .{ .proj = .w1, .form = .{ .exl3 = .{ .parts = &parts, .prefixes = &prefixes, .layout = try exl3.Layout.of(arena.allocator(), &parts) } } };
    var img = try experts(a, io, &pack, &x);
    defer img.deinit(a);
    try testing.expectEqualSlices(i32, &.{ 4, 6, 4 }, img.k2);
    try testing.expectEqualSlices(u64, &.{ 0, 2 * 8 * 64, 2 * 8 * 64 + 2 * 8 * 96 }, img.offsets);
    // rank 1's N tiles are 8..15 of each K-tile row
    for (0..3) |e| for (0..2) |kt| for (0..8) |j| {
        const tile = 2 * words[e];
        try testing.expectEqual(@as(u8, @intCast(64 * e + 16 * kt + 8 + j)), img.trellis[@intCast(img.offsets[e] + (kt * 8 + j) * tile)]);
    };
    // suh whole (a column split keeps K), svh this rank's 128 columns
    try testing.expectEqual(@as(u8, 201), img.suh[64]);
    try testing.expectEqual(@as(u8, 128), img.svh[0]);
    try testing.expectEqual(@as(u8, 128), img.svh[256 + 0]);
    try testing.expectEqual(@as(usize, 3 * 256), img.svh.len);
    var buf: [128]u8 = undefined;
    const gp: plan.GroupPlan = .{ .proj = .wq_a, .prefix = prefixes[1], .split = .row, .form = .{ .exl3 = .{ .full = try pack.group(prefixes[1], &buf), .part = try (try pack.group(prefixes[1], &buf)).part(.whole, 0, 2), .marker = null } } };
    var gi = try group(a, io, &pack, gp);
    defer gi.deinit(a);
    try testing.expectEqual(@as(u8, 64 + 16 + 15), gi.trellis[(16 + 15) * 96]);
}

test "parallel expert staging matches serial staging byte for byte across strided column splits" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const n_exp = 12;
    var specs: [n_exp * 4]@import("pack.zig").Spec = undefined;
    var nb: [n_exp * 4][56]u8 = undefined;
    var shapes: [n_exp][3]usize = undefined;
    for (0..n_exp) |e| {
        const w: usize = if (e % 3 == 0) 48 else 32;
        shapes[e] = .{ 2, 16, w };
        const base = e * 4;
        specs[base] = .{
            .name = try std.fmt.bufPrint(&nb[base], "layers.0.ffn.experts.{d}.w1.trellis", .{e}),
            .dtype = "I16",
            .shape = &shapes[e],
        };
        specs[base + 1] = .{
            .name = try std.fmt.bufPrint(&nb[base + 1], "layers.0.ffn.experts.{d}.w1.suh", .{e}),
            .dtype = "F16",
            .shape = &.{32},
        };
        specs[base + 2] = .{
            .name = try std.fmt.bufPrint(&nb[base + 2], "layers.0.ffn.experts.{d}.w1.svh", .{e}),
            .dtype = "F16",
            .shape = &.{256},
        };
        specs[base + 3] = .{
            .name = try std.fmt.bufPrint(&nb[base + 3], "layers.0.ffn.experts.{d}.w1.mul1", .{e}),
            .dtype = "I32",
            .shape = &.{},
        };
    }
    const file = try image(a, &specs);
    defer a.free(file);
    const hl = std.mem.readInt(u64, file[0..8], .little);
    var pos: usize = 8 + hl;
    for (0..n_exp) |e| {
        const tile = 2 * shapes[e][2];
        for (0..2 * 16) |ti| {
            @memset(file[pos + ti * tile ..][0..tile], @truncate(e * 31 + ti * 7 + 3));
        }
        pos += 2 * 16 * tile;
        @memset(file[pos..][0..64], @truncate(100 + e));
        pos += 64;
        for (0..256) |j| file[pos + 2 * j] = @truncate(e + j);
        pos += 512 + 4;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "x.safetensors", .data = file });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var pack = try Pack.open(a, io, dir);
    defer pack.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var parts: [n_exp]exl3.Part = undefined;
    var prefixes: [n_exp][]const u8 = undefined;
    var pbuf: [n_exp][64]u8 = undefined;
    for (0..n_exp) |e| {
        var gbuf: [128]u8 = undefined;
        prefixes[e] = try std.fmt.bufPrint(&pbuf[e], "layers.0.ffn.experts.{d}.w1", .{e});
        parts[e] = try (try pack.group(prefixes[e], &gbuf)).part(.col, 1, 2);
    }
    const lay = try exl3.Layout.of(arena.allocator(), &parts);
    const x: plan.ExpertsPlan = .{
        .proj = .w1,
        .form = .{ .exl3 = .{ .parts = &parts, .prefixes = &prefixes, .layout = lay } },
    };
    var serial = try expertsWithThreads(a, io, &pack, &x, 1);
    defer serial.deinit(a);
    var par = try expertsWithThreads(a, io, &pack, &x, 4);
    defer par.deinit(a);
    try testing.expectEqualSlices(u8, serial.trellis, par.trellis);
    try testing.expectEqualSlices(u8, serial.suh, par.suh);
    try testing.expectEqualSlices(u8, serial.svh, par.svh);
    try testing.expectEqualSlices(i32, serial.k2, par.k2);
    try testing.expectEqualSlices(u64, serial.offsets, par.offsets);
}
