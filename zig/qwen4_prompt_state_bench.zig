//! Arguments are production GDN, isolated prompt GDN and production PLE fatbin paths, in that order.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("src/families/qwen4/cuda_gdn.zig");
const ple = @import("src/families/qwen4/cuda_ple.zig");
const Config = @import("src/families/qwen4/config.zig").Config;
const Range = @import("core").weight_only.Range;
const Backend = @import("src/families/qwen4/cuda_storage.zig").Backend(cuda);
const Gdn = gdn.Kernels(cuda);
const Ple = ple.Kernels(cuda);
const Buffer = cuda.DeviceBuffer;
const alloc = std.heap.page_allocator;
const Kind = enum { recurrent, lexical };
const View = struct { buffer: Buffer, offset: usize = 0, len: usize };
const Timing = struct { event: f32, wall: f64 };
const Rig = struct {
    io: std.Io,
    b: *Backend,
    chain: *Gdn,
    prompt: *Gdn,
    lexical: *Ple,
    start: cuda.Event,
    stop: cuda.Event,
};

fn fill(b: *Backend, bytes: usize, fp32: bool, seed: usize) !Buffer {
    const data = try alloc.alloc(u32, bytes / 4);
    defer alloc.free(data);
    var prng = std.Random.DefaultPrng.init(seed + 7117);
    const r = prng.random();
    if (fp32) {
        for (data) |*v| v.* = (r.int(u32) & 0x807fffff) | 0x3e000000;
    } else {
        for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(data))) |*v| v.* = (r.int(u16) & 0x807f) | 0x3e00;
    }
    return b.upload(std.mem.sliceAsBytes(data));
}

const Case = struct {
    rig: *Rig,
    kind: Kind,
    rows: usize,
    d: [14]Buffer = undefined,
    made: usize = 0,
    lengths: [12]usize = undefined,

    fn params(self: *const Case) gdn.Params {
        return .{ .rows = self.rows, .keys = 16, .values = 32, .eps = 1e-6, .weight_flags = 11, .final_only = true };
    }

    fn init(self: *Case) !void {
        const b = self.rig.b;
        const c = self.rig.lexical.c;
        const z = try gdn.sizes(self.params());
        const tail = (c.ple_conv - 1) * c.ngram * c.wide() * 2;
        self.lengths = switch (self.kind) {
            .recurrent => .{ z.projection, z.conv_state, z.conv_weight, z.state, z.scalar, z.scalar, z.norm, z.output, z.sums, z.state, z.conv_state, 0 },
            .lexical => try ple.sizes(c, self.rows, tail, true),
        };
        var sizes: [14]usize = self.lengths ++ .{ self.lengths[1], self.lengths[if (self.kind == .recurrent) 3 else 9] };
        if (self.kind == .recurrent) {
            sizes[9] *= 16;
            sizes[10] *= 16;
        } else {
            sizes[10] = tail + 16 * c.wide() * 2;
            sizes[11] *= 16;
        }
        for (&self.d, sizes, 0..) |*buf, n, i| {
            const fp32 = switch (self.kind) {
                .recurrent => (i >= 2 and i <= 6) or i == 13,
                .lexical => (i >= 2 and i <= 4) or i == 8,
            };
            const input = switch (self.kind) {
                .recurrent => i == 0 or i == 2 or (i >= 4 and i <= 6) or i >= 12,
                .lexical => i == 0 or (i >= 2 and i <= 4) or i == 8 or i >= 12,
            };
            buf.* = if (input) try fill(b, n, fp32, i) else try b.allocate(@max(n, 16));
            self.made += 1;
        }
    }

    fn deinit(self: *Case) void {
        self.rig.b.drain() catch @panic("benchmark completion unproved");
        for (self.d[0..self.made]) |buf| self.rig.b.release(buf);
    }

    fn recurrent(self: *Case, first: usize, n: usize, prompt: bool) !void {
        const b = self.rig.b;
        var p = self.params();
        p.rows = n;
        p.final_only = prompt;
        const z = try gdn.sizes(p);
        var r: [10]Range = undefined;
        for (&r, 0..) |*v, i| v.* = .{ .address = self.d[i].ptr, .len = self.lengths[i] };
        for ([_]usize{ 0, 7, 8 }) |i| {
            const step = r[i].len / self.rows;
            r[i].address += first * step;
            r[i].len = n * step;
        }
        r[9].len = z.snapshots;
        const k = if (prompt) self.rig.prompt else self.rig.chain;
        try k.encode(b.stream, p, r);
        try gdn.saveConv(b, p, View{ .buffer = self.d[10], .len = try gdn.extent(p, z.conv_state) }, View{ .buffer = self.d[0], .offset = first * (z.projection / n), .len = z.projection }, View{ .buffer = self.d[1], .len = z.conv_state });
        if (first + n < self.rows) {
            try b.copy(self.d[3], 0, self.d[9], (n - 1) * z.state, z.state);
            try b.copy(self.d[1], 0, self.d[10], (n - 1) * z.conv_state, z.conv_state);
        }
    }

    fn lexical(self: *Case, first: usize, n: usize, prompt: bool) !void {
        const b = self.rig.b;
        const k = self.rig.lexical;
        const tail = self.lengths[9];
        var v: [12]Ple.View = undefined;
        for (&v, try ple.sizes(k.c, n, tail, prompt), 0..) |*slot, len, i| slot.* = .{ .buffer = &self.d[i], .len = len };
        for ([_]usize{ 0, 1, 5, 6, 7 }) |i| v[i].offset = first * (v[i].len / n);
        if (prompt) try k.encodePrompt(b, n, v, tail) else try k.encode(b, n, v, tail);
        if (first + n < self.rows) try b.copy(self.d[9], 0, self.d[11], (n - 1) * tail, tail);
    }

    fn run(self: *Case, prompt: bool) !Timing {
        const r = self.rig;
        const b = r.b;
        const other: usize = if (self.kind == .recurrent) 3 else 9;
        try b.copy(self.d[1], 0, self.d[12], 0, self.lengths[1]);
        try b.copy(self.d[other], 0, self.d[13], 0, self.lengths[other]);
        try b.drain();
        const t0 = std.Io.Clock.awake.now(r.io);
        try r.start.record(b.stream);
        var first: usize = 0;
        while (first < self.rows) {
            const n = if (prompt) self.rows else @min(self.rows - first, 16);
            switch (self.kind) {
                .recurrent => try self.recurrent(first, n, prompt),
                .lexical => try self.lexical(first, n, prompt),
            }
            first += n;
        }
        try r.stop.record(b.stream);
        try r.stop.synchronize();
        const ns = t0.durationTo(std.Io.Clock.awake.now(r.io)).nanoseconds;
        return .{ .wall = @as(f64, @floatFromInt(ns)) / 1e6, .event = try r.start.elapsedMs(r.stop) };
    }

    fn check(self: *Case) !void {
        const ids: []const usize = if (self.kind == .recurrent) &.{ 7, 8, 9, 10 } else &.{ 1, 5, 6, 7, 11 };
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var expected: [12][]u8 = undefined;
        _ = try self.run(false);
        for (ids) |i| {
            const n = self.lengths[i];
            const offset = if (i >= 9) ((self.rows - 1) % 16) * n else 0;
            expected[i] = try a.alloc(u8, n);
            try self.d[i].download(offset, expected[i]);
            if (i >= 9) {
                // A one-row-early commit must fail for each state component, even across a 16-row boundary.
                const stale = try a.alloc(u8, n);
                const prior: usize = switch (i) {
                    9 => 3,
                    10 => 1,
                    11 => 9,
                    else => unreachable,
                };
                if (offset == 0) try self.d[prior].download(0, stale) else try self.d[i].download(offset - n, stale);
                if (std.mem.eql(u8, expected[i], stale)) return error.StateControlMiss;
            }
            try self.rig.b.zero(self.d[i], 0, self.d[i].len);
        }
        _ = try self.run(true);
        for (ids) |i| {
            const actual = try alloc.alloc(u8, self.lengths[i]);
            defer alloc.free(actual);
            try self.d[i].download(0, actual);
            if (!std.mem.eql(u8, expected[i], actual)) {
                std.debug.print("{t} rows={d} view={d} first differing byte={d}\n", .{ self.kind, self.rows, i, std.mem.indexOfDiff(u8, expected[i], actual).? });
                return error.PromptParity;
            }
            if (i >= 9) {
                for (1..16) |frame| {
                    try self.d[i].download(frame * actual.len, actual);
                    if (!std.mem.allEqual(u8, actual, 0)) return error.PromptFrameOverwrite;
                }
            }
        }
        if (self.rows >= 2) {
            const row = self.lengths[0] / self.rows;
            const start = (self.rows - 2) * row;
            const pair = try a.alloc(u8, 2 * row);
            try self.d[0].download(start, pair);
            try self.d[0].upload(start, pair[row..]);
            try self.d[0].upload(start + row, pair[0..row]);
            _ = try self.run(true);
            try self.d[0].upload(start, pair);
            const state: usize = if (self.kind == .recurrent) 9 else 11;
            const wrong = try a.alloc(u8, self.lengths[state]);
            try self.d[state].download(0, wrong);
            if (std.mem.eql(u8, expected[state], wrong)) return error.ReorderedRowsControlMiss;
            std.debug.print("reordered final pair RED {t} rows={d}\n", .{ self.kind, self.rows });
        }
        std.debug.print("parity OK {t} rows={d}\n", .{ self.kind, self.rows });
    }

    fn measure(self: *Case) !void {
        const bytes = if (self.kind == .recurrent) self.lengths[9] + self.lengths[10] else self.lengths[11];
        for (0..5) |round| for (0..2) |arm| {
            const prompt = (round + arm) % 2 == 1;
            const t = try self.run(prompt);
            std.debug.print("{t},{d},{d},{s},{d:.4},{d:.4},{d}\n", .{ self.kind, self.rows, round, if (prompt) "prompt" else "chain16", t.event, t.wall, if (prompt) bytes else bytes * self.rows });
        };
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 4) return error.ExpectedThreeFatbins;
    var images: [3][]const u8 = undefined;
    for (&images, args[1..]) |*image, path| image.* = try std.Io.Dir.cwd().readFileAllocOptions(init.io, path, a, .limited(1 << 27), .@"16", null);
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var b: Backend = .{ .driver = &driver, .context = &ctx, .stream = stream };
    var chain = try Gdn.load(&driver, images[0]);
    defer chain.module.unload();
    var prompt = try Gdn.loadPrompt(&driver, images[1]);
    defer prompt.module.unload();
    var c: Config = undefined;
    c.hidden = 2048;
    c.streams = 4;
    c.ple_conv = 4;
    c.ngram = 3;
    c.eps = 1e-6;
    var lexical = try Ple.load(&driver, images[2], &c);
    defer lexical.module.unload();
    var start = try cuda.Event.init(&driver, true);
    defer start.deinit();
    var stop = try cuda.Event.init(&driver, true);
    defer stop.deinit();
    var rig: Rig = .{ .io = init.io, .b = &b, .chain = &chain, .prompt = &prompt, .lexical = &lexical, .start = start, .stop = stop };
    std.debug.print("kind,rows,round,path,event_ms,wall_ms,logical_state_bytes\n", .{});
    for ([_]usize{ 1, 2, 3, 8, 9, 10, 15, 16, 17, 63, 64, 65, 127, 128, 129, 512, 1024, 2048, 4096, 8192 }) |rows| {
        for ([_]Kind{ .recurrent, .lexical }) |kind| {
            var case: Case = .{ .rig = &rig, .kind = kind, .rows = rows };
            defer case.deinit();
            try case.init();
            try case.check();
            if (rows >= 512) try case.measure();
        }
    }
}
