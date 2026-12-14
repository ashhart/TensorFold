//! Batched multi-lane PLE conv, tail shift, and tap copy against their per-lane predecessors, plus planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const parts = flash.batch_state;

pub const Kind = enum { conv, shift, taps };
pub const Entry = struct { kind: Kind, fault: bool = false };
pub const entries = [_]Entry{
    .{ .kind = .conv },
    .{ .kind = .shift },
    .{ .kind = .taps },
    .{ .kind = .conv, .fault = true },
    .{ .kind = .shift, .fault = true },
    .{ .kind = .taps, .fault = true },
};

pub const max_lanes = parts.attn_lanes;
pub const PleLane = extern struct { tail: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
const streams: usize = 4;
const ple_taps: usize = 4;
const ple_dil: usize = 3;
const tail_n: usize = (ple_taps - 1) * ple_dil;
const eps: f32 = 1e-6;
const tap_slots: usize = 5;
const tap_idx: usize = 2;

comptime {
    std.debug.assert(@sizeOf(PleLane) == 16);
}

const Cfg = struct { rows: usize = 0, row0: usize = 0, active: bool = true };

fn noSums(_: c.Shape) usize {
    return 0;
}

const conv_served = [_]c.Shape{
    .{ .rows = 2, .n = 10240, .k = ple_taps },
    .{ .rows = 1, .n = 10240, .k = ple_taps },
    .{ .rows = 5, .n = 10240, .k = ple_taps },
    .{ .rows = max_lanes, .n = 10240, .k = ple_taps },
    .{ .rows = 5, .n = 8192, .k = ple_taps },
};

const shift_served = [_]c.Shape{
    .{ .rows = 2, .n = 10240, .k = tail_n },
    .{ .rows = 1, .n = 10240, .k = tail_n },
    .{ .rows = 5, .n = 10240, .k = tail_n },
    .{ .rows = max_lanes, .n = 10240, .k = tail_n },
    .{ .rows = 5, .n = 8192, .k = tail_n },
};

const taps_served = [_]c.Shape{
    .{ .rows = 2, .n = 2560, .k = tap_slots },
    .{ .rows = 1, .n = 2560, .k = tap_slots },
    .{ .rows = 5, .n = 2560, .k = tap_slots },
    .{ .rows = max_lanes, .n = 2560, .k = tap_slots },
    .{ .rows = 5, .n = 2048, .k = tap_slots },
};

pub fn symbol(kind: Kind) []const u8 {
    return switch (kind) {
        .conv => "fn_ple_conv_lanes",
        .shift => "fn_ple_shift_lanes",
        .taps => "fn_copy_taps_lanes",
    };
}

pub fn spec(entry: Entry) c.Spec {
    if (entry.fault) return switch (entry.kind) {
        .conv => .{ .name = "control: cuda flashnext fn_ple_conv_lanes wrong dilation/tail", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control perturbs dilation/tail against per-lane fn_ple_conv" }, .replaces = "fn_ple_conv a lane", .in_place = true, .served = &conv_served },
        .shift => .{ .name = "control: cuda flashnext fn_ple_shift_lanes wrong taps", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control perturbs taps against per-lane fn_shift_window" }, .replaces = "fn_shift_window a lane", .in_place = true, .served = &shift_served },
        .taps => .{ .name = "control: cuda flashnext fn_copy_taps_lanes wrong dst_off", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "control perturbs dst_off against per-lane fn_copy_cols" }, .replaces = "fn_copy_cols a lane", .served = &taps_served },
    };
    return switch (entry.kind) {
        .conv => .{ .name = "cuda flashnext PLE conv lanes fn_ple_conv_lanes", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "every lane's HOUT and NROW bit-equal to per-lane fn_ple_conv" }, .replaces = "fn_ple_conv a lane", .in_place = true, .served = &conv_served },
        .shift => .{ .name = "cuda flashnext PLE tail shift lanes fn_ple_shift_lanes", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "every lane's PLE tail bit-equal to per-lane fn_shift_window" }, .replaces = "fn_shift_window a lane", .in_place = true, .served = &shift_served },
        .taps => .{ .name = "cuda flashnext tap copy lanes fn_copy_taps_lanes", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "every lane's tap buffer bit-equal to per-lane fn_copy_cols (null tail untouched)" }, .replaces = "fn_copy_cols a lane", .served = &taps_served },
    };
}

pub const Fns = struct {
    ple_conv: cuda.Function,
    ple_conv_lanes: cuda.Function,
    shift: cuda.Function,
    ple_shift_lanes: cuda.Function,
    copy_cols: cuda.Function,
    copy_taps_lanes: cuda.Function,
};

pub const PleLanes = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: *const Fns,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    cfg: [max_lanes]Cfg = @splat(.{}),
    total_rows: usize = 0,
    /// conv: gated, pss, nc, cw, tails; shift: nrow, init_tails; taps: src.
    ins: [5]u64 = @splat(0),
    dev_lanes: u64 = 0,
    dev_lanes_fault: u64 = 0,
    out: u64 = 0,
    len: usize = 0,
    base: u64 = 0,
    fresh: ?[]u8 = null,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *PleLanes) void {
        if (self.fresh) |f| self.rig.gpu.gpa.free(f);
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn kernel(self: *PleLanes) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault) .shapes else null };
    }

    const vt = g.hooks(PleLanes);

    fn f32s(self: *PleLanes, n: usize, r: std.Random, lo: f32, hi: f32) ![]f32 {
        const v = try self.rig.gpu.gpa.alloc(f32, n);
        for (v) |*x| x.* = lo + r.float(f32) * (hi - lo);
        return v;
    }

    fn bfs(self: *PleLanes, n: usize, r: std.Random, lo: f32, hi: f32) ![]u16 {
        const v = try self.rig.gpu.gpa.alloc(u16, n);
        for (v) |*x| x.* = c.toBf16(lo + r.float(f32) * (hi - lo));
        return v;
    }

    fn lanes(self: *const PleLanes) []const Cfg {
        return self.cfg[0..self.shape.rows];
    }

    fn plan(self: *PleLanes, r: std.Random) void {
        var row0: usize = 0;
        for (self.cfg[0..self.shape.rows], 0..) |*x, i| {
            const rows = if (self.shape.rows == max_lanes) 1 + (i % 6) else 1 + r.uintLessThan(usize, 14);
            // Leave every third non-first lane inactive on tap copies so the null-tail guard is exercised.
            const active = if (self.entry.kind == .taps and i > 0 and i % 3 == 2) false else true;
            x.* = .{ .rows = rows, .row0 = row0, .active = active };
            row0 += rows;
        }
        self.total_rows = row0;
    }

    fn widest(self: *const PleLanes) usize {
        var w: usize = 0;
        for (self.lanes()) |x| w = @max(w, x.rows);
        return w;
    }

    fn admitted(self: *const PleLanes, shape: c.Shape) bool {
        if (shape.rows == 0 or shape.rows > max_lanes) return false;
        return switch (self.entry.kind) {
            .conv => (shape.n == 10240 or shape.n == 8192) and shape.k == ple_taps,
            .shift => (shape.n == 10240 or shape.n == 8192) and shape.k == tail_n,
            .taps => (shape.n == 2560 or shape.n == 2048) and shape.k == tap_slots,
        };
    }

    fn buildTable(self: *const PleLanes, o: u64, swap_first_two: bool) [max_lanes]PleLane {
        var t: [max_lanes]PleLane = @splat(.{});
        const nl = self.shape.rows;
        const w = self.shape.n;
        const tail_bytes = tail_n * w * 2;
        const pitch_bytes = tap_slots * w * 2;
        for (self.lanes(), t[0..nl], 0..) |x, *l, i| {
            l.* = .{ .row0 = @intCast(x.row0), .rows = @intCast(x.rows) };
            switch (self.entry.kind) {
                .conv => l.tail = self.ins[4] + i * tail_bytes,
                .shift => l.tail = o + i * tail_bytes,
                .taps => l.tail = if (x.active) o + x.row0 * pitch_bytes else 0,
            }
        }
        if (swap_first_two and nl >= 2) {
            const tmp = t[0].tail;
            t[0].tail = t[1].tail;
            t[1].tail = tmp;
        }
        return t;
    }

    pub fn prepare(self: *PleLanes, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        if (self.fresh) |f| self.rig.gpu.gpa.free(f);
        self.fresh = null;
        self.shape = shape;
        self.len = 0;
        if (!self.admitted(shape)) return false;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x706c656c);
        const r = prng.random();
        const a = self.rig.gpu.gpa;
        const bad = fill == .nonfinite;
        self.plan(r);
        const m = self.total_rows;
        const nl = shape.rows;
        const w = shape.n;
        switch (self.entry.kind) {
            .conv => {
                const gated = try self.bfs(m * w, r, -1, 1);
                defer a.free(gated);
                const pss = try self.f32s(m * streams, r, 0.25, 4.0);
                defer a.free(pss);
                const nc = try self.f32s(w, r, 0.5, 1.5);
                defer a.free(nc);
                const cw = try self.bfs(w * ple_taps, r, -0.5, 0.5);
                defer a.free(cw);
                const tails = try self.bfs(nl * tail_n * w, r, -1, 1);
                defer a.free(tails);
                const h = try self.bfs(m * w, r, -1, 1);
                defer a.free(h);
                if (bad) {
                    gated[3] = c.toBf16(std.math.nan(f32));
                    pss[0] = std.math.inf(f32);
                    tails[7] = c.toBf16(-std.math.inf(f32));
                    h[(m - 1) * w + 5] = c.toBf16(std.math.inf(f32));
                }
                for ([_][]const u8{
                    std.mem.sliceAsBytes(gated),
                    std.mem.sliceAsBytes(pss),
                    std.mem.sliceAsBytes(nc),
                    std.mem.sliceAsBytes(cw),
                    std.mem.sliceAsBytes(tails),
                }, 0..) |b, i| self.ins[i] = try self.rig.input(b);
                self.len = 2 * m * w * 2;
                self.fresh = try a.dupe(u8, std.mem.sliceAsBytes(h));
            },
            .shift => {
                const rows_in = try self.bfs(m * w, r, -1, 1);
                defer a.free(rows_in);
                const tails = try self.bfs(nl * tail_n * w, r, -1, 1);
                defer a.free(tails);
                if (bad) {
                    rows_in[5] = c.toBf16(std.math.nan(f32));
                    tails[11] = c.toBf16(-std.math.inf(f32));
                }
                self.ins[0] = try self.rig.input(std.mem.sliceAsBytes(rows_in));
                self.len = nl * tail_n * w * 2;
                self.fresh = try a.dupe(u8, std.mem.sliceAsBytes(tails));
            },
            .taps => {
                const src = try self.bfs(m * w, r, -1, 1);
                defer a.free(src);
                if (bad) {
                    src[1] = c.toBf16(std.math.nan(f32));
                    src[w - 1] = c.toBf16(std.math.inf(f32));
                }
                self.ins[0] = try self.rig.input(std.mem.sliceAsBytes(src));
                self.len = m * tap_slots * w * 2;
            },
        }
        self.out = try self.rig.output(self.len);
        const tab = self.buildTable(self.out, false);
        self.dev_lanes = try self.rig.input(std.mem.sliceAsBytes(tab[0..nl]));
        const tab_fault = self.buildTable(self.out, true);
        self.dev_lanes_fault = try self.rig.input(std.mem.sliceAsBytes(tab_fault[0..nl]));
        self.base = try self.rig.scratch(self.len);
        return true;
    }

    fn cint(v: usize) c_int {
        return @intCast(v);
    }

    fn restore(self: *PleLanes, o: u64) !void {
        const f = self.fresh orelse return;
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = o, .len = f.len }).upload(0, f);
    }

    fn ours(self: *PleLanes, o: u64) !void {
        const nl: u32 = @intCast(self.shape.rows);
        const w = self.shape.n;
        const m = self.total_rows;
        const rows_grid: u32 = @intCast(@max(@as(usize, 8), self.widest()));
        var a: cuda.Args = .{};
        switch (self.entry.kind) {
            .conv => {
                const d = w / streams;
                const nrow = o + m * w * 2;
                const use_swap = self.entry.fault and nl >= 2;
                const dil: usize = if (self.entry.fault and nl < 2) ple_dil - 1 else ple_dil;
                for ([_]u64{ self.ins[0], self.ins[1], self.ins[2], self.ins[3], o, o, nrow }) |v| a.add(v);
                a.add(eps);
                for ([_]usize{ d, streams, ple_taps, dil }) |v| a.add(cint(v));
                a.add(if (use_swap) self.dev_lanes_fault else self.dev_lanes);
                try cuda.launch.launch(self.f.ple_conv_lanes, .{ .grid = .{ .x = rows_grid, .y = @intCast((w + 511) / 512), .z = nl }, .block = .{ .x = 512 } }, self.rig.s, &a);
            },
            .shift => {
                const nt = if (self.entry.fault) tail_n - 1 else tail_n;
                a.add(self.ins[0]);
                a.add(@as(i64, @intCast(w)));
                a.add(cint(nt));
                a.add(cint(w));
                a.add(self.dev_lanes);
                try cuda.launch.launch(self.f.ple_shift_lanes, .{ .grid = .{ .x = @intCast((w + 255) / 256), .y = nl }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
            .taps => {
                const off = if (self.entry.fault) (tap_idx + 1) * w else tap_idx * w;
                a.add(self.ins[0]);
                a.add(@as(i64, @intCast(off)));
                a.add(@as(i64, @intCast(tap_slots * w)));
                a.add(cint(w));
                a.add(self.dev_lanes);
                try cuda.launch.launch(self.f.copy_taps_lanes, .{ .grid = .{ .x = @intCast((w + 255) / 256), .y = rows_grid, .z = nl }, .block = .{ .x = 256 } }, self.rig.s, &a);
            },
        }
    }

    fn theirs(self: *PleLanes, o: u64) !void {
        const t = self.buildTable(o, false);
        const w = self.shape.n;
        const m = self.total_rows;
        for (self.lanes(), t[0..self.shape.rows]) |x, l| {
            var a: cuda.Args = .{};
            switch (self.entry.kind) {
                .conv => {
                    const d = w / streams;
                    const row_off = x.row0 * w * 2;
                    const nrow = o + m * w * 2 + row_off;
                    for ([_]u64{ self.ins[0] + row_off, self.ins[1] + x.row0 * streams * 4, self.ins[2], l.tail, self.ins[3], o + row_off, o + row_off, nrow }) |v| a.add(v);
                    a.add(eps);
                    for ([_]usize{ d, streams, ple_taps, ple_dil }) |v| a.add(cint(v));
                    try cuda.launch.launch(self.f.ple_conv, .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast((w + 511) / 512) }, .block = .{ .x = 512 } }, self.rig.s, &a);
                },
                .shift => {
                    a.add(l.tail);
                    a.add(self.ins[0] + x.row0 * w * 2);
                    a.add(@as(i64, @intCast(w)));
                    a.add(cint(x.rows));
                    a.add(cint(tail_n));
                    a.add(cint(w));
                    try cuda.launch.launch(self.f.shift, .{ .grid = .{ .x = @intCast((w + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &a);
                },
                .taps => {
                    if (l.tail == 0) continue;
                    a.add(self.ins[0] + x.row0 * w * 2);
                    a.add(@as(i64, @intCast(w)));
                    a.add(l.tail + tap_idx * w * 2);
                    a.add(@as(i64, @intCast(tap_slots * w)));
                    a.add(cint(w));
                    try cuda.launch.launch(self.f.copy_cols, .{ .grid = .{ .x = @intCast((w + 255) / 256), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
                },
            }
        }
    }

    pub fn run(self: *PleLanes) !void {
        try self.restore(self.out);
        try self.ours(self.out);
        try self.rig.s.synchronize();
    }

    fn baseline(self: *PleLanes) ![]const u8 {
        const ff = try self.rig.gpu.gpa.alloc(u8, self.len);
        defer self.rig.gpu.gpa.free(ff);
        @memset(ff, 0xff);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.len }).upload(0, ff);
        try self.restore(self.base);
        try self.theirs(self.base);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.len);
    }

    pub fn replaced(self: *PleLanes) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *PleLanes, gate: g.Gate) !?[]const u8 {
        _ = gate;
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from the per-lane predecessor from byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *PleLanes) usize {
        return self.len;
    }

    pub fn reference(_: *PleLanes, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

test "Flash Next CUDA PLE/tail/tap lane contract covers 3 kernels and 3 planted controls" {
    std.mem.doNotOptimizeAway(&PleLanes.vt);
    try std.testing.expectEqual(@as(usize, 6), entries.len);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(PleLane));
    for (entries) |e| {
        const s = spec(e);
        try std.testing.expect(std.mem.indexOf(u8, s.name, symbol(e.kind)) != null);
        try std.testing.expect(s.replaces != null);
    }
}
