//! Batched convolution versus the frozen per-stream kernel, including every output, state and history byte.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ops = @import("inkling2").ops;
const ref = @import("contract_inkling2_ops_ref.zig");
const conv = @import("contract_inkling2_ops_conv.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;

const Entry = struct { form: conv.Form, bf16: bool, record: bool, offset: usize, rewind: bool, fault: bool = false };
pub const entries = blk: {
    var es: [81]Entry = undefined;
    var at = 0;
    for (std.meta.tags(conv.Form)) |form| for ([_]bool{ false, true }) |bf16| {
        for ([_]bool{ false, true }) |record| for ([_]usize{ 0, 4096 }) |offset| {
            for ([_]bool{ false, true }) |rewind| {
                es[at] = .{ .form = form, .bf16 = bf16, .record = record, .offset = offset, .rewind = rewind };
                at += 1;
            }
        };
    };
    es[80] = es[0];
    es[80].record = true;
    es[80].fault = true;
    break :blk es;
};
const names = blk: {
    @setEvalBranchQuota(300000);
    var ns: [entries.len][]const u8 = undefined;
    for (entries, 0..) |e, i| ns[i] = std.fmt.comptimePrint(
        "inkling2 conv bytes {s} {s} record={} offset={d} rewind={}{s}",
        .{ @tagName(e.form), if (e.bf16) "bf16" else "fp32", e.record, e.offset, e.rewind, if (e.fault) " control: one history bit" else "" },
    );
    break :blk ns;
};

/// The frozen kernel's ABI predates ConvArgs.hists.
const OldArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    dyn: u64,
    base: u64,
    resid: u64,
    out: u64,
    segs: u64 = 0,
    hist: u64,
    part_stride: i64,
    state_stride: i64 = 0,
    parts: i32,
    x_bf16: i32,
    round_in: i32,
    heads: i32,
    c: i32,
    rows: i32,
    mode: i32,
};

pub const Case = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    kern: *const ops.Kernels,
    old: cuda.Function,
    entry: usize,
    args: ops.ConvArgs = undefined,
    segs: [][4]i32 = &.{},
    histories: []u64 = &.{},
    state: []f32 = &.{},
    hist_init: [][]u8 = &.{},
    output: u64 = 0,
    output_init: []u8 = &.{},
    want: []u8 = &.{},
    sites: u64 = 0,
    backup: u64 = 0,
    total: usize = 0,

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = blk: {
        var v = g.hooks(Case);
        v.release = release;
        break :blk v;
    };

    fn release(ctx: *anyopaque) void {
        const self: *Case = @ptrCast(@alignCast(ctx));
        self.rig.finishGates();
        _ = self.arena.reset(.free_all);
        self.want = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        const e = entries[self.entry];
        const C: usize = if (e.form == .kv_static or e.form == .kv_dynamic) ref.kv_width else ref.hidden;
        const shapes = struct {
            fn served(comptime width: usize) []const c.Shape {
                return &.{ .{ .rows = 1, .n = width, .k = 1 }, .{ .rows = 64, .n = width, .k = 4 }, .{ .rows = 128, .n = width, .k = 8 }, .{ .rows = 8, .n = width, .k = 8 }, .{ .rows = 2048, .n = width, .k = 1 }, .{ .rows = 256, .n = width, .k = 16 } };
            }
        };
        return .{ .ctx = self, .vt = &vt, .control = if (e.fault) .shapes else null, .spec = .{
            .name = names[self.entry],
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .replaces = "frozen tf_ink2_conv before batching, one launch per stream",
            .nan = .{ .stated = "all output, state, private history, padding and rewind bytes equal the frozen schedule" },
            .served = if (C == ref.kv_width) shapes.served(ref.kv_width) else shapes.served(ref.hidden),
        } };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const e = entries[self.entry];
        const C = shape.n;
        if (shape.rows == 0 or shape.k == 0 or shape.k > 16) return false;
        const ns = @min(shape.k, shape.rows);
        const residual = e.form == .attn or e.form == .attn_boundary or e.form == .mlp;
        const np: usize = if (residual and !e.bf16) 2 else 1;
        const rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try ref.f32s(a, rng, np * rows * C, -4, 4);
        if (fill == .nonfinite) ref.plant(f32, x, @min(rows, 4), C, ref.asF32);
        const xb = try a.alloc(u16, x.len);
        for (xb, x) |*b, v| b.* = c.toBf16(v);
        self.state = try ref.f32s(a, rng, 16 * 3 * C, -4, 4);
        self.segs = try a.alloc([4]i32, ns);
        self.histories = try a.alloc(u64, ns);
        self.hist_init = try a.alloc([]u8, ns);
        const out_size: usize = if (e.form == .attn or e.form == .attn_boundary) 4 else 2;
        self.output_init = try a.alloc(u8, rows * C * out_size);
        @memset(self.output_init, 0xff);
        self.output = try self.rig.output(self.output_init.len);
        self.args = .{
            .x = if (e.bf16) try ref.input(&self.rig, xb) else try ref.input(&self.rig, x),
            .state = try self.rig.output(self.state.len * 4),
            .w = try ref.input(&self.rig, try ref.bfs(a, rng, 4 * C, -1, 1)),
            .dyn = if (e.form == .kv_dynamic) try ref.input(&self.rig, try ref.f32s(a, rng, rows * 4 * 4, -0.5, 0.5)) else 0,
            .base = if (e.form == .attn) try ref.input(&self.rig, try ref.bfs(a, rng, rows * C, -4, 4)) else 0,
            .resid = if (out_size == 4) self.output else if (e.form == .mlp) try ref.input(&self.rig, try ref.f32s(a, rng, rows * C, -4, 4)) else 0,
            .out = if (out_size == 2) self.output else 0,
            .part_stride = @intCast(rows * C),
            .state_stride = @intCast(3 * C),
            .parts = @intCast(np),
            .x_bf16 = @intFromBool(e.bf16),
            .round_in = @intFromBool(residual),
            .heads = 4,
            .c = @intCast(C),
            .rows = 0,
            .mode = if (e.form == .mlp) 2 else if (residual) 1 else 0,
        };
        var row0: usize = 0;
        self.total = self.output_init.len + self.state.len * 4;
        for (self.segs, self.histories, self.hist_init, 0..) |*sg, *hp, *init, i| {
            const n = if (i + 1 == ns) rows - row0 else 1 + (rows - ns) * (i + 1) / (ns * (ns + 1) / 2);
            sg.* = .{ @intCast(row0), @intCast(n), @intCast(if (ns <= 8) 2 * (ns - i) - 1 else ns - i - 1), 0 };
            init.* = try a.alloc(u8, e.offset + (n + 1) * C * 4 + 64);
            @memset(init.*, 0xa5);
            hp.* = try self.rig.output(init.len);
            self.total += init.len;
            self.args.rows = @max(self.args.rows, @as(i32, @intCast(n)));
            row0 += n;
        }
        self.args.segs = try ref.input(&self.rig, self.segs);
        self.args.hists = if (e.record) try ref.input(&self.rig, self.histories) else 0;
        self.args.hist = if (e.record) e.offset else 0;
        const site = [1]ops.RewindSite{.{ .state = self.args.state, .hist = @intCast(e.offset), .backup = 0, .c = @intCast(C) }};
        self.sites = try ref.input(&self.rig, std.mem.sliceAsBytes(&site));
        self.backup = try ref.input(&self.rig, self.state);
        try self.execute(true);
        self.want = try a.dupe(u8, try self.rig.outputBytes());
        if (!try self.rig.intact()) return error.FrozenConvGuardChanged;
        return true;
    }

    fn execute(self: *Case, old: bool) !void {
        const e = entries[self.entry];
        const C: usize = @intCast(self.args.c);
        try ref.restore(&self.rig, self.output, self.output_init);
        try ref.restore(&self.rig, self.args.state, std.mem.sliceAsBytes(self.state));
        for (self.histories, self.hist_init) |hp, init| try ref.restore(&self.rig, hp, init);
        if (old) {
            for (self.segs, self.histories) |sg, hp| {
                const row0: usize = @intCast(sg[0]);
                const offset = row0 * C;
                const one: OldArgs = .{
                    .x = self.args.x + offset * @as(usize, if (e.bf16) 2 else 4),
                    .state = self.args.state + @as(u64, @intCast(sg[2])) * 3 * C * 4,
                    .w = self.args.w,
                    .dyn = if (self.args.dyn == 0) 0 else self.args.dyn + row0 * 4 * 4 * 4,
                    .base = if (self.args.base == 0) 0 else self.args.base + offset * 2,
                    .resid = if (self.args.resid == 0) 0 else self.args.resid + offset * 4,
                    .out = if (self.args.out == 0) 0 else self.args.out + offset * 2,
                    .hist = if (e.record) hp + e.offset else 0,
                    .part_stride = self.args.part_stride,
                    .parts = self.args.parts,
                    .x_bf16 = self.args.x_bf16,
                    .round_in = self.args.round_in,
                    .heads = 4,
                    .c = self.args.c,
                    .rows = sg[1],
                    .mode = self.args.mode,
                };
                var args: cuda.Args = .{};
                args.add(one);
                try cuda.launch.launch(self.old, .{ .grid = .{ .x = @intCast((C + 127) / 128), .z = @intCast(@divTrunc(sg[1] + 31, 32)) }, .block = .{ .x = 128 } }, self.rig.s, &args);
            }
        } else try ops.conv(self.kern, self.rig.s, self.args, self.segs.len);
        if (e.record and e.rewind) for (self.segs, self.histories) |sg, hp| {
            const slot: usize = @intCast(sg[2]);
            try ops.rewind(self.kern, self.rig.s, self.sites, 1, C, self.backup + slot * 3 * C * 4, hp, slot, 0, @intCast(@divTrunc(sg[1], 2)));
        };
        try self.rig.s.synchronize();
    }

    pub fn run(self: *Case) !void {
        try self.execute(false);
        if (entries[self.entry].fault) {
            const at = self.histories[0] + entries[self.entry].offset;
            var word: [1]u8 = .{(try self.rig.bytes(at, 1))[0] ^ 1};
            try ref.restore(&self.rig, at, &word);
            try self.rig.s.synchronize();
        }
    }
    pub fn count(self: *Case) usize {
        return self.total;
    }
    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn replaced(self: *Case) ![]const u8 {
        return self.want;
    }
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try self.rig.outputBytes(), self.want)) null else "bytes differ from frozen per-stream convolution";
    }
};

test "Inkling conv byte oracle ABI and full registration matrix" {
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(OldArgs));
    try std.testing.expectEqual(@as(usize, 81), entries.len);
    var seen: [5][2][2][2][2]bool = std.mem.zeroes([5][2][2][2][2]bool);
    for (entries[0..80], names[0..80]) |e, name| {
        const cell = &seen[@backingInt(e.form)][@intFromBool(e.bf16)][@intFromBool(e.record)][@intFromBool(e.offset != 0)][@intFromBool(e.rewind)];
        try std.testing.expect(!cell.* and name.len != 0);
        cell.* = true;
    }
    try std.testing.expect(entries[80].fault);
    var fixture: Case = undefined;
    fixture.entry = 0;
    const registered = fixture.kernel();
    try std.testing.expect(registered.vt.replaced != null);
}

test "Inkling conv byte oracle releases frozen buffers between registrations" {
    const Fake = struct {
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    var fixture: Case = .{
        .rig = .{ .gpu = .{ .d = &d, .ctx = undefined, .gpa = std.testing.allocator, .io = undefined }, .s = .{ .d = &d, .handle = null } },
        .arena = .init(std.testing.allocator),
        .kern = undefined,
        .old = undefined,
        .entry = 0,
    };
    defer fixture.deinit();
    fixture.want = try fixture.arena.allocator().alloc(u8, 8192);
    try fixture.rig.outs.resize(std.testing.allocator, 8192);
    const registered = fixture.kernel();
    registered.vt.release.?(registered.ctx);
    try std.testing.expectEqual(@as(usize, 0), fixture.want.len);
    try std.testing.expectEqual(@as(usize, 0), fixture.rig.outs.capacity);
}
