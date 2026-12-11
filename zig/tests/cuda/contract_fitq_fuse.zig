//! `fitq-contract`'s fused producers (fitq_fuse.cu): each replaces tf_q35_norm or tf_q35_mlp_act then tf_fitq_rot.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("fitq_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const fq = cuda.fitq;

pub const Kind = enum { norm, act };
/// Planted fault: the fused launch's producer at half its input block.
pub const Fault = enum { none, half };
pub const Entry = struct { kind: Kind, fault: Fault = .none };
pub const entries = [_]Entry{ .{ .kind = .norm }, .{ .kind = .act }, .{ .kind = .norm, .fault = .half } };

fn noDepth(_: c.Shape) usize {
    return 0;
}

// rows x D x rot_in: attention / DeltaNet / MLP inputs (D 2048) and down's (D 6144) at blocks 2048 and 128
const norm_served = [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 2048 }, .{ .rows = 16, .n = 2048, .k = 128 }, .{ .rows = 136, .n = 2048, .k = 2048 } };
const act_served = [_]c.Shape{ .{ .rows = 1, .n = 6144, .k = 2048 }, .{ .rows = 16, .n = 6144, .k = 2048 }, .{ .rows = 8, .n = 6144, .k = 128 }, .{ .rows = 136, .n = 6144, .k = 2048 } };

pub fn spec(e: Entry) c.Spec {
    const norm = e.kind == .norm;
    return .{
        .name = if (e.fault == .half) "control: FITQ fused producer at half its input block" else if (norm) "cuda fitq_fuse tf_fitq_norm" else "cuda fitq_fuse tf_fitq_act",
        .accum = .none,
        .depth = noDepth,
        .out = .raw,
        .replaces = if (norm) "tf_q35_norm then tf_fitq_rot" else "tf_q35_mlp_act then tf_fitq_rot",
        .nan = .{ .stated = "as the row kernel then the producer: a non-finite row gives int8 zeros, sum 0 and absmax NaN" },
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, .{}, .{} },
        .served = if (norm) &norm_served else &act_served,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "the row kernel's own sums, then the producer's exact int8 sum" },
    };
}

/// One fused call's buffers: H (norm) or GATE / UP, X or act, group sums, int8 rows, absmax, sums.
pub const Case = struct {
    rig: Rig,
    k: *const fq.Kernels,
    row_fn: cuda.Function,
    entry: Entry,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    in0: []u16 = &.{},
    stale: []u16 = &.{},
    p_in: [2]u64 = .{ 0, 0 },
    w: u64 = 0,
    signs: u64 = 0,
    out: [6]u64 = @splat(0),
    lens: [6]usize = @splat(0),
    base: [6]u64 = @splat(0),

    pub fn deinit(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    /// Gates done: the last prepare's host rows go (prepare makes them again).
    pub fn finishGates(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.arena = null;
        self.in0 = &.{};
        self.stale = &.{};
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault == .half) .shapes else null };
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const d: u32 = @intCast(s.n);
        const rot_in: u32 = @intCast(s.k);
        const site: fq.fuse.Site = if (self.entry.kind == .norm) .norm else .act;
        if (s.rows == 0 or !std.math.isPowerOfTwo(rot_in) or self.k.fused.function(site, d, rot_in) == null) return false;
        if (self.entry.fault == .half and rot_in < 4) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = s;
        const n = s.rows * d;
        self.in0 = try a.alloc(u16, n);
        const in1 = try a.alloc(u16, n);
        self.stale = try a.alloc(u16, n);
        for (self.in0, in1, self.stale, 0..) |*x, *y, *z, i| {
            x.* = ref.inVal(seed, i / d, i % d);
            y.* = ref.inVal(seed + 1, i / d, i % d);
            z.* = ref.inVal(seed + 2, i / d, i % d);
        }
        if (fill == .nonfinite) for ([_]u16{ 0x7FC0, 0x7F80, 0xFF80 }, 1..) |v, r| {
            if (r < s.rows) self.in0[r * d + (r * 7) % d] = v;
        };
        const w = try a.alloc(u16, d);
        for (w, 0..) |*x, i| x.* = ref.f2bf(0.5 + @as(f32, @floatFromInt(ref.rndWord(seed + 3, i) % 1024)) / 1024.0);
        const sg = try a.alloc(u32, d / 32);
        for (sg, 0..) |*v, i| v.* = ref.rndWord(seed + 4, i);
        const ldq = fq.rowPitch(d);
        self.lens = .{ n * 2, n * 2, n / 64 * 4, s.rows * ldq, s.rows * 4, s.rows * 4 };
        // the norm adds R into H in place: H is an output, set to its prepared rows by each run
        if (self.entry.kind == .norm) {
            self.p_in = .{ 0, try self.rig.input(std.mem.sliceAsBytes(in1)) };
        } else self.p_in = .{ try self.rig.input(std.mem.sliceAsBytes(self.in0)), try self.rig.input(std.mem.sliceAsBytes(in1)) };
        self.w = try self.rig.input(std.mem.sliceAsBytes(w));
        self.signs = if (rot_in > 1) try self.rig.input(std.mem.sliceAsBytes(sg)) else 0;
        for (&self.out, &self.base, self.lens) |*o, *b, len| {
            o.* = try self.rig.output(len);
            b.* = try self.rig.scratch(len);
        }
        return true;
    }

    /// Sets H (norm) and X / act rows to prepared bytes: padding rows' stale values and norm's input.
    fn restore(self: *Case, at: [6]u64) !void {
        const view = struct {
            fn of(r: *Rig, p: u64, len: usize) cuda.DeviceBuffer {
                return .{ .d = r.gpu.d, .ptr = p, .len = len };
            }
        };
        // the norm's H is its input; the SiLU rows write no H, so that slot holds the same poison on both paths
        const h = view.of(&self.rig, at[0], self.lens[0]);
        if (self.entry.kind == .norm) try h.upload(0, std.mem.sliceAsBytes(self.in0)) else try h.fill8(0xff, self.rig.s.handle);
        try view.of(&self.rig, at[1], self.lens[1]).upload(0, std.mem.sliceAsBytes(self.stale));
        for (at[2..], self.lens[2..]) |p, len| try view.of(&self.rig, p, len).fill8(0xff, self.rig.s.handle);
    }

    fn rows(self: *Case, at: [6]u64) fq.Rows {
        return .{ .xq = at[3], .ldx = fq.rowPitch(@intCast(self.shape.n)), .amax = at[4], .sum = at[5] };
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        const d: u32 = @intCast(s.n);
        try self.restore(self.out);
        const rot: u32 = @intCast(if (self.entry.fault == .half) s.k / 2 else s.k);
        const feed: fq.fuse.Feed = .{ .rot_in = rot, .signs = if (rot > 1) self.signs else 0, .x = self.rows(self.out) };
        if (self.entry.kind == .norm) {
            const m: fq.fuse.Norm = .{ .h = self.out[0], .r = self.p_in[1], .w = self.w, .x = self.out[1], .eps = 1e-6, .d = d, .params = 0, .xs = self.out[2] };
            try self.k.fused.norm(self.rig.s, m, @intCast(s.rows), 0, feed);
        } else {
            const m: fq.fuse.Act = .{ .gate = self.p_in[0], .up = self.p_in[1], .out = self.out[1], .d = d, .params = 0, .xs = self.out[2] };
            try self.k.fused.act(self.rig.s, m, @intCast(s.rows), feed);
        }
        try self.rig.s.synchronize();
    }

    /// The replaced pair on the same inputs, in scratch buffers laid out as the outputs.
    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.shape;
        const d: u32 = @intCast(s.n);
        const n = s.rows * s.n;
        try self.restore(self.base);
        var args: cuda.Args = .{};
        if (self.entry.kind == .norm) {
            for ([_]u64{ self.base[0], self.p_in[1], self.w, self.base[1] }) |p| args.add(p);
            args.add(@as(f32, 1e-6));
            args.add(@as(i32, @intCast(d)));
            args.add(@as(u64, 0));
            args.add(self.base[2]);
            try cuda.launch.launch(self.row_fn, .{ .grid = .{ .x = @intCast(s.rows), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else {
            for ([_]u64{ self.p_in[0], self.p_in[1], self.base[1] }) |p| args.add(p);
            args.add(@as(i64, @intCast(n)));
            args.add(@as(u64, 0));
            args.add(@as(i32, @intCast(d)));
            args.add(self.base[2]);
            try cuda.launch.launch(self.row_fn, .{ .grid = .{ .x = @intCast((n + 1023) / 1024), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        }
        const rot: u32 = @intCast(s.k);
        try self.k.produce(self.rig.s, self.base[1], d, d, rot, if (rot > 1) self.signs else 0, 0, 0, self.rows(self.base), @intCast(s.rows), 0);
        const a = self.arena.?.allocator();
        var all: std.ArrayList(u8) = .empty;
        for (self.base, self.lens) |p, len| try all.appendSlice(a, try self.rig.bytes(p, len));
        return all.items;
    }

    pub fn count(self: *Case) usize {
        var n: usize = 0;
        for (self.lens) |len| n += len;
        return n;
    }

    pub fn reference(_: *Case, out: []f64, mag: []f64) !void {
        @memset(out, 0);
        @memset(mag, 0);
    }

    /// Gate 1's stated rule: the outputs equal the replaced pair's bytes on rows holding NaN and infinities.
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.arena.?.allocator().dupe(u8, try self.rig.outputBytes());
        return if (std.mem.eql(u8, got, try self.replaced())) null else "outputs differ from the row kernel then the producer";
    }
};

/// The fused cases of `fitq-contract`, each with TensorFold's own row kernel (qwen35 image) for its baseline.
pub fn cases(gpu: anytype, s: cuda.Stream, k: *const fq.Kernels, mod: *const cuda.Module, out: []Case) !void {
    for (entries, out) |e, *x| x.* = .{
        .rig = .{ .gpu = gpu, .s = s },
        .k = k,
        .row_fn = try mod.function(if (e.kind == .norm) "tf_q35_norm" else "tf_q35_mlp_act"),
        .entry = e,
    };
}

test "FITQ fused contract: two production entries replacing their pair, one control at the shapes gate" {
    try std.testing.expectEqual(@as(usize, 3), entries.len);
    try std.testing.expect(spec(.{ .kind = .norm }).replaces != null);
    try std.testing.expectEqual(@as(usize, 136), spec(.{ .kind = .act }).served[3].rows);
}
