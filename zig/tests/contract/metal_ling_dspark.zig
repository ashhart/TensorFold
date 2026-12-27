//! Ling's DSpark drafter under the contract: a draft's logits plus the Markov product of the token before it.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;

const function = "tf_ling_dspark_markov_row";
const title = "metal ling dspark " ++ function;
const Args = extern struct { vocab: u32, rank: u32, step: u32, pad: u32 = 0 };

/// One source edit each; its gate must turn red.
const Mutation = enum {
    none,
    first_token,
    fp16_sums,

    fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => title,
            .first_token => "control: metal ling dspark markov_row, every draft follows the first token",
            .fp16_sums => "control: metal ling dspark markov_row, the lanes add up in FP16",
        };
    }

    fn gate(m: Mutation) ?g.Gate {
        return switch (m) {
            .none => null,
            .first_token => .shapes,
            .fp16_sums => .sums,
        };
    }

    fn edit(m: Mutation) [2][]const u8 {
        return switch (m) {
            .none => .{ "", "" },
            .first_token => .{ "* e = w1 + ulong(seq[a.step]) * a.rank;", "* e = w1 + ulong(seq[0]) * a.rank;" },
            .fp16_sums => .{ "sum = simd_sum(sum);", "sum = float(simd_sum(half(sum)));" },
        };
    }
};

fn source(a: std.mem.Allocator, m: Mutation) ![]u8 {
    const text = @import("ling_metal").dspark;
    if (m == .none) return a.dupe(u8, text);
    const e = m.edit();
    if (std.mem.count(u8, text, e[0]) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, text, e[0], e[1]);
}

/// Four products a step, a lane's steps, the 32 lanes, then the draft's own logit.
fn depth(s: c.Shape) usize {
    return 4 + (s.k + 127) / 128 + 5 + 1;
}

/// Where gate 4 puts the negative of product i: the other half, one lane on, so no lane cancels by itself.
fn mirror(k: usize, i: usize) usize {
    return k / 2 + (i + 4) % (k / 2);
}

/// A block's five drafts at the drafter's rank; vocabularies that end inside a group of eight, and a whole one.
const served = [_]c.Shape{
    .{ .rows = 5, .n = 1021, .k = 256 },
    .{ .rows = 5, .n = 1024, .k = 256 },
    .{ .rows = 1, .n = 1, .k = 256 },
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    mutation: Mutation,
    pipe: mtl.Pipeline,
    d: ?Dense = null,
    base: []u16 = &.{},
    logits: rig_.Ref = undefined,
    w1: rig_.Ref = undefined,
    w2: rig_.Ref = undefined,
    seq: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, m: Mutation) !Probe {
        const text = try source(a, m);
        defer a.free(text);
        const pipe = try rig_.pipelineWith(device, text, function, .{ .math_functions = .precise });
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .mutation = m, .pipe = pipe };
    }

    fn drop(p: *Probe) void {
        if (p.d) |d| d.deinit();
        p.d = null;
        p.a.free(p.base);
        p.base = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{ .name = p.mutation.name(), .accum = .f32, .depth = depth, .out = .bf16, .served = &served, .tiles = .{ .{}, .{ .size = 8 }, .{} } },
            .ctx = p,
            .vt = &vt,
            .control = p.mutation.gate(),
        };
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or s.k % 4 != 0) return false;
        p.drop();
        const d = try Dense.init(p.a, s, 1);
        p.d = d;
        d.fillX(fill, seed, 2);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6d61726b);
        const rng = prng.random();
        const w2 = try p.a.alloc(u16, s.n * s.k);
        defer p.a.free(w2);
        for (w2) |*w| w.* = c.toBf16(rng.float(f32) * 2 - 1);
        // gate 4: whole products near 2^15 whose halves cancel, all but the first eight's; a partial stays under 2^24.
        // The shared fill's smaller terms need longer rows than a rank of 256 to leave FP16 behind.
        if (fill == .stress) {
            for (0..s.rows) |r| for (0..s.k / 2) |i| {
                const x: f32 = @floatFromInt(129 + 2 * rng.uintLessThan(u32, 63));
                d.x[r * s.k + i] = c.toBf16(x);
                d.x[r * s.k + mirror(s.k, i)] = c.toBf16(if (i < 8) x + 1 else x);
            };
            for (0..s.n) |v| for (0..s.k / 2) |i| {
                const w: f32 = @floatFromInt(129 + 2 * rng.uintLessThan(u32, 63));
                w2[v * s.k + i] = c.toBf16(w);
                w2[v * s.k + mirror(s.k, i)] = c.toBf16(-w);
            };
        }
        for (d.w, w2) |*w, b| w.* = c.fromBf16(b);
        p.base = try p.a.alloc(u16, s.rows * s.n);
        for (p.base) |*b| b.* = if (fill == .stress) 0 else c.toBf16(rng.float(f32) * 32 - 16);

        // draft r follows token rows - 1 - r, whose Markov row is x's row r
        const w1 = try p.a.alloc(u16, s.rows * s.k);
        defer p.a.free(w1);
        const seq = try p.a.alloc(u32, s.rows);
        defer p.a.free(seq);
        for (seq, 0..) |*t, r| {
            t.* = @intCast(s.rows - 1 - r);
            @memcpy(w1[t.* * s.k ..][0..s.k], d.x[r * s.k ..][0..s.k]);
        }
        p.logits = try p.rig.input(std.mem.sliceAsBytes(p.base));
        p.w1 = try p.rig.input(std.mem.sliceAsBytes(w1));
        p.w2 = try p.rig.input(std.mem.sliceAsBytes(w2));
        p.seq = try p.rig.input(std.mem.sliceAsBytes(seq));
        p.out = try p.rig.output(p.base.len * 2);
        return true;
    }

    pub fn count(p: *Probe) usize {
        return p.base.len;
    }

    /// One launch a draft, as a block encodes them.
    pub fn run(p: *Probe) !void {
        const s = p.d.?.shape;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        for ([_]rig_.Ref{ p.logits, p.w1, p.w2, p.seq }, 0..) |r, i| e.setBuffer(r.buf, r.off, @intCast(i));
        for (0..s.rows) |r| {
            e.setBuffer(p.out.buf, p.out.off + r * s.n * 2, 4);
            e.setValue(Args{ .vocab = @intCast(s.n), .rank = @intCast(s.k), .step = @intCast(r) }, 5);
            e.dispatchGroups(mtl.Size.of((s.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        }
        try p.rig.finish(pass);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.d.?.reference(want, mag);
        for (want, mag, p.base) |*w, *m, b| {
            w.* += c.fromBf16(b);
            m.* += @abs(c.fromBf16(b));
        }
    }

    /// Gate 4's logits are zero, so the product is the whole sum.
    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.d.?.simulate(acc, order, out);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for (std.enums.values(Mutation)) |m| {
            if (only) |needle| if (std.mem.indexOf(u8, m.name(), needle) == null) continue;
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.* = try Probe.init(s.a, s.device, s.queue, m);
            errdefer p.deinit();
            try contract.register(s.a, &s.probes, &kernels, p, p.kernel());
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
