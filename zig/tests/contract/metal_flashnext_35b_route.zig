//! 35B prompt chunk routing: top-8 picks, softmax weights, expert counts, and offsets scan.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const moe = @import("metal_flashnext_35b_moe.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

const NE = moe.NE;
const NL = moe.NL;
const TOPK = moe.TOPK;

fn none(_: c.Shape) usize {
    return 0;
}

fn depth8(_: c.Shape) usize {
    return TOPK;
}

const fp32_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the softmax denominator sums 8 terms: inside the derived bound, margins are not proved" };

pub const Out = enum { pick, wts, cnt };

/// pf_route: row r's 8 largest logits (the lowest id among equals), their bf16 softmax weights, and a count per expert.
pub fn Route(comptime which: Out) type {
    const names = [_][]const u8{ "metal flashnext 35b pf_route, 256 experts, picks", "metal flashnext 35b pf_route, 256 experts, pick weights", "metal flashnext 35b pf_route, 256 experts, expert counts" };
    const faults = [_][]const u8{ ", every pick off by one", ", weights not normalized", ", every pair counted twice" };
    const served = [_]c.Shape{ .{ .rows = 1, .n = NE, .k = TOPK }, .{ .rows = 4, .n = NE, .k = TOPK }, .{ .rows = 16, .n = NE, .k = TOPK } };
    const idx = @backingInt(which);
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        pub const exact = which != .wts;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        logits: []f32 = &.{},
        ids: [16][TOPK]u32 = undefined,
        picked: [16][TOPK]f32 = undefined,
        err: []f64 = &.{},
        refs: [4]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            return .{
                .name = if (control) "control: " ++ names[idx] ++ faults[idx] else names[idx],
                .accum = if (which == .wts) .f32 else .none,
                .depth = if (which == .wts) depth8 else none,
                .out = if (which == .wts) .f32 else .raw,
                .store = if (which == .wts) .bf16 else null,
                .nan = if (which == .wts) .propagate else .{ .stated = "a NaN logit is never picked, and the lowest id wins among equal logits" },
                .served = &served,
                .sums = fp32_sums,
            };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.prompt(a);
            defer a.free(text);
            const edit: ?P.Edit = if (!control) null else switch (which) {
                .pick => .{ .from = "PICK[r * TOPK + kk] = uint(ids[kk]);", .to = "PICK[r * TOPK + kk] = uint(ids[kk]) + 1u;", .within = "pf_route(" },
                .wts => .{ .from = "float(bfloat(ex[kk] / total))", .to = "float(bfloat(ex[kk] / (total + 1.0f)))", .within = "pf_route(" },
                .cnt => .{ .from = "CNT + ids[kk], 1u", .to = "CNT + ids[kk], 2u", .within = "pf_route(" },
            };
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_route", edit) };
        }

        pub fn deinit(p: *Self) void {
            p.a.free(p.logits);
            p.a.free(p.err);
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.k != TOPK) return false;
            p.rig.reset();
            p.a.free(p.logits);
            p.a.free(p.err);
            p.rows = shape.rows;
            p.logits = try p.a.alloc(f32, p.rows * NL);
            p.err = try p.a.alloc(f64, p.count());
            var prng = P.rngOf(seed);
            const rng = prng.random();
            for (p.logits) |*x| x.* = (rng.float(f32) * 2 - 1) * 4;
            // two equal pairs at the top of row 0: one within a lane (ids 40, 200) and one across lanes (41, 78)
            p.logits[40] = 6;
            p.logits[200] = 6;
            p.logits[41] = 5.5;
            p.logits[78] = 5.5;
            if (fill == .nonfinite) {
                // an infinite logit takes the first round and leaves its row's weights NaN; a NaN logit is never taken
                p.logits[1 * NL + 17] = std.math.inf(f32);
                p.logits[2 * NL + 3] = std.math.nan(f32);
                p.logits[3 * NL + 5] = -std.math.inf(f32);
            }
            for (0..p.rows) |r| moe.topk(p.logits[r * NL ..], &p.ids[r], &p.picked[r]);
            p.refs[0] = try p.rig.input(P.bytesOf(p.logits));
            p.refs[1] = try P.outOrScratch(&p.rig, p.rows * TOPK * 4, which == .pick);
            p.refs[2] = try P.outOrScratch(&p.rig, p.rows * TOPK * 4, which == .wts);
            p.refs[3] = try P.outOrScratch(&p.rig, NE * 4, which == .cnt);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            @memset(p.rig.bytes(r[3], NE * 4), 0);
            try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]) }, .{ 32, p.rows, 1 }, .{ 32, 1, 1 });
        }

        pub fn count(p: *const Self) usize {
            return switch (which) {
                .pick => p.rows * TOPK * 4,
                .wts => p.rows * TOPK,
                .cnt => NE * 4,
            };
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            switch (which) {
                .pick => for (0..p.rows) |r| for (p.ids[r], 0..) |id, kk| {
                    for (0..4) |b| out[(r * TOPK + kk) * 4 + b] = @floatFromInt((id >> @intCast(8 * b)) & 0xff);
                },
                .wts => for (0..p.rows) |r| {
                    var w: [TOPK]E = undefined;
                    moe.weights(m, &p.picked[r], &w);
                    for (w, 0..) |x, kk| {
                        out[r * TOPK + kk] = x.v;
                        if (errs) |e| e[r * TOPK + kk] = x.e;
                    }
                },
                .cnt => {
                    var counts: [NE]u32 = @splat(0);
                    for (p.ids[0..p.rows]) |row| for (row) |id| {
                        counts[id] += 1;
                    };
                    for (counts, 0..) |n, e| for (0..4) |b| {
                        out[e * 4 + b] = @floatFromInt((n >> @intCast(8 * b)) & 0xff);
                    };
                },
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            p.compute(.{}, want, if (which == .wts) p.err else null);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            p.compute(.{ .acc = acc, .order = order }, out, null);
        }

        /// Picks and counts are integers: every byte must equal the rule's.
        pub fn check(p: *Self, _: g.Gate) !?[]const u8 {
            if (!exact) unreachable;
            const want = try p.a.alloc(f64, p.count());
            defer p.a.free(want);
            p.compute(.{}, want, null);
            const got = try p.rig.outputBytes();
            for (want, 0..) |w, i| if (c.read(.raw, got, i) != w) return if (which == .pick) "a pick differs from the largest-logit, lowest-id rule" else "an expert's count differs from its pairs";
            return null;
        }
    };
}

/// pf_offsets: each expert's first sorted slot, an exclusive scan of the counts, which are then reset to zero.
pub const Offsets = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = NE, .k = 1 }, .{ .rows = 4, .n = NE, .k = 1 }, .{ .rows = 16, .n = NE, .k = 1 } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    pub const exact = true;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    counts: [NE]u32 = undefined,
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_offsets, 256 experts";
        return .{ .name = if (control) "control: " ++ base ++ ", each scan includes its own count" else base, .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = "counts are integers: zero and very large counts scan exactly" }, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "i < t; i++) before", .to = "i <= t; i++) before" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_offsets", edit) };
    }

    pub fn deinit(p: *Self) void {
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.n != NE) return false;
        p.rig.reset();
        var prng = P.rngOf(seed);
        const rng = prng.random();
        for (&p.counts) |*x| x.* = rng.uintLessThan(u32, @intCast(8 * shape.rows + 1));
        if (fill != .random) {
            p.counts[0] = 0;
            p.counts[7] = 1 << 20;
            p.counts[NE - 1] = 1 << 20;
        }
        p.refs[0] = try p.rig.output(NE * 4);
        p.refs[1] = try p.rig.output(NE * 4);
        p.refs[2] = try p.rig.output(NE * 4);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        @memcpy(p.rig.bytes(r[0], NE * 4), P.bytesOf(&p.counts));
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]) }, .{ NE, 1, 1 }, .{ NE, 1, 1 });
    }

    pub fn count(_: *const Self) usize {
        return 3 * NE * 4;
    }

    /// The counts back at zero, then the exclusive scan as signed words and as the cursors' words.
    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        @memset(want[0 .. NE * 4], 0);
        var before: u32 = 0;
        for (p.counts, 0..) |n, e| {
            for (0..4) |b| {
                const byte: f64 = @floatFromInt((before >> @intCast(8 * b)) & 0xff);
                want[NE * 4 + e * 4 + b] = byte;
                want[2 * NE * 4 + e * 4 + b] = byte;
            }
            before += n;
        }
        @memset(mag, 0);
    }

    pub fn check(p: *Self, _: g.Gate) !?[]const u8 {
        const want = try p.a.alloc(f64, p.count());
        defer p.a.free(want);
        const mag = try p.a.alloc(f64, p.count());
        defer p.a.free(mag);
        try p.reference(want, mag);
        const got = try p.rig.outputBytes();
        for (want, 0..) |w, i| if (c.read(.raw, got, i) != w) return "the offsets or the reset counts differ from the exclusive scan";
        return null;
    }
};
