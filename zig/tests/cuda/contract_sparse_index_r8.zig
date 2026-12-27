//! The tiled sparse index scores must also match tf_index_scores byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const base = @import("contract_sparse_index.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const gpu = cuda.sparse_index;

fn windows(comptime heads: usize) []const c.Shape {
    return comptime &[_]c.Shape{
        .{ .rows = 5, .n = 257, .k = heads },
        .{ .rows = 1, .n = 1024, .k = heads },
        .{ .rows = 2, .n = 91, .k = heads },
        .{ .rows = 8, .n = 2048, .k = heads },
    };
}

fn windowSpec(v: base.Variant) c.Spec {
    var s = base.scoresSpec(v);
    s.name = switch (v) {
        .flat => "cuda sparse index tf_index_scores_r1 (relu, weighted sum, one key head; tf_index_scores' bytes)",
        .gqa => "cuda sparse index tf_index_scores_r1 (identity, max, grouped heads; tf_index_scores' bytes)",
        .short => "control: sparse index tf_index_scores_r1 told each row one key fewer",
    };
    s.tiles[1].size = gpu.tile_keys;
    s.served = if (v == .gqa) windows(48) else windows(64);
    return s;
}

pub fn spec(v: base.Variant) c.Spec {
    var s = base.scoresSpec(v);
    s.name = switch (v) {
        .flat => "cuda sparse index tf_index_scores_r8 (relu, weighted sum, one key head; tf_index_scores' bytes)",
        .gqa => "cuda sparse index tf_index_scores_r8 (identity, max, 48 heads over 4 key heads; tf_index_scores' bytes)",
        .short => "control: sparse index scores_r8 told each row one key fewer",
    };
    s.served = if (v == .gqa) &[_]c.Shape{ .{ .rows = 12, .n = 2048, .k = 48 }, .{ .rows = 9, .n = 1024, .k = 48 } } else &[_]c.Shape{ .{ .rows = 17, .n = 2048, .k = 64 }, .{ .rows = 40, .n = 1024, .k = 64 }, .{ .rows = 9, .n = 4096, .k = 32 } };
    return s;
}

/// Both launches use the original score fixture, including its clamped counts and shortened-count control.
pub const Scores = struct {
    in: base.Scores,
    single: bool,
    rig: *rig_.Rig = undefined, // in's
    old: u64 = 0, // tf_index_scores' scores on the same inputs

    pub fn kernel(self: *Scores) g.Kernel {
        self.rig = &self.in.rig;
        return .{ .spec = if (self.single) windowSpec(self.in.v) else spec(self.in.v), .ctx = self, .vt = &vt, .control = if (self.in.v == .short) .shapes else null };
    }

    const vt = g.hooks(Scores);

    pub fn prepare(self: *Scores, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try self.in.prepare(shape, fill, seed)) return false;
        self.old = try self.in.rig.scratch(self.in.count() * 4);
        return true;
    }

    pub fn run(self: *Scores) !void {
        const d = self.in.dev;
        const sh = try self.in.sh();
        try self.in.x.runScores(self.in.rig.s, d[0], d[1], d[2], d[3], self.old, sh);
        if (self.single) {
            try self.in.x.runScoresR1(self.in.rig.s, d[0], d[1], d[2], d[3], self.in.out, sh);
        } else {
            try self.in.x.runScoresR8(self.in.rig.s, d[0], d[1], d[2], d[3], self.in.out, sh);
        }
        const old = try self.in.rig.bytes(self.old, self.in.count() * 4); // the rig's host copy, not its outputs'
        if (!std.mem.eql(u8, old, try self.in.rig.outputBytes())) return if (self.single) error.ScoresR1NotScoresBytes else error.ScoresR8NotScoresBytes;
    }

    pub fn count(self: *Scores) usize {
        return self.in.count();
    }

    pub fn reference(self: *Scores, want: []f64, mag: []f64) !void {
        return self.in.reference(want, mag);
    }

    pub fn simulate(self: *Scores, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.in.simulate(acc, order, out);
    }
};

/// The kernels and the planted control, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    x: gpu.SparseIndex,
    scores: [2][3]Scores,

    pub fn init(dev: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try dev.gpa.create(Set);
        errdefer dev.gpa.destroy(set);
        set.gpa = dev.gpa;
        set.x = try gpu.SparseIndex.load(dev.d);
        errdefer set.x.unload();
        for (&set.scores, [_]bool{ false, true }) |*group, single| {
            for (group, [_]base.Variant{ .flat, .gqa, .short }) |*t, v| {
                t.* = .{ .in = .{ .rig = .{ .gpu = dev, .s = s }, .x = &set.x, .v = v }, .single = single };
                try list.append(a, t.kernel());
            }
        }
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.scores) |*group| for (group) |*t| t.in.deinit();
        set.x.unload();
        set.gpa.destroy(set);
    }
};
