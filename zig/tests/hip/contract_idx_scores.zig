//! Flash Next's indexer block scores under the contract on HIP: relu-summed heads against an fp64 reference.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

const heads = 4;
const dims = 128;
const top = 4;
const tree_ratio = 4;
const tree_extra = 3;

/// Fp32 sums over a head's dims, then over the heads.
fn depth(_: c.Shape) usize {
    return dims + heads;
}

const why = "a lane's dims 32 apart, the 32-lane xor tree, then the heads";
const why_wmma = "opt-in TF_HIP_IDX_WMMA=1: 16-wide bf16 WMMA k-steps in fp32, then relu and sum over the 4 heads";
const rule = "a dot that is NaN adds 0 (relu by fmaxf); an infinite q reaches the blocks whose key carries its sign";

pub const Mode = enum {
    fp32,
    fp32_tree,
    wmma_bf16,
    wmma_bf16_tree,

    fn tree(self: Mode) bool {
        return self == .fp32_tree or self == .wmma_bf16_tree;
    }

    fn wmma(self: Mode) bool {
        return self == .wmma_bf16 or self == .wmma_bf16_tree;
    }
};

pub fn spec(k: kit.Kind, mode: Mode) c.Spec {
    if (mode == .wmma_bf16) {
        return .{
            .name = "hip tf_fn_idx_scores_wmma_bf16 (opt-in TF_HIP_IDX_WMMA=1)",
            .accum = .f32,
            .depth = depth,
            .ops = 2,
            .out = .f32,
            .nan = .{ .stated = rule },
            .tiles = .{ .{ .size = 64, .min = 1 }, .{ .size = 64, .min = 1 }, .{} },
            // exercises both small-row WMMA (<=16 rows) and prefill 64x64 WMMA (>16 rows) plus tails
            .served = &.{
                .{ .rows = 64, .n = 8192, .k = dims },
                .{ .rows = 19, .n = 2051, .k = dims },
                .{ .rows = 8, .n = 32768, .k = dims },
            },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = why_wmma, .exact = false },
        };
    }
    if (mode.tree()) {
        return .{
            .name = if (mode.wmma())
                "hip tf_fn_idx_scores_small_wmma_bf16 tree row_pooled (opt-in TF_HIP_IDX_WMMA=1)"
            else if (k == .bf16)
                "hip tf_fn_idx_scores_tree (bf16 keys)"
            else
                "hip tf_fn_idx_scores_tree (fp16 keys)",
            .accum = .f32,
            .depth = depth,
            .ops = 2,
            .out = .f32,
            .nan = .{ .stated = rule },
            .tiles = if (mode.wmma())
                .{ .{ .size = 16, .min = 1 }, .{ .size = 64, .min = 1 }, .{} }
            else
                .{ .{ .size = 8, .min = 1 }, .{ .size = 8, .min = 1 }, .{} },
            // exercises shared pooled blocks + per-row row_pooled tail wave (both straddling and aligned)
            .served = &.{
                .{ .rows = 9, .n = 139, .k = dims },
                .{ .rows = 16, .n = 2051, .k = dims },
                .{ .rows = 8, .n = 32768, .k = dims },
            },
            .replaces = if (mode.wmma()) null else "frozen generic tf_fn_idx_scores_tree",
            .sums = .{ .f16 = 0, .bf16 = 0, .why = if (mode.wmma()) why_wmma else why, .exact = false },
        };
    }
    return .{
        .name = if (k == .bf16) "hip tf_fn_idx_scores (bf16 keys)" else "hip tf_fn_idx_scores (fp16 keys)",
        .accum = .f32,
        .depth = depth,
        .ops = 2, // the relu and the divide by sqrt(dims)
        .out = .f32,
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 8, .min = 1 }, .{ .size = 8, .min = 1 }, .{} },
        // a 64-row slice over a 32K prompt's blocks, a tail of rows past one tile, and a deep cache
        .served = &.{
            .{ .rows = 64, .n = 8192, .k = dims },
            .{ .rows = 13, .n = 2051, .k = dims },
            .{ .rows = 8, .n = 32768, .k = dims },
        },
        .replaces = "frozen generic tf_fn_idx_scores",
        .sums = .{ .f16 = 0, .bf16 = 0, .why = why, .exact = false },
    };
}

/// Either the real launch or a control that drops the last head so gate 3 catches the missing sum.
pub const Fault = enum {
    none,
    one_head_short,
    baseline_mismatch,

    fn name(f: Fault, mode: Mode) ?[]const u8 {
        return switch (f) {
            .none => null,
            .baseline_mismatch => "control: index scores baseline differs by one output bit",
            .one_head_short => switch (mode) {
                .wmma_bf16 => "control: tf_fn_idx_scores_wmma_bf16 leaves out each row's last head",
                .wmma_bf16_tree => "control: tf_fn_idx_scores_small_wmma_bf16 tree leaves out each row's last head",
                .fp32_tree => "control: tf_fn_idx_scores_tree leaves out each row's last head",
                .fp32 => "control: tf_fn_idx_scores leaves out each row's last head",
            },
        };
    }
};

/// Rows of q against a cache of pooled block keys of the kind; every row scores every block.
pub const IdxScores = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    k: kit.Kind,
    mode: Mode,
    fault: Fault,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    q: []f32 = &.{},
    keys: []f64 = &.{},
    row_keys: []f64 = &.{},
    base_b: usize = 0,
    dev: [5]u64 = @splat(0),
    out: u64 = 0,
    base_q: u64 = 0,
    base_out: u64 = 0,
    baseline: ?hip.Function = null,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, f: Fault) IdxScores {
        return initMode(a, rt, s, l, .fp32, f);
    }

    pub fn initMode(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, m: Mode, f: Fault) IdxScores {
        const k: kit.Kind = if (m.wmma()) .bf16 else kit.act();
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .k = k, .mode = m, .fault = f, .arena = .init(a) };
    }

    pub fn deinit(self: *IdxScores) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    /// The control keeps the spec under its own name and must go red at gate 3 (shapes).
    pub fn kernel(self: *IdxScores) g.Kernel {
        var s = spec(self.k, self.mode);
        const control = self.fault.name(self.mode);
        if (control) |name| s.name = name;
        return .{ .spec = s, .ctx = self, .vt = if (self.mode.wmma()) &wmma_vt else &vt, .control = if (control != null) .shapes else null };
    }

    const vt = g.hooks(IdxScores);
    const wmma_vt = blk: {
        var table = vt;
        table.replaced = null;
        break :blk table;
    };

    pub fn bindBaseline(self: *IdxScores, ctl: hip.Module) !void {
        self.baseline = try ctl.function(if (self.mode.tree()) "tf_ctl_idx_scores_tree" else "tf_ctl_idx_scores");
    }

    pub fn replaced(self: *IdxScores) ![]const u8 {
        const s = self.shape;
        const d = self.dev;
        var args: hip.launch.Args = .{};
        try args.add(self.base_q);
        try args.add(d[1]);
        if (self.mode.tree()) {
            try args.add(d[3]);
            try args.add(d[4]);
        }
        try args.add(d[2]);
        try args.add(self.base_out);
        inline for (.{ @as(c_int, @backingInt(self.k)), @as(c_int, @intCast(s.rows)), @as(c_int, heads), @as(c_int, dims), @as(c_int, @intCast(s.n)), @as(i64, @intCast(s.n)), @as(c_int, top) }) |v| try args.add(v);
        if (self.mode.tree()) {
            try args.add(@as(c_int, tree_ratio));
            try args.add(@as(c_int, tree_extra));
        }
        try self.l.go(self.baseline orelse return error.MissingIndexBaseline, .{ .x = @intCast((s.n + 7) / 8), .y = @intCast((s.rows + 7) / 8), .z = 1 }, .{ .x = 256, .y = 1, .z = 1 }, 0, self.rig.s.handle, &args);
        const bytes = try self.rig.bytes(self.base_out, self.count() * 4);
        if (self.fault == .baseline_mismatch) bytes[0] ^= 1;
        return bytes;
    }

    /// Random: values in [-1, 1) exact in the kind. Stress: small integers, so every sum is exact.
    pub fn prepare(self: *IdxScores, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k != dims or shape.rows < 1 or shape.n <= top or shape.n > 40000) return false;
        if (self.mode.tree() and (shape.rows > 16 or shape.n <= tree_extra)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        const is_wmma = self.mode.wmma();
        self.q = try a.alloc(f32, shape.rows * heads * dims);
        if (is_wmma and !stress) {
            // Serving q comes from tf_qk_rope with kind=bf16, so each float is an exact BF16 value.
            const qv, _ = try kit.values(a, rng, .bf16, self.q.len, -1, 1);
            for (self.q, qv) |*dst, src| dst.* = @floatCast(src);
        } else {
            for (self.q) |*x| {
                x.* = if (stress) @floatFromInt(rng.intRangeAtMost(i32, -3, 3)) else @floatCast(rng.float(f64) * 2 - 1);
            }
        }
        self.keys, const kb = try kit.values(a, rng, self.k, shape.n * dims, -1, 1);
        if (stress) for (self.keys, 0..) |*x, i| {
            x.* = @floatFromInt(rng.intRangeAtMost(i32, -3, 3));
            kit.put(self.k, kb, i, x.*);
        };
        self.row_keys = &.{};
        self.base_b = shape.n;
        var row_pooled_dev: u64 = 0;
        var pos0_dev: u64 = 0;
        if (self.mode.tree()) {
            self.base_b = shape.n - tree_extra;
            self.row_keys, const rkb = try kit.values(a, rng, self.k, shape.rows * tree_extra * dims, -1, 1);
            if (stress) for (self.row_keys, 0..) |*x, i| {
                x.* = @floatFromInt(rng.intRangeAtMost(i32, -3, 3));
                kit.put(self.k, rkb, i, x.*);
            };
            const pos0 = [_]i32{@intCast(self.base_b * tree_ratio)};
            row_pooled_dev = try self.rig.input(rkb);
            pos0_dev = try self.rig.input(std.mem.sliceAsBytes(&pos0));
        }
        if (fill == .nonfinite) self.q[heads * dims] = std.math.inf(f32); // row 1, head 0, dim 0
        const q_upload = if (self.mode != .fp32 and self.fault == .one_head_short) blk: {
            const qf = try a.dupe(f32, self.q);
            for (0..shape.rows) |r| @memset(qf[(r * heads + (heads - 1)) * dims ..][0..dims], 0);
            break :blk qf;
        } else self.q;
        const complete = try a.alloc(i32, shape.rows);
        @memset(complete, @intCast(shape.n));
        self.dev = .{
            try self.rig.input(std.mem.sliceAsBytes(q_upload)),
            try self.rig.input(kb),
            try self.rig.input(std.mem.sliceAsBytes(complete)),
            row_pooled_dev,
            pos0_dev,
        };
        self.base_q = if (is_wmma) 0 else try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.out = try self.rig.output(shape.rows * shape.n * 4);
        self.base_out = try self.rig.scratch(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(self: *IdxScores) !void {
        const s = self.shape;
        const d = self.dev;
        if (self.mode == .wmma_bf16) {
            try self.l.fn_idx_scores_bf16(
                @ptrFromInt(d[0]),
                @ptrFromInt(d[1]),
                @ptrFromInt(d[2]),
                @ptrFromInt(self.out),
                @backingInt(self.k),
                @intCast(s.rows),
                heads,
                dims,
                @intCast(s.n),
                @intCast(s.n),
                top,
                self.rig.s.handle,
            );
        } else if (self.mode.tree()) {
            const launch = if (self.mode.wmma()) &hip.Launcher.fn_idx_scores_tree_bf16 else &hip.Launcher.fn_idx_scores_tree;
            try launch(
                self.l,
                @ptrFromInt(d[0]),
                @ptrFromInt(d[1]),
                @ptrFromInt(d[3]),
                @ptrFromInt(d[4]),
                @ptrFromInt(d[2]),
                @ptrFromInt(self.out),
                @backingInt(self.k),
                @intCast(s.rows),
                heads,
                dims,
                @intCast(s.n),
                @intCast(s.n),
                top,
                tree_ratio,
                tree_extra,
                self.rig.s.handle,
            );
        } else {
            const run_heads: c_int = if (self.fault == .one_head_short) heads - 1 else heads;
            try self.l.fn_idx_scores(
                @ptrFromInt(d[0]),
                @ptrFromInt(d[1]),
                @ptrFromInt(d[2]),
                @ptrFromInt(self.out),
                @backingInt(self.k),
                @intCast(s.rows),
                run_heads,
                dims,
                @intCast(s.n),
                @intCast(s.n),
                top,
                self.rig.s.handle,
            );
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *IdxScores) usize {
        return self.shape.rows * self.shape.n;
    }

    /// fp64 scores: each head's dot over the dims, a NaN dot as 0, the rest relu'd, summed over heads, / sqrt(dims).
    pub fn reference(self: *IdxScores, want: []f64, mag: []f64) !void {
        const n = self.shape.n;
        for (0..self.shape.rows) |r| for (0..n) |b| {
            const krow = if (self.mode.tree() and b >= self.base_b)
                self.row_keys[(r * tree_extra + (b - self.base_b)) * dims ..][0..dims]
            else
                self.keys[b * dims ..][0..dims];
            var total: f64 = 0;
            var size: f64 = 0;
            for (0..heads) |h| {
                var dot: f64 = 0;
                var m: f64 = 0;
                for (0..dims) |d| {
                    const p = @as(f64, self.q[(r * heads + h) * dims + d]) * krow[d];
                    dot += p;
                    m += @abs(p);
                }
                if (!std.math.isNan(dot) and dot > 0) total += dot;
                size += m;
            }
            want[r * n + b] = total / @sqrt(@as(f64, dims));
            mag[r * n + b] = size / @sqrt(@as(f64, dims));
        };
    }

    /// Every sum is exact on the stress fill's integers, in any order.
    pub fn simulate(self: *IdxScores, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try self.arena.allocator().alloc(f64, out.len);
        try self.reference(out, mag);
    }
};
