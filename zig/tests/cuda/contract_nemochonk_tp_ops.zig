//! NemoChonk CUDA TP=2 contract fixtures (part 1): control write, sharded embed, wide rep, MTP prep, reductions.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Iv = ref.Iv;
const Sums = ref.Sums;
const Function = cuda.Function;

pub const PutWordsBuf = extern struct { w: [96]u32 };
pub const NormArgs = extern struct { D: u32, x_stride: u32, y_stride: u32, eps: f32 };

pub const hidden_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 3072, .k = 1 },
    .{ .rows = 1, .n = 3072, .k = 1 },
    .{ .rows = 17, .n = 3072, .k = 1 },
    .{ .rows = 4, .n = 5632, .k = 1 },
};

pub const reduce_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 3072, .k = 2 },
    .{ .rows = 1, .n = 3072, .k = 2 },
    .{ .rows = 17, .n = 3072, .k = 2 },
    .{ .rows = 4, .n = 5632, .k = 2 },
};

pub const mtp_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 6144, .k = 3072 },
    .{ .rows = 1, .n = 6144, .k = 3072 },
    .{ .rows = 16, .n = 6144, .k = 3072 },
    .{ .rows = 4, .n = 11264, .k = 5632 },
};

pub fn launch3d(f: Function, s: cuda.Stream, gx: u32, gy: u32, gz: u32, bx: u32, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy, .z = gz }, .block = .{ .x = bx } }, s, &a);
}

pub fn sameBits(comptime T: type, have: T, want: T) bool {
    if (std.math.isNan(have) and std.math.isNan(want)) return true;
    return @as(@Int(.unsigned, @bitSizeOf(T)), @bitCast(have)) == @as(@Int(.unsigned, @bitSizeOf(T)), @bitCast(want));
}

pub fn read(comptime T: type, bytes: []const u8, i: usize) T {
    const U = @Int(.unsigned, @bitSizeOf(T));
    return @bitCast(std.mem.readInt(U, bytes[i * @sizeOf(T) ..][0..@sizeOf(T)], .little));
}

pub fn toBf(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

fn mtpDepth(s: c.Shape) usize {
    return ((s.k / 4 + 255) / 256) * 4 + 5 + 8;
}

/// Inline step header/payload device copy (`nc_put_words`), up to 96 u32 words.
pub const PutWords = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    words: PutWordsBuf = undefined,
    out: u64 = 0,

    const served = [_]c.Shape{
        .{ .rows = 1, .n = 16, .k = 1 },
        .{ .rows = 1, .n = 17, .k = 1 },
        .{ .rows = 1, .n = 96, .k = 1 },
    };

    pub fn spec(self: *const PutWords) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_put_words drops final word"
        else
            "cuda nemochonk_tp nc_put_words (inline 96-word TP control write)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "exact 32-bit word copy including NaN and infinity bit patterns" },
            .tiles = .{ .{}, .{ .size = 32, .step = 1, .min = 1 }, .{} },
            .served = &served,
        };
    }

    pub fn control(self: *const PutWords) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(_: *PutWords, _: std.mem.Allocator) void {}

    pub fn prepare(self: *PutWords, _: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > 96) return false;
        self.shape = shape;
        for (&self.words.w) |*w| w.* = rng.int(u32);
        if (fill == .nonfinite) {
            const pats = [_]u32{ 0x7fc0_0000, 0x7f80_0000, 0xff80_0000, 0x8000_0000 };
            for (pats, 0..) |p, i| if (i < shape.n) {
                self.words.w[i] = p;
            };
        }
        self.out = try rig.output(shape.n * 4);
        return true;
    }

    pub fn run(self: *PutWords, rig: *rig_.Rig) !void {
        try launch3d(self.f, rig.s, 1, 1, 1, 128, .{ self.out, @as(u32, @intCast(self.shape.n)), self.words });
    }

    pub fn count(self: *const PutWords) usize {
        return self.shape.n * 4;
    }

    pub fn check(self: *const PutWords, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        for (0..self.shape.n) |i| {
            const have = read(u32, got, i);
            const want = self.words.w[i];
            if (have != want) return try std.fmt.bufPrint(msg, "word {d}: 0x{x} where 0x{x} is due", .{ i, have, want });
        }
        return null;
    }
};

/// Vocab-sharded embedding lookup (`nc_embed_shard`): in-range [v_lo, v_hi) copied bit-exact, else 0.
pub const EmbedShard = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    ids: []u32 = &.{},
    table: []u16 = &.{},
    dev: [2]u64 = @splat(0),
    out: u64 = 0,

    const v_lo: u32 = 131072;
    const shard_rows: u32 = 64;
    const v_hi: u32 = v_lo + shard_rows;

    pub fn spec(self: *const EmbedShard) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_embed_shard exclusive v_lo bound"
        else
            "cuda nemochonk_tp nc_embed_shard (vocab-sharded BF16 embedding lookup)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "in-range tokens copy exact BF16 bits including NaN/Inf; out-of-range write 0" },
            .tiles = .{ .{}, .{ .size = 1024, .step = 4, .min = 4 }, .{} },
            .served = &hidden_shapes,
        };
    }

    pub fn control(self: *const EmbedShard) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *EmbedShard, a: std.mem.Allocator) void {
        a.free(self.ids);
        a.free(self.table);
        self.ids = &.{};
        self.table = &.{};
    }

    pub fn prepare(self: *EmbedShard, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return false;
        self.free(a);
        self.shape = shape;
        self.ids = try a.alloc(u32, shape.rows);
        for (self.ids, 0..) |*id, r| {
            id.* = switch (r % 5) {
                0 => v_lo,
                1 => v_hi - 1,
                2 => v_lo - 1,
                3 => v_hi,
                else => v_lo + @as(u32, @intCast(r % shard_rows)),
            };
        }
        self.table = try ref.bfs(a, rng, shard_rows * shape.n, -4, 4);
        if (fill == .nonfinite) {
            const vals = [_]f32{ ref.nan, ref.inf, -ref.inf };
            for (vals, 0..) |v, i| if (i < shape.n) {
                self.table[i] = c.toBf16(v);
                self.table[(shard_rows - 1) * shape.n + i] = c.toBf16(v);
            };
        }
        self.dev = .{ try ref.input(rig, self.ids), try ref.input(rig, self.table) };
        self.out = try rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *EmbedShard, rig: *rig_.Rig) !void {
        const d: u32 = @intCast(self.shape.n);
        const rows: u32 = @intCast(self.shape.rows);
        const gx: u32 = ((d >> 2) + 255) / 256;
        try launch3d(self.f, rig.s, gx, rows, 1, 256, .{ self.dev[0], self.dev[1], self.out, d, rows, v_lo, v_hi });
    }

    pub fn count(self: *const EmbedShard) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn check(self: *const EmbedShard, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const d = self.shape.n;
        for (0..self.shape.rows) |r| {
            const tok = self.ids[r];
            const in_range = tok >= v_lo and tok < v_hi;
            for (0..d) |i| {
                const have = read(u16, got, r * d + i);
                const want: u16 = if (in_range) self.table[@as(usize, tok - v_lo) * d + i] else 0;
                if (have != want) return try std.fmt.bufPrint(msg, "row {d} col {d} tok {d}: 0x{x} where 0x{x} is due", .{ r, i, tok, have, want });
            }
        }
        return null;
    }
};

/// Replicate reduced embedding [rows, D] -> 3 wide streams [rows, 3, D] (`nc_replicate_wide`).
pub const ReplicateWide = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const ReplicateWide) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_replicate_wide skips stream 2"
        else
            "cuda nemochonk_tp nc_replicate_wide (3-stream wide residual replication)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "exact BF16 bit copy into all 3 residual streams, NaN/Inf preserved" },
            .tiles = .{ .{}, .{ .size = 1024, .step = 4, .min = 4 }, .{} },
            .served = &hidden_shapes,
        };
    }

    pub fn control(self: *const ReplicateWide) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *ReplicateWide, a: std.mem.Allocator) void {
        a.free(self.x);
        self.x = &.{};
    }

    pub fn prepare(self: *ReplicateWide, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 4 != 0) return false;
        self.free(a);
        self.shape = shape;
        self.x = try ref.bfs(a, rng, shape.rows * shape.n, -8, 8);
        if (fill == .nonfinite) {
            for ([_]f32{ ref.nan, ref.inf, -ref.inf }, 0..) |v, i| if (i < self.x.len) {
                self.x[i] = c.toBf16(v);
            };
        }
        self.dev = try ref.input(rig, self.x);
        self.out = try rig.output(shape.rows * 3 * shape.n * 2);
        return true;
    }

    pub fn run(self: *ReplicateWide, rig: *rig_.Rig) !void {
        const d: u32 = @intCast(self.shape.n);
        const rows: u32 = @intCast(self.shape.rows);
        const gx: u32 = ((d >> 2) + 255) / 256;
        try launch3d(self.f, rig.s, gx, rows, 1, 256, .{ self.dev, self.out, d, rows });
    }

    pub fn count(self: *const ReplicateWide) usize {
        return self.shape.rows * 3 * self.shape.n * 2;
    }

    pub fn check(self: *const ReplicateWide, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const d = self.shape.n;
        for (0..self.shape.rows) |r| {
            for (0..3) |s| {
                for (0..d) |i| {
                    const have = read(u16, got, (r * 3 + s) * d + i);
                    const want = self.x[r * d + i];
                    if (have != want) return try std.fmt.bufPrint(msg, "row {d} stream {d} col {d}: 0x{x} where 0x{x} is due", .{ r, s, i, have, want });
                }
            }
        }
        return null;
    }
};

/// Fused dual RMSNorm + concat (`nc_mtp_prep_emb`) checked against float64 intervals and Gate 4 FP32 sums.
pub const MtpPrepEmb = struct {
    pub const Mode = enum { prod, ctl_fp16, ctl_rtz };
    f: Function,
    mode: Mode = .prod,
    shape: c.Shape = undefined,
    xe: []u16 = &.{},
    hi: []u16 = &.{},
    ne: []u16 = &.{},
    nh: []u16 = &.{},
    dev: [4]u64 = @splat(0),
    out: u64 = 0,

    pub const sums = {};
    const eps: f32 = 1e-5;
    const sum_why = "bf16 output rounds a pairwise bf16 sum of squares to the same bf16; fp16 overflows past 65504 to zero";

    pub fn spec(self: *const MtpPrepEmb) c.Spec {
        const name = switch (self.mode) {
            .prod => "cuda nemochonk_tp nc_mtp_prep_emb (dual FP32 RMSNorm + concat)",
            .ctl_fp16 => "control: cuda nemochonk_tp nc_mtp_prep_emb with FP16 sum of squares",
            .ctl_rtz => "control: cuda nemochonk_tp nc_mtp_prep_emb rounded toward zero",
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = mtpDepth,
            .ops = 4,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 1024, .step = 4, .min = 4 } },
            .served = &mtp_shapes,
            .sums = .{ .f16 = 40, .bf16 = 0, .why = sum_why },
        };
    }

    pub fn control(self: *const MtpPrepEmb) ?g.Gate {
        return switch (self.mode) {
            .prod => null,
            .ctl_fp16 => .sums,
            .ctl_rtz => .shapes,
        };
    }

    pub fn free(self: *MtpPrepEmb, a: std.mem.Allocator) void {
        for ([_]*[]u16{ &self.xe, &self.hi, &self.ne, &self.nh }) |p| {
            a.free(p.*);
            p.* = &.{};
        }
    }

    pub fn prepare(self: *MtpPrepEmb, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        const d = shape.k;
        if (shape.rows == 0 or d == 0 or d % 4 != 0 or d > 8192) return false;
        self.free(a);
        self.shape = shape;
        const total = shape.rows * d;
        self.xe = try ref.bfs(a, rng, total, -2, 2);
        self.hi = try ref.bfs(a, rng, total, -2, 2);
        self.ne = try ref.bfs(a, rng, d, 0.5, 1.5);
        self.nh = try ref.bfs(a, rng, d, 0.5, 1.5);
        if (fill == .stress) {
            @memset(self.ne, c.toBf16(1.0));
            @memset(self.nh, c.toBf16(1.0));
            for (0..shape.rows) |r| {
                @memset(self.xe[r * d ..][0..d], c.toBf16(4.0));
                @memset(self.hi[r * d ..][0..d], c.toBf16(4.0));
                self.xe[r * d] = c.toBf16(256.0);
                self.hi[r * d] = c.toBf16(256.0);
            }
        } else if (fill == .nonfinite) {
            if (shape.rows >= 1) self.xe[0] = c.toBf16(ref.nan);
            if (shape.rows >= 2) {
                self.xe[d] = c.toBf16(ref.inf);
                self.hi[d + 1] = c.toBf16(-ref.inf);
            }
            if (shape.rows >= 3) {
                self.xe[2 * d + 2] = c.toBf16(-ref.inf);
                self.hi[2 * d] = c.toBf16(ref.nan);
            }
        }
        self.dev = .{
            try ref.input(rig, self.xe),
            try ref.input(rig, self.hi),
            try ref.input(rig, self.ne),
            try ref.input(rig, self.nh),
        };
        self.out = try rig.output(shape.rows * 2 * d * 2);
        return true;
    }

    pub fn run(self: *MtpPrepEmb, rig: *rig_.Rig) !void {
        const d: u32 = @intCast(self.shape.k);
        const na: NormArgs = .{ .D = d, .x_stride = d, .y_stride = d, .eps = eps };
        try launch3d(self.f, rig.s, @intCast(self.shape.rows), 1, 1, 256, .{
            self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.out, na,
        });
    }

    pub fn count(self: *const MtpPrepEmb) usize {
        return self.shape.rows * 2 * self.shape.k;
    }

    pub fn solve(self: *const MtpPrepEmb, a: std.mem.Allocator, s: Sums, out: []Iv) !void {
        const d = self.shape.k;
        const sq = try a.alloc(Iv, d);
        defer a.free(sq);
        const scratch = try a.alloc(f64, d);
        defer a.free(scratch);
        const depth = mtpDepth(self.shape);
        const d_iv = Iv.of(@floatFromInt(d));
        const eps_iv = Iv.of(eps);
        for (0..self.shape.rows) |r| {
            const er = self.xe[r * d ..][0..d];
            const hr = self.hi[r * d ..][0..d];
            for (sq, er) |*q, v| q.* = Iv.of(ref.bf(v)).mul(Iv.of(ref.bf(v)));
            const rstde = s.sum(sq, depth, scratch).div(d_iv).add(eps_iv).rsqrt();
            for (sq, hr) |*q, v| q.* = Iv.of(ref.bf(v)).mul(Iv.of(ref.bf(v)));
            const rstdh = s.sum(sq, depth, scratch).div(d_iv).add(eps_iv).rsqrt();
            const o = r * 2 * d;
            for (0..d) |i| {
                out[o + i] = Iv.of(ref.bf(er[i])).mul(rstde).mul(Iv.of(ref.bf(self.ne[i]))).bf();
                out[o + d + i] = Iv.of(ref.bf(hr[i])).mul(rstdh).mul(Iv.of(ref.bf(self.nh[i]))).bf();
            }
        }
    }
};

/// Rank-order BF16 sum (`nc_reduce_add_bf16`): FP32 sum of world ranks rounded once to BF16.
pub const ReduceAddBf16 = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    gathered: []u16 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const ReduceAddBf16) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_reduce_add_bf16 truncates toward zero"
        else
            "cuda nemochonk_tp nc_reduce_add_bf16 (rank-order BF16 reduction)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "rank-order FP32 add then RNE BF16, including NaN and +Inf/-Inf" },
            .tiles = .{ .{}, .{ .size = 1024, .step = 1, .min = 1 }, .{} },
            .served = &reduce_shapes,
        };
    }

    pub fn control(self: *const ReduceAddBf16) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *ReduceAddBf16, a: std.mem.Allocator) void {
        a.free(self.gathered);
        self.gathered = &.{};
    }

    pub fn prepare(self: *ReduceAddBf16, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const n = shape.rows * shape.n;
        const w = shape.k;
        self.gathered = try ref.bfs(a, rng, w * n, -32, 32);
        if (fill == .nonfinite and w >= 2 and n >= 4) {
            self.gathered[0] = c.toBf16(ref.nan);
            self.gathered[n + 1] = c.toBf16(ref.inf);
            self.gathered[2] = c.toBf16(ref.inf);
            self.gathered[n + 2] = c.toBf16(-ref.inf);
            self.gathered[n + 3] = c.toBf16(-ref.inf);
        }
        self.dev = try ref.input(rig, self.gathered);
        self.out = try rig.output(n * 2);
        return true;
    }

    pub fn run(self: *ReduceAddBf16, rig: *rig_.Rig) !void {
        const n: u32 = @intCast(self.shape.rows * self.shape.n);
        const gx: u32 = ((n + 3) / 4 + 255) / 256;
        try launch3d(self.f, rig.s, gx, 1, 1, 256, .{ self.out, self.dev, n, @as(u32, @intCast(self.shape.k)) });
    }

    pub fn count(self: *const ReduceAddBf16) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn check(self: *const ReduceAddBf16, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const n = self.shape.rows * self.shape.n;
        for (0..n) |i| {
            var s = c.fromBf16(self.gathered[i]);
            for (1..self.shape.k) |r| s += c.fromBf16(self.gathered[r * n + i]);
            const want = toBf(s);
            const have = c.fromBf16(read(u16, got, i));
            if (!sameBits(f32, have, want)) return try std.fmt.bufPrint(msg, "elem {d}: {e} where {e} is due", .{ i, have, want });
        }
        return null;
    }
};

/// Rank-order FP32 sum (`nc_reduce_add_f32`), exact IEEE FP32 addition in rank order.
pub const ReduceAddF32 = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    gathered: []f32 = &.{},
    dev: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const ReduceAddF32) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_reduce_add_f32 rounds rank 1 through BF16"
        else
            "cuda nemochonk_tp nc_reduce_add_f32 (rank-order FP32 reduction)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "rank-order IEEE FP32 addition, NaN and infinities propagated" },
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &reduce_shapes,
        };
    }

    pub fn control(self: *const ReduceAddF32) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *ReduceAddF32, a: std.mem.Allocator) void {
        a.free(self.gathered);
        self.gathered = &.{};
    }

    pub fn prepare(self: *ReduceAddF32, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const n = shape.rows * shape.n;
        const w = shape.k;
        self.gathered = try ref.f32s(a, rng, w * n, -64, 64);
        if (fill == .nonfinite and w >= 2 and n >= 4) {
            self.gathered[0] = ref.nan;
            self.gathered[n + 1] = ref.inf;
            self.gathered[2] = ref.inf;
            self.gathered[n + 2] = -ref.inf;
            self.gathered[n + 3] = -ref.inf;
        }
        self.dev = try ref.input(rig, self.gathered);
        self.out = try rig.output(n * 4);
        return true;
    }

    pub fn run(self: *ReduceAddF32, rig: *rig_.Rig) !void {
        const n: u32 = @intCast(self.shape.rows * self.shape.n);
        try launch3d(self.f, rig.s, (n + 255) / 256, 1, 1, 256, .{ self.out, self.dev, n, @as(u32, @intCast(self.shape.k)) });
    }

    pub fn count(self: *const ReduceAddF32) usize {
        return self.shape.rows * self.shape.n * 4;
    }

    pub fn check(self: *const ReduceAddF32, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const n = self.shape.rows * self.shape.n;
        for (0..n) |i| {
            var want = self.gathered[i];
            for (1..self.shape.k) |r| want += self.gathered[r * n + i];
            const have = read(f32, got, i);
            if (!sameBits(f32, have, want)) return try std.fmt.bufPrint(msg, "elem {d}: {e} where {e} is due", .{ i, have, want });
        }
        return null;
    }
};
