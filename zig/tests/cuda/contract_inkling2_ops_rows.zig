//! Inkling 2's row kernels under the contract: tf_ink2_embed, tf_ink2_rowdot (the tile kernels its twins), softcap.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_inkling2_ops_ref.zig");
const stage = @import("contract_inkling2_rowdot_stage.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Iv = ref.Iv;
const Sums = ref.Sums;
const ops = ref.ops;
const C = ref.hidden;

/// Rows of the fixture's table: ids are a bijection of the rows, so planted rows stay in their rows.
const table_rows = 4096;

fn embedDepth(s: c.Shape) usize {
    return ref.blockDepth(s.k, 256);
}

/// Rows x hidden x hidden: a prompt chunk, a verify window, one decode row (the drafter's anchor embeds one too).
pub fn embedSpec(shifted: bool) c.Spec {
    const served = &[_]c.Shape{ .{ .rows = 16, .n = C, .k = C }, .{ .rows = 1, .n = C, .k = C }, .{ .rows = 128, .n = C, .k = C }, .{ .rows = 2048, .n = C, .k = C }, .{ .rows = 16, .n = 2304, .k = 2304 }, .{ .rows = 1, .n = 2304, .k = 2304 }, .{ .rows = 128, .n = 2304, .k = 2304 }, .{ .rows = 2048, .n = 2304, .k = 2304 } };
    if (shifted) return .{ .name = "control: inkling2 ops tf_ink2_embed gathering the next row", .accum = .f32, .depth = embedDepth, .out = .bf16, .served = served[0..2] };
    return .{ .name = "inkling2 ops tf_ink2_embed (embed_norm, rounded once)", .accum = .f32, .depth = embedDepth, .out = .bf16, .served = served };
}

/// out = bf16(w * (e * rsqrtf(mean(e^2) + eps))) of each id's embedding row.
pub const Embed = struct {
    kern: *const ops.Kernels,
    shifted: bool = false,
    shape: c.Shape = undefined,
    table: []u16 = &.{}, // [table_rows + 1][C]: the control reads one row on
    w: []u16 = &.{},
    ids: []i32 = &.{},
    dev: [3]u64 = @splat(0),
    out: u64 = 0,

    pub const sums = {};

    pub fn spec(self: *const Embed) c.Spec {
        return embedSpec(self.shifted);
    }

    pub fn control(self: *const Embed) ?g.Gate {
        return if (self.shifted) .shapes else null;
    }

    pub fn free(self: *Embed, a: std.mem.Allocator) void {
        a.free(self.table);
        a.free(self.w);
        a.free(self.ids);
        self.table = &.{};
        self.w = &.{};
        self.ids = &.{};
    }

    /// Embeddings in [-1, 1); stress: integers in [-48, 48] (squares to 2^21.7: fp16 overflows, bf16 loses).
    pub fn prepare(self: *Embed, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.rows > table_rows or shape.n != shape.k or shape.n % 8 != 0) return false;
        self.free(a);
        self.shape = shape;
        const n = shape.n;
        self.table = try a.alloc(u16, (table_rows + 1) * n);
        for (self.table) |*v| v.* = c.toBf16(if (fill == .stress) ref.int(rng, -48, 48) else rng.float(f32) * 2 - 1);
        self.w = try ref.bfs(a, rng, n, 0.5, 1.5);
        self.ids = try a.alloc(i32, shape.rows);
        for (self.ids, 0..) |*id, r| id.* = @intCast((r * 1031 + 17) % table_rows);
        if (fill == .nonfinite) for (0..@min(shape.rows, 4)) |r| {
            const row = self.table[@as(usize, @intCast(self.ids[r])) * n ..][0..n];
            const at = [_]usize{ n / 3, n / 2, n - 1, 0 };
            const put = [_]f32{ ref.nan, ref.inf, -ref.inf, ref.inf };
            row[at[r]] = c.toBf16(put[r]);
            if (r == 3) row[n - 1] = c.toBf16(-ref.inf);
        };
        self.dev = .{ try ref.input(rig, self.ids), try ref.input(rig, self.table), try ref.input(rig, self.w) };
        self.out = try rig.output(shape.rows * n * 2);
        return true;
    }

    pub fn run(self: *Embed, rig: *rig_.Rig) !void {
        const table = self.dev[1] + if (self.shifted) self.shape.n * 2 else 0;
        try ops.embed(self.kern, rig.s, self.dev[0], self.shape.rows, table, self.dev[2], self.out, self.shape.n, ref.eps);
    }

    pub fn count(self: *const Embed) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn solve(self: *const Embed, a: std.mem.Allocator, s: Sums, out: []Iv) !void {
        const n = self.shape.n;
        const terms = try a.alloc(Iv, n);
        defer a.free(terms);
        const scratch = try a.alloc(f64, n);
        defer a.free(scratch);
        for (0..self.shape.rows) |r| {
            const e = self.table[@as(usize, @intCast(self.ids[r])) * n ..][0..n];
            for (terms, e) |*t, v| t.* = Iv.of(ref.bf(v) * ref.bf(v));
            const inv = ref.rms(s.sum(terms, embedDepth(self.shape), scratch), n, ref.eps);
            for (out[r * n ..][0..n], e, self.w) |*o, v, wv| o.* = Iv.of(ref.bf(wv)).mul(Iv.of(ref.bf(v)).mul(inv)).bf();
        }
    }
};

/// The row dots: the router (fp32 sigmoid scores), sinks (bf16 sigmoid), dynamic conv taps, Mini's bf16 projections.
pub const Dot = enum { router, sink, taps, proj };

fn bf16Out(d: Dot) bool {
    return d == .sink or d == .proj;
}

fn sigmoidOf(d: Dot) bool {
    return d == .router or d == .sink;
}

/// A lane's columns 32 apart, then the warp's 5 shuffles.
fn dotDepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 5;
}

/// Rows x outputs x hidden; tiles: calls of 32 rows or more with fp32 out (router, taps), bit-equal to tf_ink2_rowdot.
pub fn dotSpec(d: Dot, tiles: bool, short: bool, offset: bool) c.Spec {
    const plain: []const c.Shape = switch (d) { // comptime arrays: a spec outlives this call
        .router => &.{ .{ .rows = 16, .n = 384, .k = C }, .{ .rows = 1, .n = 384, .k = C }, .{ .rows = 31, .n = 384, .k = C }, .{ .rows = 7, .n = 384, .k = C }, .{ .rows = 16, .n = 128, .k = 2304 }, .{ .rows = 1, .n = 128, .k = 2304 }, .{ .rows = 31, .n = 128, .k = 2304 }, .{ .rows = 7, .n = 128, .k = 2304 } },
        .sink => &.{ .{ .rows = 16, .n = 24, .k = C }, .{ .rows = 1, .n = 24, .k = C }, .{ .rows = 128, .n = 24, .k = C }, .{ .rows = 2048, .n = 24, .k = C }, .{ .rows = 16, .n = 24, .k = 2304 }, .{ .rows = 1, .n = 24, .k = 2304 }, .{ .rows = 128, .n = 24, .k = 2304 }, .{ .rows = 2048, .n = 24, .k = 2304 } },
        .taps => &.{ .{ .rows = 16, .n = 16, .k = C }, .{ .rows = 1, .n = 16, .k = C }, .{ .rows = 31, .n = 16, .k = C }, .{ .rows = 16, .n = 16, .k = 2304 }, .{ .rows = 1, .n = 16, .k = 2304 }, .{ .rows = 31, .n = 16, .k = 2304 } },
        // Mini's rel table, attention gate, sinks (no sigmoid) over 2304, the output projection over 3072
        .proj => &.{ .{ .rows = 16, .n = 384, .k = 2304 }, .{ .rows = 1, .n = 3072, .k = 2304 }, .{ .rows = 128, .n = 24, .k = 2304 }, .{ .rows = 128, .n = 384, .k = 2304 }, .{ .rows = 64, .n = 2304, .k = 3072 }, .{ .rows = 4, .n = 2304, .k = 3072 } },
    };
    // bf16: 129 rows on, 32 outputs on (sinks stay on tf_ink2_rowdot); k 127/129 and 24 outputs take the fallback
    const wide: []const c.Shape = if (d == .proj) // the last two: DFlash2's absorb, fc and k/v_proj at up to 256 rows
        &.{ .{ .rows = 129, .n = 384, .k = 2304 }, .{ .rows = 2048, .n = 384, .k = 2304 }, .{ .rows = 129, .n = 40, .k = 2304 }, .{ .rows = 160, .n = 3072, .k = 2304 }, .{ .rows = 257, .n = 2304, .k = 3072 }, .{ .rows = 2048, .n = 24, .k = 2304 }, .{ .rows = 129, .n = 384, .k = 127 }, .{ .rows = 129, .n = 384, .k = 129 }, .{ .rows = 200, .n = 2304, .k = 9216 }, .{ .rows = 256, .n = 1024, .k = 2304 } }
    else if (d == .sink)
        &.{ .{ .rows = 129, .n = 64, .k = 2304 }, .{ .rows = 2048, .n = 64, .k = 2304 } }
    else if (d == .router)
        &.{ .{ .rows = 64, .n = 384, .k = C }, .{ .rows = 32, .n = 384, .k = C }, .{ .rows = 100, .n = 384, .k = C }, .{ .rows = 2048, .n = 384, .k = C }, .{ .rows = 64, .n = 128, .k = 2304 }, .{ .rows = 32, .n = 128, .k = 2304 }, .{ .rows = 100, .n = 128, .k = 2304 }, .{ .rows = 2048, .n = 128, .k = 2304 } }
    else
        &.{ .{ .rows = 64, .n = 16, .k = C }, .{ .rows = 32, .n = 16, .k = C }, .{ .rows = 100, .n = 16, .k = C }, .{ .rows = 2048, .n = 16, .k = C }, .{ .rows = 64, .n = 16, .k = 2304 }, .{ .rows = 32, .n = 16, .k = 2304 }, .{ .rows = 100, .n = 16, .k = 2304 }, .{ .rows = 2048, .n = 16, .k = 2304 } };
    const names = [4][2][]const u8{
        .{ "inkling2 ops tf_ink2_rowdot router (fp32 sigmoid scores)", "inkling2 ops tf_ink2_rowdot_tiles router (fp32 sigmoid scores)" },
        .{ "inkling2 ops tf_ink2_rowdot attention sinks (bf16 sigmoid)", "inkling2 ops tf_ink2_rowdot_tiles_bf16 sigmoid (bf16)" },
        .{ "inkling2 ops tf_ink2_rowdot dynamic conv taps (fp32)", "inkling2 ops tf_ink2_rowdot_tiles dynamic conv taps (fp32)" },
        .{ "inkling2 ops tf_ink2_rowdot Mini projections (bf16)", "inkling2 ops tf_ink2_rowdot_tiles_bf16 Mini projections (bf16)" },
    };
    var s: c.Spec = .{ .name = names[@backingInt(d)][@intFromBool(tiles)], .accum = .f32, .depth = dotDepth, .out = if (bf16Out(d)) .bf16 else .f32, .served = if (tiles) wide else plain };
    // bf16 outs take the tiles past a decode round's 128 rows only (ops.rowdot)
    s.tiles = if (tiles) .{ .{ .size = 32, .min = if (bf16Out(d)) 129 else 32 }, .{ .size = 16, .min = if (bf16Out(d)) 32 else 1 }, .{} } else .{ .{}, .{ .size = 8 }, .{} };
    if (tiles) s.replaces = "tf_ink2_rowdot";
    if (offset) {
        s.name = "inkling2 ops row dots bf16 with x and W 2 bytes off 16-byte alignment (prompt rows fall back)";
        s.served = wide[0..2];
    } else if (short and tiles) {
        s.name = "control: inkling2 ops tf_ink2_rowdot_tiles_bf16 one 128-column step short";
        s.served = wide[0..2];
    } else if (short) {
        s.name = "control: inkling2 ops tf_ink2_rowdot router one 32-column step short";
        s.tiles = .{ .{}, .{}, .{} };
        s.served = plain[0..2];
    }
    return s;
}

/// Rows x outputs x hidden through ops.rowdot's stream (8 MiB+ weights): gate and wo (bf16), a head (fp32 like taps).
pub fn streamSpec(d: Dot) c.Spec {
    const served: []const c.Shape = if (d == .proj) // tails: outputs 3073/2305, hidden 2312/1032 (a short last chunk)
        &.{ .{ .rows = 1, .n = 3072, .k = 2304 }, .{ .rows = 4, .n = 3072, .k = 2304 }, .{ .rows = 16, .n = 3072, .k = 2312 }, .{ .rows = 128, .n = 3072, .k = 2304 }, .{ .rows = 1, .n = 2304, .k = 3072 }, .{ .rows = 8, .n = 2304, .k = 3072 }, .{ .rows = 3, .n = 3073, .k = 2304 }, .{ .rows = 9, .n = 2305, .k = 3080 }, .{ .rows = 2, .n = 2048, .k = 2312 }, .{ .rows = 7, .n = 4100, .k = 1032 } }
    else
        &.{ .{ .rows = 1, .n = 4099, .k = 2304 }, .{ .rows = 5, .n = 4099, .k = 2304 }, .{ .rows = 8, .n = 1825, .k = 2304 }, .{ .rows = 31, .n = 1825, .k = 2304 } };
    const name = if (d == .proj) "inkling2 ops tf_ink2_rowdot_stream Mini projections (bf16)" else "inkling2 ops tf_ink2_rowdot_stream head (fp32)";
    return .{ .name = name, .accum = .f32, .depth = dotDepth, .out = if (bf16Out(d)) .bf16 else .f32, .served = served, .replaces = "tf_ink2_rowdot", .tiles = .{ .{ .size = 8 }, .{}, .{} } };
}

/// Decode rows 9..16 on 8 MiB+ weights take the 16-row tile; 2048 x 2048 sits on the floor, 4099 splits an out tile.
pub fn decode16Spec(d: Dot, short: bool) c.Spec {
    const served: []const c.Shape = if (d == .proj)
        &.{ .{ .rows = 9, .n = 2304, .k = 2304 }, .{ .rows = 16, .n = 2304, .k = 2304 }, .{ .rows = 15, .n = 3072, .k = 2304 }, .{ .rows = 12, .n = 2304, .k = 3072 }, .{ .rows = 9, .n = 2048, .k = 2048 }, .{ .rows = 16, .n = 4099, .k = 2304 } }
    else
        &.{ .{ .rows = 9, .n = 1825, .k = 2304 }, .{ .rows = 16, .n = 1825, .k = 2304 }, .{ .rows = 13, .n = 4099, .k = 2304 } };
    if (short) return .{ .name = "control: inkling2 ops tf_ink2_rowdot_rows16_bf16 one 128-column step short", .accum = .f32, .depth = dotDepth, .out = if (bf16Out(d)) .bf16 else .f32, .served = served[0..2], .replaces = "tf_ink2_rowdot" };
    const name = if (d == .proj) "inkling2 ops tf_ink2_rowdot_rows16_bf16 Mini projections (bf16)" else "inkling2 ops tf_ink2_rowdot_rows16 head (fp32)";
    return .{ .name = name, .accum = .f32, .depth = dotDepth, .out = if (bf16Out(d)) .bf16 else .f32, .served = served, .replaces = "tf_ink2_rowdot", .tiles = .{ .{ .size = 16, .min = 9 }, .{ .size = 16 }, .{} } };
}

/// ops.rowdot's whole-row staging: odd J idles a warp, 8192 columns fill 48 KiB; short zeroes x's last 128 columns
pub fn smallSpec(d: Dot, short: bool, reversed: bool) c.Spec {
    const served: []const c.Shape = switch (d) {
        .router => &.{ .{ .rows = 1, .n = 128, .k = 2304 }, .{ .rows = 4, .n = 128, .k = 2304 }, .{ .rows = 2, .n = 128, .k = 2304 }, .{ .rows = 3, .n = 127, .k = 2304 }, .{ .rows = 4, .n = 1, .k = 128 }, .{ .rows = 2, .n = 33, .k = 8192 }, .{ .rows = 1, .n = 227, .k = 2304 } },
        .sink => &.{ .{ .rows = 1, .n = 24, .k = 2304 }, .{ .rows = 4, .n = 24, .k = 2304 }, .{ .rows = 2, .n = 24, .k = 2304 }, .{ .rows = 3, .n = 3, .k = 384 } },
        else => &.{ .{ .rows = 1, .n = 32, .k = 2304 }, .{ .rows = 4, .n = 16, .k = 2304 }, .{ .rows = 3, .n = 32, .k = 2304 }, .{ .rows = 4, .n = 15, .k = 2304 }, .{ .rows = 2, .n = 31, .k = 256 } },
    };
    if (reversed) return .{ .name = "control: inkling2 ops tf_ink2_rowdot_small sinks over x and W reversed, posing as tf_ink2_rowdot", .accum = .f32, .depth = dotDepth, .out = .bf16, .served = served[0..2], .replaces = "tf_ink2_rowdot" };
    const name = if (short) "control: inkling2 ops tf_ink2_rowdot_small router missing x's last 128 columns" else switch (d) {
        .router => "inkling2 ops tf_ink2_rowdot_small router (fp32 sigmoid scores)",
        .sink => "inkling2 ops tf_ink2_rowdot_small attention sinks (bf16 sigmoid)",
        else => "inkling2 ops tf_ink2_rowdot_small dynamic conv taps (fp32)",
    };
    return .{ .name = name, .accum = .f32, .depth = dotDepth, .out = if (bf16Out(d)) .bf16 else .f32, .served = if (short) served[0..2] else served, .replaces = "tf_ink2_rowdot", .tiles = .{ .{}, .{ .size = 2 }, .{} } };
}

/// out[row, j] = act(x[row] . W[j]) in fp32 over bf16 inputs.
pub const Rowdot = struct {
    kern: *const ops.Kernels,
    dot: Dot,
    staged: bool = false,
    stage_probe: bool = false,
    prompt_64x16: bool = false,
    pattern: stage.Pattern = .q,
    // Small gate probes pad zero rows to129 so they still exercise the production prompt dispatcher.
    tile_rows: usize = 0,
    tile_out: u64 = 0,
    tiles: bool = false,
    short: bool = false,
    offset: bool = false, // x and W 2 bytes past 16-byte alignment: ops.rowdot keeps tf_ink2_rowdot
    stream: bool = false, // with tiles: the stream's shapes, through ops.rowdot against tf_ink2_rowdot
    decode16: bool = false, // with tiles: decode rows 9..16 on 8 MiB+ weights, the 16-row tile's band
    small: bool = false, // with tiles: decode rows under 1 MiB of weights, through ops.rowdot against tf_ink2_rowdot
    reversed: bool = false, // with small: the control, x's and W's rows reversed (the same dots, summed downward)
    rdev: [2]u64 = @splat(0),
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    dev: [2]u64 = @splat(0),
    planted: u64 = 0, // short control: x with its last 128 columns zero, read by the tile launch only
    out: u64 = 0,
    base: u64 = 0,

    pub const sums = {};

    pub fn spec(self: *const Rowdot) c.Spec {
        if (self.prompt_64x16) {
            var s = stage.spec(self.pattern, self.short, false, false, dotDepth);
            s.name = if (self.short) "control: inkling2 tf_ink2_rowdot_bf16_64x16 missing last slab" else if (self.pattern == .overflow) "inkling2 tf_ink2_rowdot_bf16_64x16 finite overflow and cancellation" else "inkling2 tf_ink2_rowdot_bf16_64x16 exact prompt projections";
            s.served = &.{ .{ .rows = 2, .n = 3072, .k = 2304 }, .{ .rows = 2, .n = 2304, .k = 3072 } };
            s.replaces = "tf_ink2_rowdot_tiles_bf16_staged";
            s.tiles = .{ .{}, .{}, .{} };
            return s;
        }
        if (self.staged) return stage.spec(self.pattern, self.short, self.offset, self.stage_probe, dotDepth);
        if (self.stream) return streamSpec(self.dot);
        if (self.decode16) return decode16Spec(self.dot, self.short);
        if (self.small) return smallSpec(self.dot, self.short, self.reversed);
        return dotSpec(self.dot, self.tiles, self.short, self.offset);
    }

    pub fn control(self: *const Rowdot) ?g.Gate {
        return if (self.short or self.reversed) .shapes else null;
    }

    pub fn free(self: *Rowdot, a: std.mem.Allocator) void {
        a.free(self.x);
        a.free(self.w);
        self.x = &.{};
        self.w = &.{};
    }

    fn outBytes(self: *const Rowdot) usize {
        return self.count() * @as(usize, if (bf16Out(self.dot)) 2 else 4);
    }

    /// Values in [-1, 1); stress: integers in [8, 16], each row's second half its first's mirror one step on.
    pub fn prepare(self: *Rowdot, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (self.prompt_64x16 and (self.kern.prompt_64x16 == null or shape.rows > 2048 or !((shape.n == 3072 and shape.k == 2304) or (shape.n == 2304 and shape.k == 3072)))) return false;
        if (shape.rows == 0 or shape.n == 0 or (shape.k % 128 != 0 and self.dot != .proj and !self.staged)) return false;
        self.free(a);
        self.shape = shape;
        self.tile_rows = if (self.prompt_64x16) 2048 else if (self.staged and (fill != .random or self.stage_probe) and shape.k % 128 == 0 and shape.n >= 32 and !self.offset) @max(shape.rows, 129) else shape.rows;
        const K = shape.k;
        const wl: f32 = if (self.dot == .router) 0.1 else 1;
        self.x = try ref.bfs(a, rng, shape.rows * K, -1, 1);
        self.w = try ref.bfs(a, rng, shape.n * K, -wl, wl);
        if (self.staged and fill == .random) stage.fill(self.pattern, self.x, self.w, K);
        if (fill == .stress) {
            const h = K / 2;
            for ([_][]u16{ self.x, self.w }, 0..) |m, mi| for (0..m.len / K) |r| {
                const row = m[r * K ..][0..K];
                for (0..h) |i| {
                    const v = ref.int(rng, 8, 16);
                    row[i] = c.toBf16(v);
                    row[h + (i + 1) % h] = c.toBf16(if (mi == 0) v else -v);
                }
            };
        }
        if (self.staged and self.short) {
            @memset(self.x, 0);
            @memset(self.w, 0);
            for (0..shape.rows) |r| @memset(self.x[r * K + K - 128 ..][0..128], c.toBf16(1));
            for (0..shape.n) |j| @memset(self.w[j * K + K - 128 ..][0..128], c.toBf16(1));
        }
        if (fill == .nonfinite or (self.staged and self.pattern == .nonfinite and fill == .random)) ref.plant(u16, self.x, shape.rows, K, ref.asBf);
        if (self.staged and self.pattern == .nonfinite and fill == .random) ref.plant(u16, self.w, shape.n, K, ref.asBf);
        // bf16 replacements: x row 0 and W row 0 hold an order witness in lane 0's chain (columns 0, 32 and 64)
        if (fill == .random and self.tiles and bf16Out(self.dot) and !self.staged and !self.offset and K > 64) {
            @memset(self.x[0..K], 0);
            core.contract.order_witness.cell(u16, self.x[0..K], 32, c.toBf16);
            for (0..3) |i| self.w[32 * i] = c.toBf16(1);
        }
        self.dev = .{ try self.upload(a, rig, self.x), try self.upload(a, rig, self.w) };
        if (self.reversed) {
            const rx = try a.dupe(u16, self.x);
            defer a.free(rx);
            const rw = try a.dupe(u16, self.w);
            defer a.free(rw);
            core.contract.order_witness.reverseRows(u16, rx, K);
            core.contract.order_witness.reverseRows(u16, rw, K);
            self.rdev = .{ try ref.input(rig, rx), try ref.input(rig, rw) };
        }
        if (self.tile_rows != shape.rows) {
            const padded = try a.alloc(u16, self.tile_rows * K);
            defer a.free(padded);
            @memset(padded, 0);
            @memcpy(padded[0..self.x.len], self.x);
            self.dev[0] = try ref.input(rig, padded);
        }
        if (self.short and self.tiles) { // a skipped last step: C stays K, so the strides are unchanged
            const z = try a.alloc(u16, self.tile_rows * K);
            defer a.free(z);
            @memcpy(z[0..self.x.len], self.x);
            @memset(z[self.x.len..], 0);
            for (0..shape.rows) |r| @memset(z[r * K + K - 128 ..][0..128], 0);
            self.planted = try self.upload(a, rig, z);
        }
        self.out = try rig.output(self.outBytes());
        self.tile_out = if (self.tile_rows != shape.rows) try rig.scratch(self.tile_rows * shape.n * 2) else self.out;
        if (self.tiles) self.base = try rig.scratch(self.tile_rows * shape.n * @as(usize, if (bf16Out(self.dot)) 2 else 4));
        return true;
    }

    fn upload(self: *const Rowdot, a: std.mem.Allocator, rig: *rig_.Rig, x: []const u16) !u64 {
        if (!self.offset) return ref.input(rig, x);
        const p = try a.alloc(u16, x.len + 1);
        defer a.free(p);
        p[0] = 0;
        @memcpy(p[1..], x);
        return (try ref.input(rig, p)) + 2;
    }

    /// tf_ink2_rowdot's launch as ops.rowdot makes it below 32 rows.
    fn plain(self: *const Rowdot, s: cuda.Stream, out: u64, k: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], out }) |v| a.add(v);
        for ([_]usize{ self.shape.n, k, @intFromBool(bf16Out(self.dot)), @intFromBool(sigmoidOf(self.dot)) }) |v| a.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(self.kern.rowdot, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.shape.n + 7) / 8) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn run(self: *Rowdot, rig: *rig_.Rig) !void {
        if (self.short and !self.tiles) return self.plain(rig.s, self.out, self.shape.k - 32);
        if (!self.tiles) return self.plain(rig.s, self.out, self.shape.k);
        const x = if (self.short) self.planted else if (self.reversed) self.rdev[0] else self.dev[0];
        const kern = if (self.prompt_64x16) ops.contractKernels(self.kern) else self.kern.*;
        try ops.rowdot(&kern, rig.s, x, if (self.reversed) self.rdev[1] else self.dev[1], self.tile_out, self.tile_rows, self.shape.n, self.shape.k, bf16Out(self.dot), sigmoidOf(self.dot));
        if (self.tile_out != self.out) {
            const b: cuda.DeviceBuffer = .{ .d = rig.gpu.d, .ptr = self.out, .len = self.outBytes(), .borrowed = true };
            try b.copyFrom(0, self.tile_out, self.outBytes(), rig.s.handle);
        }
    }

    pub fn replaced(self: *Rowdot, rig: *rig_.Rig) ![]const u8 {
        if (self.staged and self.tile_rows >= 129 and self.shape.n >= 32 and self.shape.k % 128 == 0 and !self.offset) {
            var a: cuda.Args = .{};
            for ([_]u64{ self.dev[0], self.dev[1], self.base }) |v| a.add(v);
            for ([_]usize{ self.tile_rows, self.shape.n, self.shape.k, @intFromBool(sigmoidOf(self.dot)) }) |v| a.add(@as(i32, @intCast(v)));
            try cuda.launch.launch(if (self.prompt_64x16) self.kern.rowdot_tiles_bf16 else self.kern.rowdot_tiles_bf16_reference, .{ .grid = .{ .x = @intCast((self.tile_rows + 31) / 32), .y = @intCast((self.shape.n + 15) / 16) }, .block = .{ .x = 256 } }, rig.s, &a);
        } else try self.plain(rig.s, self.base, self.shape.k);
        return rig.bytes(self.base, self.outBytes());
    }

    pub fn count(self: *const Rowdot) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn solve(self: *const Rowdot, a: std.mem.Allocator, s: Sums, out: []Iv) !void {
        const K = self.shape.k;
        const terms = try a.alloc(Iv, K);
        defer a.free(terms);
        const scratch = try a.alloc(f64, K);
        defer a.free(scratch);
        for (0..self.shape.rows) |r| for (0..self.shape.n) |j| {
            for (terms, self.x[r * K ..][0..K], self.w[j * K ..][0..K]) |*t, xv, wv| t.* = Iv.of(ref.bf(xv) * ref.bf(wv));
            var v = s.sum(terms, dotDepth(self.shape), scratch);
            if (sigmoidOf(self.dot)) v = ref.sigmoid(v);
            out[r * self.shape.n + j] = if (bf16Out(self.dot)) v.bf() else v;
        };
    }
};

/// Rows x a rank's vocabulary share x 1: the head's fp32 logits, in place.
pub fn capSpec(wrong: bool) c.Spec {
    const served = &[_]c.Shape{ .{ .rows = 16, .n = ref.share, .k = 1 }, .{ .rows = 1, .n = ref.share, .k = 1 }, .{ .rows = 128, .n = ref.share, .k = 1 } };
    return .{ .name = if (wrong) "control: inkling2 ops tf_ink2_softcap at cap 20" else "inkling2 ops tf_ink2_softcap (final logits, cap 30, in place)", .accum = .none, .depth = ref.noSums, .out = .f32, .in_place = true, .served = if (wrong) served[0..1] else served };
}

/// x = tanhf(x / 30) * 30 over the logits in place.
pub const Softcap = struct {
    kern: *const ops.Kernels,
    wrong: bool = false,
    shape: c.Shape = undefined,
    x: []f32 = &.{},
    out: u64 = 0,

    pub fn spec(self: *const Softcap) c.Spec {
        return capSpec(self.wrong);
    }

    pub fn control(self: *const Softcap) ?g.Gate {
        return if (self.wrong) .shapes else null;
    }

    pub fn free(self: *Softcap, a: std.mem.Allocator) void {
        a.free(self.x);
        self.x = &.{};
    }

    /// Logits in [-90, 90): past the cap's knee both ways.
    pub fn prepare(self: *Softcap, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        self.free(a);
        self.shape = shape;
        self.x = try ref.f32s(a, rng, shape.rows * shape.n, -90, 90);
        if (fill == .nonfinite) ref.plant(f32, self.x, shape.rows, shape.n, ref.asF32);
        self.out = try rig.output(self.x.len * 4);
        return true;
    }

    pub fn run(self: *Softcap, rig: *rig_.Rig) !void {
        try ref.restore(rig, self.out, std.mem.sliceAsBytes(self.x));
        try ops.softcap(self.kern, rig.s, self.out, self.x.len, if (self.wrong) 20 else 30);
    }

    pub fn count(self: *const Softcap) usize {
        return self.x.len;
    }

    pub fn solve(self: *const Softcap, _: std.mem.Allocator, _: Sums, out: []Iv) !void {
        for (out, self.x) |*o, v| o.* = ref.tanh(Iv.of(v).div(Iv.of(30))).mul(Iv.of(30));
    }
};
