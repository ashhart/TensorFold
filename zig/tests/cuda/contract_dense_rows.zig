//! Unscaled dense_rows originals, column-batched replacements and their planted reduction-reorder controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const moe_k = @import("contract_moe.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;

pub const DenseMode = enum { original, columns, control };
pub const DenseVariant = struct {
    cols: usize,
    name: []const u8,
    control_name: []const u8,
    symbol: [:0]const u8,
    control_symbol: [:0]const u8,
};
pub const dense_variants = [_]DenseVariant{
    .{
        .cols = 4,
        .name = "cuda dense rows tf_dense_rows_c4_1",
        .control_name = "control: reversed warp tree tf_ctl_dense_rows_c4_1",
        .symbol = "tf_dense_rows_c4_1",
        .control_symbol = "tf_ctl_dense_rows_c4_1",
    },
    .{
        .cols = 4,
        .name = "cuda dense rows tf_dense_rows_c4_4",
        .control_name = "control: reversed warp tree tf_ctl_dense_rows_c4_4",
        .symbol = "tf_dense_rows_c4_4",
        .control_symbol = "tf_ctl_dense_rows_c4_4",
    },
    .{
        .cols = 4,
        .name = "cuda dense rows tf_dense_rows_c4_16",
        .control_name = "control: reversed warp tree tf_ctl_dense_rows_c4_16",
        .symbol = "tf_dense_rows_c4_16",
        .control_symbol = "tf_ctl_dense_rows_c4_16",
    },
    .{
        .cols = 2,
        .name = "cuda dense rows tf_dense_rows_c2_32",
        .control_name = "control: reversed warp tree tf_ctl_dense_rows_c2_32",
        .symbol = "tf_dense_rows_c2_32",
        .control_symbol = "tf_ctl_dense_rows_c2_32",
    },
};

pub const DenseRows = struct {
    rig: rig_.Rig,
    tile: usize,
    g: *const cuda.dense_rows.DenseRows,
    mode: DenseMode = .original,
    f: ?cuda.Function = null,
    d: ?Dense = null,
    dev: [3]u64 = @splat(0),
    base: u64 = 0,

    pub fn deinit(self: *DenseRows) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *DenseRows) g.Kernel {
        var declared = moe_k.denseSpec(self.tile);
        if (self.mode != .original) {
            const v = dense_variants[self.tile];
            declared.name = if (self.mode == .control) v.control_name else v.name;
            declared.replaces = moe_k.denseSpec(self.tile).name;
        }
        return .{ .spec = declared, .ctx = self, .vt = &vt, .control = if (self.mode == .control) .shapes else null };
    }

    const vt = g.hooks(DenseRows);

    pub fn prepare(self: *DenseRows, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k % 8 != 0 or shape.k == 0 or shape.n == 0 or shape.rows == 0) return false;
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 1);
        const bits = try a.alloc(u16, d.w.len);
        defer a.free(bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x77);
        const rng = prng.random();
        const k = shape.k;
        for (bits) |*b| b.* = c.toBf16(if (fill == .stress) 0 else rng.float(f32) * 2 - 1);
        if (fill == .stress) for (0..shape.n) |j| for (0..k / 2) |i| {
            const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 7));
            bits[j * k + i] = c.toBf16(v);
            bits[j * k + k / 2 + i] = c.toBf16(-v);
        };
        for (d.w, bits) |*w, b| w.* = c.fromBf16(b);
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(bits));
        self.dev[2] = try self.rig.output(d.outputs() * 4);
        if (self.mode != .original or self.tile == moe_k.dense_tiles.len) self.base = try self.rig.scratch(d.outputs() * 4);
        return true;
    }

    /// The wrapper's launch, at this entry's row tile whatever the row count.
    fn launch(self: *DenseRows, f: cuda.Function, rt: usize, columns: usize, out: u64) !void {
        const sh = self.d.?.shape;
        var a: cuda.Args = .{};
        a.add(self.dev[0]);
        a.add(@as(i64, @intCast(sh.k)));
        a.add(self.dev[1]);
        a.add(out);
        a.add(@as(i64, @intCast(sh.n)));
        for ([_]usize{ sh.rows, sh.n, sh.k }) |v| a.add(@as(i32, @intCast(v)));
        const per_block = 8 * columns;
        const grid: cuda.Dim3 = .{
            .x = @intCast((sh.n + per_block - 1) / per_block),
            .y = @intCast((sh.rows + rt - 1) / rt),
            .z = 1,
        };
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = 256 } }, self.rig.s, &a);
    }

    pub fn run(self: *DenseRows) !void {
        const tiled = self.tile == moe_k.dense_tiles.len;
        const rt = if (tiled) 64 else moe_k.dense_tiles[self.tile];
        const columns = if (self.mode == .original) 1 else dense_variants[self.tile].cols;
        const f = self.f orelse if (tiled) self.g.tiled else self.g.fns[self.tile];
        try self.launch(f, rt, columns, self.dev[2]);
        try self.rig.s.synchronize();
    }

    /// The original tile on the same inputs, with its original launch grid.
    pub fn replaced(self: *DenseRows) ![]const u8 {
        const base_tile = if (self.tile < moe_k.dense_tiles.len) self.tile else moe_k.dense_tiles.len - 1;
        try self.launch(self.g.fns[base_tile], moe_k.dense_tiles[base_tile], 1, self.base);
        return self.rig.bytes(self.base, self.count() * 4);
    }

    pub fn count(self: *DenseRows) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *DenseRows, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *DenseRows, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

/// Every tile in original, column-batched and control modes, resolved against the loaded module.
pub fn modes(
    gpu: check.Gpu,
    s: cuda.Stream,
    fns: *const cuda.dense_rows.DenseRows,
    controls: cuda.Module,
) ![moe_k.dense_tiles.len * 3 + 1]DenseRows {
    var out: [moe_k.dense_tiles.len * 3 + 1]DenseRows = undefined;
    var built: usize = 0;
    errdefer for (out[0..built]) |*x| x.deinit();
    for (out[0 .. moe_k.dense_tiles.len * 3], 0..) |*x, i| {
        const tile = i % moe_k.dense_tiles.len;
        const mode: DenseMode = @fromBackingInt(@intCast(i / moe_k.dense_tiles.len));
        const v = dense_variants[tile];
        const f: ?cuda.Function = switch (mode) {
            .original => null,
            .columns => try fns.mod.function(v.symbol),
            .control => try controls.function(v.control_symbol),
        };
        x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .tile = tile, .g = fns, .mode = mode, .f = f };
        built += 1;
    }
    out[moe_k.dense_tiles.len * 3] = .{ .rig = .{ .gpu = gpu, .s = s }, .tile = moe_k.dense_tiles.len, .g = fns };
    return out;
}
