//! The twelve Flash Next CUDA DFlash2 launches, guarded buffers, exact selectors, and planted red controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_flashnext_dflash2_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const ops = flash.cuda_dflash2_ops;
const Kind = ref.Kind;

pub const Fault = enum { none, shapes, nonfinite };
pub const Entry = struct { kind: Kind, fault: Fault = .none };
pub const entries = [_]Entry{
    .{ .kind = .rope_init },                      .{ .kind = .embed },                      .{ .kind = .norm },                        .{ .kind = .norm16 },
    .{ .kind = .conv },                           .{ .kind = .ctx_kv },                     .{ .kind = .block_qkv },                   .{ .kind = .attend },
    .{ .kind = .attend_merge },                   .{ .kind = .silu_mul },                   .{ .kind = .topk16 },                      .{ .kind = .walk },
    .{ .kind = .rope_init, .fault = .shapes },    .{ .kind = .embed, .fault = .shapes },    .{ .kind = .norm, .fault = .shapes },      .{ .kind = .norm16, .fault = .shapes },
    .{ .kind = .conv, .fault = .shapes },         .{ .kind = .ctx_kv, .fault = .shapes },   .{ .kind = .block_qkv, .fault = .shapes }, .{ .kind = .attend, .fault = .shapes },
    .{ .kind = .attend_merge, .fault = .shapes }, .{ .kind = .silu_mul, .fault = .shapes }, .{ .kind = .topk16, .fault = .shapes },    .{ .kind = .walk, .fault = .shapes },
    .{ .kind = .topk16, .fault = .nonfinite },    .{ .kind = .walk, .fault = .nonfinite },
};

fn symbols(kind: Kind) []const []const u8 {
    return switch (kind) {
        .rope_init => &.{"tf_fn_df2_rope_init"},
        .embed => &.{"tf_fn_df2_embed"},
        .norm => &.{"tf_fn_df2_norm"},
        .norm16 => &.{"tf_fn_df2_norm16"},
        .conv => &.{"tf_fn_df2_conv"},
        .ctx_kv => &.{"tf_fn_df2_ctx_kv"},
        .block_qkv => &.{"tf_fn_df2_block_qkv"},
        .attend => &.{"tf_fn_df2_attend"},
        .attend_merge => &.{"tf_fn_df2_attend_merge"},
        .silu_mul => &.{"tf_fn_df2_silu_mul"},
        .topk16 => &.{ "tf_fn_df2_topk16_split", "tf_fn_df2_topk16_merge" },
        .walk => &.{"tf_fn_df2_walk"},
    };
}
fn name(e: Entry) []const u8 {
    if (e.fault == .none) return switch (e.kind) {
        .rope_init => "cuda flashnext_dflash2 tf_fn_df2_rope_init",
        .embed => "cuda flashnext_dflash2 tf_fn_df2_embed",
        .norm => "cuda flashnext_dflash2 tf_fn_df2_norm",
        .norm16 => "cuda flashnext_dflash2 tf_fn_df2_norm16",
        .conv => "cuda flashnext_dflash2 tf_fn_df2_conv",
        .ctx_kv => "cuda flashnext_dflash2 tf_fn_df2_ctx_kv",
        .block_qkv => "cuda flashnext_dflash2 tf_fn_df2_block_qkv",
        .attend => "cuda flashnext_dflash2 tf_fn_df2_attend",
        .attend_merge => "cuda flashnext_dflash2 tf_fn_df2_attend_merge",
        .silu_mul => "cuda flashnext_dflash2 tf_fn_df2_silu_mul",
        .topk16 => "cuda flashnext_dflash2 tf_fn_df2_topk16_split + tf_fn_df2_topk16_merge",
        .walk => "cuda flashnext_dflash2 tf_fn_df2_walk",
    };
    if (e.fault == .nonfinite) return switch (e.kind) {
        .topk16 => "control: cuda flashnext_dflash2 topk16 accepts non-finite scores",
        .walk => "control: cuda flashnext_dflash2 walk reads a rejected predecessor",
        else => unreachable,
    };
    return switch (e.kind) {
        .rope_init => "control: cuda flashnext_dflash2 tf_fn_df2_rope_init wrong arguments",
        .embed => "control: cuda flashnext_dflash2 tf_fn_df2_embed wrong arguments",
        .norm => "control: cuda flashnext_dflash2 tf_fn_df2_norm wrong arguments",
        .norm16 => "control: cuda flashnext_dflash2 tf_fn_df2_norm16 wrong arguments",
        .conv => "control: cuda flashnext_dflash2 tf_fn_df2_conv wrong arguments",
        .ctx_kv => "control: cuda flashnext_dflash2 tf_fn_df2_ctx_kv wrong arguments",
        .block_qkv => "control: cuda flashnext_dflash2 tf_fn_df2_block_qkv wrong arguments",
        .attend => "control: cuda flashnext_dflash2 tf_fn_df2_attend wrong arguments",
        .attend_merge => "control: cuda flashnext_dflash2 tf_fn_df2_attend_merge wrong arguments",
        .silu_mul => "control: cuda flashnext_dflash2 tf_fn_df2_silu_mul wrong arguments",
        .topk16 => "control: cuda flashnext_dflash2 tf_fn_df2_topk16_split + tf_fn_df2_topk16_merge wrong arguments",
        .walk => "control: cuda flashnext_dflash2 tf_fn_df2_walk wrong arguments",
    };
}
fn served(kind: Kind) []const c.Shape {
    return switch (kind) {
        .rope_init => &.{ .{ .rows = 5, .n = 64, .k = 0 }, .{ .rows = 1, .n = 64, .k = 1 } },
        .embed => &.{ .{ .rows = ref.BLOCK, .n = ref.H, .k = 0 }, .{ .rows = 1, .n = ref.H, .k = 0 } },
        .norm, .conv => &.{ .{ .rows = ref.BLOCK, .n = ref.H, .k = 0 }, .{ .rows = ref.BLOCK, .n = ref.H, .k = 1 } },
        .norm16 => &.{ .{ .rows = 5, .n = ref.H, .k = 0 }, .{ .rows = 1, .n = ref.H, .k = 0 }, .{ .rows = ref.BLOCK, .n = ref.H, .k = 0 } },
        .ctx_kv => &.{ .{ .rows = 5, .n = ref.KV, .k = 17 }, .{ .rows = 1, .n = ref.KV, .k = 31 }, .{ .rows = ref.BLOCK, .n = ref.KV, .k = 67 } },
        .block_qkv => &.{ .{ .rows = ref.BLOCK, .n = ref.Q, .k = 17 }, .{ .rows = ref.BLOCK, .n = ref.Q, .k = 67 } },
        .attend => &.{ .{ .rows = ref.BLOCK, .n = 0, .k = 0 }, .{ .rows = ref.BLOCK, .n = 17, .k = 0 }, .{ .rows = ref.BLOCK, .n = 140, .k = 1 } },
        .attend_merge => &.{ .{ .rows = ref.BLOCK, .n = 1, .k = 0 }, .{ .rows = ref.BLOCK, .n = 2, .k = 0 }, .{ .rows = ref.BLOCK, .n = 3, .k = 0 } },
        .silu_mul => &.{.{ .rows = ref.BLOCK, .n = ref.INTER, .k = 0 }},
        .topk16 => &.{ .{ .rows = 7, .n = 64, .k = 0 }, .{ .rows = 7, .n = 4096, .k = 0 }, .{ .rows = 7, .n = 256, .k = 1 } },
        .walk => &.{ .{ .rows = 7, .n = 64, .k = 1 }, .{ .rows = 7, .n = 64, .k = 0 } },
    };
}
fn depth(s: c.Shape) usize {
    return s.k + 16;
}
fn rounded(values: []f32) void {
    for (values) |*v| v.* = ref.bf(v.*);
}
fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, args);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: Rig,
    kernels: *const ops.Kernels,
    controls: *const cuda.Module,
    entry: Entry,
    shape: c.Shape = undefined,
    f: [6][]f32 = @splat(&.{}),
    u: [3][]u32 = @splat(&.{}),
    refs: [6]u64 = @splat(0),
    outs: [3]u64 = @splat(0),
    inv_pow: u64 = 0,
    topk_pvals: u64 = 0,
    topk_pids: u64 = 0,
    topk_pnf: u64 = 0,
    meta: ops.DraftMeta = undefined,
    meta_fault: u64 = 0,
    attend_args: ops.AttendArgs = undefined,

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    const vt = g.hooks(Probe);
    pub fn kernel(self: *Probe) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = switch (self.entry.fault) {
            .none => null,
            .shapes => .shapes,
            .nonfinite => .nonfinite,
        }, .spec = .{
            .name = name(self.entry),
            .accum = .none,
            .depth = depth,
            .out = switch (self.entry.kind) {
                .rope_init => .raw,
                .embed, .attend, .topk16, .walk => .f32,
                else => .bf16,
            },
            .served = served(self.entry.kind),
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "serial FP32/FP64 reference, exact selector outputs and explicit BF16/guard invariants" },
        } };
    }
    pub fn count(self: *Probe) usize {
        const rows = self.shape.rows;
        return switch (self.entry.kind) {
            .rope_init => 64 * 8,
            .embed => rows * ref.H,
            .norm => 2 * rows * ref.H,
            .norm16, .conv => rows * ref.H,
            .ctx_kv => 2 * rows * ref.KV,
            .block_qkv => rows * (ref.Q + 2 * ref.KV),
            .attend => rows * ref.QH * self.attend_args.chunks * ref.PART,
            .attend_merge => rows * ref.Q,
            .silu_mul => rows * ref.INTER,
            .topk16 => 2 * rows * ref.TOPK,
            .walk => 1 + rows,
        };
    }
    fn floats(self: *Probe, n: usize, rng: std.Random) ![]f32 {
        const values = try self.arena.allocator().alloc(f32, n);
        for (values) |*v| v.* = rng.float(f32) * 0.5 - 0.25;
        return values;
    }
    fn inputF(self: *Probe, values: []const f32, is_bf: bool) !u64 {
        if (!is_bf) return self.rig.input(std.mem.sliceAsBytes(values));
        const bits = try self.arena.allocator().alloc(u16, values.len);
        for (bits, values) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }
    fn output(self: *Probe, slot: usize, elements: usize, elem: c.Elem) !void {
        self.outs[slot] = try self.rig.output(elements * c.size(elem));
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        var admitted = false;
        for (served(self.entry.kind)) |s| if (std.meta.eql(shape, s)) {
            admitted = true;
            break;
        };
        if (!admitted) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = @splat(&.{});
        self.u = @splat(&.{});
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nf = fill == .nonfinite;
        const rows = shape.rows;
        switch (self.entry.kind) {
            .rope_init => {
                self.f[0] = try self.arena.allocator().alloc(f32, 1);
                self.f[0][0] = if (nf) std.math.nan(f32) else if (shape.k != 0) 1_000_000.0 else ref.THETA;
                try self.output(0, 64 * 8, .raw);
            },
            .embed => {
                const vocab = 32;
                self.u[0] = try self.arena.allocator().alloc(u32, rows);
                for (self.u[0], 0..) |*id, i| id.* = @intCast((i * 5 + 3) % vocab);
                self.f[0] = try self.floats(vocab * ref.H, rng);
                if (nf) self.f[0][self.u[0][0] * ref.H] = std.math.nan(f32);
                rounded(self.f[0]);
                self.refs[0] = try self.rig.input(std.mem.sliceAsBytes(self.u[0]));
                self.refs[1] = try self.inputF(self.f[0], true);
                try self.output(0, rows * ref.H, .f32);
            },
            .norm => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                self.f[1] = try self.floats(rows * ref.H, rng);
                self.f[2] = try self.floats(ref.H, rng);
                for (self.f[2]) |*w| w.* = 1.25 + w.*;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[1]);
                rounded(self.f[2]);
                try self.output(0, rows * ref.H, .f32);
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[0], .len = rows * ref.H * 4 }).upload(0, std.mem.sliceAsBytes(self.f[0]));
                self.refs[0] = try self.inputF(self.f[1], true);
                self.refs[1] = try self.inputF(self.f[2], true);
                try self.output(1, rows * ref.H, .bf16);
            },
            .norm16 => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                self.f[1] = try self.floats(ref.H, rng);
                for (self.f[1]) |*w| w.* = 1.5 + w.*;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                rounded(self.f[1]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.refs[1] = try self.inputF(self.f[1], true);
                try self.output(0, rows * ref.H, .bf16);
            },
            .conv => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                self.f[1] = try self.floats(rows * 4 * ref.GROUPS, rng);
                self.f[2] = try self.floats(4 * ref.H, rng);
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (self.f[0..3]) |v| rounded(v);
                for (0..3) |j| self.refs[j] = try self.inputF(self.f[j], true);
                try self.output(0, rows * ref.H, .bf16);
            },
            .ctx_kv => {
                self.f[0] = try self.floats(rows * ref.KV, rng);
                self.f[1] = try self.floats(rows * ref.KV, rng);
                self.f[2] = try self.floats(ref.D, rng);
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (self.f[0..3]) |v| rounded(v);
                for (0..3) |j| self.refs[j] = try self.inputF(self.f[j], true);
                var pows: [64]f64 = undefined;
                for (0..64) |i| pows[i] = std.math.pow(f64, @as(f64, ref.THETA), @as(f64, @floatFromInt(2 * i)) / 128.0);
                self.inv_pow = try self.rig.input(std.mem.sliceAsBytes(&pows));
                try self.output(0, rows * ref.KV, .bf16);
                try self.output(1, rows * ref.KV, .bf16);
            },
            .block_qkv => {
                const sizes = [_]usize{ rows * ref.Q, rows * ref.KV, rows * ref.KV, ref.D, ref.D };
                for (sizes, 0..) |n, j| {
                    self.f[j] = try self.floats(n, rng);
                    rounded(self.f[j]);
                }
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (0..5) |j| self.refs[j] = try self.inputF(self.f[j], true);
                var pows: [64]f64 = undefined;
                for (0..64) |i| pows[i] = std.math.pow(f64, @as(f64, ref.THETA), @as(f64, @floatFromInt(2 * i)) / 128.0);
                self.inv_pow = try self.rig.input(std.mem.sliceAsBytes(&pows));
                self.meta = .{ .anchor = @intCast(shape.k), .from = 0, .lo = 0, .retained = 0, .keys = @intCast(rows) };
                self.refs[5] = try self.rig.input(std.mem.asBytes(&self.meta));
                var bad_meta = self.meta;
                bad_meta.anchor += 1;
                self.meta_fault = try self.rig.input(std.mem.asBytes(&bad_meta));
                try self.output(0, rows * ref.Q, .bf16);
                try self.output(1, rows * ref.KV, .bf16);
                try self.output(2, rows * ref.KV, .bf16);
            },
            .attend => {
                const retained = shape.n;
                const ring = @max(retained, 1);
                const keys = retained + rows;
                const chunks = (keys + 127) / 128;
                self.meta = .{ .anchor = @intCast(retained + 20), .from = 20, .lo = 20, .retained = @intCast(retained), .keys = @intCast(keys) };
                self.attend_args = .{ .rows = @intCast(rows), .window = if (shape.k != 0) 64 else 2048, .ring = @intCast(ring), .chunks = @intCast(chunks), .scale = 1.0 / @sqrt(@as(f32, ref.D)) };
                const sizes = [_]usize{ rows * ref.Q, rows * ref.KV, rows * ref.KV, ring * ref.KV, ring * ref.KV };
                for (sizes, 0..) |n, j| {
                    self.f[j] = try self.floats(n, rng);
                    rounded(self.f[j]);
                }
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (0..5) |j| self.refs[j] = try self.inputF(self.f[j], true);
                self.refs[5] = try self.rig.input(std.mem.asBytes(&self.meta));
                var bad_meta = self.meta;
                bad_meta.from += 1;
                self.meta_fault = try self.rig.input(std.mem.asBytes(&bad_meta));
                try self.output(0, rows * ref.QH * chunks * ref.PART, .f32);
            },
            .attend_merge => {
                const chunks = shape.n;
                self.attend_args = .{ .rows = @intCast(rows), .window = 2048, .ring = 1, .chunks = @intCast(chunks), .scale = 1.0 };
                self.f[0] = try self.floats(rows * ref.QH * chunks * ref.PART, rng);
                for (0..rows) |r| for (0..ref.KVH) |kh| for (0..chunks) |ch| for (0..ref.G) |gg| {
                    const base = (((r * ref.KVH + kh) * chunks + ch) * ref.G + gg) * ref.PART;
                    self.f[0][base + ref.D] = if (chunks >= 3 and ch == 1 and r == 0 and kh == 0 and gg == 0)
                        -std.math.inf(f32)
                    else
                        @as(f32, @floatFromInt(ch)) * 1.5 - 0.5 + rng.float(f32) * 0.25;
                    self.f[0][base + ref.D + 1] = if (self.f[0][base + ref.D] == -std.math.inf(f32)) 0.0 else 0.5 + rng.float(f32) * 2.0;
                };
                if (nf) self.f[0][ref.D] = std.math.nan(f32);
                self.refs[0] = try self.inputF(self.f[0], false);
                try self.output(0, rows * ref.Q, .bf16);
            },
            .silu_mul => {
                self.f[0] = try self.floats(rows * ref.INTER, rng);
                self.f[1] = try self.floats(rows * ref.INTER, rng);
                for (self.f[0]) |*v| v.* *= 8.0;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                rounded(self.f[1]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.refs[1] = try self.inputF(self.f[1], true);
                try self.output(0, rows * ref.INTER, .bf16);
            },
            .topk16 => {
                const vocab = shape.n;
                const stride = vocab + 16;
                self.f[0] = try self.floats(rows * stride, rng);
                for (self.f[0]) |*v| v.* = rng.float(f32) * 40.0 - 20.0;
                if (shape.k != 0) for (0..rows) |r| {
                    for (0..vocab) |tok| self.f[0][r * stride + tok] = 1.0;
                    self.f[0][r * stride + 5] = 5.0;
                    self.f[0][r * stride + 9] = 4.0;
                };
                if (nf) {
                    self.f[0][3] = std.math.nan(f32);
                    self.f[0][stride + 7] = std.math.inf(f32);
                    self.f[0][2 * stride + 11] = -std.math.inf(f32);
                }
                rounded(self.f[0]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.topk_pvals = try self.rig.scratch(rows * ops.topk_splits * ref.TOPK * 4);
                self.topk_pids = try self.rig.scratch(rows * ops.topk_splits * ref.TOPK * 4);
                self.topk_pnf = try self.rig.scratch(rows * ops.topk_splits * 4);
                try self.output(0, rows * ref.TOPK, .f32);
                try self.output(1, rows * ref.TOPK, .f32);
            },
            .walk => {
                const vocab = shape.n;
                self.f[0] = try self.floats(rows * ref.TOPK, rng);
                self.u[0] = try self.arena.allocator().alloc(u32, rows * ref.TOPK);
                self.f[1] = try self.floats(rows * ref.RANK, rng);
                self.f[2] = try self.floats(vocab * ref.RANK, rng);
                self.f[3] = try self.floats(vocab * ref.RANK, rng);
                for (self.f[0]) |*v| v.* = 0.05 * v.*;
                for (self.f[1]) |*v| v.* = 1.0 + v.*;
                for (self.f[2]) |*v| v.* = 0.5 * v.*;
                for (self.f[3]) |*v| v.* = 0.5 * v.*;
                for (0..rows) |e| {
                    for (0..ref.TOPK) |ci| self.u[0][e * ref.TOPK + ci] = @intCast((e * 7 + ci * 3 + 1) % vocab);
                }
                const seed_tok: u32 = 2;
                const target_cand = self.u[0][5];
                for (0..ref.RANK) |d| {
                    self.f[1][d] = 1.0;
                    self.f[2][seed_tok * ref.RANK + d] = 0.5;
                    self.f[3][target_cand * ref.RANK + d] = 1.0;
                }
                self.f[0][0] = 2.0;
                self.f[0][5] = 0.0;
                for (self.f[1..4]) |v| rounded(v);
                if (nf) for (0..ref.TOPK) |ci| {
                    self.u[0][ci] = 0xffffffff;
                    self.f[0][ci] = -std.math.inf(f32);
                };
                self.refs[0] = try self.inputF(self.f[0], false);
                self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(self.u[0]));
                self.refs[2] = try self.inputF(self.f[1], true);
                self.refs[3] = try self.inputF(self.f[2], true);
                self.refs[4] = try self.inputF(self.f[3], true);
                try self.output(0, 1 + rows, .f32);
                const seq_init = try self.arena.allocator().alloc(u32, 1 + rows);
                seq_init[0] = seed_tok;
                for (seq_init[1..]) |*v| v.* = 0x12345678;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[0], .len = (1 + rows) * 4 }).upload(0, std.mem.sliceAsBytes(seq_init));
            },
        }
        return true;
    }

    pub fn run(self: *Probe) !void {
        const R = self.refs;
        const O = self.outs;
        const k = self.kernels;
        const s = self.rig.s;
        const fault = self.entry.fault == .shapes;
        switch (self.entry.kind) {
            .rope_init => {
                var a: cuda.Args = .{};
                a.add(if (fault) self.f[0][0] * 2.0 else self.f[0][0]);
                a.add(O[0]);
                try go(k.rope_init_fn, s, .{ .x = 1 }, 64, &a);
            },
            .embed => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(ops.EmbedArgs{ .rows = @intCast(self.shape.rows), .width = if (fault) ref.H - 16 else ref.H });
                a.add(O[0]);
                try go(k.embed_fn, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .norm => {
                var a: cuda.Args = .{};
                a.add(O[0]);
                a.add(R[0]);
                a.add(R[1]);
                a.add(ops.NormArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .eps = ref.EPS, .add = @intFromBool((self.shape.k != 0) != fault) });
                a.add(O[1]);
                try go(k.norm_fn, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .norm16 => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(if (fault) R[0] else R[1]);
                a.add(ops.NormArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .eps = ref.EPS, .add = 0 });
                a.add(O[0]);
                try go(k.norm16_fn, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .conv => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(R[2]);
                a.add(ops.ConvArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .block = ref.BLOCK, .groups = ref.GROUPS, .side = @intCast(self.shape.k ^ @intFromBool(fault)) });
                a.add(O[0]);
                try go(k.conv_fn, s, .{ .x = (ref.H + 255) / 256, .y = @intCast(self.shape.rows) }, 256, &a);
            },
            .ctx_kv => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(R[2]);
                a.add(self.inv_pow);
                a.add(ops.CtxArgs{ .rows = @intCast(self.shape.rows), .pos0 = @intCast(self.shape.k + @intFromBool(fault)), .ring = @intCast(self.shape.rows), .eps = ref.EPS, .theta = ref.THETA });
                a.add(O[0]);
                a.add(O[1]);
                try go(k.ctx_kv_fn, s, .{ .x = ref.KVH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .block_qkv => {
                var a: cuda.Args = .{};
                for (R[0..5]) |v| a.add(v);
                a.add(self.inv_pow);
                a.add(if (fault) self.meta_fault else R[5]);
                a.add(ops.BlockQkvArgs{ .rows = @intCast(self.shape.rows), .block = ref.BLOCK, .eps = ref.EPS, .theta = ref.THETA });
                for (O) |v| a.add(v);
                try go(k.block_qkv_fn, s, .{ .x = ref.QH + ref.KVH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .attend => {
                var a: cuda.Args = .{};
                for (R[0..5]) |v| a.add(v);
                a.add(if (fault) self.meta_fault else R[5]);
                a.add(self.attend_args);
                a.add(O[0]);
                try go(k.attend_fn, s, .{ .x = ref.KVH, .y = @intCast(self.shape.rows), .z = self.attend_args.chunks }, 256, &a);
            },
            .attend_merge => {
                var launch_args = self.attend_args;
                launch_args.chunks -= @intFromBool(fault);
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(launch_args);
                a.add(O[0]);
                try go(k.merge_fn, s, .{ .x = ref.QH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .silu_mul => {
                var a: cuda.Args = .{};
                a.add(if (fault) R[1] else R[0]);
                a.add(if (fault) R[0] else R[1]);
                a.add(ops.ActArgs{ .count = @intCast(self.shape.rows * ref.INTER) });
                a.add(O[0]);
                try go(k.silu_fn, s, .{ .x = @intCast((self.shape.rows * ref.INTER + 255) / 256) }, 256, &a);
            },
            .topk16 => {
                const args = ops.TopkArgs{ .rows = @intCast(self.shape.rows), .vocab = @intCast(self.shape.n), .k = ref.TOPK, .stride = @intCast(self.shape.n + @as(usize, if (fault) 0 else 16)) };
                if (self.entry.fault == .nonfinite) {
                    var a: cuda.Args = .{};
                    a.add(R[0]);
                    a.add(args);
                    a.add(O[0]);
                    a.add(O[1]);
                    const f = try self.controls.function("tf_ctl_ink2_df2_topk_nonfinite");
                    try go(f, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
                } else {
                    var a: cuda.Args = .{};
                    a.add(R[0]);
                    a.add(args);
                    a.add(self.topk_pvals);
                    a.add(self.topk_pids);
                    a.add(self.topk_pnf);
                    try go(k.topk_split_fn, s, .{ .x = @intCast(self.shape.rows), .y = ops.topk_splits }, 256, &a);
                    var b: cuda.Args = .{};
                    b.add(self.topk_pvals);
                    b.add(self.topk_pids);
                    b.add(self.topk_pnf);
                    b.add(args);
                    b.add(O[0]);
                    b.add(O[1]);
                    try go(k.topk_merge_fn, s, .{ .x = @intCast(self.shape.rows) }, 32, &b);
                }
            },
            .walk => {
                var a: cuda.Args = .{};
                for (R[0..5]) |v| a.add(v);
                a.add(ops.WalkArgs{ .slots = @intCast(self.shape.rows), .rank = ref.RANK, .top = @as(u32, ref.TOPK) - @as(u32, @intFromBool(fault)), .vocab = @intCast(self.shape.n), .softcap = if (self.shape.k != 0) 30.0 else 0.0 });
                a.add(O[0]);
                const f = if (self.entry.fault == .nonfinite) try self.controls.function("tf_ctl_ink2_df2_walk_nonfinite") else k.walk_fn;
                try go(f, s, .{ .x = 1 }, 256, &a);
            },
        }
        try s.synchronize();
    }
    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        ref.computeReference(self.entry.kind, self.shape, self.meta, self.attend_args, self.f, self.u, want, mag);
    }
    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        if (gate != .shapes and gate != .nonfinite) return "numeric hooks must be used";
        const bytes = try self.rig.outputBytes();
        if (self.entry.kind == .rope_init) return ref.checkRopeInit(self.f[0][0], bytes);
        if (self.entry.kind == .topk16) return ref.checkTopk16(self.a, self.shape, self.f[0], bytes);
        if (self.entry.kind == .walk) return ref.checkWalk(self.shape, self.f, self.u[0], bytes);
        const want = try self.a.alloc(f64, self.count());
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, self.count());
        defer self.a.free(mag);
        try self.reference(want, mag);
        return ref.checkNumeric(self.entry.kind, self.shape, want, bytes);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    kernels: ops.Kernels,
    controls: cuda.Module,
    probes: [entries.len]Probe = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .kernels = try ops.Kernels.load(gpu.d), .controls = controls };
        errdefer self.kernels.unload();
        for (&self.probes, entries) |*probe, entry| probe.* = .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .gpu = gpu, .s = s },
            .kernels = &self.kernels,
            .controls = &self.controls,
            .entry = entry,
        };
        errdefer for (&self.probes) |*probe| probe.deinit();
        for (&self.probes) |*probe| try list.append(a, probe.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.probes) |*probe| probe.deinit();
        self.kernels.unload();
        self.a.destroy(self);
    }
};

test "Flash Next CUDA DFlash2 contract covers twelve launches and each planted control" {
    std.mem.doNotOptimizeAway(&Probe.vt);
    try std.testing.expectEqual(@as(usize, 12), entries.len - 14);
    try std.testing.expectEqual(@as(usize, 26), entries.len);
    for (entries) |e| if (e.fault == .none) for (symbols(e.kind)) |sym| try std.testing.expect(std.mem.indexOf(u8, name(e), sym) != null);
}
