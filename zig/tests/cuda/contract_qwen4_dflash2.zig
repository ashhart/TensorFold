//! Twelve Qwen4 CUDA DFlash2 launches, guarded buffers, exact selectors, and twelve planted red controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_qwen4_dflash2_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Kind = ref.Kind;

pub const Fault = enum { none, shapes };
pub const Entry = struct { kind: Kind, fault: Fault = .none };
pub const entries = [_]Entry{
    .{ .kind = .tap_copy },                      .{ .kind = .build_resid },                   .{ .kind = .norm16 },
    .{ .kind = .norm },                          .{ .kind = .conv },                          .{ .kind = .ctx_kv },
    .{ .kind = .block_qkv },                     .{ .kind = .attend },                        .{ .kind = .attend_merge },
    .{ .kind = .silu_mul_gu },                   .{ .kind = .topk16 },                        .{ .kind = .walk },
    .{ .kind = .tap_copy, .fault = .shapes },    .{ .kind = .build_resid, .fault = .shapes }, .{ .kind = .norm16, .fault = .shapes },
    .{ .kind = .norm, .fault = .shapes },        .{ .kind = .conv, .fault = .shapes },        .{ .kind = .ctx_kv, .fault = .shapes },
    .{ .kind = .block_qkv, .fault = .shapes },   .{ .kind = .attend, .fault = .shapes },      .{ .kind = .attend_merge, .fault = .shapes },
    .{ .kind = .silu_mul_gu, .fault = .shapes }, .{ .kind = .topk16, .fault = .shapes },      .{ .kind = .walk, .fault = .shapes },
};

fn name(e: Entry) []const u8 {
    if (e.fault == .none) return switch (e.kind) {
        .tap_copy => "cuda qwen4_dflash2 q4_df2_tap_copy",
        .build_resid => "cuda qwen4_dflash2 q4_df2_build_resid",
        .norm16 => "cuda qwen4_dflash2 q4_df2_norm16",
        .norm => "cuda qwen4_dflash2 q4_df2_norm",
        .conv => "cuda qwen4_dflash2 q4_df2_conv",
        .ctx_kv => "cuda qwen4_dflash2 q4_df2_ctx_kv",
        .block_qkv => "cuda qwen4_dflash2 q4_df2_block_qkv",
        .attend => "cuda qwen4_dflash2 q4_df2_attend",
        .attend_merge => "cuda qwen4_dflash2 q4_df2_attend_merge",
        .silu_mul_gu => "cuda qwen4_dflash2 q4_df2_silu_mul_gu",
        .topk16 => "cuda qwen4_dflash2 q4_df2_topk16",
        .walk => "cuda qwen4_dflash2 q4_df2_walk",
    };
    return switch (e.kind) {
        .tap_copy => "control: cuda qwen4_dflash2 q4_df2_tap_copy wrong tap index",
        .build_resid => "control: cuda qwen4_dflash2 q4_df2_build_resid wrong streams",
        .norm16 => "control: cuda qwen4_dflash2 q4_df2_norm16 wrong weight",
        .norm => "control: cuda qwen4_dflash2 q4_df2_norm wrong add flag",
        .conv => "control: cuda qwen4_dflash2 q4_df2_conv wrong side",
        .ctx_kv => "control: cuda qwen4_dflash2 q4_df2_ctx_kv wrong pos0",
        .block_qkv => "control: cuda qwen4_dflash2 q4_df2_block_qkv wrong pos0",
        .attend => "control: cuda qwen4_dflash2 q4_df2_attend wrong causal flag",
        .attend_merge => "control: cuda qwen4_dflash2 q4_df2_attend_merge dropped chunk",
        .silu_mul_gu => "control: cuda qwen4_dflash2 q4_df2_silu_mul_gu wrong width",
        .topk16 => "control: cuda qwen4_dflash2 q4_df2_topk16 wrong stride",
        .walk => "control: cuda qwen4_dflash2 q4_df2_walk truncated top",
    };
}

fn served(kind: Kind) []const c.Shape {
    return switch (kind) {
        .tap_copy => &.{ .{ .rows = 1, .n = ref.H, .k = 0 }, .{ .rows = ref.BLOCK, .n = ref.H, .k = 3 } },
        .build_resid => &.{.{ .rows = ref.BLOCK, .n = ref.H, .k = 0 }},
        .norm16 => &.{ .{ .rows = 1, .n = ref.H, .k = 0 }, .{ .rows = ref.BLOCK, .n = ref.H, .k = 0 } },
        .norm, .conv => &.{ .{ .rows = ref.BLOCK, .n = ref.H, .k = 0 }, .{ .rows = ref.BLOCK, .n = ref.H, .k = 1 } },
        .ctx_kv => &.{ .{ .rows = 5, .n = ref.KV, .k = 17 }, .{ .rows = ref.BLOCK, .n = ref.KV, .k = 67 } },
        .block_qkv => &.{ .{ .rows = ref.BLOCK, .n = ref.Q, .k = 17 }, .{ .rows = ref.BLOCK, .n = ref.Q, .k = 67 } },
        .attend => &.{ .{ .rows = ref.BLOCK, .n = 0, .k = 1 }, .{ .rows = ref.BLOCK, .n = 17, .k = 1 }, .{ .rows = ref.BLOCK, .n = 140, .k = 0 } },
        .attend_merge => &.{ .{ .rows = ref.BLOCK, .n = 1, .k = 0 }, .{ .rows = ref.BLOCK, .n = 2, .k = 0 }, .{ .rows = ref.BLOCK, .n = 3, .k = 0 } },
        .silu_mul_gu => &.{.{ .rows = ref.BLOCK, .n = ref.INTER, .k = 0 }},
        .topk16 => &.{ .{ .rows = 7, .n = 64, .k = 0 }, .{ .rows = 7, .n = 4096, .k = 0 }, .{ .rows = 7, .n = 256, .k = 1 } },
        .walk => &.{ .{ .rows = 7, .n = 64, .k = 0 }, .{ .rows = 7, .n = 64, .k = 1 } },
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

const Kernels = struct {
    mod: cuda.Module,
    tap_copy: cuda.Function,
    build_resid: cuda.Function,
    norm16: cuda.Function,
    norm: cuda.Function,
    conv: cuda.Function,
    ctx_kv: cuda.Function,
    block_qkv: cuda.Function,
    attend: cuda.Function,
    attend_merge: cuda.Function,
    silu_mul_gu: cuda.Function,
    topk16: cuda.Function,
    walk: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        var mod = try cuda.Module.load(d, cuda.kernels.fitq_qwen4_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .tap_copy = try mod.function("q4_df2_tap_copy"),
            .build_resid = try mod.function("q4_df2_build_resid"),
            .norm16 = try mod.function("q4_df2_norm16"),
            .norm = try mod.function("q4_df2_norm"),
            .conv = try mod.function("q4_df2_conv"),
            .ctx_kv = try mod.function("q4_df2_ctx_kv"),
            .block_qkv = try mod.function("q4_df2_block_qkv"),
            .attend = try mod.function("q4_df2_attend"),
            .attend_merge = try mod.function("q4_df2_attend_merge"),
            .silu_mul_gu = try mod.function("q4_df2_silu_mul_gu"),
            .topk16 = try mod.function("q4_df2_topk16"),
            .walk = try mod.function("q4_df2_walk"),
        };
    }

    fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: Rig,
    kernels: *const Kernels,
    entry: Entry,
    shape: c.Shape = undefined,
    f: [6][]f32 = @splat(&.{}),
    ui: []u32 = &.{},
    refs: [6]u64 = @splat(0),
    outs: [3]u64 = @splat(0),
    attend_args: ref.AttendArgs = undefined,

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(Probe);
    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (self.entry.fault == .shapes) .shapes else null,
            .spec = .{
                .name = name(self.entry),
                .accum = .none,
                .depth = depth,
                .out = switch (self.entry.kind) {
                    .build_resid, .attend, .topk16, .walk => .f32,
                    else => .bf16,
                },
                .served = served(self.entry.kind),
                .sums = .{ .f16 = 0, .bf16 = 0, .why = "serial FP32 reference and exact selector invariants" },
            },
        };
    }

    pub fn count(self: *Probe) usize {
        const rows = self.shape.rows;
        return switch (self.entry.kind) {
            .tap_copy => rows * ref.TAPS * ref.H,
            .build_resid, .norm16, .conv => rows * ref.H,
            .norm => 2 * rows * ref.H,
            .ctx_kv => 2 * rows * ref.KV,
            .block_qkv => rows * (ref.Q + 2 * ref.KV),
            .attend => rows * ref.QH * self.attend_args.chunks * ref.PART,
            .attend_merge => rows * ref.Q,
            .silu_mul_gu => rows * ref.INTER,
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
        if (fill == .stress) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const nf = fill == .nonfinite;
        switch (self.entry.kind) {
            .tap_copy => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                self.refs[0] = try self.inputF(self.f[0], true);
                try self.output(0, rows * ref.TAPS * ref.H, .bf16);
                const zero = try self.arena.allocator().alloc(u16, rows * ref.TAPS * ref.H);
                @memset(zero, 0);
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[0], .len = zero.len * 2 }).upload(0, std.mem.sliceAsBytes(zero));
            },
            .build_resid => {
                self.f[0] = try self.floats(ref.H, rng);
                self.f[1] = try self.floats(ref.H, rng);
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                rounded(self.f[1]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.refs[1] = try self.inputF(self.f[1], true);
                try self.output(0, rows * ref.H, .f32);
            },
            .norm16 => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                self.f[1] = try self.floats(ref.H, rng);
                for (self.f[1]) |*v| v.* += 1.0;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                rounded(self.f[1]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.refs[1] = try self.inputF(self.f[1], true);
                try self.output(0, rows * ref.H, .bf16);
            },
            .norm => {
                self.f[0] = try self.floats(rows * ref.H, rng);
                self.f[1] = try self.floats(rows * ref.H, rng);
                self.f[2] = try self.floats(ref.H, rng);
                for (self.f[2]) |*v| v.* += 1.0;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[1]);
                rounded(self.f[2]);
                self.refs[0] = try self.inputF(self.f[1], true);
                self.refs[1] = try self.inputF(self.f[2], true);
                try self.output(0, rows * ref.H, .f32);
                try self.output(1, rows * ref.H, .bf16);
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.outs[0], .len = rows * ref.H * 4 }).upload(0, std.mem.sliceAsBytes(self.f[0]));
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
                self.f[0] = try self.floats(rows * 2 * ref.KV, rng);
                self.f[1] = try self.floats(ref.D, rng);
                for (self.f[1]) |*v| v.* += 1.0;
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                rounded(self.f[1]);
                self.refs[0] = try self.inputF(self.f[0], true);
                self.refs[1] = try self.inputF(self.f[1], true);
                try self.output(0, rows * ref.KV, .bf16);
                try self.output(1, rows * ref.KV, .bf16);
            },
            .block_qkv => {
                self.f[0] = try self.floats(rows * (ref.Q + 2 * ref.KV), rng);
                self.f[1] = try self.floats(ref.D, rng);
                self.f[2] = try self.floats(ref.D, rng);
                for (self.f[1]) |*v| v.* += 1.0;
                for (self.f[2]) |*v| v.* += 1.0;
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (self.f[0..3]) |v| rounded(v);
                for (0..3) |j| self.refs[j] = try self.inputF(self.f[j], true);
                try self.output(0, rows * ref.Q, .bf16);
                try self.output(1, rows * ref.KV, .bf16);
                try self.output(2, rows * ref.KV, .bf16);
            },
            .attend => {
                const retained = shape.n;
                const ring = @max(retained, 1);
                const keys = retained + rows;
                const chunks = (keys + 127) / 128;
                self.attend_args = .{
                    .rows = @intCast(rows),
                    .anchor = @intCast(retained + 20),
                    .from = 20,
                    .lo = 20,
                    .retained = @intCast(retained),
                    .keys = @intCast(keys),
                    .window = 2048,
                    .ring = @intCast(ring),
                    .chunks = @intCast(chunks),
                    .causal = @intCast(shape.k),
                    .scale = 1.0 / @sqrt(@as(f32, ref.D)),
                };
                const sizes = [_]usize{ rows * ref.Q, rows * ref.KV, rows * ref.KV, ring * ref.KV, ring * ref.KV };
                for (sizes, 0..) |n, j| {
                    self.f[j] = try self.floats(n, rng);
                    rounded(self.f[j]);
                }
                if (nf) self.f[0][0] = std.math.nan(f32);
                for (0..5) |j| self.refs[j] = try self.inputF(self.f[j], true);
                try self.output(0, rows * ref.QH * chunks * ref.PART, .f32);
            },
            .attend_merge => {
                const chunks = shape.n;
                self.attend_args = .{ .rows = @intCast(rows), .anchor = 0, .from = 0, .lo = 0, .retained = 0, .keys = @intCast(chunks * 128), .window = 2048, .ring = 1, .chunks = @intCast(chunks), .causal = 1, .scale = 1.0 };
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
            .silu_mul_gu => {
                self.f[0] = try self.floats(rows * 2 * ref.INTER, rng);
                for (0..rows) |r| for (0..ref.INTER) |col| {
                    self.f[0][r * 2 * ref.INTER + col] *= 8.0;
                };
                if (nf) self.f[0][0] = std.math.nan(f32);
                rounded(self.f[0]);
                self.refs[0] = try self.inputF(self.f[0], true);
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
                try self.output(0, rows * ref.TOPK, .f32);
                try self.output(1, rows * ref.TOPK, .f32);
            },
            .walk => {
                const vocab = shape.n;
                self.f[0] = try self.floats(rows * ref.TOPK, rng);
                self.ui = try self.arena.allocator().alloc(u32, rows * ref.TOPK);
                self.f[1] = try self.floats(rows * ref.RANK, rng);
                self.f[2] = try self.floats(vocab * ref.RANK, rng);
                self.f[3] = try self.floats(vocab * ref.RANK, rng);
                for (self.f[0]) |*v| v.* *= 0.05;
                for (self.f[1]) |*v| v.* += 1.0;
                for (self.f[2]) |*v| v.* *= 0.5;
                for (self.f[3]) |*v| v.* *= 0.5;
                for (0..rows) |e| {
                    for (0..ref.TOPK) |ci| self.ui[e * ref.TOPK + ci] = @intCast((e * 7 + ci * 3 + 1) % vocab);
                }
                const seed_tok: u32 = 2;
                const target_cand = self.ui[5];
                for (0..ref.RANK) |d| {
                    self.f[1][d] = 1.0;
                    self.f[2][seed_tok * ref.RANK + d] = 0.5;
                    self.f[3][target_cand * ref.RANK + d] = 1.0;
                }
                self.f[0][0] = 2.0;
                self.f[0][5] = 0.0;
                for (self.f[1..4]) |v| rounded(v);
                if (nf) for (0..ref.TOPK) |ci| {
                    self.ui[ci] = 0xffffffff;
                    self.f[0][ci] = -std.math.inf(f32);
                };
                self.refs[0] = try self.inputF(self.f[0], false);
                self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(self.ui));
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
            .tap_copy => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(O[0]);
                a.add(@as(u32, @intCast(self.shape.rows)));
                a.add(@as(u32, ref.H));
                a.add(@as(u32, ref.TAPS));
                a.add(@as(u32, @intCast((self.shape.k + @intFromBool(fault)) % ref.TAPS)));
                try go(k.tap_copy, s, .{ .x = (ref.H + 255) / 256, .y = @intCast(self.shape.rows) }, 256, &a);
            },
            .build_resid => {
                var a: cuda.Args = .{};
                a.add(if (fault) R[1] else R[0]);
                a.add(R[1]);
                a.add(O[0]);
                a.add(@as(u32, 1));
                a.add(@as(u32, @intCast(self.shape.rows)));
                a.add(@as(u32, ref.H));
                try go(k.build_resid, s, .{ .x = (ref.H + 255) / 256, .y = @intCast(self.shape.rows), .z = 1 }, 256, &a);
            },
            .norm16 => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(if (fault) R[0] else R[1]);
                a.add(ref.NormArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .eps = ref.EPS, .add = 0 });
                a.add(O[0]);
                try go(k.norm16, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .norm => {
                var a: cuda.Args = .{};
                a.add(O[0]);
                a.add(R[0]);
                a.add(R[1]);
                a.add(ref.NormArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .eps = ref.EPS, .add = @intFromBool((self.shape.k != 0) != fault) });
                a.add(O[1]);
                try go(k.norm, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .conv => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(R[2]);
                a.add(ref.ConvArgs{ .rows = @intCast(self.shape.rows), .width = ref.H, .block = ref.BLOCK, .groups = ref.GROUPS, .side = @intCast(self.shape.k ^ @intFromBool(fault)) });
                a.add(O[0]);
                try go(k.conv, s, .{ .x = (ref.H + 255) / 256, .y = @intCast(self.shape.rows) }, 256, &a);
            },
            .ctx_kv => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(ref.CtxArgs{ .rows = @intCast(self.shape.rows), .pos0 = @intCast(self.shape.k + @intFromBool(fault)), .ring = @intCast(self.shape.rows), .eps = ref.EPS, .theta = ref.THETA });
                a.add(O[0]);
                a.add(O[1]);
                try go(k.ctx_kv, s, .{ .x = ref.KVH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .block_qkv => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(R[1]);
                a.add(R[2]);
                a.add(ref.BlockQkvArgs{ .rows = @intCast(self.shape.rows), .block = ref.BLOCK, .pos0 = @intCast(self.shape.k + @intFromBool(fault)), .eps = ref.EPS, .theta = ref.THETA });
                for (O) |v| a.add(v);
                try go(k.block_qkv, s, .{ .x = ref.QH + ref.KVH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .attend => {
                var launch_args = self.attend_args;
                if (fault) launch_args.causal ^= 1;
                var a: cuda.Args = .{};
                for (R[0..5]) |v| a.add(v);
                a.add(launch_args);
                a.add(O[0]);
                try go(k.attend, s, .{ .x = ref.KVH, .y = @intCast(self.shape.rows), .z = launch_args.chunks }, 32, &a);
            },
            .attend_merge => {
                var launch_args = self.attend_args;
                launch_args.chunks -= @intFromBool(fault);
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(launch_args);
                a.add(O[0]);
                try go(k.attend_merge, s, .{ .x = ref.QH, .y = @intCast(self.shape.rows) }, 32, &a);
            },
            .silu_mul_gu => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(O[0]);
                a.add(@as(u32, @intCast(self.shape.rows)));
                a.add(@as(u32, @intCast(ref.INTER - @as(usize, if (fault) 16 else 0))));
                try go(k.silu_mul_gu, s, .{ .x = (ref.INTER + 255) / 256, .y = @intCast(self.shape.rows) }, 256, &a);
            },
            .topk16 => {
                var a: cuda.Args = .{};
                a.add(R[0]);
                a.add(ref.TopkArgs{ .rows = @intCast(self.shape.rows), .vocab = @intCast(self.shape.n), .k = ref.TOPK, .stride = @intCast(self.shape.n + @as(usize, if (fault) 0 else 16)) });
                a.add(O[0]);
                a.add(O[1]);
                try go(k.topk16, s, .{ .x = @intCast(self.shape.rows) }, 256, &a);
            },
            .walk => {
                var a: cuda.Args = .{};
                for (R[0..5]) |v| a.add(v);
                a.add(ref.WalkArgs{ .slots = @intCast(self.shape.rows), .rank = ref.RANK, .top = @as(u32, ref.TOPK) - @as(u32, @intFromBool(fault)), .vocab = @intCast(self.shape.n), .softcap = if (self.shape.k != 0) 30.0 else 0.0 });
                a.add(O[0]);
                try go(k.walk, s, .{ .x = 1 }, 256, &a);
            },
        }
        try s.synchronize();
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        ref.computeReference(self.entry.kind, self.shape, self.attend_args, self.f, want, mag);
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        if (gate != .shapes and gate != .nonfinite) return "numeric hooks must be used";
        const bytes = try self.rig.outputBytes();
        if (self.entry.kind == .topk16) return ref.checkTopk16(self.a, self.shape, self.f[0], bytes);
        if (self.entry.kind == .walk) return ref.checkWalk(self.shape, self.f, self.ui, bytes);
        const want = try self.a.alloc(f64, self.count());
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, self.count());
        defer self.a.free(mag);
        try self.reference(want, mag);
        return ref.checkNumeric(self.entry.kind, self.shape, want, bytes);
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    kernels: Kernels,
    probes: [entries.len]Probe = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var kernels = try Kernels.load(gpu.d);
        errdefer kernels.unload();
        set.* = .{ .gpa = gpu.gpa, .kernels = kernels };
        for (entries, &set.probes) |e, *p| {
            p.* = .{ .a = gpu.gpa, .arena = .init(gpu.gpa), .rig = .{ .gpu = gpu, .s = s }, .kernels = &set.kernels, .entry = e };
        }
        for (&set.probes) |*p| try list.append(a, p.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.probes) |*p| p.deinit();
        set.kernels.unload();
        set.gpa.destroy(set);
    }
};
