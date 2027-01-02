//! Muse-Glimmer CUDA kernel contracts: patch embed, vision attention, controls, family Set, and EXL3 seam check.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const limits_ = @import("contract_limits.zig");
const ref = @import("contract_muse_glimmer_ref.zig");
const vis = @import("contract_muse_glimmer_vis.zig");
const prefill = @import("contract_muse_glimmer_prefill.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

fn depthPatch(s: c.Shape) usize {
    return (s.k + 31) / 32 + 12;
}

fn depthAttn(s: c.Shape) usize {
    return s.rows * 96 + 32;
}

const patch_served = [_]c.Shape{ .{ .rows = 8, .n = 64, .k = 588 }, .{ .rows = 16, .n = 256, .k = 588 } };
const attn_served = [_]c.Shape{ .{ .rows = 8, .n = 4, .k = 96 }, .{ .rows = 24, .n = 16, .k = 96 } };
const attn_why = "softmax + value mix on bf16 outputs; gate 4 proves fp16 overflow miss alone";

pub const PatchCase = struct {
    rig: rig_.Rig,
    fn_: cuda.Function,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    gh: usize = 2,
    gw: usize = 4,
    pos_h: usize = 4,
    pos_w: usize = 4,
    pixels: []f32 = &.{},
    w: []u16 = &.{},
    pos: []u16 = &.{},
    dev: struct { px: u64 = 0, w: u64 = 0, pos: u64 = 0, out: u64 = 0 } = .{},

    pub fn deinit(self: *PatchCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *PatchCase) g.Kernel {
        return .{
            .spec = .{
                .name = "cuda muse_glimmer_vision tf_mg_vis_patch_embed",
                .accum = .f32,
                .depth = depthPatch,
                .ops = 8,
                .out = .bf16,
                .served = &patch_served,
                .sums = .{ .bf16 = 0, .exact = false, .why = "bf16 patch output rounds after dot; gate 4 proves fp16 overflow miss alone" },
            },
            .ctx = self,
            .vt = &vt,
        };
    }

    const vt = g.hooks(PatchCase);

    pub fn prepare(self: *PatchCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.rows % 2 != 0) return false;
        self.shape = shape;
        self.gh = 2;
        self.gw = shape.rows / 2;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.pixels = try a.alloc(f32, shape.rows * shape.k);
        self.w = try a.alloc(u16, shape.n * shape.k);
        self.pos = try a.alloc(u16, self.pos_h * self.pos_w * shape.n);
        if (fill == .stress) {
            @memset(self.pos, 0);
            for (self.w) |*v| v.* = c.toBf16(1.0);
            for (self.pixels, 0..) |*v, i| v.* = if (i % shape.k == 0) 0x1p20 else if (i % shape.k == 1) -0x1p20 else 1.0;
        } else {
            for (self.pixels) |*v| v.* = rng.floatNorm(f32);
            for (self.w) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.25);
            for (self.pos) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.25);
            if (fill == .nonfinite) {
                self.pixels[0] = std.math.nan(f32);
                if (shape.rows > 1) self.pixels[shape.k + 1] = std.math.inf(f32);
                if (shape.rows > 2) self.pixels[2 * shape.k + 2] = -std.math.inf(f32);
            }
        }
        self.dev.px = try self.rig.input(std.mem.sliceAsBytes(self.pixels));
        self.dev.w = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.dev.pos = try self.rig.input(std.mem.sliceAsBytes(self.pos));
        self.dev.out = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *PatchCase) !void {
        var a: cuda.Args = .{};
        a.add(self.dev.px);
        a.add(self.dev.w);
        a.add(self.dev.pos);
        a.add(self.dev.out);
        a.add(@as(u32, @intCast(self.shape.rows)));
        a.add(@as(u32, @intCast(self.shape.k)));
        a.add(@as(u32, @intCast(self.shape.n)));
        a.add(@as(u32, @intCast(self.gh)));
        a.add(@as(u32, @intCast(self.gw)));
        a.add(@as(u32, @intCast(self.pos_h)));
        a.add(@as(u32, @intCast(self.pos_w)));
        a.add(@as(u32, 1));
        try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = @intCast((self.shape.n + 3) / 4), .y = @intCast(self.shape.rows) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *PatchCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *PatchCase, want: []f64, mag: []f64) !void {
        return ref.patchEmbed(self.rig.gpu.gpa, self.pixels, self.w, self.pos, self.shape.rows, self.shape.k, self.shape.n, self.gh, self.gw, self.pos_h, self.pos_w, true, null, .sequential, want, mag);
    }

    pub fn simulate(self: *PatchCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return ref.patchEmbed(self.rig.gpu.gpa, self.pixels, self.w, self.pos, self.shape.rows, self.shape.k, self.shape.n, self.gh, self.gw, self.pos_h, self.pos_w, true, acc, order, out, null);
    }
};

pub const AttnCase = struct {
    rig: rig_.Rig,
    fn_: cuda.Function,
    full_attn: bool,
    control: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    sm_scale: f32 = 1.0 / @sqrt(@as(f32, 96.0)),
    q: []u16 = &.{},
    k: []u16 = &.{},
    v: []u16 = &.{},
    bounds: [][2]u32 = &.{},
    dev: struct { q: u64 = 0, k: u64 = 0, v: u64 = 0, b: u64 = 0, out: u64 = 0 } = .{},

    pub fn deinit(self: *AttnCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *AttnCase) g.Kernel {
        const nm = if (self.control)
            "control: muse_glimmer vision attention using fmaxf (drops NaN)"
        else if (self.full_attn)
            "cuda muse_glimmer_vision tf_mg_vis_attn (full)"
        else
            "cuda muse_glimmer_vision tf_mg_vis_attn (windowed)";
        return .{
            .spec = .{
                .name = nm,
                .accum = .f32,
                .depth = depthAttn,
                .ops = 12,
                .out = .bf16,
                .served = &attn_served,
                .sums = .{ .bf16 = 0, .exact = false, .why = attn_why },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .nonfinite else null,
        };
    }

    const vt = g.hooks(AttnCase);

    pub fn prepare(self: *AttnCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows == 0 or shape.n == 0 or shape.k != 96) return false;
        self.shape = shape;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const elems = shape.rows * shape.n * 96;
        self.q = try a.alloc(u16, elems);
        self.k = try a.alloc(u16, elems);
        self.v = try a.alloc(u16, elems);
        self.bounds = try a.alloc([2]u32, shape.rows);
        const half_r: u32 = @intCast(@max(@as(usize, 1), shape.rows / 2));
        for (self.bounds, 0..) |*bd, r| {
            if (self.full_attn) bd.* = .{ 0, @intCast(shape.rows) } else if (r < half_r) bd.* = .{ 0, half_r } else bd.* = .{ half_r, @intCast(shape.rows) };
        }
        if (fill == .stress) {
            @memset(self.q, 0);
            @memset(self.k, 0);
            for (self.v, 0..) |*vv, i| vv.* = c.toBf16(if (i % 2 == 0) 0x1p19 else 0x1p18);
        } else {
            for (self.q) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            for (self.k) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            for (self.v) |*v| v.* = c.toBf16(rng.floatNorm(f32) * 0.5);
            if (fill == .nonfinite) {
                self.k[1] = 0x7fc0; // NaN in row 0, head 0: contaminates window 0 only; window 1 stays finite!
            }
        }
        self.dev.q = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.dev.k = try self.rig.input(std.mem.sliceAsBytes(self.k));
        self.dev.v = try self.rig.input(std.mem.sliceAsBytes(self.v));
        self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.bounds));
        self.dev.out = try self.rig.output(elems * 2);
        return true;
    }

    pub fn run(self: *AttnCase) !void {
        var a: cuda.Args = .{};
        a.add(self.dev.q);
        a.add(self.dev.k);
        a.add(self.dev.v);
        a.add(self.dev.out);
        a.add(self.dev.b);
        a.add(@as(u32, @intCast(self.shape.rows)));
        a.add(@as(u32, @intCast(self.shape.n)));
        a.add(@as(u32, 96));
        a.add(@as(u32, @intFromBool(self.full_attn)));
        a.add(self.sm_scale);
        try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = @intCast(self.shape.n), .y = @intCast((self.shape.rows + 3) / 4) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *AttnCase) usize {
        return self.shape.rows * self.shape.n * 96;
    }

    pub fn reference(self: *AttnCase, want: []f64, mag: []f64) !void {
        return ref.visAttn(self.rig.gpu.gpa, self.q, self.k, self.v, self.bounds, self.shape.rows, self.shape.n, self.full_attn, self.sm_scale, null, .sequential, want, mag);
    }

    pub fn simulate(self: *AttnCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return ref.visAttn(self.rig.gpu.gpa, self.q, self.k, self.v, self.bounds, self.shape.rows, self.shape.n, self.full_attn, self.sm_scale, acc, order, out, null);
    }
};

const op_kinds = std.enums.values(vis.Kind);

pub const Set = struct {
    gpa: std.mem.Allocator,
    vis_mod: cuda.Module,
    df2_mod: cuda.Module,
    patch: PatchCase,
    attn_win: AttnCase,
    attn_full: AttnCase,
    attn_ctl: AttnCase,
    ops: [op_kinds.len]vis.OpCase,
    prefill_mod: ?cuda.Module,
    prompts: [4]prefill.Case,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, ctl: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.gpa = a;
        self.vis_mod = try cuda.Module.load(gpu.d, try limits_.image("muse_glimmer_vision"));
        errdefer self.vis_mod.unload();
        self.df2_mod = try cuda.Module.load(gpu.d, try limits_.image("muse_glimmer_dflash2"));
        errdefer self.df2_mod.unload();
        self.patch = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_ = try self.vis_mod.function("tf_mg_vis_patch_embed"), .arena = .init(a) };
        errdefer self.patch.deinit();
        self.attn_win = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_ = try self.vis_mod.function("tf_mg_vis_attn"), .full_attn = false, .arena = .init(a) };
        errdefer self.attn_win.deinit();
        self.attn_full = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_ = try self.vis_mod.function("tf_mg_vis_attn"), .full_attn = true, .arena = .init(a) };
        errdefer self.attn_full.deinit();
        self.attn_ctl = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_ = try ctl.function("tf_ctl_mg_vis_attn_fmax"), .full_attn = false, .control = true, .arena = .init(a) };
        errdefer self.attn_ctl.deinit();
        var built: usize = 0;
        errdefer for (self.ops[0..built]) |*op| op.deinit();
        for (op_kinds, &self.ops) |k, *op| {
            const mod = if (vis.controlGate(k) != null) ctl else if (k == .df_block_embed_bf16) self.df2_mod else self.vis_mod;
            op.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = k, .fn_ = try mod.function(vis.symbol(k)), .arena = .init(a) };
            built += 1;
        }
        try list.append(a, self.patch.kernel());
        try list.append(a, self.attn_win.kernel());
        try list.append(a, self.attn_full.kernel());
        try list.append(a, self.attn_ctl.kernel());
        for (&self.ops) |*op| try list.append(a, op.kernel());
        self.prefill_mod = null;
        if (try gpu.ctx.capability() == 121) {
            var mod = try cuda.Module.load(gpu.d, try limits_.image("muse_glimmer_attn"));
            errdefer mod.unload();
            const old = try mod.function(prefill.generic);
            inline for (prefill.symbols, 0..) |symbol, i| {
                const f = try mod.function(symbol);
                inline for (0..2) |j| {
                    const item = &self.prompts[2 * i + j];
                    item.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .old = old, .sliding = i == 1, .control = j == 1 };
                    try list.append(a, item.kernel(symbol));
                }
            }
            self.prefill_mod = mod;
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        if (self.prefill_mod) |*mod| {
            for (&self.prompts) |*item| item.rig.deinit();
            mod.unload();
        }
        for (&self.ops) |*op| op.deinit();
        self.attn_ctl.deinit();
        self.attn_full.deinit();
        self.attn_win.deinit();
        self.patch.deinit();
        self.df2_mod.unload();
        self.vis_mod.unload();
        self.gpa.destroy(self);
    }
};

/// Verifies 0-ULP bit-equality across the 128-row EXL3 boundary (M=1, 16, 128, 129, 256) for mcg and mul1 4-bit.
pub fn seamCheck(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var de = try cuda.exl3.Dense.load(gpu.d);
    defer de.unload();
    const k: usize = 512;
    const n: usize = 512;
    const max_m: usize = 256;
    const halves: u32 = 8;
    const tile_words = (core.exl3_format.Width{ .halves = halves }).tileWords();
    var prng = std.Random.DefaultPrng.init(0x5ea1128);
    const rng = prng.random();
    const trellis = try a.alloc(i16, (k / 16) * (n / 16) * tile_words);
    defer a.free(trellis);
    const suh = try a.alloc(u16, k);
    defer a.free(suh);
    const svh = try a.alloc(u16, n);
    defer a.free(svh);
    const x_host = try a.alloc(u16, max_m * k);
    defer a.free(x_host);
    for (trellis) |*v| v.* = rng.int(i16);
    for (suh) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
    for (svh) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
    for (x_host) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
    var d_t = try cuda.DeviceBuffer.alloc(gpu.d, trellis.len * 2);
    defer d_t.free();
    var d_suh = try cuda.DeviceBuffer.alloc(gpu.d, suh.len * 2);
    defer d_suh.free();
    var d_svh = try cuda.DeviceBuffer.alloc(gpu.d, svh.len * 2);
    defer d_svh.free();
    var d_x = try cuda.DeviceBuffer.alloc(gpu.d, x_host.len * 2);
    defer d_x.free();
    var d_y_ref = try cuda.DeviceBuffer.alloc(gpu.d, max_m * n * 2);
    defer d_y_ref.free();
    var d_y_cmp = try cuda.DeviceBuffer.alloc(gpu.d, max_m * n * 2);
    defer d_y_cmp.free();
    try d_t.upload(0, std.mem.sliceAsBytes(trellis));
    try d_suh.upload(0, std.mem.sliceAsBytes(suh));
    try d_svh.upload(0, std.mem.sliceAsBytes(svh));
    try d_x.upload(0, std.mem.sliceAsBytes(x_host));
    const st = cuda.exl3.strides(k, n, halves, false);
    const ref_bytes = try a.alloc(u8, max_m * n * 2);
    defer a.free(ref_bytes);
    const cmp_bytes = try a.alloc(u8, max_m * n * 2);
    defer a.free(cmp_bytes);
    for ([_]cuda.exl3.Codebook{ .mcg, .mul1 }) |cb| {
        const w: cuda.exl3.Weight = .{ .trellis = d_t.ptr, .suh = d_suh.ptr, .svh = d_svh.ptr, .k = k, .n = n, .halves = halves, .codebook = cb, .stride_k = st.k, .stride_nb = st.nb };
        try de.reserve(s, w);
        try de.prompt(s, w, d_x.ptr, .bf16, 256, d_y_ref.ptr, .bf16);
        try s.synchronize();
        try cuda.memory.download(gpu.d, d_y_ref.ptr, ref_bytes);
        for ([_]usize{ 1, 16, 128, 129, 130 }) |m| {
            try de.prompt(s, w, d_x.ptr, .bf16, m, d_y_cmp.ptr, .bf16);
            try s.synchronize();
            const bytes = m * n * 2;
            try cuda.memory.download(gpu.d, d_y_cmp.ptr, cmp_bytes[0..bytes]);
            try check.expect(std.mem.eql(u8, ref_bytes[0..bytes], cmp_bytes[0..bytes]), "EXL3 seam mismatch for {t} at M={d}", .{ cb, m });
        }
        // Also verify row 128 alone matches row 128 inside M=129 and M=256 (prefix-cache cut across 128!).
        try de.prompt(s, w, d_x.ptr + 128 * k * 2, .bf16, 1, d_y_cmp.ptr, .bf16);
        try s.synchronize();
        try cuda.memory.download(gpu.d, d_y_cmp.ptr, cmp_bytes[0 .. n * 2]);
        try check.expect(std.mem.eql(u8, ref_bytes[128 * n * 2 ..][0 .. n * 2], cmp_bytes[0 .. n * 2]), "EXL3 row-128 cut mismatch for {t}", .{cb});
    }
    check.pass("muse-glimmer-exl3-seam: 0-ULP bit-equal across M=1,16,128,129,130,256 and row-128 resume cut (mcg + mul1)", .{});
}
