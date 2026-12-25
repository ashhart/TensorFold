//! Volta (sm_70) qmmf contract: M=1 row-1 path against emulated MMA multi-row tiles (FP4, FP8G, BF16).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const q = cuda.qmmf;
const qhalf = cuda.qmmf_half;
const quarter_threads: u32 = 64;
const quarter_shared: u32 = 16384;

pub const Kind = enum {
    fp4_bn64,
    fp4_bn64_fuse,
    fp4_bn32,
    fp8g_bn64,
    fp8g_bn64_fuse,
    fp8g_bn32,
    bf16_bn64,
    bf16_bn64_fuse,
    bf16_bn32,
    bf16_bn16,
    ctl_fp4_bn64,
    ctl_fp8g_bn64,
    ctl_bf16_bn16,
};

fn modeOf(kind: Kind) q.Mode {
    return switch (kind) {
        .fp4_bn64, .fp4_bn64_fuse, .fp4_bn32, .ctl_fp4_bn64 => .fp4,
        .fp8g_bn64, .fp8g_bn64_fuse, .fp8g_bn32, .ctl_fp8g_bn64 => .fp8g,
        .bf16_bn64, .bf16_bn64_fuse, .bf16_bn32, .bf16_bn16, .ctl_bf16_bn16 => .bf16,
    };
}

fn bnOf(kind: Kind) usize {
    return switch (kind) {
        .bf16_bn16, .ctl_bf16_bn16 => 16,
        .fp4_bn32, .fp8g_bn32, .bf16_bn32 => 32,
        else => 64,
    };
}

fn isFused(kind: Kind) bool {
    return kind == .fp4_bn64_fuse or kind == .fp8g_bn64_fuse or kind == .bf16_bn64_fuse;
}

fn isControl(kind: Kind) bool {
    return kind == .ctl_fp4_bn64 or kind == .ctl_fp8g_bn64 or kind == .ctl_bf16_bn16;
}

fn depth(s: c.Shape) usize {
    return s.k / 16 + 24;
}

const served_all = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 512 },
    .{ .rows = 1, .n = 128, .k = 1024 },
    .{ .rows = 1, .n = 256, .k = 2048 },
    .{ .rows = 1, .n = 96, .k = 2048 },
    .{ .rows = 1, .n = 48, .k = 512 },
    .{ .rows = 17, .n = 96, .k = 1024 },
};

const served_ctl = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 1024 },
};

pub fn spec(kind: Kind) c.Spec {
    const tiles = [3]c.Tile{
        .{ .size = 16 },
        .{ .size = bnOf(kind), .step = 16, .min = 16 },
        .{ .size = 512, .step = 64, .min = 64 },
    };
    const name: []const u8 = switch (kind) {
        .fp4_bn64 => "volta qmmf FP4 M=1 row1 BN=64 FUSE=0",
        .fp4_bn64_fuse => "volta qmmf FP4 M=1 row1 BN=64 FUSE=1",
        .fp4_bn32 => "volta qmmf FP4 M=1 row1 BN=32 FUSE=0",
        .fp8g_bn64 => "volta qmmf FP8G M=1 row1 BN=64 FUSE=0",
        .fp8g_bn64_fuse => "volta qmmf FP8G BM=64 BN=64 FUSE=1",
        .fp8g_bn32 => "volta qmmf FP8G M=1 row1 BN=32 FUSE=0",
        .bf16_bn64 => "volta qmmf BF16 M=1 row1 BN=64 FUSE=0",
        .bf16_bn64_fuse => "volta qmmf BF16 M=1 row1 BN=64 FUSE=1",
        .bf16_bn32 => "volta qmmf BF16 M=1 row1 BN=32 FUSE=0",
        .bf16_bn16 => "volta qmmf BF16 M=1 row1 BN=16 FUSE=0",
        .ctl_fp4_bn64 => "control: volta qmmf FP4 BN=64 at 1.5x scale",
        .ctl_fp8g_bn64 => "control: volta qmmf FP8G BN=64 at 1.5x scale",
        .ctl_bf16_bn16 => "control: volta qmmf BF16 BN=16 at 1.5x scale",
    };
    const rep: []const u8 = switch (kind) {
        .fp8g_bn64_fuse => "volta qmmf FP8G M=1 row1 BN=64 + reduce",
        else => "volta qmmf multi-row emulated mma_bf16_sm70 tile",
    };
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 1,
        .out = .bf16,
        .replaces = rep,
        .tiles = tiles,
        .served = if (isControl(kind)) &served_ctl else &served_all,
    };
}

fn fillFp4(a: std.mem.Allocator, rig: *Rig, d: Dense, fill: g.Fill, seed: u64) !q.Weight {
    const n = d.shape.n;
    const k = d.shape.k;
    const codes = try a.alloc(u8, n * k / 2);
    defer a.free(codes);
    const scales = try a.alloc(u8, n * (k / 16));
    defer a.free(scales);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x70f4);
    const rng = prng.random();
    if (fill == .stress) {
        @memset(codes, 0);
        @memset(scales, 0x38);
        const pos = [_]u8{ 2, 4, 5, 6, 7 }; // e2m1 exact integers 1, 2, 3, 4, 6
        for (0..n) |r| {
            for (0..k / 2) |col| {
                const v = pos[rng.uintLessThan(usize, pos.len)];
                const at0 = r * k + col;
                const at1 = r * k + k / 2 + col;
                if (at0 & 1 == 0) codes[at0 / 2] = v else codes[at0 / 2] |= v << 4;
                if (at1 & 1 == 0) codes[at1 / 2] = v | 8 else codes[at1 / 2] |= (v | 8) << 4;
            }
        }
    } else {
        for (codes) |*v| v.* = rng.int(u8);
        for (scales) |*v| v.* = 0x20 + rng.uintLessThan(u8, 0x28);
    }
    for (0..n) |r| for (0..k) |col| {
        const at = r * k + col;
        const nib: u4 = @truncate((codes[at / 2] >> @as(u3, @intCast((at & 1) * 4))) & 15);
        d.w[at] = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(scales[r * (k / 16) + col / 16]);
    };
    const npad = cuda.nvfp4.padded(n);
    const words = try a.alloc(u32, npad * k / 8);
    defer a.free(words);
    const packed_scales = try a.alloc(u8, npad * (k / 16));
    defer a.free(packed_scales);
    cuda.nvfp4.packWords(words, codes, n, k);
    cuda.nvfp4.packScales(packed_scales, scales, n, k);
    return cuda.nvfp4.weight(try rig.input(std.mem.sliceAsBytes(words)), try rig.input(packed_scales), 1.0, n, k);
}

fn fillFp8g(a: std.mem.Allocator, rig: *Rig, d: Dense, fill: g.Fill, seed: u64) !q.Weight {
    const n = d.shape.n;
    const k = d.shape.k;
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    const nb = (n + 127) / 128;
    const kb = (k + 127) / 128;
    const inv = try a.alloc(f32, nb * kb);
    defer a.free(inv);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x70f8);
    const rng = prng.random();
    if (fill == .stress) {
        @memset(inv, 1.0);
        const pos = [_]u8{ 0x38, 0x40, 0x44, 0x48, 0x4C }; // e4m3 exact integers 1, 2, 3, 4, 6
        for (0..n) |r| for (0..k / 2) |col| {
            const v = pos[rng.uintLessThan(usize, pos.len)];
            codes[r * k + col] = v;
            codes[r * k + k / 2 + col] = v | 0x80;
        };
    } else {
        for (inv) |*s| s.* = 0.02 + rng.float(f32) * 0.04;
        for (codes) |*v| {
            const sign: u8 = if (rng.boolean()) 0x80 else 0;
            v.* = sign | (0x10 + rng.uintLessThan(u8, 0x58));
        }
    }
    for (0..n) |r| for (0..k) |col| {
        d.w[r * k + col] = core.quant.fp8.e4m3(codes[r * k + col]) * inv[(r / 128) * kb + col / 128];
    };
    const npad = cuda.fp8.padded(n);
    const p_codes = try a.alloc(u8, npad * k);
    defer a.free(p_codes);
    const p_scales = try a.alloc(f32, npad * (k / q.group));
    defer a.free(p_scales);
    cuda.fp8.packCodes(p_codes, codes, n, k);
    cuda.fp8.packScales(p_scales, inv, n, k);
    return cuda.fp8.weight(try rig.input(p_codes), try rig.input(std.mem.sliceAsBytes(p_scales)), n, k);
}

fn fillBf16(a: std.mem.Allocator, rig: *Rig, d: Dense, fill: g.Fill, seed: u64) !q.Weight {
    const n = d.shape.n;
    const k = d.shape.k;
    var prng = std.Random.DefaultPrng.init(seed ^ 0x70bf);
    const rng = prng.random();
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    for (w) |*v| {
        const f: f32 = if (fill == .stress) @floatFromInt(@as(i32, 1) + @as(i32, @intCast(rng.uintLessThan(u32, 6)))) else rng.float(f32) * 0.1 - 0.05;
        v.* = c.toBf16(f);
    }
    if (fill == .stress) for (0..n) |r| for (k / 2..k) |col| {
        w[r * k + col] = w[r * k + col - k / 2] | 0x8000;
    };
    for (d.w, w) |*o, v| o.* = c.fromBf16(v);
    const tiled = try a.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer a.free(tiled);
    q.packBf16(tiled, w, n, k);
    return cuda.modelopt.bf16Weight(try rig.input(std.mem.sliceAsBytes(tiled)), n, k);
}

pub const VoltaQmmf = struct {
    rig: Rig,
    kind: Kind,
    lane: *const q.Lane,
    half_n: *const qhalf.Set,
    d: ?Dense = null,
    weight: q.Weight = undefined,
    x: u64 = 0,
    x_multi: u64 = 0,
    m_multi: usize = 0,
    out: u64 = 0,
    base: u64 = 0,
    part: u64 = 0,
    base_part: u64 = 0,

    const vt = g.hooks(VoltaQmmf);

    pub fn kernel(self: *VoltaQmmf) g.Kernel {
        return .{ .spec = spec(self.kind), .ctx = self, .vt = &vt, .control = if (isControl(self.kind)) .shapes else null };
    }

    pub fn deinit(self: *VoltaQmmf) void {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.deinit();
    }

    pub fn prepare(self: *VoltaQmmf, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.part = 0;
        self.base_part = 0;
        self.rig.reset();
        if (shape.rows == 0 or shape.rows > 64 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        errdefer d.deinit();
        d.fillX(fill, seed, 64);
        self.weight = switch (modeOf(self.kind)) {
            .fp4 => try fillFp4(a, &self.rig, d, fill, seed),
            .fp8g => try fillFp8g(a, &self.rig, d, fill, seed),
            .bf16 => try fillBf16(a, &self.rig, d, fill, seed),
            else => unreachable,
        };
        self.d = d;
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        // Pad row count so every BM=16 tile in replaced() sees >=2 rows and takes emulated mma_bf16_sm70.
        self.m_multi = if (shape.rows == 1 or shape.rows % 16 == 1) shape.rows + 1 else shape.rows;
        if (self.m_multi == shape.rows) {
            self.x_multi = self.x;
        } else {
            const xpad = try a.alloc(u16, self.m_multi * shape.k);
            defer a.free(xpad);
            @memcpy(xpad[0 .. shape.rows * shape.k], d.x);
            @memcpy(xpad[shape.rows * shape.k ..][0..shape.k], d.x[0..shape.k]);
            self.x_multi = try self.rig.input(std.mem.sliceAsBytes(xpad));
        }
        const out_bytes = shape.rows * shape.n * 2;
        self.out = try self.rig.output(out_bytes);
        self.base = try self.rig.scratch(self.m_multi * shape.n * 2);
        const sk = q.splitK(shape.n, shape.k);
        if (sk > 1) {
            self.part = try self.rig.scratch(sk * shape.n * 4);
            self.base_part = try self.rig.scratch(sk * self.m_multi * shape.n * 4);
        }
        return true;
    }

    fn launchKernel(
        self: *VoltaQmmf,
        f: cuda.Function,
        bm: usize,
        bn: usize,
        threads: u32,
        shared: u32,
        fused: bool,
        x: u64,
        m: usize,
        w: q.Weight,
        out: u64,
        part: u64,
    ) !void {
        const sk = q.splitK(w.n, w.k);
        const reduce = !fused and sk > 1;
        const rows_t = (m + bm - 1) / bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
        var args: cuda.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(out);
        args.add(if (reduce) part else @as(u64, 0));
        inline for (.{ m, w.n, w.k, sk, w.npad, w.k, band }) |v| args.add(@as(i32, @intCast(v)));
        try cuda.launch.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + bn - 1) / bn)), .y = 1, .z = if (fused) 1 else sk },
            .block = .{ .x = threads, .y = 1, .z = 1 },
            .shared = shared,
        }, self.rig.s, &args);
        if (reduce) {
            const total: usize = m * w.n;
            var r: cuda.Args = .{};
            r.add(part);
            r.add(out);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(sk)));
            r.add(w.scale);
            try cuda.launch.launch(self.lane.reduce[0], .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, self.rig.s, &r);
        }
    }

    fn candidateFn(self: *const VoltaQmmf) struct { f: cuda.Function, bm: usize, bn: usize, threads: u32, shared: u32, fused: bool } {
        return switch (self.kind) {
            .fp4_bn64, .ctl_fp4_bn64 => .{ .f = self.lane.fns[0][0], .bm = 16, .bn = 64, .threads = 128, .shared = q.sharedBytes(.fp4, 16), .fused = false },
            .fp4_bn64_fuse => .{ .f = self.lane.fuse_s_fp4[0][0], .bm = 16, .bn = 64, .threads = 128, .shared = q.sharedBytes(.fp4, 16), .fused = true },
            .fp4_bn32 => .{ .f = self.half_n[0][0][0], .bm = 16, .bn = 32, .threads = 128, .shared = q.halfShared(.fp4), .fused = false },
            .fp8g_bn64, .ctl_fp8g_bn64 => .{ .f = self.lane.fns[3][0], .bm = 16, .bn = 64, .threads = 128, .shared = q.sharedBytes(.fp8g, 16), .fused = false },
            .fp8g_bn64_fuse => .{ .f = self.lane.fns[3][6], .bm = 64, .bn = 64, .threads = 128, .shared = q.sharedBytes(.fp8g, 64), .fused = true },
            .fp8g_bn32 => .{ .f = self.half_n[2][0][0], .bm = 16, .bn = 32, .threads = 128, .shared = q.halfShared(.fp8g), .fused = false },
            .bf16_bn64 => .{ .f = self.lane.fns[4][0], .bm = 16, .bn = 64, .threads = 128, .shared = q.sharedBytes(.bf16, 16), .fused = false },
            .bf16_bn64_fuse => .{ .f = self.lane.fuse_s[1][0][0], .bm = 16, .bn = 64, .threads = 128, .shared = q.sharedBytes(.bf16, 16), .fused = true },
            .bf16_bn32 => .{ .f = self.lane.half[1][0][0], .bm = 16, .bn = 32, .threads = 128, .shared = q.halfShared(.bf16), .fused = false },
            .bf16_bn16, .ctl_bf16_bn16 => .{ .f = self.lane.quarter[0][0], .bm = 16, .bn = 16, .threads = quarter_threads, .shared = quarter_shared, .fused = false },
        };
    }

    pub fn run(self: *VoltaQmmf) !void {
        const sh = self.d.?.shape;
        var w = self.weight;
        if (isControl(self.kind)) w.scale = 1.5;
        const cfg = self.candidateFn();
        if (self.kind == .fp8g_bn64_fuse) {
            try self.launchKernel(cfg.f, cfg.bm, cfg.bn, cfg.threads, cfg.shared, cfg.fused, self.x, sh.rows, w, self.out, 0);
        } else {
            for (0..sh.rows) |r| {
                try self.launchKernel(cfg.f, cfg.bm, cfg.bn, cfg.threads, cfg.shared, cfg.fused, self.x + r * sh.k * 2, 1, w, self.out + r * sh.n * 2, self.part);
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *VoltaQmmf) ![]const u8 {
        const sh = self.d.?.shape;
        if (self.kind == .fp8g_bn64_fuse) {
            for (0..sh.rows) |r| {
                try self.launchKernel(self.lane.fns[3][0], 16, 64, 128, q.sharedBytes(.fp8g, 16), false, self.x + r * sh.k * 2, 1, self.weight, self.base + r * sh.n * 2, self.part);
            }
        } else {
            const m_idx: usize = @backingInt(modeOf(self.kind));
            const fused = isFused(self.kind);
            const f = if (fused) (if (modeOf(self.kind) == .fp4) self.lane.fuse_s_fp4[0][0] else self.lane.fuse_s[1][0][0]) else self.lane.fns[m_idx][0];
            try self.launchKernel(f, 16, 64, 128, q.sharedBytes(modeOf(self.kind), 16), fused, self.x_multi, self.m_multi, self.weight, self.base, self.base_part);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, sh.rows * sh.n * 2);
    }

    pub fn count(self: *VoltaQmmf) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *VoltaQmmf, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *VoltaQmmf, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    lane: q.Lane,
    half_n: qhalf.Set,
    entries: [kinds.len]VoltaQmmf,

    const kinds = std.enums.values(Kind);

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        const cap = try gpu.ctx.capability();
        self.a = a;
        self.lane = try q.Lane.load(gpu.d, cap / 10);
        errdefer self.lane.unload();
        self.half_n = try qhalf.load(&self.lane);
        for (&self.entries, kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .lane = &self.lane, .half_n = &self.half_n };
        errdefer for (&self.entries) |*x| x.deinit();
        for (&self.entries) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.entries) |*x| x.deinit();
        self.lane.unload();
        self.a.destroy(self);
    }
};
