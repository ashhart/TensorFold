//! Volta (sm_70) kernel contract suite: qmm_volta, Volta qwen35 decode attention, Volta prefill attention, and Gate 5.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const attn = @import("contract_attn.zig");
const q35_k = @import("contract_q35_attn.zig");
const shard = @import("contract_shard.zig");
const after = @import("contract_after.zig");
const live = @import("contract_limits.zig").live;
const options = @import("contract_options");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Affine = contract.affine.Affine;
const qlinear = cuda.qlinear;
const kk = cuda.kernels;

const controls_img = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_volta_controls").*;
};

fn qmmDepth(s: c.Shape) usize {
    return 64 + 64 + 2 * (s.k / 64) + 16;
}

const QmmKind = enum { decode_bits, decode_xs0_frag, decode_many, decode_f32, prefill_chunks, ctl_narrow, ctl_drop_nan };

fn qmmSpec(kind: QmmKind) c.Spec {
    const decode_shapes = &[_]c.Shape{
        .{ .rows = 1, .n = 48, .k = 512 },     .{ .rows = 7, .n = 48, .k = 5120 },   .{ .rows = 16, .n = 48, .k = 5120 },
        .{ .rows = 1, .n = 256, .k = 512 },    .{ .rows = 3, .n = 1024, .k = 2048 }, .{ .rows = 7, .n = 512, .k = 5120 },
        .{ .rows = 8, .n = 1280, .k = 5120 },  .{ .rows = 9, .n = 192, .k = 1024 },  .{ .rows = 16, .n = 1024, .k = 5120 },
        .{ .rows = 17, .n = 512, .k = 5120 },  .{ .rows = 32, .n = 512, .k = 5120 }, .{ .rows = 64, .n = 256, .k = 1024 },
        .{ .rows = 128, .n = 256, .k = 1024 },
    };
    const xs0_shapes = &[_]c.Shape{ .{ .rows = 2, .n = 48, .k = 512 }, .{ .rows = 9, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 512, .k = 5120 } };
    const many_shapes = &[_]c.Shape{ .{ .rows = 1, .n = 48, .k = 512 }, .{ .rows = 8, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 512, .k = 5120 } };
    const f32_shapes = &[_]c.Shape{ .{ .rows = 1, .n = 48, .k = 512 }, .{ .rows = 7, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 512, .k = 5120 } };
    const prefill_shapes = &[_]c.Shape{
        .{ .rows = 1, .n = 48, .k = 512 },    .{ .rows = 17, .n = 48, .k = 1024 },  .{ .rows = 1, .n = 256, .k = 512 },
        .{ .rows = 17, .n = 384, .k = 1024 }, .{ .rows = 64, .n = 512, .k = 2048 }, .{ .rows = 128, .n = 512, .k = 2048 },
        .{ .rows = 513, .n = 256, .k = 512 },
    };
    const ctl_shapes = &[_]c.Shape{.{ .rows = 4, .n = 128, .k = 512 }};
    const tiles = [3]c.Tile{ .{ .size = 16 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 512, .step = 64, .min = 64 } };
    return switch (kind) {
        .decode_bits => .{ .name = "volta qmm4 decode/verify (row-independent mt1/mt2/mt4)", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .replaces = "one-row Volta decode", .tiles = tiles, .served = decode_shapes, .sums = .{} },
        .decode_xs0_frag => .{ .name = "volta qmm4 decode/verify xs_in=0 frag prep", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .replaces = "Volta decode with host-computed xs", .tiles = tiles, .served = xs0_shapes, .sums = .{} },
        .decode_many => .{ .name = "volta qmm4 decodeMany (two-projection batch)", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .replaces = "separate Volta decode launches", .tiles = tiles, .served = many_shapes, .sums = .{} },
        .decode_f32 => .{ .name = "volta qmm4 decodeF32 (fp32 output)", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .f32, .replaces = "one-row Volta decodeF32", .tiles = tiles, .served = f32_shapes, .sums = .{} },
        .prefill_chunks => .{ .name = "volta qmm4 prefill (chunk-invariant slabs)", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .replaces = "split Volta prefill slabs", .tiles = tiles, .served = prefill_shapes, .sums = .{} },
        .ctl_narrow => .{ .name = "control volta qmm4 narrow fp16 accumulation", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .tiles = tiles, .served = ctl_shapes, .sums = .{} },
        .ctl_drop_nan => .{ .name = "control volta qmm4 dropping non-finite inputs", .accum = .f32, .depth = qmmDepth, .ops = 3, .out = .bf16, .tiles = tiles, .served = ctl_shapes, .sums = .{} },
    };
}

const VoltaQmm = struct {
    rig: rig_.Rig,
    kind: QmmKind,
    affine4: *const qlinear.Affine4Kernels,
    ctl: ?cuda.Function = null,
    f: ?Affine = null,
    x: u64 = 0,
    xs: u64 = 0,
    raw_w: u64 = 0,
    raw_s: u64 = 0,
    raw_b: u64 = 0,
    q: qlinear.Affine4 = undefined,
    out: u64 = 0,
    out2: u64 = 0,
    base: u64 = 0,

    const vt = g.hooks(VoltaQmm);

    pub fn kernel(self: *VoltaQmm) g.Kernel {
        const ctl_gate: ?g.Gate = switch (self.kind) {
            .ctl_narrow => .sums,
            .ctl_drop_nan => .nonfinite,
            else => null,
        };
        return .{ .spec = qmmSpec(self.kind), .ctx = self, .vt = &vt, .control = ctl_gate };
    }

    pub fn deinit(self: *VoltaQmm) void {
        if (self.f) |*f| f.deinit();
        self.f = null;
        self.rig.deinit();
    }

    fn elemBytes(self: *const VoltaQmm) usize {
        return if (self.kind == .decode_f32) 4 else 2;
    }

    pub fn prepare(self: *VoltaQmm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k == 0 or shape.k % 64 != 0 or shape.n == 0) return false;
        const is_dec = self.kind == .decode_bits or self.kind == .decode_xs0_frag or self.kind == .decode_many or self.kind == .decode_f32;
        if (is_dec and shape.rows > cuda.volta_affine.max_verify_rows) return false;
        if (self.kind == .decode_xs0_frag and shape.rows < 2) return false;
        if (self.f) |*f| f.deinit();
        self.f = null;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var f = try Affine.init(a, shape, 4, 64);
        errdefer f.deinit();
        try f.fill(fill, seed);
        self.f = f;
        const words = try a.alloc(u32, shape.n * shape.k / 8);
        defer a.free(words);
        f.words(words);
        const xs = try a.alloc(f32, shape.rows * (shape.k / 64));
        defer a.free(xs);
        for (xs, 0..) |*v, i| {
            var s: f32 = 0;
            for (f.x[i * 64 ..][0..64]) |h| s += c.fromBf16(h);
            v.* = s;
        }
        self.x = try self.rig.input(std.mem.sliceAsBytes(f.x));
        self.xs = try self.rig.input(std.mem.sliceAsBytes(xs));
        self.raw_w = try self.rig.input(std.mem.sliceAsBytes(words));
        self.raw_s = try self.rig.input(std.mem.sliceAsBytes(f.scales));
        self.raw_b = try self.rig.input(std.mem.sliceAsBytes(f.biases));
        const lay = qlinear.Affine4.layout(shape.n, shape.k);
        const zeros = try a.alloc(u8, lay.words);
        defer a.free(zeros);
        @memset(zeros, 0);
        self.q = .{ .w = try self.rig.input(zeros), .s = try self.rig.input(zeros[0..lay.scales]), .b = try self.rig.input(zeros[0..lay.scales]), .n = shape.n, .k = shape.k, .npad = lay.npad };
        try self.affine4.pack(self.rig.s, self.raw_w, self.raw_s, self.raw_b, self.q);
        try self.rig.s.synchronize();
        const out_bytes = shape.rows * shape.n * self.elemBytes();
        if (self.kind != .ctl_narrow and self.kind != .ctl_drop_nan) self.base = try self.rig.scratch(out_bytes);
        self.out = try self.rig.output(out_bytes);
        if (self.kind == .decode_many) self.out2 = try self.rig.scratch(out_bytes);
        return true;
    }

    pub fn run(self: *VoltaQmm) !void {
        const f = self.f.?;
        const s = self.rig.s;
        switch (self.kind) {
            .decode_bits => try self.affine4.decode(s, self.x, self.xs, self.q, self.out, f.shape.rows),
            .decode_xs0_frag => try self.affine4.decode(s, self.x, 0, self.q, self.out, f.shape.rows),
            .decode_many => try self.affine4.decodeMany(s, self.x, self.xs, &.{ .{ .q = self.q, .out = self.out2 }, .{ .q = self.q, .out = self.out } }, f.shape.rows),
            .decode_f32 => try self.affine4.volta.?.decodeF32(s, self.x, self.xs, self.q, self.out, f.shape.rows),
            .prefill_chunks => try self.affine4.prompt(s, self.x, self.q, self.out, f.shape.rows),
            .ctl_narrow, .ctl_drop_nan => {
                const total = f.shape.rows * f.shape.n;
                var args: cuda.Args = .{};
                for ([_]u64{ self.x, self.raw_w, self.raw_s, self.raw_b, self.out }) |p| args.add(p);
                for ([_]usize{ f.shape.rows, f.shape.n, f.shape.k }) |v| args.add(@as(c_int, @intCast(v)));
                try cuda.launch.launch(self.ctl.?, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
            },
        }
        try s.synchronize();
    }

    pub fn replaced(self: *VoltaQmm) ![]const u8 {
        const f = self.f.?;
        const s = self.rig.s;
        const n = f.shape.n;
        const k = f.shape.k;
        const eb = self.elemBytes();
        switch (self.kind) {
            .decode_bits, .decode_many => {
                for (0..f.shape.rows) |r| {
                    try self.affine4.decode(s, self.x + r * k * 2, self.xs + r * (k / 64) * 4, self.q, self.base + r * n * 2, 1);
                }
            },
            .decode_xs0_frag => try self.affine4.decode(s, self.x, self.xs, self.q, self.base, f.shape.rows),
            .decode_f32 => {
                for (0..f.shape.rows) |r| {
                    try self.affine4.volta.?.decodeF32(s, self.x + r * k * 2, self.xs + r * (k / 64) * 4, self.q, self.base + r * n * 4, 1);
                }
            },
            .prefill_chunks => {
                if (f.shape.rows <= 1) {
                    try self.affine4.prompt(s, self.x, self.q, self.base, f.shape.rows);
                } else {
                    const split = f.shape.rows / 2;
                    try self.affine4.prompt(s, self.x, self.q, self.base, split);
                    try self.affine4.prompt(s, self.x + split * k * 2, self.q, self.base + split * n * 2, f.shape.rows - split);
                }
            },
            else => unreachable,
        }
        try s.synchronize();
        return self.rig.bytes(self.base, f.shape.rows * n * eb);
    }

    pub fn count(self: *VoltaQmm) usize {
        return self.f.?.shape.rows * self.f.?.shape.n;
    }

    pub fn reference(self: *VoltaQmm, want: []f64, mag: []f64) !void {
        try self.f.?.reference(want, mag);
    }

    pub fn simulate(self: *VoltaQmm, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.f.?.simulate(acc, order, out);
    }
};

const hd = 256;
const scale: f32 = 1.0 / 16.0;
const prefill_smem: u32 = 65536;
const page_ids_max: u32 = 768;

fn prefillDepth(s: c.Shape) usize {
    return s.k + s.rows + 64;
}

const PrefillKind = enum { whole, paged, p256, p256_ids, ctl_fmaxf };

fn prefillSpec(kind: PrefillKind) c.Spec {
    const shapes = &[_]c.Shape{
        .{ .rows = 8, .n = 8, .k = 19 },   .{ .rows = 1, .n = 8, .k = 19 },   .{ .rows = 17, .n = 8, .k = 0 },
        .{ .rows = 32, .n = 24, .k = 33 }, .{ .rows = 65, .n = 24, .k = 64 }, .{ .rows = 96, .n = 8, .k = 128 },
    };
    const p256_shapes = &[_]c.Shape{ .{ .rows = 8, .n = 8, .k = 19 }, .{ .rows = 17, .n = 8, .k = 250 }, .{ .rows = 65, .n = 24, .k = 510 } };
    const ctl_shapes = &[_]c.Shape{.{ .rows = 4, .n = 8, .k = 16 }};
    return switch (kind) {
        .whole => .{ .name = "volta prefill_attention hpattn_whole (chunk-invariant)", .accum = .f32, .depth = prefillDepth, .ops = 3, .out = .bf16, .replaces = "chunked Volta hpattn_whole", .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 32 } }, .served = shapes, .sums = .{ .why = attn.why } },
        .paged => .{ .name = "volta prefill_attention hpattn_paged (ptok=48)", .accum = .f32, .depth = prefillDepth, .ops = 3, .out = .bf16, .replaces = "chunked Volta hpattn_paged", .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 32 } }, .served = shapes, .sums = .{ .why = attn.why } },
        .p256 => .{ .name = "volta prefill_attention hpattn_p256 (ptok=256)", .accum = .f32, .depth = prefillDepth, .ops = 3, .out = .bf16, .replaces = "chunked Volta hpattn_p256", .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 32 } }, .served = p256_shapes, .sums = .{ .why = attn.why } },
        .p256_ids => .{ .name = "volta prefill_attention hpattn_p256_ids (ptok=256, smem ids)", .accum = .f32, .depth = prefillDepth, .ops = 3, .out = .bf16, .replaces = "chunked Volta hpattn_p256_ids", .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 32 } }, .served = p256_shapes, .sums = .{ .why = attn.why } },
        .ctl_fmaxf => .{ .name = "control volta prefill_attention fmaxf dropping NaN", .accum = .f32, .depth = prefillDepth, .ops = 3, .out = .bf16, .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 32 } }, .served = ctl_shapes, .sums = .{ .why = attn.why } },
    };
}

const VoltaPrefillAttn = struct {
    rig: rig_.Rig,
    kind: PrefillKind,
    func: cuda.Function,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    qh: usize = 8,
    kvh: usize = 2,
    offset: usize = 0,
    cap: usize = 0,
    ptok: usize = 0,
    page_stride: usize = 0,
    npages: usize = 0,
    r: ?attn.Ref = null,
    q: []u16 = &.{},
    k: []u16 = &.{},
    v: []u16 = &.{},
    dq: u64 = 0,
    dk: u64 = 0,
    dv: u64 = 0,
    dpt: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,

    const vt = g.hooks(VoltaPrefillAttn);

    pub fn kernel(self: *VoltaPrefillAttn) g.Kernel {
        return .{ .spec = prefillSpec(self.kind), .ctx = self, .vt = &vt, .control = if (self.kind == .ctl_fmaxf) .nonfinite else null };
    }

    pub fn deinit(self: *VoltaPrefillAttn) void {
        const a = self.rig.gpu.gpa;
        if (self.r) |*r| r.deinit();
        self.r = null;
        if (self.q.len > 0) a.free(self.q);
        if (self.k.len > 0) a.free(self.k);
        if (self.v.len > 0) a.free(self.v);
        self.q = &.{};
        self.k = &.{};
        self.v = &.{};
        self.rig.deinit();
    }

    pub fn prepare(self: *VoltaPrefillAttn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 256) return false;
        const a = self.rig.gpu.gpa;
        if (self.r) |*r| r.deinit();
        if (self.q.len > 0) a.free(self.q);
        if (self.k.len > 0) a.free(self.k);
        if (self.v.len > 0) a.free(self.v);
        self.rig.reset();
        self.shape = shape;
        self.qh = if (shape.n >= 24) 24 else 8;
        self.kvh = if (self.qh == 24) 4 else 2;
        self.offset = shape.k;
        self.cap = self.offset + shape.rows;
        self.r = try attn.Ref.init(a, hd, self.cap);
        self.q = try a.alloc(u16, shape.rows * self.qh * hd);
        self.k = try a.alloc(u16, self.kvh * self.cap * hd);
        self.v = try a.alloc(u16, self.kvh * self.cap * hd);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70a1);
        const rng = prng.random();
        for (self.q) |*h| h.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
        for (self.k) |*h| h.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
        for (self.v) |*h| h.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
        if (fill == .stress) {
            const col = try a.alloc(f32, self.cap);
            defer a.free(col);
            for (0..self.kvh) |kh| {
                for (1..self.cap) |t| @memcpy(self.k[(kh * self.cap + t) * hd ..][0..hd], self.k[kh * self.cap * hd ..][0..hd]);
                for (0..hd) |d| {
                    attn.mirrored(rng, col);
                    for (0..self.cap) |t| self.v[(kh * self.cap + t) * hd + d] = c.toBf16(col[t]);
                }
            }
        } else if (fill == .nonfinite) {
            self.q[3] = c.toBf16(std.math.nan(f32));
            if (self.cap > 1) self.k[1 * hd + 5] = c.toBf16(std.math.nan(f32));
            self.v[0 * hd + 7] = c.toBf16(std.math.inf(f32));
            // Future causal key V=+Inf on kv_head 1: rows 0..rows-2 must stay finite, only last row sees it.
            if (self.kvh > 1 and self.cap > 1) self.v[(1 * self.cap + (self.cap - 1)) * hd + 11] = c.toBf16(std.math.inf(f32));
        }
        self.dq = try self.rig.input(std.mem.sliceAsBytes(self.q));
        if (self.kind == .whole or self.kind == .ctl_fmaxf) {
            self.dk = try self.rig.input(std.mem.sliceAsBytes(self.k));
            self.dv = try self.rig.input(std.mem.sliceAsBytes(self.v));
            self.dpt = 0;
        } else {
            self.ptok = if (self.kind == .paged) 48 else 256;
            self.npages = (self.cap + self.ptok - 1) / self.ptok;
            const heads = self.kvh * self.ptok;
            const page_elems = 2 * heads * hd;
            self.page_stride = page_elems;
            const pool = try a.alloc(u16, self.npages * page_elems);
            defer a.free(pool);
            @memset(pool, 0);
            const pt = try a.alloc(i32, self.npages);
            defer a.free(pt);
            for (0..self.npages) |p| pt[p] = @intCast(self.npages - 1 - p); // reversed page ids
            for (0..self.kvh) |kh| {
                for (0..self.cap) |t| {
                    const pid: usize = @intCast(pt[t / self.ptok]);
                    const off = t % self.ptok;
                    const pbase = pid * page_elems;
                    @memcpy(pool[pbase + (kh * self.ptok + off) * hd ..][0..hd], self.k[(kh * self.cap + t) * hd ..][0..hd]);
                    @memcpy(pool[pbase + (heads + kh * self.ptok + off) * hd ..][0..hd], self.v[(kh * self.cap + t) * hd ..][0..hd]);
                }
            }
            const kv_dev = try self.rig.input(std.mem.sliceAsBytes(pool));
            self.dk = kv_dev;
            self.dv = kv_dev + heads * hd * 2;
            self.dpt = try self.rig.input(std.mem.sliceAsBytes(pt));
        }
        const out_bytes = shape.rows * self.qh * hd * 2;
        if (self.kind != .ctl_fmaxf) self.base = try self.rig.scratch(out_bytes);
        self.out = try self.rig.output(out_bytes);
        return true;
    }

    fn launchRange(self: *VoltaPrefillAttn, q_off: usize, rows: usize, dst: u64) !void {
        const s = self.rig.s;
        const off = self.offset + q_off;
        var args: cuda.Args = .{};
        switch (self.kind) {
            .whole, .paged, .p256, .p256_ids => {
                const group = self.qh / self.kvh;
                args.add(self.dq + q_off * self.qh * hd * 2);
                args.add(self.dk);
                args.add(self.dv);
                args.add(dst);
                for ([_]usize{ off, rows, self.qh, self.kvh, group }) |v| args.add(@as(c_int, @intCast(v)));
                args.add(scale);
                args.add(@as(c_int, @intCast(self.cap)));
                var shared: u32 = prefill_smem;
                if (self.kind != .whole) {
                    args.add(self.dpt);
                    args.add(@as(i64, @intCast(self.page_stride)));
                    if (self.kind == .p256_ids) {
                        const ids: u32 = @intCast((off + rows + 255) / 256);
                        const pn: u32 = if (ids <= page_ids_max) ids else 0;
                        args.add(@as(c_int, @intCast(pn)));
                        shared += 4 * pn;
                    } else if (self.kind == .p256) {
                        args.add(@as(c_int, 0));
                    } else {
                        args.add(@as(c_int, @intCast(self.ptok)));
                    }
                }
                const grid: cuda.Dim3 = .{ .x = @intCast((rows + 31) / 32), .y = @intCast(self.qh / 2), .z = 1 };
                try cuda.launch.launch(self.func, .{ .grid = grid, .block = .{ .x = 256 }, .shared = shared }, s, &args);
            },
            .ctl_fmaxf => {
                args.add(self.dq + q_off * self.qh * hd * 2);
                args.add(self.dk);
                args.add(self.dv);
                args.add(dst);
                for ([_]usize{ rows, self.qh, self.kvh, hd, off }) |v| args.add(@as(c_int, @intCast(v)));
                args.add(scale);
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(self.qh) }, .block = .{ .x = 256 } }, s, &args);
            },
        }
    }

    pub fn run(self: *VoltaPrefillAttn) !void {
        try self.launchRange(0, self.shape.rows, self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *VoltaPrefillAttn) ![]const u8 {
        if (self.shape.rows <= 1) {
            try self.launchRange(0, self.shape.rows, self.base);
        } else {
            const split = self.shape.rows / 2;
            try self.launchRange(0, split, self.base);
            try self.launchRange(split, self.shape.rows - split, self.base + split * self.qh * hd * 2);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, self.shape.rows * self.qh * hd * 2);
    }

    pub fn count(self: *VoltaPrefillAttn) usize {
        return self.shape.rows * self.qh * hd;
    }

    pub fn load(self: *VoltaPrefillAttn, index: usize, h: *attn.Head) !void {
        const row = index / self.qh;
        const qh_i = index % self.qh;
        const kh = qh_i / (self.qh / self.kvh);
        const n = self.offset + row + 1;
        for (0..hd) |d| h.q[d] = c.fromBf16(self.q[(row * self.qh + qh_i) * hd + d]);
        for (0..n) |t| {
            for (0..hd) |d| {
                h.k[t * hd + d] = c.fromBf16(self.k[(kh * self.cap + t) * hd + d]);
                h.v[t * hd + d] = c.fromBf16(self.v[(kh * self.cap + t) * hd + d]);
            }
        }
        h.n = n;
    }

    pub fn check(self: *VoltaPrefillAttn, at: g.Gate) !?[]const u8 {
        return self.r.?.check(self, self.shape.rows * self.qh, scale, try self.rig.outputBytes(), at);
    }

    pub fn reference(self: *VoltaPrefillAttn, want: []f64, mag: []f64) !void {
        return self.r.?.reference(self, self.shape.rows * self.qh, scale, want, mag);
    }

    pub fn simulate(self: *VoltaPrefillAttn, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(self, self.shape.rows * self.qh, scale, acc, order, out);
    }
};

/// Verify Volta tail-span head slicing (`tail_tile * (k / 64) * 2` for [npad/32][kg][32] scales/biases) matches full().
fn checkTailSpanSlice(gpu: check.Gpu, s: cuda.Stream, affine4: *const qlinear.Affine4Kernels) !void {
    const a = gpu.gpa;
    const rows: usize = 8;
    const n: usize = 1024;
    const k: usize = 512;
    const tail_tile: usize = 512;
    const tail_n: usize = n - tail_tile;
    var f = try Affine.init(a, .{ .rows = rows, .n = n, .k = k }, 4, 64);
    defer f.deinit();
    try f.fill(.random, 0x7059a1);
    const words = try a.alloc(u32, n * k / 8);
    defer a.free(words);
    f.words(words);
    var rig: rig_.Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    const x = try rig.input(std.mem.sliceAsBytes(f.x));
    const rw = try rig.input(std.mem.sliceAsBytes(words));
    const rs = try rig.input(std.mem.sliceAsBytes(f.scales));
    const rb = try rig.input(std.mem.sliceAsBytes(f.biases));
    const lay = qlinear.Affine4.layout(n, k);
    const zeros = try a.alloc(u8, lay.words);
    defer a.free(zeros);
    @memset(zeros, 0);
    const q: qlinear.Affine4 = .{ .w = try rig.input(zeros), .s = try rig.input(zeros[0..lay.scales]), .b = try rig.input(zeros[0..lay.scales]), .n = n, .k = k, .npad = lay.npad };
    try affine4.pack(s, rw, rs, rb, q);
    const sb_off = tail_tile * (k / 64) * 2;
    const tail_q: qlinear.Affine4 = .{ .w = q.w + tail_tile * k / 2, .s = q.s + sb_off, .b = q.b + sb_off, .n = tail_n, .k = k, .npad = q.npad };
    const full_out = try rig.scratch(rows * n * 2);
    const tail_out = try rig.output(rows * tail_n * 2);
    try affine4.decode(s, x, 0, q, full_out, rows);
    try affine4.decode(s, x, 0, tail_q, tail_out, rows);
    try s.synchronize();
    const full_bytes = try a.dupe(u8, try rig.bytes(full_out, rows * n * 2));
    defer a.free(full_bytes);
    const tail_bytes = try rig.bytes(tail_out, rows * tail_n * 2);
    for (0..rows) |r| {
        const want = full_bytes[(r * n + tail_tile) * 2 ..][0 .. tail_n * 2];
        const got = tail_bytes[r * tail_n * 2 ..][0 .. tail_n * 2];
        try check.expect(std.mem.eql(u8, want, got), "volta tail-span head slice mismatch at row {d}", .{r});
    }
    check.pass("volta tail-span DFlash2 head slice: bit-equal to full projection ({d} rows x {d} tail cols)", .{ rows, tail_n });
}

/// Run Volta (sm_70) kernel contract gates 1-4, planted controls, and gate 5 on this GPU.
pub fn run(gpu: check.Gpu, opt: shard.Options) !void {
    const a = gpu.gpa;
    if (!kk.available) return error.BuiltWithoutKernels;
    if (!options.volta_controls) {
        std.debug.print("FAIL kernel-contract: the controls are built only with -Dnvcc; without them no gate is proven\n", .{});
        return error.TestFailed;
    }
    const t0 = check.now(gpu.io);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var qmm_mod = try cuda.Module.load(gpu.d, kk.qmm_volta);
    defer qmm_mod.unload();
    var q35_mod = try cuda.Module.load(gpu.d, kk.qwen35);
    defer q35_mod.unload();
    var pattn_mod = try cuda.Module.load(gpu.d, kk.prefill_attention_volta);
    defer pattn_mod.unload();
    var ctl_mod = try cuda.Module.load(gpu.d, &controls_img.bytes);
    defer ctl_mod.unload();

    var affine4 = try qlinear.Affine4Kernels.resolveVolta(gpu.d, qmm_mod, 8192);
    defer affine4.deinit();
    if (opt.words.len == 0) try checkTailSpanSlice(gpu, s, &affine4);

    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);

    var qmms = [_]VoltaQmm{
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .decode_bits, .affine4 = &affine4 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .decode_xs0_frag, .affine4 = &affine4 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .decode_many, .affine4 = &affine4 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .decode_f32, .affine4 = &affine4 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .prefill_chunks, .affine4 = &affine4 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .ctl_narrow, .affine4 = &affine4, .ctl = try ctl_mod.function("tf_ctl_volta_qmm4_narrow") },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .ctl_drop_nan, .affine4 = &affine4, .ctl = try ctl_mod.function("tf_ctl_volta_qmm4_drop_nan") },
    };
    defer for (&qmms) |*q| q.deinit();
    for (&qmms) |*q| try kernels.append(a, q.kernel());

    const hp_whole = try pattn_mod.function("_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi");
    const hp_paged = try pattn_mod.function("_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi");
    const hp_p256 = try pattn_mod.function("_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi");
    const hp_p256_ids = try pattn_mod.function("_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi");
    for ([_]cuda.Function{ hp_whole, hp_paged, hp_p256 }) |f| try f.allowDynamicShared(prefill_smem);
    try hp_p256_ids.allowDynamicShared(prefill_smem + 4 * page_ids_max);
    var pattns = [_]VoltaPrefillAttn{
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .whole, .func = hp_whole },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .paged, .func = hp_paged },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .p256, .func = hp_p256 },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .p256_ids, .func = hp_p256_ids },
        .{ .rig = .{ .gpu = gpu, .s = s }, .kind = .ctl_fmaxf, .func = try ctl_mod.function("tf_ctl_volta_attn_fmaxf") },
    };
    defer for (&pattns) |*p| p.deinit();
    for (&pattns) |*p| try kernels.append(a, p.kernel());

    const bf16_forms = [_]q35_k.Form{
        .{ .cache = .bf16 },
        .{ .cache = .bf16, .all_rows = true },
        .{ .cache = .bf16, .whole = true },
        .{ .cache = .bf16, .join = true },
        .{ .cache = .bf16, .control = true },
    };
    var q35s: [bf16_forms.len]q35_k.Q35 = undefined;
    for (bf16_forms, &q35s) |f, *x| x.* = try q35_k.Q35.init(.{ .gpu = gpu, .s = s }, f, q35_mod, q35_mod);
    defer for (&q35s) |*x| x.deinit();
    for (&q35s) |*x| try kernels.append(a, x.kernel());

    const q35_taps = try @import("contract_qwen35_tap.zig").Group.create(a, gpu, s, q35_mod, &kernels);
    defer q35_taps.destroy();

    const nvfp4 = try @import("contract_volta_nvfp4.zig").Group.create(a, gpu, s, &kernels);
    defer nvfp4.destroy();

    const qmmf_volta = try @import("contract_volta_qmmf.zig").Group.create(a, gpu, s, &kernels);
    defer qmmf_volta.destroy();
    const sioq_hsq4 = try @import("contract_sioq_hsq4.zig").Set.init(gpu, s, a, &kernels);
    defer sioq_hsq4.deinit();

    const p2p_g = try @import("contract_volta_p2p.zig").Group.create(a, gpu, s, &kernels);
    defer p2p_g.destroy();

    const vtc_mm = try @import("contract_volta_vtc_mm.zig").Group.create(a, gpu, s, &kernels);
    defer vtc_mm.destroy();

    const vtc_attn = try @import("contract_volta_vtc_attn.zig").Group.create(a, gpu, s, &kernels);
    defer vtc_attn.destroy();

    const vtc_hcn = try @import("contract_volta_vtc_hcn.zig").Group.create(a, gpu, s, &kernels);
    defer vtc_hcn.destroy();

    const sh = opt.effectiveShard();
    var t_start: i96 = t0;
    var listed: usize = 0;
    const t = try after.gates(gpu, &kernels, opt, &t_start, &listed);
    const t1 = check.now(gpu.io);
    var records: shard.Coverage = .{};
    const lim = try live(gpu, opt.words, sh, &records);
    const t2 = check.now(gpu.io);
    const gates_ms: u64 = @intCast(@divTrunc(t1 - t_start, std.time.ns_per_ms));
    const limits_ms: u64 = @intCast(@divTrunc(t2 - t1, std.time.ns_per_ms));
    const sum: shard.Summary = .{ .filtered = opt.words.len > 0, .tally = t, .limits = lim, .gates_ms = gates_ms, .limits_ms = limits_ms };
    std.debug.print("{f}\n", .{sum});
    try check.expect(sum.problems() == 0, "kernel-contract: {d} gate failures, {d} controls missed, {d} limit problems", .{ t.failed, t.missed, lim });
}
