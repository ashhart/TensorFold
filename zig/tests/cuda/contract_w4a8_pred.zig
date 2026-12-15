//! tf_w4a8_prefill_pred: tf_w4a8_prefill's bytes on a clear flag, qmm_prefill's two-stage BF16 tile's on a raised one.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const ref = @import("w4a8_ref.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

/// Clean rows, a NaN in the last row (the quantizer raises the flag), or a raised flag with no fallback input.
pub const Mode = enum { clear, raised, skip };
/// A planted control: the flag forced high on clean rows, or a raised flag read as clear.
pub const Fault = enum { none, force_flag, drop_flag };

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{
    .{ .rows = 129, .n = 129, .k = 256 },    .{ .rows = 127, .n = 127, .k = 64 },
    .{ .rows = 17, .n = 65, .k = 192 },      .{ .rows = 4096, .n = 1, .k = 64 },
    .{ .rows = 1, .n = 6144, .k = 5120 },    .{ .rows = 410, .n = 5120, .k = 6144 },
    .{ .rows = 2048, .n = 1024, .k = 5120 },
};

fn spec(mode: Mode) c.Spec {
    return .{
        .name = switch (mode) {
            .clear => "cuda w4a8 tf_w4a8_prefill_pred (clean rows, int8 tile)",
            .raised => "cuda w4a8 tf_w4a8_prefill_pred (flagged rows, BF16 tile)",
            .skip => "cuda w4a8 tf_w4a8_prefill_pred (flagged rows, no fallback input: output untouched)",
        },
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .replaces = switch (mode) {
            .clear => "tf_w4a8_prefill on the quantizer's rows",
            .raised => "qmm_prefill's two-stage 128x128 BF16 tile",
            .skip => "the output as poisoned before the launch",
        },
        .nan = .{ .stated = "a nonfinite input raises the quantizer's flag; the flagged launch equals qmm_prefill's BF16 tile byte for byte" },
        .tiles = .{ .{ .size = 128 }, .{ .size = 128 }, .{ .size = 256, .step = 64, .min = 64 } },
        .served = &served,
    };
}

pub const Pred = struct {
    rig: Rig,
    kernels: cuda.w4a8.Kernels,
    bf16_tile: cuda.Function,
    mode: Mode,
    fault: Fault = .none,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: u64 = 0,
    ws: u64 = 0,
    flag: u64 = 0,
    out: u64 = 0,
    weight: cuda.qlinear.Affine4 = undefined,
    raised: bool = false,

    pub fn deinit(self: *Pred) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Pred) g.Kernel {
        var s = spec(self.mode);
        if (self.fault != .none) {
            s.name = if (self.fault == .force_flag) "cuda w4a8 CONTROL pred runs the BF16 tile on clean rows" else "cuda w4a8 CONTROL pred reads a raised flag as clear";
            if (self.fault == .drop_flag) s.replaces = null;
        }
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = switch (self.fault) {
            .none => null,
            .force_flag => .shapes,
            .drop_flag => .nonfinite,
        } };
    }

    const vt = g.hooks(Pred);

    pub fn prepare(self: *Pred, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const a = self.arena.allocator();
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const x = try a.alloc(u16, shape.rows * k);
        for (x, 0..) |*h, i| h.* = c.toBf16(if (fill == .stress) (if (i % 2 == 0) @as(f32, 32768) else -1) else (r.float(f32) * 2 - 1) * (if (i % 97 == 0) @as(f32, 16) else 1));
        if (fill == .nonfinite) {
            const row = (shape.rows - 1) * k;
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| x[row + i * 64 % k + i] = c.toBf16(v);
        }
        if (self.mode != .clear) x[x.len - 1] = c.toBf16(std.math.nan(f32));
        const layout = cuda.qlinear.Affine4.layout(n, k);
        const codes = try a.alloc(u8, n * k);
        for (codes) |*v| v.* = r.uintLessThan(u8, 16);
        const words = try a.alloc(u32, layout.words / 4);
        ref.pack(words, codes, n, k);
        const scales = try a.alloc(u16, layout.scales / 2);
        const biases = try a.alloc(u16, layout.scales / 2);
        @memset(scales, 0);
        @memset(biases, 0);
        for (0..n) |col| for (0..k / 64) |j| {
            scales[j * layout.npad + col] = c.toBf16(0.0625 + r.float(f32) * 0.125);
            biases[j * layout.npad + col] = c.toBf16(-0.75 + r.float(f32) * 0.25);
        };
        self.weight = .{ .w = try self.rig.input(std.mem.sliceAsBytes(words)), .s = try self.rig.input(std.mem.sliceAsBytes(scales)), .b = try self.rig.input(std.mem.sliceAsBytes(biases)), .n = n, .k = k, .npad = layout.npad };
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.ws = try self.rig.scratch(cuda.w4a8.Kernels.scratch(shape.rows, k));
        self.flag = try self.rig.scratch(4);
        self.out = try self.rig.output(shape.rows * n * 2);
        return true;
    }

    fn readFlag(self: *Pred) !bool {
        return std.mem.readInt(u32, (try self.rig.bytes(self.flag, 4))[0..4], .little) != 0;
    }

    /// The predicated launch as `promptAsync` makes it, with `flag` in place of the quantizer's.
    fn launchPred(self: *Pred, x: u64, flag: u64) !void {
        const s = self.shape;
        const q = self.weight;
        const xa = self.ws + s.rows * s.k;
        const xs = xa + s.rows * (s.k / 64) * 4;
        const rows_t = (s.rows + 127) / 128;
        var b: cuda.Args = .{};
        inline for (.{ x, self.ws, xa, xs, q.w, q.s, q.b, self.out }) |v| b.add(v);
        inline for (.{ s.rows, q.n, q.k, q.npad, @max(1, @min(rows_t, (12 << 20) / (128 * q.k * 2))) }) |v| b.add(@as(c_int, @intCast(v)));
        b.add(flag);
        try cuda.launch.launch(self.kernels.prefill_pred.?, .{ .grid = .{ .x = @intCast(rows_t * ((q.n + 127) / 128)) }, .block = .{ .x = 256 }, .shared = cuda.w4a8.smem }, self.rig.s, &b);
    }

    pub fn run(self: *Pred) !void {
        const s = self.shape;
        if (self.fault == .none) {
            if (self.mode == .skip) {
                try self.kernels.promptAsyncSkip(self.rig.s, self.x, self.weight, self.out, s.rows, self.ws, self.flag);
            } else try self.kernels.promptAsync(self.rig.s, self.x, self.weight, self.out, s.rows, self.ws, self.flag);
            self.raised = try self.readFlag();
            return;
        }
        const xa = self.ws + s.rows * s.k;
        try self.kernels.quantizeRowsAsync(self.rig.s, self.x, self.ws, xa, xa + s.rows * (s.k / 64) * 4, s.rows, s.k, s.k, self.flag);
        self.raised = try self.readFlag();
        const forced: u32 = if (self.fault == .force_flag) 1 else 0;
        const wrong = try self.rig.scratch(4);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = wrong, .len = 4, .borrowed = true }).upload(0, std.mem.asBytes(&forced));
        try self.launchPred(self.x, wrong);
        try self.rig.s.synchronize();
    }

    /// What the launch stands for, chosen by the quantizer's own verdict on these rows.
    pub fn replaced(self: *Pred) ![]const u8 {
        const s = self.shape;
        const bytes = s.rows * s.n * 2;
        const host = try self.arena.allocator().alloc(u8, bytes);
        if (self.raised and self.mode == .skip) {
            @memset(host, 0xff);
            return host;
        }
        var tmp = try cuda.DeviceBuffer.alloc(self.rig.gpu.d, bytes);
        defer tmp.free();
        const xa = self.ws + s.rows * s.k;
        if (self.raised) {
            const q = self.weight;
            const rows_t = (s.rows + 127) / 128;
            var b: cuda.Args = .{};
            inline for (.{ self.x, q.w, q.s, q.b, tmp.ptr }) |v| b.add(v);
            inline for (.{ s.rows, q.n, q.k, q.npad, q.k, @max(1, @min(rows_t, (12 << 20) / (128 * q.k * 2))) }) |v| b.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(self.bf16_tile, .{ .grid = .{ .x = @intCast(rows_t * ((q.n + 127) / 128)) }, .block = .{ .x = 256 }, .shared = cuda.qlinear.prefill2_smem }, self.rig.s, &b);
        } else try self.kernels.launchTile(self.rig.s, 0, self.ws, xa, xa + s.rows * (s.k / 64) * 4, self.weight, tmp.ptr, s.rows);
        try self.rig.s.synchronize();
        try tmp.download(0, host);
        return host;
    }

    pub fn count(self: *Pred) usize {
        return self.shape.rows * self.shape.n * 2;
    }

    pub fn reference(_: *Pred, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Gate 1's stated rule: the planted values raise the flag, and the bytes equal the BF16 tile's, NaN included.
    pub fn check(self: *Pred, _: g.Gate) !?[]const u8 {
        if (!self.raised) return "the planted nonfinite inputs left the quantizer's flag clear";
        const got = try self.arena.allocator().dupe(u8, try self.rig.outputBytes());
        if (!std.mem.eql(u8, got, try self.replaced())) return "the flagged launch's bytes differ from what it stands for";
        if (self.mode == .skip) return null;
        for (0..got.len / 2) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return "no output is nonfinite: the planted values prove nothing";
    }
};

/// The three modes and both controls, on the w4a8 image's predicated launch and qmm_prefill's two-stage tile.
pub const Group = struct {
    w4a8: cuda.Module,
    qmm: cuda.Module,
    cases: [5]Pred,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.w4a8 = try cuda.Module.load(gpu.d, cuda.kernels.w4a8_prefill);
        errdefer self.w4a8.unload();
        self.qmm = try cuda.Module.load(gpu.d, cuda.kernels.qmm_prefill);
        errdefer self.qmm.unload();
        var fns = try cuda.w4a8.Kernels.resolve(self.w4a8);
        fns.resolveZeroSync(self.w4a8);
        if (fns.prefill_pred == null) return error.MissingSymbol;
        const tile = try self.qmm.function(cuda.qlinear.symbols.prefill2);
        try tile.allowDynamicShared(cuda.qlinear.prefill2_smem);
        const configs = [5]struct { Mode, Fault }{ .{ .clear, .none }, .{ .raised, .none }, .{ .skip, .none }, .{ .clear, .force_flag }, .{ .raised, .drop_flag } };
        for (&self.cases, configs) |*p, cfg| p.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kernels = fns, .bf16_tile = tile, .mode = cfg[0], .fault = cfg[1], .arena = .init(a) };
        for (&self.cases) |*p| try kernels.append(a, p.kernel());
        return self;
    }

    pub fn destroy(self: *Group, a: std.mem.Allocator) void {
        for (&self.cases) |*p| p.deinit();
        self.qmm.unload();
        self.w4a8.unload();
        a.destroy(self);
    }
};
