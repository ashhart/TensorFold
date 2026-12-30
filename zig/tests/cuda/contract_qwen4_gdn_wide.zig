//! The three-stage final-only Qwen4 GDN on sm_121: out, sums and final state bit-equal to qwen4_gdn_prompt.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const nk = 16;
const nv = 32;
const d = 128;
const y_n = nv * d;
const x_n = y_n / 32;
const state_n = y_n * d;
const conv_n = 2 * nk * d + y_n;
const pitch = conv_n + y_n + 2 * nv;
const strip: usize = 1024;
const scratch_row: usize = nk * 2 * d + y_n / 2 + nv * 2;
const max_rows = 8192;
const eps: f32 = 1e-6;

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{
    .{ .rows = 8, .n = y_n, .k = d },
    .{ .rows = 16, .n = y_n, .k = d },
    .{ .rows = 128, .n = y_n, .k = d },
    .{ .rows = 2048, .n = y_n, .k = d },
    .{ .rows = max_rows, .n = y_n, .k = d },
};

/// The kernel a case names, and with `fault` the fault planted in its stage.
pub const Stage = enum { prepare, recur, finish };

const Config = struct { stage: Stage, flags: u4, gate: u1, fault: bool = false };
/// The four production weight masks under both gates, then one control a stage.
const configs = [_]Config{
    .{ .stage = .prepare, .flags = 11, .gate = 1 },
    .{ .stage = .prepare, .flags = 3, .gate = 0 },
    .{ .stage = .recur, .flags = 7, .gate = 1 },
    .{ .stage = .recur, .flags = 15, .gate = 0 },
    .{ .stage = .finish, .flags = 15, .gate = 1 },
    .{ .stage = .finish, .flags = 7, .gate = 0 },
    .{ .stage = .finish, .flags = 3, .gate = 1 },
    .{ .stage = .recur, .flags = 11, .gate = 0 },
    .{ .stage = .prepare, .flags = 11, .gate = 1, .fault = true },
    .{ .stage = .recur, .flags = 11, .gate = 1, .fault = true },
    .{ .stage = .finish, .flags = 11, .gate = 1, .fault = true },
};

pub const Fns = struct { prompt: cuda.Function, prepare: cuda.Function, recur: cuda.Function, finish: cuda.Function };

pub const Case = struct {
    rig: rig_.Rig,
    f: *const Fns,
    cfg: Config,
    rows: usize = 0,
    /// projection, history, conv weight, prior state, log A, dt bias, norm weight
    ins: [7]u64 = @splat(0),
    /// out, group sums, final state
    outs: [3]u64 = @splat(0),
    lens: [3]usize = @splat(0),
    tmp: u64 = 0,
    base: u64 = 0,
    label: [96]u8 = undefined,
    msg: [160]u8 = undefined,

    pub fn kernel(self: *Case) g.Kernel {
        const name = std.fmt.bufPrint(&self.label, "{s}q4wide qwen4_gdn_{t} flags {d} gate {d}{s}", .{
            if (self.cfg.fault) "control: " else "",
            self.cfg.stage,
            self.cfg.flags,
            self.cfg.gate,
            if (!self.cfg.fault) "" else switch (self.cfg.stage) {
                .prepare => " copies key head 1 over key head 0",
                .recur => " restarts each strip from the prior state",
                .finish => " gates every strip with the first strip's rows",
            },
        }) catch unreachable;
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (self.cfg.fault) .shapes else null,
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "out, group sums and final state bit-equal to qwen4_gdn_prompt, non-finite inputs included" },
                .replaces = "qwen4_gdn_prompt",
                .tiles = .{ .{ .size = strip, .step = 8, .min = 8 }, .{}, .{} },
                .served = &served,
            },
        };
    }

    const vt = g.hooks(Case);

    fn upload(self: *Case, comptime T: type, n: usize, r: std.Random, base: f32, amp: f32, plant: bool) !u64 {
        const a = self.rig.gpu.gpa;
        const v = try a.alloc(T, n);
        defer a.free(v);
        for (v) |*x| {
            const f = base + amp * (2 * r.float(f32) - 1);
            x.* = if (T == f32) f else @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        if (plant) {
            const nan: f32 = std.math.nan(f32);
            const inf: f32 = std.math.inf(f32);
            for ([_]f32{ nan, inf, -inf }, [_]usize{ 3, n / 2 + 1, n - 5 }) |p, i|
                v[i] = if (T == f32) p else @truncate(@as(u32, @bitCast(p)) >> 16);
        }
        return self.rig.input(std.mem.sliceAsBytes(v));
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        if (shape.rows < 8 or shape.rows % 8 != 0 or shape.rows > max_rows or shape.n != y_n or shape.k != d) return false;
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x67646e77);
        const r = prng.random();
        const flags = self.cfg.flags;
        const odd = fill == .nonfinite;
        self.ins[0] = try self.upload(u16, self.rows * pitch, r, 0, 1, odd);
        self.ins[1] = try self.upload(u16, 3 * conv_n, r, 0, 1, false);
        self.ins[2] = if (flags & 1 != 0) try self.upload(f32, 4 * conv_n, r, 0, 0.5, false) else try self.upload(u16, 4 * conv_n, r, 0, 0.5, false);
        self.ins[3] = try self.upload(f32, state_n, r, 0, 0.125, odd);
        self.ins[4] = try self.upload(f32, nv, r, -4, 3, false);
        self.ins[5] = try self.upload(f32, nv, r, -1, 1, false);
        self.ins[6] = if (flags & 2 != 0) try self.upload(f32, d, r, 1, 0.4, false) else try self.upload(u16, d, r, 1, 0.4, false);
        self.lens = .{ self.rows * y_n * 2, self.rows * x_n * 4, state_n * 4 };
        for (self.lens, &self.outs) |len, *dst| dst.* = try self.rig.output(len);
        self.tmp = try self.rig.scratch(@as(usize, @min(self.rows, strip)) * scratch_row * 4);
        self.base = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *Case) !void {
        const fault = if (self.cfg.fault) self.cfg.stage else null;
        const flags: c_int = self.cfg.flags;
        var first: usize = 0;
        while (first < self.rows) : (first += strip) {
            const n: usize = @min(strip, self.rows - first);
            const rows: c_int = @intCast(n);
            const at: c_int = @intCast(first);
            const y = self.outs[0] + first * y_n * 2;
            var a: cuda.Args = .{};
            for ([_]usize{ 0, 1, 2, 4, 5 }) |i| a.add(self.ins[i]);
            a.add(self.tmp);
            a.add(rows);
            a.add(flags);
            a.add(at);
            try cuda.launch.launch(self.f.prepare, .{ .grid = .{ .x = @intCast(n * 9 / 4) }, .block = .{ .x = 128 } }, self.rig.s, &a);
            if (fault == .prepare) {
                // Key head 1 over key head 0 in qk[16][n][2][128]: only value heads 0 and 1 read key head 0.
                const qk: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.tmp, .len = n * 2 * d * 4 * nk };
                const words = try self.rig.gpu.gpa.alloc(f32, 2 * n * 2 * d);
                defer self.rig.gpu.gpa.free(words);
                try self.rig.s.synchronize();
                try qk.download(0, std.mem.sliceAsBytes(words));
                for (0..n) |r| @memcpy(words[r * 2 * d + d ..][0..d], words[(n + r) * 2 * d + d ..][0..d]);
                try qk.upload(0, std.mem.sliceAsBytes(words[0 .. n * 2 * d]));
            }
            a = .{};
            a.add(self.tmp);
            a.add(if (first == 0 or fault == .recur) self.ins[3] else self.outs[2]);
            a.add(self.outs[2]);
            a.add(y);
            a.add(rows);
            try cuda.launch.launch(self.f.recur, .{ .grid = .{ .x = 512 }, .block = .{ .x = 64 } }, self.rig.s, &a);
            a = .{};
            a.add(self.ins[0]);
            a.add(self.ins[6]);
            a.add(y);
            a.add(self.outs[1] + first * x_n * 4);
            a.add(eps);
            a.add(rows);
            a.add(@as(c_int, self.cfg.gate));
            a.add(flags);
            a.add(if (fault == .finish) 0 else at);
            try cuda.launch.launch(self.f.finish, .{ .grid = .{ .x = @intCast(n * nv) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        var a: cuda.Args = .{};
        for (self.ins) |ptr| a.add(ptr);
        a.add(eps);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base);
        a.add(self.base + self.lens[0]);
        a.add(self.base + self.lens[0] + self.lens[1]);
        a.add(@as(c_int, nk));
        a.add(@as(c_int, nv));
        a.add(@as(c_int, self.cfg.gate));
        a.add(@as(c_int, self.cfg.flags));
        try cuda.launch.launch(self.f.prompt, .{ .grid = .{ .x = nv }, .block = .{ .x = 1024 } }, self.rig.s, &a);
        return self.rig.bytes(self.base, self.count());
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        const at = std.mem.indexOfDiff(u8, got, want) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from qwen4_gdn_prompt from byte {d}", .{at});
    }

    pub fn count(self: *Case) usize {
        return self.lens[0] + self.lens[1] + self.lens[2];
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

/// sm_121 only, as in serving: other devices register nothing.
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    fns: Fns,
    cases: [configs.len]Case = undefined,

    pub fn create(gpu: check_.Gpu, s: cuda.Stream, image: []const u8, kernels: *std.ArrayList(g.Kernel)) !?*Set {
        if (try gpu.ctx.capability() != 121) return null;
        const a = gpu.gpa;
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, image);
        errdefer self.mod.unload();
        self.fns = .{
            .prompt = try self.mod.function("qwen4_gdn_prompt"),
            .prepare = try self.mod.function("qwen4_gdn_prepare"),
            .recur = try self.mod.function("qwen4_gdn_recur"),
            .finish = try self.mod.function("qwen4_gdn_finish"),
        };
        try kernels.ensureUnusedCapacity(a, configs.len);
        for (configs, &self.cases) |cfg, *x| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = &self.fns, .cfg = cfg };
            kernels.appendAssumeCapacity(x.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Set) void {
        for (&self.cases) |*x| x.rig.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
