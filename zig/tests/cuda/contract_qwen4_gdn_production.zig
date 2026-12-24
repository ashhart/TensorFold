//! qwen4_gdn's final-state strips across many strips on sm_121: out, sums and state bit-equal to qwen4_gdn_prompt.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const rig_ = @import("contract_rig.zig");
const check_ = @import("check.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Range = core.weight_only.Range;
const Gdn = family.cuda_gdn.Kernels(cuda);
const Wide = family.cuda_gdn_wide;

const nk = 16;
const nv = 32;
const d = 128;
const y_n = nv * d;
const x_n = y_n / 32;
const state_n = y_n * d;
const conv_n = 2 * nk * d + y_n;
const pitch = conv_n + y_n + 2 * nv;
const strip = Wide.strip;
const max_rows = 8192;
const eps: f32 = 1e-6;

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Inside one strip, across two and eight strips, and a short last strip at the top.
const served = [_]c.Shape{
    .{ .rows = 8, .n = y_n, .k = d },
    .{ .rows = 16, .n = y_n, .k = d },
    .{ .rows = 128, .n = y_n, .k = d },
    .{ .rows = 2048, .n = y_n, .k = d },
    .{ .rows = max_rows - 1, .n = y_n, .k = d },
    .{ .rows = max_rows, .n = y_n, .k = d },
};

/// The kernel a case names, and with `fault` the fault planted in its stage.
pub const Stage = enum { prepare, recur, recur_fast, finish };

const Config = struct { stage: Stage, flags: u4, gate: family.cuda_gdn.Gate, fault: bool = false };
/// Each recurrence over the four production weight masks under both gates, then one control a stage.
const configs = [_]Config{
    .{ .stage = .recur_fast, .flags = 11, .gate = .silu },
    .{ .stage = .recur_fast, .flags = 3, .gate = .sigmoid },
    .{ .stage = .recur_fast, .flags = 7, .gate = .silu },
    .{ .stage = .recur_fast, .flags = 15, .gate = .sigmoid },
    .{ .stage = .recur, .flags = 15, .gate = .silu },
    .{ .stage = .recur, .flags = 7, .gate = .sigmoid },
    .{ .stage = .recur, .flags = 3, .gate = .silu },
    .{ .stage = .recur, .flags = 11, .gate = .sigmoid },
    .{ .stage = .prepare, .flags = 11, .gate = .silu, .fault = true },
    .{ .stage = .recur, .flags = 11, .gate = .silu, .fault = true },
    .{ .stage = .recur_fast, .flags = 11, .gate = .silu, .fault = true },
    .{ .stage = .finish, .flags = 11, .gate = .silu, .fault = true },
};

pub const Case = struct {
    rig: rig_.Rig,
    gdn: *const Gdn,
    prompt: cuda.Function,
    cfg: Config,
    rows: usize = 0,
    /// projection, history, conv weight, prior state, log A, dt bias, norm weight, out, group sums, final state
    at: [10]Range = undefined,
    tmp: Range = undefined,
    base: u64 = 0,
    label: [112]u8 = undefined,
    msg: [160]u8 = undefined,

    pub fn kernel(self: *Case) g.Kernel {
        const name = std.fmt.bufPrint(&self.label, "{s}qwen4_gdn qwen4_gdn_{t} strips flags {d} {t}{s}", .{
            if (self.cfg.fault) "control: " else "",
            self.cfg.stage,
            self.cfg.flags,
            self.cfg.gate,
            if (!self.cfg.fault) "" else switch (self.cfg.stage) {
                .prepare => " copies key head 1 over key head 0",
                .recur, .recur_fast => " restarts each strip from the prior state",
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
                .tiles = .{ .{ .size = strip, .step = 1, .min = 8 }, .{}, .{} },
                .served = &served,
            },
        };
    }

    const vt = g.hooks(Case);

    fn upload(self: *Case, comptime T: type, n: usize, r: std.Random, base: f32, amp: f32, plant: bool) !Range {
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
        return .{ .address = try self.rig.input(std.mem.sliceAsBytes(v)), .len = n * @sizeOf(T) };
    }

    fn params(self: *const Case) family.cuda_gdn.Params {
        return .{ .rows = self.rows, .keys = nk, .values = nv, .eps = eps, .gate = self.cfg.gate, .weight_flags = self.cfg.flags };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        if (shape.rows < 8 or shape.rows > max_rows or shape.n != y_n or shape.k != d) return false;
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x67646e77);
        const r = prng.random();
        const flags = self.cfg.flags;
        const odd = fill == .nonfinite;
        self.at[0] = try self.upload(u16, self.rows * pitch, r, 0, 1, odd);
        self.at[1] = try self.upload(u16, 3 * conv_n, r, 0, 1, false);
        self.at[2] = if (flags & 1 != 0) try self.upload(f32, 4 * conv_n, r, 0, 0.5, false) else try self.upload(u16, 4 * conv_n, r, 0, 0.5, false);
        self.at[3] = try self.upload(f32, state_n, r, 0, 0.125, odd);
        self.at[4] = try self.upload(f32, nv, r, -4, 3, false);
        self.at[5] = try self.upload(f32, nv, r, -1, 1, false);
        self.at[6] = if (flags & 2 != 0) try self.upload(f32, d, r, 1, 0.4, false) else try self.upload(u16, d, r, 1, 0.4, false);
        for ([_]usize{ self.rows * y_n * 2, self.rows * x_n * 4, state_n * 4 }, 7..) |len, i|
            self.at[i] = .{ .address = try self.rig.output(len), .len = len };
        const tmp_len = @min(self.rows, strip) * @as(usize, Wide.words) * 4;
        self.tmp = .{ .address = try self.rig.scratch(tmp_len), .len = tmp_len };
        self.base = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *Case) !void {
        const w = self.gdn.wide orelse return error.Qwen4GdnControls;
        if (!self.cfg.fault) {
            var k = w;
            if (self.cfg.stage == .recur) k.recur_fast = null;
            if (!try k.encode(self.rig.s, self.params(), self.at, self.tmp)) return error.Qwen4GdnWideRefused;
        } else try self.planted(w);
        try self.rig.s.synchronize();
    }

    /// The production strip loop with one fault planted in the named stage.
    fn planted(self: *Case, w: Wide.Kernels(cuda)) !void {
        const stage = self.cfg.stage;
        const flags: c_int = self.cfg.flags;
        const s = self.rig.s;
        var first: usize = 0;
        while (first < self.rows) : (first += strip) {
            const n: usize = @min(strip, self.rows - first);
            const rows: c_int = @intCast(n);
            const start: c_int = @intCast(first);
            const y = self.at[7].address + first * y_n * 2;
            var a: cuda.Args = .{};
            for ([_]usize{ 0, 1, 2, 4, 5 }) |i| a.add(@as(u64, self.at[i].address));
            a.add(@as(u64, self.tmp.address));
            a.add(rows);
            a.add(flags);
            a.add(start);
            const qkv_jobs = ((n + 7) / 8) * 64;
            try cuda.launch.launch(w.prepare, .{ .grid = .{ .x = @intCast((qkv_jobs + n + 3) / 4) }, .block = .{ .x = 128 } }, s, &a);
            if (stage == .prepare) {
                // Key head 1 over key head 0 in qk[16][n][2][128]: only value heads 0 and 1 read key head 0.
                const qk: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.tmp.address, .len = n * 2 * d * 4 * nk };
                const words = try self.rig.gpu.gpa.alloc(f32, 2 * n * 2 * d);
                defer self.rig.gpu.gpa.free(words);
                try s.synchronize();
                try qk.download(0, std.mem.sliceAsBytes(words));
                for (0..n) |r| @memcpy(words[r * 2 * d + d ..][0..d], words[(n + r) * 2 * d + d ..][0..d]);
                try qk.upload(0, std.mem.sliceAsBytes(words[0 .. n * 2 * d]));
            }
            a = .{};
            a.add(@as(u64, self.tmp.address));
            a.add(@as(u64, if (first == 0 or stage == .recur or stage == .recur_fast) self.at[3].address else self.at[9].address));
            a.add(@as(u64, self.at[9].address));
            a.add(@as(u64, y));
            a.add(rows);
            if (stage == .recur) {
                try cuda.launch.launch(w.recur, .{ .grid = .{ .x = 512 }, .block = .{ .x = 64 } }, s, &a);
            } else {
                const fast = w.recur_fast orelse return error.Qwen4GdnControls;
                try cuda.launch.launch(fast, .{ .grid = .{ .x = 1024 }, .block = .{ .x = 128 } }, s, &a);
            }
            a = .{};
            a.add(@as(u64, self.at[0].address));
            a.add(@as(u64, self.at[6].address));
            a.add(@as(u64, y));
            a.add(@as(u64, self.at[8].address + first * x_n * 4));
            a.add(eps);
            a.add(rows);
            a.add(@as(c_int, @backingInt(self.cfg.gate)));
            a.add(flags);
            a.add(if (stage == .finish) 0 else start);
            try cuda.launch.launch(w.finish, .{ .grid = .{ .x = @intCast(n * nv) }, .block = .{ .x = 128 } }, s, &a);
        }
    }

    pub fn replaced(self: *Case) ![]const u8 {
        var a: cuda.Args = .{};
        for (self.at[0..7]) |x| a.add(@as(u64, x.address));
        a.add(eps);
        a.add(@as(c_int, @intCast(self.rows)));
        a.add(self.base);
        a.add(self.base + self.at[7].len);
        a.add(self.base + self.at[7].len + self.at[8].len);
        a.add(@as(c_int, nk));
        a.add(@as(c_int, nv));
        a.add(@as(c_int, @backingInt(self.cfg.gate)));
        a.add(@as(c_int, self.cfg.flags));
        try cuda.launch.launch(self.prompt, .{ .grid = .{ .x = nv }, .block = .{ .x = 1024 } }, self.rig.s, &a);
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
        return self.at[7].len + self.at[8].len + self.at[9].len;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

/// sm_121 only: other devices register nothing.
pub const Set = struct {
    a: std.mem.Allocator,
    s: cuda.Stream,
    gdn: Gdn,
    mod: cuda.Module,
    cases: [configs.len]Case = undefined,

    pub fn create(gpu: check_.Gpu, s: cuda.Stream, prompt_image: []const u8, kernels: *std.ArrayList(g.Kernel)) !?*Set {
        if (try gpu.ctx.capability() != 121) return null;
        const a = gpu.gpa;
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.s = s;
        self.gdn = try Gdn.load(gpu.d, cuda.kernels.qwen4_gdn);
        errdefer self.gdn.close(s) catch {};
        const wide = self.gdn.wide orelse return error.Qwen4GdnControls;
        if (wide.recur_fast == null) return error.Qwen4GdnControls;
        self.mod = try cuda.Module.load(gpu.d, prompt_image);
        errdefer self.mod.unload();
        const prompt = try self.mod.function("qwen4_gdn_prompt");
        try kernels.ensureUnusedCapacity(a, configs.len);
        for (configs, &self.cases) |cfg, *x| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .gdn = &self.gdn, .prompt = prompt, .cfg = cfg };
            kernels.appendAssumeCapacity(x.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Set) void {
        for (&self.cases) |*x| x.rig.deinit();
        self.mod.unload();
        self.gdn.close(self.s) catch {};
        self.a.destroy(self);
    }
};
