//! Muse Glimmer 1.5 NVFP4 under the kernel contract: embedding and draft-tree KV rows, each with a planted control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const values = core.contract.quant.doubles;

const vocab = 64;
fn depth(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{
    .{ .rows = 1, .n = 6656, .k = 1 },
    .{ .rows = 16, .n = 6656, .k = 1 },
    .{ .rows = 64, .n = 6656, .k = 1 },
};

pub const Case = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool,
    name: []const u8,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    ids: []i32 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    scale2: f32 = 0.375,
    dev: [4]u64 = undefined,

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depth,
                .ops = 2,
                .out = .bf16,
                .tiles = .{ .{}, .{ .size = 4096, .step = 16, .min = 16 }, .{} },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 16 != 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        const d = shape.n;
        const ng = d / 16;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.ids = try a.alloc(i32, shape.rows);
        for (self.ids, 0..) |*v, i| v.* = @intCast(if (i == 0) vocab - 1 else rng.uintLessThan(usize, vocab));
        self.codes = try a.alloc(u8, vocab * d / 2);
        rng.bytes(self.codes);
        self.scales = try a.alloc(u8, vocab * ng);
        for (self.scales) |*s| {
            var b = rng.int(u8) & 0x7F;
            if (b == 0x7F) b = 0x7E;
            s.* = b;
        }
        self.scale2 = if (fill == .stress) 0x1p120 else 0.375;
        if (fill == .nonfinite) {
            const t0: usize = @intCast(self.ids[0]);
            self.scales[t0 * ng] = 0x7F; // E4M3FN NaN
            if (shape.rows > 1) {
                const t1: usize = @intCast(self.ids[1]);
                self.scales[t1 * ng] = 0xFF; // negative E4M3FN NaN
            }
        }
        self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        self.dev[1] = try self.rig.input(self.codes);
        self.dev[2] = try self.rig.input(self.scales);
        self.dev[3] = try self.rig.output(shape.rows * d * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        const ng = self.shape.n / 16;
        var a: cuda.Args = .{};
        for ([_]u64{ self.dev[0], self.dev[1], self.dev[2] }) |v| a.add(v);
        a.add(self.scale2);
        a.add(self.dev[3]);
        a.add(@as(c_int, @intCast(self.shape.n)));
        try cuda.launch.launch(self.fn_k, .{
            .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((ng + 255) / 256), .z = 1 },
            .block = .{ .x = 256 },
        }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const d = self.shape.n;
        const ng = d / 16;
        const s2: f64 = self.scale2;
        for (0..self.shape.rows) |r| {
            const tok: usize = @intCast(self.ids[r]);
            for (0..ng) |gr| {
                const sc = values.e4m3[self.scales[tok * ng + gr]] * s2;
                const cbase = (tok * ng + gr) * 8;
                for (0..8) |bi| {
                    const byte = self.codes[cbase + bi];
                    const lo = values.e2m1[byte & 0xF] * sc;
                    const hi = values.e2m1[byte >> 4] * sc;
                    const o = r * d + gr * 16 + bi * 2;
                    want[o] = lo;
                    mag[o] = @abs(lo);
                    want[o + 1] = hi;
                    mag[o + 1] = @abs(hi);
                }
            }
        }
    }
};

/// One cache tf_mg_kv_rows_write stores a round's rows in: a sliding layer's ring or a full layer's context.
const Cache = struct { slots: usize, ring_window: i32, base: i64 };
const ring_slots = 2048 + 1024; // the window beside one prompt chunk
const caches = [_]Cache{
    .{ .slots = ring_slots, .ring_window = 2048, .base = 100 },
    .{ .slots = ring_slots, .ring_window = 2048, .base = ring_slots - 5 }, // a tree's sixth row wraps
    .{ .slots = ring_slots, .ring_window = 2048, .base = 3 * ring_slots }, // whole laps in
    .{ .slots = 4096, .ring_window = 0, .base = 2000 },
    .{ .slots = 4096, .ring_window = 0, .base = 4096 - 5 }, // a tree's sixth row is past the context
    .{ .slots = 4096, .ring_window = 0, .base = 4096 },
    .{ .slots = ring_slots, .ring_window = 2048, .base = -1 },
    .{ .slots = 4096, .ring_window = 0, .base = -1 },
};
const kv_served = [_]c.Shape{ .{ .rows = 1, .n = 256, .k = 1 }, .{ .rows = 16, .n = 256, .k = 1 } };

/// tf_mg_kv_rows_write over every cache above: rows copied bit for bit, every other slot left as it was.
pub const KvRows = struct {
    rig: rig_.Rig,
    fn_k: cuda.Function,
    control: bool,
    name: []const u8,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    want: []u8 = &.{},
    rows: [2]u64 = undefined,
    bases: u64 = 0,
    out: [caches.len][2]u64 = undefined,

    const vt = g.hooks(KvRows);

    pub fn kernel(self: *KvRows) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .nan = .{ .stated = "every bit, NaN payloads included, lands at its slot and no other slot changes" },
                .tiles = .{ .{ .size = 16 }, .{}, .{} },
                .served = &kv_served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn deinit(self: *KvRows) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn count(self: *const KvRows) usize {
        return self.want.len;
    }

    pub fn prepare(self: *KvRows, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        var kv: [2][]u16 = undefined;
        for (&kv, &self.rows) |*x, *dev| {
            x.* = try a.alloc(u16, shape.rows * shape.n);
            for (x.*) |*v| v.* = prng.random().int(u16);
            if (fill == .nonfinite) for (x.*, 0..) |*v, i| {
                if (i % 5 == 0) v.* = ([_]u16{ 0x7fc1, 0xffa5, 0x7f80, 0xff80 })[i / 5 % 4];
            };
            dev.* = try self.rig.input(std.mem.sliceAsBytes(x.*));
        }
        var bases: [caches.len]i64 = undefined;
        for (&bases, caches) |*b, cache| b.* = cache.base;
        self.bases = try self.rig.input(std.mem.sliceAsBytes(&bases));
        const row_bytes = shape.n * 2;
        var total: usize = 0;
        for (caches) |cache| total += 2 * cache.slots * row_bytes;
        self.want = try a.alloc(u8, total);
        @memset(self.want, 0xff); // the rig's untouched output
        var at: usize = 0;
        for (caches, &self.out) |cache, *outs| for (kv, outs) |x, *dev| {
            dev.* = try self.rig.output(cache.slots * row_bytes);
            const rows = std.mem.sliceAsBytes(x);
            for (0..shape.rows) |r| {
                const slot = slotOf(cache, r) orelse continue;
                @memcpy(self.want[at + slot * row_bytes ..][0..row_bytes], rows[r * row_bytes ..][0..row_bytes]);
            }
            at += cache.slots * row_bytes;
        };
        return true;
    }

    fn slotOf(cache: Cache, row: usize) ?usize {
        if (cache.base < 0) return null;
        const pos = @as(usize, @intCast(cache.base)) + row;
        if (cache.ring_window > 0) return pos % cache.slots;
        return if (pos < cache.slots) pos else null;
    }

    pub fn run(self: *KvRows) !void {
        for (caches, self.out, 0..) |cache, outs, i| {
            var a: cuda.Args = .{};
            for ([_]u64{ self.rows[0], self.rows[1], outs[0], outs[1], self.bases + i * @sizeOf(i64) }) |v| a.add(v);
            a.add(@as(i64, @intCast(cache.slots)));
            a.add(cache.ring_window);
            a.add(@as(c_int, @intCast(self.shape.n)));
            try cuda.launch.launch(self.fn_k, .{ .grid = .{ .x = @intCast(self.shape.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *KvRows, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *KvRows, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, self.want, try self.rig.outputBytes())) return "a row is not at its slot, or another slot changed";
        if (!try self.rig.intact()) return "a row landed outside its cache";
        return null;
    }
};

pub const Set = struct {
    mod: ?cuda.Module = null,
    cases: [2]Case = undefined,
    kv_rows: [2]KvRows = undefined,
    used: usize = 0,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, ctl_mod: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !void {
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.muse_glimmer_nvfp4);
        self.cases[0] = .{
            .rig = .{ .gpu = gpu, .s = s },
            .fn_k = try self.mod.?.function("tf_mg_embed_nvfp4"),
            .control = false,
            .name = "cuda muse_glimmer_nvfp4 tf_mg_embed_nvfp4",
        };
        self.cases[1] = .{
            .rig = .{ .gpu = gpu, .s = s },
            .fn_k = try ctl_mod.function("tf_ctl_mg_embed_nvfp4"),
            .control = true,
            .name = "control: muse_glimmer_nvfp4 tf_mg_embed_nvfp4 without scale2",
        };
        self.kv_rows[0] = .{
            .rig = .{ .gpu = gpu, .s = s },
            .fn_k = try self.mod.?.function("tf_mg_kv_rows_write"),
            .control = false,
            .name = "cuda muse_glimmer_nvfp4 tf_mg_kv_rows_write",
        };
        self.kv_rows[1] = .{
            .rig = .{ .gpu = gpu, .s = s },
            .fn_k = try ctl_mod.function("tf_ctl_mg_kv_rows_write"),
            .control = true,
            .name = "control: muse_glimmer_nvfp4 tf_mg_kv_rows_write without the ring's modulo",
        };
        self.used = 2;
        for (&self.cases) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.kv_rows) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.used]) |*x| x.deinit();
        for (self.kv_rows[0..self.used]) |*x| x.deinit();
        if (self.mod) |*m| m.unload();
    }
};
