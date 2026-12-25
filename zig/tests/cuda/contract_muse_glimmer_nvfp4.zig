//! Muse Glimmer 1.5 NVFP4 embedding lookup under the kernel contract, with its planted scale2-drop control.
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

pub const Set = struct {
    mod: ?cuda.Module = null,
    cases: [2]Case = undefined,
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
        self.used = 2;
        for (&self.cases) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.used]) |*x| x.deinit();
        if (self.mod) |*m| m.unload();
    }
};
