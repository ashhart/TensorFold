//! Actual GLM down dispatch: a hot expert with a 64-pair plan, compared to its unchanged waves path; gate 4's sums.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const sums = @import("contract_glm_wide_sums.zig");
const c = core.contract.spec;
const g = core.contract.gates;
pub fn spec() c.Spec {
    return sums.spec("cuda GLM wide expert fact down", &sums.served);
}
pub const Partial = struct {
    rig: rig_.Rig,
    ks: *glm.experts.Kernels,
    shape: c.Shape = undefined,
    plan: glm.experts.Plan = undefined,
    layer: cuda.experts.Layer = undefined,
    x: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    nonfinite: bool = false,
    corrupt: bool = false,
    reversed: bool = false, // the sums control: its simulation folds tile 0's partials last first
    host: ?struct { x: []u16, codes: []u8, scales: []u8, global: f32, pairs: usize } = null,
    pub fn kernel(self: *Partial) g.Kernel {
        var s = spec();
        if (self.nonfinite) s.name = "cuda GLM wide expert fact down nonfinite";
        if (self.corrupt) s.name = "control: GLM wide expert output byte changed";
        if (self.reversed) s.name = "control: GLM wide expert sums with tile 0's partials folded last first";
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.corrupt) .shapes else if (self.reversed) .sums else null };
    }
    const vt = g.hooks(Partial);
    pub fn deinit(self: *Partial) void {
        self.free();
        self.rig.deinit();
    }
    fn free(self: *Partial) void {
        const h = self.host orelse return;
        const a = self.rig.gpu.gpa;
        a.free(h.x);
        a.free(h.codes);
        a.free(h.scales);
        self.host = null;
    }
    /// f32 outputs, every slot of every row: a pair the plan leaves out stays as the poison (NaN).
    pub fn count(self: *Partial) usize {
        return self.shape.rows * 2 * self.shape.n;
    }
    pub fn prepare(self: *Partial, asked: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (asked.rows < 1 or asked.rows > 64 or asked.n != 4096 or (asked.k != 512 and asked.k != 1024)) return false;
        self.free();
        self.rig.reset();
        var shape = asked;
        // gate 4 asks at most 4 rows: run the wide tile's fewest, every slot routed so every output is a sum
        if (fill == .stress) shape.rows = sums.stressRows(asked.rows);
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        const k = shape.k;
        // the host copies are owned by `host` from the start, so free() is their one release
        self.host = .{ .x = &.{}, .codes = &.{}, .scales = &.{}, .global = 0, .pairs = 0 };
        const h = &self.host.?;
        h.x = try a.alloc(u16, shape.rows * 2 * k);
        h.codes = try a.alloc(u8, n * k / 2);
        h.scales = try a.alloc(u8, n * k / 16);
        const x = h.x;
        const codes = h.codes;
        const scales = h.scales;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var global: f32 = 0.125;
        if (fill == .stress) {
            sums.stress(x, codes, scales, n, k, rng);
            global = 1;
        } else {
            for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            rng.bytes(codes);
            @memset(scales, 0x20);
        }
        if ((self.nonfinite and fill != .stress) or fill == .nonfinite) for (0..shape.rows) |row| for ([_]u16{ 0x7fc1, 0xffc2, 0x7f80, 0xff80 }, 0..) |bits, i| {
            x[row * 2 * k + 31 + i * 32] = bits;
        };
        const pairs = if (fill == .stress) 2 * shape.rows else shape.rows;
        h.global = global;
        h.pairs = pairs;
        const words = try a.alloc(u32, cuda.experts.Nvfp4Experts.bytes(1, n, k, 1) / 4);
        defer a.free(words);
        cuda.experts.Nvfp4Experts.packOne(words, codes, scales, n, k);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.layer = .{ .format = .nvfp4, .up = 0, .down = try self.rig.input(std.mem.sliceAsBytes(words)), .down_scale = try self.rig.input(std.mem.asBytes(&global)), .dims = n, .width = k, .experts = 1 };
        const items = [_]i32{ 0, 0, @intCast(pairs) };
        const counts = [_]i32{1};
        const members = try a.alloc(i32, pairs);
        defer a.free(members);
        // a stress call routes both slots of a row; the others leave odd slots out, the untouched ones the rule names
        for (members, 0..) |*v, i| v.* = @intCast(if (fill == .stress) i else i * 2);
        self.plan = .{ .route = .{ .items = try self.rig.input(std.mem.asBytes(&items)), .counts = try self.rig.input(std.mem.asBytes(&counts)), .members = try self.rig.input(std.mem.sliceAsBytes(members)), .rank = 0, .hist = 0 }, .slots = 2, .experts = 2, .prompt = false, .fact = true };
        self.out = try self.rig.output(self.count() * 4);
        self.base = try self.rig.scratch(self.count() * 4);
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.count() * 4 };
        try b.fill8(0xff, self.rig.s.handle);
        return true;
    }
    fn launch(self: *Partial, wide: bool) !void {
        var ks = self.ks.*;
        ks.wide_tile = wide;
        try glm.experts.run(&ks, self.rig.s, .down_f32, self.layer, self.plan, self.x, self.shape.k, self.shape.rows, if (wide) self.out else self.base, 1);
        try self.rig.s.synchronize();
    }
    pub fn run(self: *Partial) !void {
        try self.launch(true);
        if (self.corrupt) {
            const bytes = try self.rig.outputBytes();
            var byte = [_]u8{bytes[0] ^ 1};
            const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.out, .len = self.count() * 4 };
            try b.upload(0, &byte);
        }
    }
    pub fn replaced(self: *Partial) ![]const u8 {
        try self.launch(false);
        return self.rig.bytes(self.base, self.count() * 4);
    }
    fn fold(self: *const Partial) sums.Fold {
        const h = self.host.?;
        return .{ .x = h.x, .codes = h.codes, .scales = h.scales, .global = h.global, .n = self.shape.n, .k = self.shape.k, .pairs = h.pairs, .reversed = if (self.reversed) 0 else null };
    }
    /// Gate 4 alone reads these, on a stress call: every slot routed, so every output is a fold of k products.
    pub fn reference(self: *Partial, want: []f64, mag: []f64) !void {
        self.fold().reference(want, mag);
    }
    pub fn simulate(self: *Partial, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.fold().simulate(acc, order, out);
    }
    pub fn check(self: *Partial, _: g.Gate) !?[]const u8 {
        const got = try self.rig.gpu.gpa.dupe(u8, try self.rig.outputBytes());
        defer self.rig.gpu.gpa.free(got);
        return if (std.mem.eql(u8, got, try self.replaced())) null else "GLM wide expert output differs from original waves";
    }
};
pub const Suite = struct {
    ks: glm.experts.Kernels,
    cells: [4]Partial,
    pub fn create(gpu: @import("check.zig").Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Suite {
        const a = gpu.gpa;
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        self.ks = .{ .nvfp4 = try cuda.experts.Nvfp4Experts.load(gpu.d, @intCast(try gpu.ctx.attribute(.multiprocessor_count))), .b32 = null, .router = undefined };
        errdefer self.ks.nvfp4.unload();
        for (&self.cells, 0..) |*p, i| {
            p.* = .{ .rig = .{ .gpu = gpu, .s = s }, .ks = &self.ks, .nonfinite = i == 1, .corrupt = i == 2, .reversed = i == 3 };
            try kernels.append(a, p.kernel());
        }
        return self;
    }
    pub fn destroy(self: *Suite) void {
        const a = self.cells[0].rig.gpu.gpa;
        for (&self.cells) |*p| p.deinit();
        self.ks.nvfp4.unload();
        a.destroy(self);
    }
};
