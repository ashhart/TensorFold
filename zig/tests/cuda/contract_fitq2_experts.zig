//! FITQ 2.0 routed experts under the contract on CUDA: grouped products, output steps, and prompts against decode.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_fitq2_ref.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const ex = cuda.exl3_experts;
const tiles = cuda.exl3.fitq2_tiles;

const Step = @import("contract_fitq2_step.zig").Step;
const experts = ref.experts;
const slots = ref.slots;
const held = ref.held;
const picks = ref.picks;
const Side = ref.Side;
const sh = ref.sh;

fn noSums(_: c.Shape) usize {
    return 0;
}

/// One projection of every expert as Experts.run launches it: gate with up (n split), or down (k split).
pub const Grouped = struct {
    rig: rig_.Rig,
    mod: cuda.Module,
    halves: u32,
    side: Side,
    fault: enum { none, unpaired, short } = .none,
    shape: c.Shape = undefined,
    sk: usize = 1,
    used: usize = 0,
    pick: []i32 = &.{},
    x: []u16 = &.{}, // fp16 [mats][pairs][k]
    mats: [2][experts]ref.Matrix = @splat(@splat(.{})),
    in: [9]u64 = undefined,
    out: u64 = 0,

    const vt = g.hooks(Grouped);
    const gate_served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(17, 384, 256) };
    const down_served = [_]c.Shape{ sh(3, 512, 256), sh(1, 2048, 1024), sh(17, 256, 384) };

    fn depth(s: c.Shape) usize {
        return s.k / 16 + 16 + 4;
    }

    pub fn kernel(self: *Grouped) g.Kernel {
        const name = switch (self.fault) {
            .unpaired => "control: FITQ 2.0 expert tiles left in their stored word order",
            .short => "control: FITQ 2.0 expert width table a block short",
            .none => if (self.side == .down) (if (self.halves == ref.fitq + 5) "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_5 (down)" else "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_8 (down)") else if (self.halves == ref.fitq + 4) "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_4 (gate and up)" else "cuda FITQ 2.0 experts tf_exl3_grouped_fitq_8 (gate and up)",
        };
        return .{ .spec = .{ .name = name, .accum = .f32, .depth = depth, .out = .f32, .tiles = .{ .{ .size = 16 }, .{}, .{} }, .served = if (self.side == .down) &down_served else &gate_served }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }

    fn count_(self: *const Grouped) usize {
        return if (self.side == .gate_up) 2 else 1;
    }

    fn drop(self: *Grouped) void {
        const a = self.rig.gpu.gpa;
        for (&self.mats) |*side| for (side) |*m| m.deinit(a);
        a.free(self.pick);
        a.free(self.x);
        self.pick = &.{};
        self.x = &.{};
    }

    pub fn deinit(self: *Grouped) void {
        self.drop();
        self.rig.deinit();
    }

    /// stress: rows of multiples of 256, whose products with half steps sum exactly in fp32 and overflow fp16.
    pub fn prepare(self: *Grouped, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n % 128 != 0 or s.k % 128 != 0 or (self.side == .gate_up and s.k % 256 != 0)) return false;
        const a = self.rig.gpu.gpa;
        self.drop();
        self.rig.reset();
        self.shape = s;
        self.sk = try ex.plan(s.k, s.n, self.side == .gate_up);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pairs = s.rows * slots;
        self.pick = try a.alloc(i32, pairs);
        picks(rng, self.pick);
        self.x = try a.alloc(u16, self.count_() * pairs * s.k);
        for (self.x) |*v| v.* = if (fill == .stress) ref.bitsOf(@floatFromInt(256 * (1 + rng.uintLessThan(u32, 32)))) else ref.bitsOf(rng.float(f32) * 4 - 2);
        if (fill == .nonfinite and pairs > 3) {
            self.x[s.k + 3] = 0x7e00;
            self.x[2 * s.k + 5] = 0x7c00;
            self.x[3 * s.k - 1] = 0xfc00;
        }
        const blocks = (if (self.side == .down) s.k else s.n) / 128;
        var tp: [2][experts]u64 = undefined;
        for (0..self.count_()) |m| for (0..experts) |e| {
            const own = 128 * if (m == 1) ref.heldUp(blocks, e) else held(blocks, e);
            self.mats[m][e] = try ref.Matrix.random(a, rng, self.halves, if (self.side == .down) own else s.k, if (self.side == .down) s.n else own, self.fault != .unpaired);
            tp[m][e] = try self.rig.input(std.mem.sliceAsBytes(self.mats[m][e].words));
        };
        var table: [2][experts]i32 = undefined;
        const side: tiles.Side = .{ .halves = self.halves, .blocks = blocks, .across = (if (self.side == .down) s.n else s.k) / 128 };
        for (0..self.count_()) |m| for (0..experts) |e| {
            const share = if (m == 1) ref.heldUp(blocks, e) else held(blocks, e);
            table[m][e] = try side.entry(tp[m][e], self.mats[m][e].words.len * 4, share);
            if (self.fault == .short and share > 1) table[m][e] -= 256;
        };
        if (self.count_() == 1) table[1] = table[0];
        var ids: [experts]i32 = undefined;
        const members = try a.alloc(i32, experts * s.rows);
        defer a.free(members);
        @memset(members, -1);
        self.used = 0;
        for (0..experts) |e| {
            var m: usize = 0;
            for (self.pick, 0..) |pe, p| if (pe == e) {
                members[self.used * s.rows + m] = @intCast(p / slots * 32 + p % slots);
                m += 1;
            };
            if (m == 0) continue;
            ids[self.used] = @intCast(e);
            self.used += 1;
        }
        const x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const t0 = try self.rig.input(std.mem.sliceAsBytes(&tp[0]));
        const two = self.side == .gate_up;
        const w = try self.rig.input(std.mem.sliceAsBytes(&table[0]));
        const wu = try self.rig.input(std.mem.sliceAsBytes(&table[1]));
        self.in = .{ x, if (two) x + pairs * s.k * 2 else x, t0, if (two) try self.rig.input(std.mem.sliceAsBytes(&tp[1])) else t0, w, if (two) wu else w, try self.rig.input(std.mem.sliceAsBytes(ids[0..self.used])), try self.rig.input(std.mem.asBytes(&@as(i32, @intCast(self.used)))), try self.rig.input(std.mem.sliceAsBytes(members)) };
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    /// The columns an uneven expert does not hold stay as they were: zero here, as the reference has them.
    pub fn run(self: *Grouped) !void {
        const s = self.shape;
        try self.rig.zero(self.out, self.count() * 4);
        var args: cuda.Args = .{};
        for (self.in) |p| args.add(p);
        args.add(self.out);
        for ([_]usize{ s.k, s.n, s.rows * slots, self.sk, s.rows, slots, experts, self.count_(), 0, 0 }) |v| args.add(@as(i32, @intCast(v)));
        args.add(@as(i32, -1));
        const f = try self.mod.function(switch (self.halves - ref.fitq) {
            4 => "tf_exl3_grouped_fitq_4",
            5 => "tf_exl3_grouped_fitq_5",
            else => "tf_exl3_grouped_fitq_8",
        });
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.used), .y = @intCast(s.n / 128), .z = @intCast(self.count_() * self.sk * ((s.rows + 15) / 16)) }, .block = .{ .x = 128 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Grouped) usize {
        return self.count_() * self.sk * self.shape.rows * slots * self.shape.n;
    }

    fn outputs(self: *Grouped, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const pairs = s.rows * slots;
        const t = try a.alloc(f64, s.k / self.sk);
        defer a.free(t);
        for (0..self.count_()) |m| for (0..self.sk) |q| for (0..pairs) |p| {
            const w = &self.mats[m][@intCast(self.pick[p])];
            const n = if (self.side == .down) s.n else w.w.len / s.k;
            const per = w.w.len / n / self.sk;
            for (0..s.n) |j| {
                const o = ((m * self.sk + q) * pairs + p) * s.n + j;
                want[o] = 0;
                if (mag) |v| v[o] = 0;
                if (j >= n) continue;
                var abs: f64 = 0;
                var sum: f64 = 0;
                for (t[0..per], q * per..) |*v, i| {
                    v.* = ref.f16Of(self.x[(m * pairs + p) * s.k + i]) * w.w[i * n + j];
                    sum += v.*;
                    abs += @abs(v.*);
                }
                want[o] = if (acc) |ac| contract.rows.sumIn(ac, order, t[0..per]) else sum;
                if (mag) |v| v[o] = abs;
            }
        };
    }

    pub fn reference(self: *Grouped, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }
    pub fn simulate(self: *Grouped, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

/// A loader's uploads for Side.table, on the rig.
const Sink = struct {
    rig: *rig_.Rig,

    pub fn put(k: Sink, _: anytype, bytes: []const u8) !u64 {
        return k.rig.input(bytes);
    }
};

/// A whole layer's prompt kernels (rotation, gate with up, down) against its decode kernels, uneven shares and all.
pub const Prompt = struct {
    rig: rig_.Rig,
    e: *const ex.Experts,
    k: ex.prompt.Kernels,
    router: cuda.grouped.Router,
    swapped: bool = false, // the control: gate and up exchange their scales
    shape: c.Shape = undefined,
    l: ex.Layer = undefined,
    x: u64 = 0,
    pick: u64 = 0,
    decode: ex.Scratch = undefined,
    sc: ex.prompt.Scratch = undefined,
    plan: cuda.grouped.Plan = undefined,
    out: u64 = 0,
    msg: [120]u8 = undefined,

    const vt = g.hooks(Prompt);
    /// rows, the model's width, an expert's.
    const served = [_]c.Shape{ sh(4, 512, 256), sh(1, 256, 128), sh(17, 512, 384), sh(70, 256, 256) };

    pub fn kernel(self: *Prompt) g.Kernel {
        return .{ .spec = .{
            .name = if (self.swapped) "control: FITQ 2.0 prompt experts with gate and up's scales exchanged" else "cuda FITQ 2.0 prompt experts tf_exl3_prompt_rotate_fitq / _gu_fitq / _down_fitq",
            .accum = .none,
            .depth = noSums,
            .out = .f32,
            .replaces = "tf_exl3_grouped_fitq_4 / _5 with tf_exl3_gateup_fitq and tf_exl3_down_fitq",
            .nan = .{ .stated = "the decode kernels' own bytes: a NaN and both infinities in x reach the outputs as theirs do" },
            .served = &served,
        }, .ctx = self, .vt = &vt, .control = if (self.swapped) .shapes else null };
    }

    pub fn deinit(self: *Prompt) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *Prompt, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const a = self.rig.gpu.gpa;
        self.rig.reset();
        self.shape = s;
        const dims = s.n;
        const width = s.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const h = ref.fitq;
        self.l = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = experts, .dims = dims, .width = width, .codebook = .mul1, .uniform_k2_gu = h + 4, .uniform_k2_d = h + 5, .shared_input = true };
        var checked: tiles.Tables = undefined;
        inline for (.{ "gate", "up", "down" }, .{ "svh_g", "svh_u", "svh_d" }, 0..) |tp, svh, i| { // the layer's own addresses stay 0
            const code = h + @as(u32, if (i == 2) 5 else 4);
            const n = if (i == 2) dims else width;
            const all = try a.alloc(f32, experts * n);
            defer a.free(all);
            ref.scales(rng, all);
            for (all) |*v| v.* /= 4; // products of half steps up to 22.5, times a unit near 1/8: an activation near 1
            var shares: [experts]tiles.Share = undefined;
            for (&shares, 0..) |*t, e| {
                const blocks = if (i == 1) ref.heldUp(width / 128, e) else held(width / 128, e);
                const own = 128 * blocks;
                var m = try ref.Matrix.random(a, rng, code, if (i == 2) own else dims, if (i == 2) dims else own, true);
                defer m.deinit(a);
                t.* = .{ .ptr = try self.rig.input(std.mem.sliceAsBytes(m.words)), .bytes = m.words.len * 4, .held = blocks };
                if (i < 2) @memset(all[e * n + own .. (e + 1) * n], 0); // past its share an expert's scales are zero
            }
            const side: tiles.Side = .{ .halves = code, .blocks = width / 128, .across = dims / 128 };
            const r = ref.record(code, if (i == 2) width else dims, if (i == 2) dims else 2 * width);
            @field(checked, tp) = try side.table(a, &@as([experts]@TypeOf(&r), @splat(&r)), &shares, Sink{ .rig = &self.rig });
            @field(self.l, svh) = try self.rig.input(std.mem.sliceAsBytes(all));
        }
        self.l.fitq = checked;
        const suh = try a.alloc(u16, experts * @max(dims, width));
        defer a.free(suh);
        ref.signs(rng, suh);
        for (1..experts) |e| @memcpy(suh[e * dims ..][0..dims], suh[0..dims]); // one rotation for every gate and up
        self.l.suh_g = try self.rig.input(std.mem.sliceAsBytes(suh[0 .. experts * dims]));
        self.l.suh_u = self.l.suh_g;
        ref.signs(rng, suh);
        self.l.suh_d = try self.rig.input(std.mem.sliceAsBytes(suh[0 .. experts * width]));
        const x = try a.alloc(u16, s.rows * dims);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
        if (fill == .nonfinite and s.rows > 2) {
            x[dims + 3] = 0x7fc0;
            x[2 * dims + 5] = 0x7f80;
            x[2 * dims + 200] = 0xff80;
        }
        const pairs = s.rows * slots;
        const pick = try a.alloc(i32, pairs);
        defer a.free(pick);
        picks(rng, pick);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.pick = try self.rig.input(std.mem.sliceAsBytes(pick));
        self.decode = try ex.scratch(try self.rig.scratch(try ex.scratchBytes(self.l, s.rows, slots)), self.l, s.rows, slots);
        self.sc = try ex.prompt.scratch(try self.rig.scratch(try ex.prompt.bytes(self.l, s.rows, slots)), self.l, s.rows, slots);
        self.plan = .{
            .members = try self.rig.scratch(pairs * 4),
            .items = try self.rig.scratch(cuda.grouped.maxItems(pairs, experts, ex.prompt.mul1_tile) * 12),
            .counts = try self.rig.scratch(8),
            .rank = try self.rig.scratch(4),
            .hist = try self.rig.scratch(4),
        };
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    pub fn run(self: *Prompt) !void {
        var l = self.l;
        if (self.swapped) std.mem.swap(u64, &l.svh_g, &l.svh_u);
        const xd: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.sc.xd, .len = self.shape.rows * slots * self.l.width * 2 };
        try xd.fill8(0xff, self.rig.s.handle); // a NaN wherever no launch writes
        try self.k.run(self.e, self.router, self.rig.s, l, self.x, l.dims, self.pick, self.shape.rows, self.sc, self.plan, self.out, null);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Prompt) ![]const u8 {
        const z: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.decode.xd, .len = self.decode.y - self.decode.xd };
        try z.fill8(0xff, self.rig.s.handle); // xd and z: a NaN wherever no launch writes
        try self.e.runSlots(self.rig.s, self.l, self.x, self.l.dims, .bf16, self.pick, self.shape.rows, self.decode);
        return self.rig.bytes(self.decode.y, self.count() * 4);
    }

    /// Activations at `at` past each expert's share: zeros, whatever the memory held before.
    fn past(self: *Prompt, at: u64, whose: []const u8) !?[]const u8 {
        const w = self.l.width;
        const pairs = self.shape.rows * slots;
        const pick = try self.rig.gpu.gpa.dupe(u8, try self.rig.bytes(self.pick, pairs * 4));
        defer self.rig.gpu.gpa.free(pick);
        const xd = try self.rig.bytes(at, pairs * w * 2);
        for (0..pairs) |p| {
            const e: usize = std.mem.readInt(u32, pick[p * 4 ..][0..4], .little);
            for (128 * ref.heldBoth(w / 128, e)..w) |j| if (c.read(.f16, xd, p * w + j) != 0) return try std.fmt.bufPrint(&self.msg, "{s} pair {d}: activation {d} is past its expert's share and not zero", .{ whose, p, j });
        }
        return null;
    }

    pub fn check(self: *Prompt, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from decode's", .{ at, got.len });
        if (try self.past(self.decode.xd, "decode")) |why| return why;
        if (try self.past(self.sc.xd, "prompt")) |why| return why;
        for (0..self.count()) |i| if (!std.math.isFinite(c.read(.f32, got, i))) return null;
        return "no output is non-finite: the planted values prove nothing";
    }

    pub fn count(self: *Prompt) usize {
        return self.shape.rows * slots * self.shape.n;
    }

    pub fn reference(_: *Prompt, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    e: ex.Experts,
    routes: cuda.Module,
    grouped: [6]Grouped,
    steps: [5]Step,
    prompts: [2]Prompt,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.e = try ex.Experts.load(gpu.d);
        errdefer self.e.unload();
        self.routes = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.routes.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const mod = self.e.mod;
        const h = ref.fitq;
        self.grouped = .{
            .{ .rig = rig, .mod = mod, .halves = h + 4, .side = .gate_up },
            .{ .rig = rig, .mod = mod, .halves = h + 5, .side = .down },
            .{ .rig = rig, .mod = mod, .halves = h + 8, .side = .gate_up },
            .{ .rig = rig, .mod = mod, .halves = h + 8, .side = .down },
            .{ .rig = rig, .mod = mod, .halves = h + 5, .side = .down, .fault = .unpaired },
            .{ .rig = rig, .mod = mod, .halves = h + 4, .side = .gate_up, .fault = .short },
        };
        for (&self.steps, 0..) |*k, i| k.* = .{ .rig = rig, .mod = mod, .side = if (i % 2 == 0) .gate_up else .down, .fault = if (i == 4) .full else if (i >= 2) .unsigned else .none };
        const router = try cuda.grouped.Router.resolve(self.routes);
        for (&self.prompts, 0..) |*k, i| k.* = .{ .rig = rig, .e = &self.e, .k = try ex.prompt.Kernels.resolve(mod), .router = router, .swapped = i == 1 };
        for (&self.grouped) |*k| try kernels.append(a, k.kernel());
        for (&self.steps) |*k| try kernels.append(a, k.kernel());
        for (&self.prompts) |*k| try kernels.append(a, k.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.grouped) |*k| k.deinit();
        for (&self.steps) |*k| k.deinit();
        for (&self.prompts) |*k| k.deinit();
        self.routes.unload();
        self.e.unload();
        self.a.destroy(self);
    }
};
