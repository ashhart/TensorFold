//! Drama 3's routed FP8 experts (drama3_fp8.cu on fp8_experts_parts.cuh): the down, and the set its contract runs.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const modelopt = @import("contract_flashnext_modelopt.zig");
const routed = @import("contract_drama3_fp8_routed.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const ex = cuda.experts;
const grouped = cuda.grouped;

fn depth(s: c.Shape) usize {
    return s.k / 16 + s.k / 128 + 24;
}

/// drama3_fp8.cu's instances, [decode, prompt][gate-up, down]: the names drama3/cuda/kernels.zig resolves.
const symbols = [2][2][:0]const u8{
    .{
        "_ZN9tf_d3_fp817fp8_expert_kernelILi2ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
        "_ZN9tf_d3_fp817fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
    },
    .{
        "_ZN9tf_d3_fp824fp8_expert_prompt_kernelILi2ELi4ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
        "_ZN9tf_d3_fp824fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_PvifiS8_",
    },
};

const experts = 4; // routed experts in the fixture; every pair picks `target`, the rest hold NaN codes
const target = 2;

// The down (2,048 x 512) over pairs (tokens times eight picks): decode at 1 and 2 tokens, prompt from 3 tokens.
const decode_served = [_]c.Shape{ .{ .rows = 8, .n = 2048, .k = 512 }, .{ .rows = 16, .n = 2048, .k = 512 } };
const prompt_served = [_]c.Shape{ .{ .rows = 24, .n = 2048, .k = 512 }, .{ .rows = 1024, .n = 2048, .k = 512 } };

/// The fp32 down on FP8 rows, each row's 128-group scales (2^-2..2^2, exact in bf16) in xsc; controls run them 1.5x.
pub const Down = struct {
    rig: Rig,
    set: *const Set,
    prompt: bool,
    control: bool = false,
    d: ?Dense = null,
    w: u64 = 0,
    scale: u64 = 0,
    xsc: u64 = 0,
    plan: grouped.Plan = undefined,
    picks: u64 = 0,
    x: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Down);

    pub fn deinit(self: *Down) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Down) g.Kernel {
        const name = if (self.control)
            (if (self.prompt) "control: drama3_fp8 prompt down at 1.5x row scales" else "control: drama3_fp8 decode down at 1.5x row scales")
        else if (self.prompt)
            "cuda drama3_fp8 prompt down fp32 (FP8 rows, 128-group row scales)"
        else
            "cuda drama3_fp8 decode down fp32 (FP8 rows, 128-group row scales)";
        const rows: usize = if (self.prompt) ex.promptTile(.fp8g) else 16;
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            .ops = 1,
            .out = .f32,
            .tiles = .{ .{ .size = rows }, .{ .size = ex.Fp8Experts.cols, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = if (self.prompt) &prompt_served else &decode_served,
        } };
    }

    pub fn prepare(self: *Down, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const n = shape.n;
        const k = shape.k;
        if (shape.rows == 0 or n == 0 or k == 0 or n % 128 != 0 or k % 128 != 0) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 256);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xd3f8);
        const rng = prng.random();
        // the device's X holds the codes as filled; the reference's x is each value times its row's group scale
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const groups = k / 128;
        const xs = try a.alloc(f32, shape.rows * groups);
        defer a.free(xs);
        for (xs) |*s| s.* = if (fill == .stress) 1 else std.math.ldexp(@as(f32, 1), @as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
        for (d.x, 0..) |*v, i| v.* = c.toBf16(c.fromBf16(v.*) * xs[(i / k) * groups + (i % k) / 128]);
        if (self.control) for (xs) |*s| {
            s.* *= 1.5;
        };
        self.xsc = try self.rig.input(std.mem.sliceAsBytes(xs));
        // E4M3 codes [experts][n][k]: the target's values, every other expert's codes NaN so a misread goes red
        const codes = try a.alloc(u8, experts * n * k);
        defer a.free(codes);
        @memset(codes, 0x7f);
        const mine = codes[target * n * k ..][0 .. n * k];
        if (fill == .stress) {
            const vals = try a.alloc(f32, n * k);
            defer a.free(vals);
            modelopt.stress(rng, n, k, vals);
            for (mine, vals) |*code, v| code.* = try modelopt.codeOf(v);
        } else for (mine) |*code| {
            code.* = rng.int(u8);
            if (code.* & 0x7f == 0x7f) code.* ^= 1;
        }
        // f32 block scales [experts][1][n/128][k/128]: 1 for sums the stress inputs keep exact, else 2^-8 to 2^-5
        const blocks = (n / 128) * groups;
        const scales = try a.alloc(f32, experts * blocks);
        defer a.free(scales);
        for (scales) |*s| s.* = if (fill == .stress) 1 else std.math.ldexp(@as(f32, 1), -5 - @as(i32, @intCast(rng.uintLessThan(u32, 4))));
        for (d.w, 0..) |*w, i| w.* = core.quant.fp8.e4m3(mine[i]) * scales[target * blocks + (i / k / 128) * groups + (i % k) / 128];
        const packed_codes = try a.alloc(u32, experts * n * k / 4);
        defer a.free(packed_codes);
        for (0..experts) |e| ex.Fp8Experts.packOne(packed_codes[e * n * k / 4 ..][0 .. n * k / 4], codes[e * n * k ..][0 .. n * k], n, k);
        self.w = try self.rig.input(std.mem.sliceAsBytes(packed_codes));
        self.scale = try self.rig.input(std.mem.sliceAsBytes(scales));
        const picks = try a.alloc(i32, shape.rows);
        defer a.free(picks);
        @memset(picks, target);
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        const pairs = shape.rows;
        const wide = pairs > grouped.small;
        const sizes = [5]usize{ pairs * 4, grouped.maxItems(pairs, experts, 16) * 12, 8, (if (wide) pairs else 1) * 4, (if (wide) (pairs + 1023) / 1024 * experts else 1) * 4 };
        var bufs: [5]u64 = undefined;
        for (sizes, &bufs) |len, *b| b.* = try self.rig.scratch(len);
        self.plan = .{ .members = bufs[0], .items = bufs[1], .counts = bufs[2], .rank = bufs[3], .hist = bufs[4] };
        self.out = try self.rig.output(d.outputs() * 4);
        return true;
    }

    /// The router's plan, then the down over pair rows (no slots).
    pub fn run(self: *Down) !void {
        const s = self.d.?.shape;
        const tile: usize = if (self.prompt) ex.promptTile(.fp8g) else 16;
        try self.set.router.route(self.rig.s, self.picks, s.rows, experts, tile, self.plan);
        try self.set.launch(self.rig.s, .{ .up = false, .prompt = self.prompt, .x = self.x, .slots = 0, .xsc = self.xsc, .w = self.w, .scale = self.scale, .n = s.n, .k = s.k, .plan = self.plan, .items = grouped.maxItems(s.rows, experts, tile), .out = self.out });
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Down) usize {
        return self.d.?.outputs();
    }
    pub fn reference(self: *Down, want: []f64, mag: []f64) !void {
        try self.d.?.reference(want, mag);
    }
    pub fn simulate(self: *Down, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.d.?.simulate(acc, order, out);
    }
};

/// One expert launch: `n` outputs a pair over `k` inputs, from token rows (`slots` pairs each) or pair rows (0).
pub const Call = struct { up: bool, prompt: bool, x: u64, slots: usize, xsc: u64, w: u64, scale: u64, n: usize, k: usize, plan: grouped.Plan, items: usize, out: u64 };

/// The drama3_fp8 image's four kernels, their byte comparisons and their controls, appended to `list`.
pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    plan_mod: cuda.Module,
    router: grouped.Router = undefined,
    fns: [2][2]cuda.Function = undefined,
    resident: [2][2]usize = undefined,
    kernels: [4]Down = undefined,
    routed: [routed.entries.len]routed.Routed = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.drama3_fp8);
        errdefer mod.unload();
        var plan_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer plan_mod.unload();
        set.* = .{ .gpa = gpu.gpa, .mod = mod, .plan_mod = plan_mod };
        set.router = try grouped.Router.resolve(set.plan_mod);
        const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
        for (symbols, &set.fns, &set.resident) |names, *fns, *most| for (names, fns, most) |name, *f, *r| {
            f.* = try set.mod.function(name);
            r.* = @max(1, try f.occupancy(128, 0)) * sms;
        };
        const r: Rig = .{ .gpu = gpu, .s = s };
        set.kernels = .{
            .{ .rig = r, .set = set, .prompt = false },
            .{ .rig = r, .set = set, .prompt = true },
            .{ .rig = r, .set = set, .prompt = false, .control = true },
            .{ .rig = r, .set = set, .prompt = true, .control = true },
        };
        for (&set.routed, routed.entries) |*x, e| x.* = .{ .rig = r, .set = set, .entry = e };
        for (&set.kernels) |*x| try list.append(a, x.kernel());
        for (&set.routed) |*x| try list.append(a, x.kernel());
        return set;
    }

    /// A launch with the grid and arguments of drama3/cuda/kernels.zig's `experts`.
    pub fn launch(set: *const Set, s: cuda.Stream, call: Call) !void {
        const pi: usize = @intFromBool(call.prompt);
        const ei: usize = @intFromBool(!call.up);
        const nb = call.n / 32;
        const blocks = if (call.prompt) call.items * (nb / @as(usize, if (call.up) 2 else 4)) else (call.items * nb + 3) / 4;
        var a: cuda.Args = .{};
        a.add(call.x);
        a.add(@as(i32, @intCast(call.k)));
        a.add(@as(i32, @intCast(call.slots)));
        a.add(call.w);
        a.add(call.scale);
        a.add(@as(i32, @intCast(call.k / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ call.plan.items, call.plan.counts, call.plan.members, call.out }) |v| a.add(v);
        a.add(@as(i32, @intCast(call.n)));
        a.add(@as(f32, 0.0));
        a.add(@as(i32, -1));
        a.add(call.xsc);
        try cuda.launch.launch(set.fns[pi][ei], .{ .grid = .{ .x = @intCast(@min(blocks, set.resident[pi][ei])) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn deinit(set: *Set) void {
        for (&set.routed) |*x| x.deinit();
        for (&set.kernels) |*x| x.deinit();
        set.plan_mod.unload();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};

/// These kernels' gates 1-4 and their controls alone (tf-cuda-test drama3-fp8-contract).
pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6b63, &t);
    std.debug.print("SUMMARY {d} kernels: {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed });
    try check.expect(t.problems() == 0, "drama3-fp8-contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}
