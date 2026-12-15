//! Reuse the FP8G prompt ABI, changing only the loaded functions and their measured occupancy.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const c = ct.spec;
const g = ct.gates;
const checks = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const fx = @import("q4wide_fixture.zig");
const Fp8 = cuda.experts.Fp8Experts;
const grouped = cuda.grouped;

pub const Suite = struct {
    old: Fp8,
    wide: Fp8,
    router: grouped.Router,
    cases: [2 * std.enums.values(fx.Fault).len]Case = undefined,
    production_gdn: ?*@import("contract_qwen4_gdn_production.zig").Set = null,
    gdn: ?*@import("contract_qwen4_gdn_wide.zig").Set = null,
    hc: ?*@import("contract_q4wide_hc.zig").Set = null,

    pub fn create(gpu: checks.Gpu, stream: cuda.Stream, router_mod: cuda.Module, image: []const u8, kernels: *std.ArrayList(g.Kernel)) !*Suite {
        const a = gpu.gpa;
        const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        self.router = try grouped.Router.resolve(router_mod);
        self.old = try Fp8.load(gpu.d, sms);
        errdefer self.old.unload();
        self.wide = self.old;
        self.wide.mod = try cuda.Module.load(gpu.d, image);
        errdefer self.wide.unload();
        try kernels.ensureUnusedCapacity(a, self.cases.len);
        const start = kernels.items.len;
        errdefer kernels.shrinkRetainingCapacity(start);
        var i: usize = 0;
        inline for (.{ cuda.experts.Epi.up, cuda.experts.Epi.down_bf16 }) |epi| {
            const up = epi == .up;
            const f = try self.wide.mod.function(if (up) "tf_q4wide_up" else "tf_q4wide_down");
            const resident = try f.occupancy(128, 0);
            if (resident == 0 or try f.attribute(.shared_size_bytes) != 32768) return error.Q4wideLaunchResources;
            self.wide.fns[1][@backingInt(epi)] = f;
            self.wide.resident[1][@backingInt(epi)] = resident * sms;
            inline for (std.enums.values(fx.Fault)) |fault| {
                const case = &self.cases[i];
                case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .suite = self, .epi = epi, .fault = fault };
                kernels.appendAssumeCapacity(case.kernel(up, fault));
                i += 1;
            }
        }
        self.gdn = try @import("contract_qwen4_gdn_wide.zig").Set.create(gpu, stream, try @import("contract_limits.zig").image("qwen4_prompt_state"), kernels);
        errdefer if (self.gdn) |x| x.destroy();
        self.production_gdn = try @import("contract_qwen4_gdn_production.zig").Set.create(gpu, stream, try @import("contract_limits.zig").image("qwen4_prompt_state"), kernels);
        errdefer if (self.production_gdn) |x| x.destroy();
        self.hc = try @import("contract_q4wide_hc.zig").Set.create(gpu, stream, try @import("contract_limits.zig").image("q4wide_dense"), kernels);
        return self;
    }

    pub fn destroy(self: *Suite) void {
        const a = self.cases[0].rig.gpu.gpa;
        for (&self.cases) |*case| case.rig.deinit();
        if (self.production_gdn) |x| x.destroy();
        if (self.gdn) |x| x.destroy();
        if (self.hc) |x| x.destroy();
        self.wide.unload();
        self.old.unload();
        a.destroy(self);
    }
};

const Call = struct {
    in: cuda.experts.Rows,
    layer: cuda.experts.Layer,
    plan: grouped.Plan,
    bound: usize,
};

const Case = struct {
    rig: Rig,
    suite: *Suite,
    epi: cuda.experts.Epi,
    fault: fx.Fault,
    shape: c.Shape = undefined,
    decode: Call = undefined,
    prompt: Call = undefined,
    candidate: Call = undefined,
    output: u64 = 0,
    base: u64 = 0,
    comparison: u64 = 0,

    const vt = g.hooks(Case);

    fn kernel(self: *Case, comptime up: bool, comptime fault: fx.Fault) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .spec = fx.spec(up, fault),
            .control = if (fault == .clean) null else .shapes,
            .input_group = fx.spec(up, .clean).name,
        };
    }

    fn route(self: *Case, ids: []const i32, tile: usize, call: *Call) !void {
        const r = &self.rig;
        const pairs = ids.len;
        const bound = grouped.maxItems(pairs, fx.experts, tile);
        const blocks = (pairs + grouped.small - 1) / grouped.small;
        const p: grouped.Plan = .{
            .members = try r.scratch(pairs * 4),
            .items = try r.scratch(bound * 12),
            .counts = try r.scratch(8),
            .rank = try r.scratch(pairs * 4),
            .hist = try r.scratch(blocks * fx.experts * 4),
        };
        try self.suite.router.route(r.s, try r.input(std.mem.sliceAsBytes(ids)), pairs, fx.experts, tile, p);
        // Freeze the router's outputs as guarded, read-only operands for the repeat gate.
        call.plan = .{
            .members = try r.input(try r.bytes(p.members, pairs * 4)),
            .items = try r.input(try r.bytes(p.items, bound * 12)),
            .counts = try r.input(try r.bytes(p.counts, 8)),
            .rank = 0,
            .hist = 0,
        };
        call.bound = bound;
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 129 or s.k == 0 or s.k > 2048 or s.n == 0 or s.n > 2048 or
            s.k % 128 != 0 or s.n % 128 != 0) return false;
        if (fill == .stress and s.k < fx.stress_k) return false;
        const r = &self.rig;
        r.reset();
        self.shape = s;
        const a = r.gpu.gpa;
        const up = self.epi == .up;
        const pairs = s.rows * fx.slots;
        const stride = s.k + @as(usize, if (s.rows == 17) 8 else 0);
        const size = fx.experts * s.n * s.k * @as(usize, if (up) 2 else 1);
        const x = try a.alloc(u16, (if (up) s.rows else pairs) * stride);
        defer a.free(x);
        const table = try a.alloc(u32, size / 4);
        defer a.free(table);
        const scales = try a.alloc(f32, size / (128 * 128));
        defer a.free(scales);
        const ids = try a.alloc(i32, pairs);
        defer a.free(ids);
        var prng = std.Random.DefaultPrng.init(seed);
        fx.route(ids);
        fx.inputs(x, stride, s.k, fill, prng.random());
        try fx.weights(a, up, s, fill, prng.random(), table, scales);
        const w = try r.input(std.mem.sliceAsBytes(table));
        const sc = try r.input(std.mem.sliceAsBytes(scales));
        self.decode = .{
            .in = .{ .x = try r.input(std.mem.sliceAsBytes(x)), .stride = stride, .slots = if (up) fx.slots else 0 },
            .layer = .{
                .format = .fp8g,
                .experts = fx.experts,
                .dims = if (up) s.k else s.n,
                .width = if (up) s.n else s.k,
                .up = if (up) w else 0,
                .down = if (up) 0 else w,
                .up_scale = if (up) sc else 0,
                .down_scale = if (up) 0 else sc,
            },
            .plan = undefined,
            .bound = 0,
        };
        try self.route(ids, 16, &self.decode);
        self.prompt = self.decode;
        try self.route(ids, 64, &self.prompt);
        self.candidate = self.prompt;
        switch (self.fault) {
            .clean => {},
            .early_scale => {
                fx.earlyScale(x, stride, s.k, scales);
                self.candidate.in.x = try r.input(std.mem.sliceAsBytes(x));
                const altered = try r.input(std.mem.sliceAsBytes(scales));
                if (up) self.candidate.layer.up_scale = altered else self.candidate.layer.down_scale = altered;
            },
            .swap_pair => {
                std.mem.swap(i32, &ids[0], &ids[1]);
                try self.route(ids, 64, &self.candidate);
            },
            .short_tail => try self.route(ids[0 .. pairs - 1], 64, &self.candidate),
        }
        const bytes = self.count() * 2;
        self.output = try r.output(bytes);
        self.base = try r.scratch(bytes);
        self.comparison = try r.scratch(bytes);
        return true;
    }

    fn launch(self: *Case, kernels: *const Fp8, call: Call, prompt: bool, out: u64) !void {
        try kernels.run(self.rig.s, self.epi, call.in, call.layer, call.plan, prompt, out, call.bound, -1);
    }

    pub fn run(self: *Case) !void {
        try self.launch(&self.suite.wide, self.candidate, true, self.output);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const r = &self.rig;
        const len = self.count() * 2;
        try self.launch(&self.suite.old, self.decode, false, self.base);
        try self.launch(&self.suite.old, self.prompt, true, self.comparison);
        const want = try r.gpu.gpa.dupe(u8, try r.bytes(self.base, len));
        defer r.gpu.gpa.free(want);
        try checks.sameBytes("FP8G prompt vs decode", try r.bytes(self.comparison, len), want);
        if (self.fault != .clean) {
            // A control must produce precisely the faulty result, including poison on the omitted pair.
            const buf: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = self.comparison, .len = len };
            try buf.fill8(0xff, r.s.handle);
            try self.launch(&self.suite.old, self.candidate, true, self.comparison);
            const faulty = try r.gpu.gpa.dupe(u8, try r.bytes(self.comparison, len));
            defer r.gpu.gpa.free(faulty);
            try checks.sameBytes("q4wide planted fault", try r.bytes(self.output, len), faulty);
        }
        if (!try r.intact()) return error.Q4wideGuard;
        return r.bytes(self.base, len);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const want = try self.replaced();
        if (!std.mem.eql(u8, got, want)) return "nonfinite bytes differ from FP8G decode";
        for (0..self.count()) |i| {
            const pair = i / self.shape.n;
            const up = self.epi == .up;
            const row = if (up) pair / fx.slots else pair;
            const expected: c.Class = switch (row) {
                0, 3 => .nan,
                1 => .pos_inf,
                2 => if (up) .nan else .neg_inf,
                else => .finite,
            };
            if (c.classOf(c.read(.bf16, got, i)) != expected) return "unexpected class on unit weights";
        }
        return null;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * fx.slots * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        fx.stress(self.epi == .up, self.shape, .none, .sequential, want);
        @memset(mag, fx.stress_magnitude);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        fx.stress(self.epi == .up, self.shape, acc, order, out);
    }
};

test "q4wide registrations retain the case and static callbacks after kernel returns" {
    inline for (.{ true, false }) |up| {
        inline for (std.enums.values(fx.Fault)) |fault| {
            var case: Case = undefined;
            const k = case.kernel(up, fault);
            try std.testing.expect(k.vt == &Case.vt);
            case.shape = k.spec.served[0];
            try std.testing.expectEqual(@as(usize, if (up) 2048 else 512), case.shape.k);
            try std.testing.expectEqual(case.shape.rows * fx.slots * case.shape.n, k.vt.count(k.ctx));
        }
    }
}
