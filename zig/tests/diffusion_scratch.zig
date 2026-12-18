//! Host tests for diffusion transactional scratch ownership, OOM rollback, capacity, and numerical gates.
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const qwen_image = @import("qwen_image");
const ideogram46 = @import("ideogram46");
const metrics = @import("diffusion_metrics.zig");
const vae_ownership = @import("diffusion_vae_ownership.zig");

test {
    _ = metrics;
    _ = vae_ownership;
}

const FakePool = struct {
    next_handle: u64 = 0x1000,
    live: usize = 0,
    alloc_count: usize = 0,
    fail_on_alloc: ?usize = null,
    double_frees: usize = 0,
    freed: [512]u64 = undefined,
    freed_len: usize = 0,

    const Buf = struct {
        pool: *FakePool,
        ptr: u64 = 0,
        len: usize = 0,
        valid: bool = true,
    };

    fn empty(self: *FakePool) Buf {
        return .{ .pool = self, .ptr = 0, .len = 0, .valid = true };
    }

    fn alloc(self: *FakePool, bytes: usize) error{OutOfDeviceMemory}!Buf {
        const idx = self.alloc_count;
        self.alloc_count += 1;
        if (self.fail_on_alloc) |f| if (idx == f) return error.OutOfDeviceMemory;
        if (bytes == 0) return self.empty();
        const h = self.next_handle;
        self.next_handle += 0x100;
        self.live += 1;
        return .{ .pool = self, .ptr = h, .len = bytes, .valid = true };
    }

    fn reset(b: *Buf) void {
        std.debug.assert(b.valid);
        const old = b.*;
        b.* = old.pool.empty();
        if (old.ptr != 0) {
            for (old.pool.freed[0..old.pool.freed_len]) |prev| {
                if (prev == old.ptr) old.pool.double_frees += 1;
            }
            old.pool.freed[old.pool.freed_len] = old.ptr;
            old.pool.freed_len += 1;
            old.pool.live -= 1;
        }
    }
};

const IdeogramScratchSim = struct {
    pool: *FakePool,
    quantized: bool,
    max_l: usize = 0,
    max_cond: usize = 0,
    max_n_tok: usize = 0,
    // 6 quant + 6 cond (incl. 3 ref) + 2 target (z/v) + 19 seq = 33 scratch buffers
    bufs: [33]FakePool.Buf,

    fn init(pool: *FakePool, quantized: bool) IdeogramScratchSim {
        var s: IdeogramScratchSim = .{ .pool = pool, .quantized = quantized, .bufs = undefined };
        for (&s.bufs) |*b| b.* = pool.empty();
        return s;
    }

    fn freeAll(s: *IdeogramScratchSim) void {
        for (&s.bufs) |*b| FakePool.reset(b);
        s.max_l = 0;
        s.max_cond = 0;
        s.max_n_tok = 0;
    }

    fn ensure(s: *IdeogramScratchSim, cond_len: usize, l_total: usize) !void {
        if (cond_len == 0 or cond_len >= l_total) return error.InvalidShape;
        const n_tok = l_total - cond_len;
        if (l_total <= s.max_l and cond_len <= s.max_cond and n_tok <= s.max_n_tok) return;
        const new_l = @max(l_total, s.max_l);
        const new_cond = @max(cond_len, s.max_cond);
        const new_n_tok = @max(n_tok, s.max_n_tok);

        var tx: diff.scratch.Tx(FakePool.Buf, 34) = .{};
        errdefer tx.rollback(FakePool.reset);
        if (s.quantized) {
            for (0..6) |i| {
                const need = new_l * (i + 1) * 16;
                if (s.bufs[i].len < need) tx.stage(&s.bufs[i], try s.pool.alloc(need));
            }
        }
        for (6..12) |i| {
            const need = new_cond * (i + 1) * 8;
            if (s.bufs[i].len < need) tx.stage(&s.bufs[i], try s.pool.alloc(need));
        }
        for (12..14) |i| {
            const need = new_n_tok * 128 * 4;
            if (s.bufs[i].len < need) tx.stage(&s.bufs[i], try s.pool.alloc(need));
        }
        for (14..33) |i| {
            const need = new_l * 64;
            if (s.bufs[i].len < need) tx.stage(&s.bufs[i], try s.pool.alloc(need));
        }
        tx.commit(FakePool.reset);
        s.max_l = new_l;
        s.max_cond = new_cond;
        s.max_n_tok = new_n_tok;
    }
};

test "diffusion scratch: Ideogram BF16 growth, teardown, and empty quant buffers" {
    var pool: FakePool = .{};
    var sim = IdeogramScratchSim.init(&pool, false);
    defer sim.freeAll();

    try sim.ensure(1088, 5184); // Edit 1024x1024: n_tok=4096
    for (0..6) |i| try std.testing.expectEqual(@as(u64, 0), sim.bufs[i].ptr);
    try std.testing.expectEqual(@as(usize, 27), pool.live);
    try std.testing.expectEqual(@as(usize, 4096), sim.max_n_tok);

    // Opposite direction: smaller cond_len=64, same/smaller l_total=4672, LARGER n_tok=4608!
    const old_z = sim.bufs[12].ptr;
    const old_v = sim.bufs[13].ptr;
    try sim.ensure(64, 4672);
    try std.testing.expectEqual(@as(usize, 4608), sim.max_n_tok);
    try std.testing.expect(sim.bufs[12].ptr != old_z);
    try std.testing.expect(sim.bufs[13].ptr != old_v);
    try std.testing.expectEqual(@as(usize, 4608 * 128 * 4), sim.bufs[12].len);

    // Even larger n_tok=5120 with identical l_total=5184
    try sim.ensure(64, 5184);
    try std.testing.expectEqual(@as(usize, 5120), sim.max_n_tok);
    try std.testing.expectEqual(@as(usize, 5120 * 128 * 4), sim.bufs[12].len);

    // Repeated teardown must leave zero leaks and zero double frees
    sim.freeAll();
    sim.freeAll();
    try std.testing.expectEqual(@as(usize, 0), pool.live);
    try std.testing.expectEqual(@as(usize, 0), pool.double_frees);
}

test "diffusion scratch: OOM rollback at every allocation slot preserves live handles" {
    for (0..33) |fail_slot| {
        var pool: FakePool = .{};
        var sim = IdeogramScratchSim.init(&pool, true);
        defer sim.freeAll();

        try sim.ensure(64, 1024);
        var snap_ptrs: [33]u64 = undefined;
        for (sim.bufs, 0..) |b, i| snap_ptrs[i] = b.ptr;
        const live_before = pool.live;

        pool.fail_on_alloc = pool.alloc_count + fail_slot;
        try std.testing.expectError(error.OutOfDeviceMemory, sim.ensure(128, 2048));
        pool.fail_on_alloc = null;

        try std.testing.expectEqual(@as(usize, 1024), sim.max_l);
        try std.testing.expectEqual(@as(usize, 64), sim.max_cond);
        try std.testing.expectEqual(@as(usize, 960), sim.max_n_tok);
        try std.testing.expectEqual(live_before, pool.live);
        for (sim.bufs, 0..) |b, i| try std.testing.expectEqual(snap_ptrs[i], b.ptr);

        // Smaller request still succeeds immediately, then larger retry succeeds
        try sim.ensure(64, 1024);
        try sim.ensure(128, 2048);
        try std.testing.expectEqual(@as(usize, 2048), sim.max_l);
        sim.freeAll();
        try std.testing.expectEqual(@as(usize, 0), pool.live);
        try std.testing.expectEqual(@as(usize, 0), pool.double_frees);
    }
}

test "diffusion scratch: Qwen CFG one-shot reservation capacities and Blackwell target check" {
    const cases = [_]struct { img: usize, c: usize, u: usize, kv: usize, work: usize }{
        .{ .img = 4096, .c = 64, .u = 1200, .kv = 5296, .work = 8192 },
        .{ .img = 4096, .c = 1200, .u = 64, .kv = 5296, .work = 8192 },
        .{ .img = 4096, .c = 512, .u = 512, .kv = 4608, .work = 8192 },
        .{ .img = 4096, .c = 64, .u = 0, .kv = 4160, .work = 8192 },
        .{ .img = 256, .c = 1536, .u = 64, .kv = 1792, .work = 1536 },
    };
    for (cases) |tc| {
        const max_pref = @max(tc.c, tc.u);
        const kv = tc.img + max_pref;
        const work = ((@max(2 * tc.img, max_pref) + 127) / 128) * 128;
        try std.testing.expectEqual(tc.kv, kv);
        try std.testing.expectEqual(tc.work, work);
    }

    try std.testing.expect(!diff.images.hasDeclaredBlackwellTarget(&.{ 80, 86, 89 }, null));
    try std.testing.expect(diff.images.hasDeclaredBlackwellTarget(&.{ 80, 86, 89, 120, 121 }, null));
    try std.testing.expect(!diff.images.hasDeclaredBlackwellTarget(&.{}, 89));
    try std.testing.expect(diff.images.hasDeclaredBlackwellTarget(&.{}, 121));
}

const FakeLt = struct {
    var destroys: usize = 0;

    fn destroyHandle(_: cuda.cublaslt.Handle) callconv(.c) cuda.cublaslt.Status {
        destroys += 1;
        return 0;
    }

    fn destroyDesc(_: cuda.cublaslt.MatmulDesc) callconv(.c) cuda.cublaslt.Status {
        destroys += 1;
        return 0;
    }

    fn destroyLayout(_: cuda.cublaslt.Layout) callconv(.c) cuda.cublaslt.Status {
        destroys += 1;
        return 0;
    }

    fn destroyPref(_: cuda.cublaslt.Preference) callconv(.c) cuda.cublaslt.Status {
        destroys += 1;
        return 0;
    }

    fn api() cuda.cublaslt.Api {
        var a: cuda.cublaslt.Api = undefined;
        a.cublasLtDestroy = destroyHandle;
        a.cublasLtMatmulDescDestroy = destroyDesc;
        a.cublasLtMatrixLayoutDestroy = destroyLayout;
        a.cublasLtMatmulPreferenceDestroy = destroyPref;
        return a;
    }
};

fn fakeLinear(lt: *const cuda.cublaslt.Library) cuda.cublaslt.Linear {
    return .{
        .lt = lt,
        .handle = null,
        .desc = null,
        .a = null,
        .b = null,
        .c = null,
        .pref = null,
        .algo = .{ .data = .{ 0, 0, 0, 0, 0, 0, 0, 0 } },
        .workspace_need = 0,
        .epilogue = .none,
    };
}

fn fakeFp4Linear(lt: *const cuda.cublaslt.Library) diff.fp4_linear.Fp4Linear {
    return .{
        .lt = lt,
        .handle = null,
        .desc = null,
        .a = null,
        .b = null,
        .c = null,
        .algo = .{ .data = .{ 0, 0, 0, 0, 0, 0, 0, 0 } },
        .workspace_need = 0,
    };
}

noinline fn openQwenModelWithCachedPlan(gpa: std.mem.Allocator, d: *const cuda.Driver) !*qwen_image.Model {
    const m = try qwen_image.Model.initHeapShell(gpa, d);
    errdefer gpa.destroy(m);
    m.gemms = .{
        .gpa = gpa,
        .lt = .{ .lib = undefined, .api = FakeLt.api() },
        .workspace = diff.scratch.empty(d),
    };
    errdefer m.gemms.plans.deinit(gpa);
    try m.gemms.plans.put(gpa, .{ 64, 64, 16 }, fakeLinear(&m.gemms.lt));
    m.quant = .{
        .qk = undefined,
        .fp4_gemms = .{
            .gpa = gpa,
            .lt = &m.gemms.lt,
            .workspace = diff.scratch.empty(d),
            .zero_dev = diff.scratch.empty(d),
        },
        .delayed_amax_buf = diff.scratch.empty(d),
        .amax_u32_buf = diff.scratch.empty(d),
        .t_act_buf = diff.scratch.empty(d),
        .alpha_buf = diff.scratch.empty(d),
    };
    errdefer m.quant.?.fp4_gemms.plans.deinit(gpa);
    try m.quant.?.fp4_gemms.plans.put(gpa, .{ 128, 128, 64 }, fakeFp4Linear(&m.gemms.lt));
    return m;
}

noinline fn openMovedAndReboundModel(gpa: std.mem.Allocator, d: *const cuda.Driver) !*qwen_image.Model {
    var stack_gemms: cuda.vit.Gemms = .{
        .gpa = gpa,
        .lt = .{ .lib = undefined, .api = FakeLt.api() },
        .workspace = diff.scratch.empty(d),
    };
    errdefer stack_gemms.plans.deinit(gpa);
    try stack_gemms.plans.put(gpa, .{ 128, 64, 16 }, fakeLinear(&stack_gemms.lt));
    var stack_quant: qwen_image.model.QuantState = .{
        .qk = undefined,
        .fp4_gemms = .{
            .gpa = gpa,
            .lt = &stack_gemms.lt,
            .workspace = diff.scratch.empty(d),
            .zero_dev = diff.scratch.empty(d),
        },
        .delayed_amax_buf = diff.scratch.empty(d),
        .amax_u32_buf = diff.scratch.empty(d),
        .t_act_buf = diff.scratch.empty(d),
        .alpha_buf = diff.scratch.empty(d),
    };
    errdefer stack_quant.fp4_gemms.plans.deinit(gpa);
    try stack_quant.fp4_gemms.plans.put(gpa, .{ 128, 128, 64 }, fakeFp4Linear(&stack_gemms.lt));
    const m = try qwen_image.Model.initHeapShell(gpa, d);
    m.gemms = stack_gemms;
    m.quant = stack_quant;
    qwen_image.Model.rebindOwnerPointers(m);
    return m;
}

noinline fn openIdeogramModelWithQuant(gpa: std.mem.Allocator, d: *const cuda.Driver) !*ideogram46.Model {
    const m = try ideogram46.Model.initHeapShell(gpa, d);
    errdefer gpa.destroy(m);
    m.gemms = .{
        .gpa = gpa,
        .lt = .{ .lib = undefined, .api = FakeLt.api() },
        .workspace = diff.scratch.empty(d),
    };
    errdefer m.gemms.plans.deinit(gpa);
    try m.gemms.plans.put(gpa, .{ 64, 64, 16 }, fakeLinear(&m.gemms.lt));
    m.quant = .{
        .qk = undefined,
        .fp4_gemms = .{
            .gpa = gpa,
            .lt = &m.gemms.lt,
            .workspace = diff.scratch.empty(d),
            .zero_dev = diff.scratch.empty(d),
        },
        .delayed_amax_buf = diff.scratch.empty(d),
        .amax_u32_buf = diff.scratch.empty(d),
        .t_act_buf = diff.scratch.empty(d),
        .alpha_buf = diff.scratch.empty(d),
    };
    errdefer m.quant.?.fp4_gemms.plans.deinit(gpa);
    try m.quant.?.fp4_gemms.plans.put(gpa, .{ 128, 128, 64 }, fakeFp4Linear(&m.gemms.lt));
    return m;
}

noinline fn openIdeogramMovedAndRebound(gpa: std.mem.Allocator, d: *const cuda.Driver) !*ideogram46.Model {
    var stack_gemms: cuda.vit.Gemms = .{
        .gpa = gpa,
        .lt = .{ .lib = undefined, .api = FakeLt.api() },
        .workspace = diff.scratch.empty(d),
    };
    errdefer stack_gemms.plans.deinit(gpa);
    try stack_gemms.plans.put(gpa, .{ 128, 64, 16 }, fakeLinear(&stack_gemms.lt));
    var stack_quant: ideogram46.model.QuantState = .{
        .qk = undefined,
        .fp4_gemms = .{
            .gpa = gpa,
            .lt = &stack_gemms.lt,
            .workspace = diff.scratch.empty(d),
            .zero_dev = diff.scratch.empty(d),
        },
        .delayed_amax_buf = diff.scratch.empty(d),
        .amax_u32_buf = diff.scratch.empty(d),
        .t_act_buf = diff.scratch.empty(d),
        .alpha_buf = diff.scratch.empty(d),
    };
    errdefer stack_quant.fp4_gemms.plans.deinit(gpa);
    try stack_quant.fp4_gemms.plans.put(gpa, .{ 128, 128, 64 }, fakeFp4Linear(&stack_gemms.lt));
    const m = try ideogram46.Model.initHeapShell(gpa, d);
    m.gemms = stack_gemms;
    m.quant = stack_quant;
    ideogram46.Model.rebindOwnerPointers(m);
    return m;
}

noinline fn clobberStackFrame() u8 {
    var buf: [4096]u8 = @splat(0xaa);
    std.mem.doNotOptimizeAway(&buf);
    return buf[0] ^ buf[4095];
}

test "qwen_image: heap-stable gemms owner keeps cached plan lt valid across open and deinit" {
    const gpa = std.testing.allocator;
    const dummy_drv: cuda.Driver = undefined;

    FakeLt.destroys = 0;
    const m1 = try openQwenModelWithCachedPlan(gpa, &dummy_drv);
    defer gpa.destroy(m1);
    _ = clobberStackFrame();
    const p1 = m1.gemms.plans.getPtr(.{ 64, 64, 16 }).?;
    try std.testing.expectEqual(&m1.gemms.lt, p1.lt);
    try std.testing.expectEqual(&m1.gemms.lt, m1.quant.?.fp4_gemms.lt);
    const f1 = m1.quant.?.fp4_gemms.plans.getPtr(.{ 128, 128, 64 }).?;
    try std.testing.expectEqual(&m1.gemms.lt, f1.lt);
    f1.deinit();
    m1.quant.?.fp4_gemms.plans.deinit(gpa);
    p1.deinit();
    m1.gemms.plans.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 11), FakeLt.destroys);

    FakeLt.destroys = 0;
    const m2 = try openMovedAndReboundModel(gpa, &dummy_drv);
    defer gpa.destroy(m2);
    _ = clobberStackFrame();
    const p2 = m2.gemms.plans.getPtr(.{ 128, 64, 16 }).?;
    try std.testing.expectEqual(&m2.gemms.lt, p2.lt);
    try std.testing.expectEqual(&m2.gemms.lt, m2.quant.?.fp4_gemms.lt);
    const f2 = m2.quant.?.fp4_gemms.plans.getPtr(.{ 128, 128, 64 }).?;
    try std.testing.expectEqual(&m2.gemms.lt, f2.lt);
    f2.deinit();
    m2.quant.?.fp4_gemms.plans.deinit(gpa);
    p2.deinit();
    m2.gemms.plans.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 11), FakeLt.destroys);
}

test "ideogram46: heap-stable gemms owner keeps quant fp4_gemms.lt and cached plans valid" {
    const gpa = std.testing.allocator;
    const dummy_drv: cuda.Driver = undefined;

    FakeLt.destroys = 0;
    const m1 = try openIdeogramModelWithQuant(gpa, &dummy_drv);
    defer gpa.destroy(m1);
    _ = clobberStackFrame();
    const p1 = m1.gemms.plans.getPtr(.{ 64, 64, 16 }).?;
    try std.testing.expectEqual(&m1.gemms.lt, p1.lt);
    try std.testing.expectEqual(&m1.gemms.lt, m1.quant.?.fp4_gemms.lt);
    const f1 = m1.quant.?.fp4_gemms.plans.getPtr(.{ 128, 128, 64 }).?;
    try std.testing.expectEqual(&m1.gemms.lt, f1.lt);
    f1.deinit();
    m1.quant.?.fp4_gemms.plans.deinit(gpa);
    p1.deinit();
    m1.gemms.plans.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 11), FakeLt.destroys);

    FakeLt.destroys = 0;
    const m2 = try openIdeogramMovedAndRebound(gpa, &dummy_drv);
    defer gpa.destroy(m2);
    _ = clobberStackFrame();
    const p2 = m2.gemms.plans.getPtr(.{ 128, 64, 16 }).?;
    try std.testing.expectEqual(&m2.gemms.lt, p2.lt);
    try std.testing.expectEqual(&m2.gemms.lt, m2.quant.?.fp4_gemms.lt);
    const f2 = m2.quant.?.fp4_gemms.plans.getPtr(.{ 128, 128, 64 }).?;
    try std.testing.expectEqual(&m2.gemms.lt, f2.lt);
    f2.deinit();
    m2.quant.?.fp4_gemms.plans.deinit(gpa);
    p2.deinit();
    m2.gemms.plans.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 11), FakeLt.destroys);
}

const FakeCapDriver = struct {
    var expected_dev: cuda.abi.Device = 0;
    var major: c_int = 12;
    var minor: c_int = 1;
    var calls: usize = 0;

    fn getAttribute(out: *c_int, attr: cuda.abi.DeviceAttribute, dev: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        calls += 1;
        if (dev != expected_dev) return 101;
        out.* = switch (attr) {
            .compute_capability_major => major,
            .compute_capability_minor => minor,
            else => return 1,
        };
        return cuda.abi.success;
    }

    fn make() cuda.Driver {
        var api: cuda.abi.Api = undefined;
        api.cuDeviceGetAttribute = getAttribute;
        return .{ .lib = undefined, .api = api };
    }
};

test "diffusion_cuda: deviceCapability reads compute capability directly from CUdevice handle" {
    const drv = FakeCapDriver.make();
    FakeCapDriver.expected_dev = 3;
    FakeCapDriver.major = 12;
    FakeCapDriver.minor = 1;
    FakeCapDriver.calls = 0;
    try std.testing.expectEqual(@as(u32, 121), try diff.images.deviceCapability(&drv, 3));
    try std.testing.expectEqual(@as(usize, 2), FakeCapDriver.calls);

    FakeCapDriver.major = 8;
    FakeCapDriver.minor = 9;
    try std.testing.expectEqual(@as(u32, 89), try diff.images.deviceCapability(&drv, 3));
}
