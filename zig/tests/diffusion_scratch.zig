//! Host tests for diffusion transactional scratch ownership, OOM rollback, capacity predicates, and numerical gates.
const std = @import("std");
const diff = @import("diffusion_cuda");
const metrics = @import("diffusion_metrics.zig");

test {
    _ = metrics;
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
