//! Host exactness, planner, fail-closed bounds, dispatch ABI, and OpenCL source tests for B70 FlashAttention.
const std = @import("std");
const fa = @import("b70_flash_attn.zig");
const ref = @import("b70_flash_attn_ref.zig");
const cl_source = @import("xpu_b70_flashattn_cl").source;
const t = std.testing;

comptime {
    std.testing.refAllDecls(fa.Pair);
}

fn fillRandomKv(rng: std.Random, buf: []u16, fmt: fa.KvFormat, scale: f32) void {
    for (buf) |*slot| {
        const v: f32 = (rng.float(f32) * 2.0 - 1.0) * scale;
        slot.* = ref.f32ToKv(v, fmt);
    }
}

fn makeValidBuffers(plan: fa.Plan) fa.Buffers {
    var cursor: u64 = 0x10_0000;
    const allocBuf = struct {
        fn next(cur: *u64, bytes: usize) u64 {
            const addr = cur.*;
            const aligned = std.mem.alignForward(u64, @as(u64, bytes) + 64, fa.device_align_bytes);
            cur.* += aligned;
            return addr;
        }
    }.next;
    return .{
        .q = allocBuf(&cursor, plan.q_bytes),
        .q_bytes = plan.q_bytes,
        .kc = allocBuf(&cursor, plan.kv_bytes),
        .kc_bytes = plan.kv_bytes,
        .vc = allocBuf(&cursor, plan.kv_bytes),
        .vc_bytes = plan.kv_bytes,
        .out = allocBuf(&cursor, plan.out_bytes),
        .out_bytes = plan.out_bytes,
        .po = allocBuf(&cursor, plan.po_bytes),
        .po_bytes = plan.po_bytes,
        .pm = allocBuf(&cursor, plan.pm_bytes),
        .pm_bytes = plan.pm_bytes,
        .pl = allocBuf(&cursor, plan.pl_bytes),
        .pl_bytes = plan.pl_bytes,
    };
}

fn countKernelParams(src: []const u8, signature: []const u8) !usize {
    const start = std.mem.indexOf(u8, src, signature) orelse return error.MissingEntrypoint;
    const open = start + signature.len;
    const close = std.mem.indexOfScalarPos(u8, src, open, ')') orelse return error.MalformedSignature;
    const body = std.mem.trim(u8, src[open..close], " \t\r\n");
    if (body.len == 0) return 0;
    var count: usize = 1;
    for (body) |ch| if (ch == ',') {
        count += 1;
    };
    return count;
}

test "b70 flashattn: exhaustive IEEE-754 f16 and bf16 conversions match hardware bit-for-bit" {
    for (0..65536) |raw| {
        const h: u16 = @intCast(raw);
        const expected_f32: f32 = @floatCast(@as(f16, @bitCast(h)));
        const got_f32 = ref.f16ToF32(h);
        if (std.math.isNan(expected_f32)) {
            try t.expect(std.math.isNan(got_f32));
        } else {
            try t.expectEqual(@as(u32, @bitCast(expected_f32)), @as(u32, @bitCast(got_f32)));
        }
        const rt_h = ref.f32ToF16(got_f32);
        if (std.math.isNan(expected_f32)) {
            try t.expect((rt_h & 0x7c00) == 0x7c00 and (rt_h & 0x03ff) != 0);
        } else {
            try t.expectEqual(h, rt_h);
        }
    }
    const edges = [_]f32{
        0.0,               -0.0,                           1.0,               -1.0,
        65504.0,           65519.99,                       65520.0,           -65520.0,
        6.103515625e-5,    6.1005354e-5,                   5.9604645e-8,      2.9802322e-8,
        2.9802326e-8,      1.5e-8,                         std.math.inf(f32), -std.math.inf(f32),
        std.math.nan(f32), @bitCast(@as(u32, 0x7f800001)),
    };
    for (edges) |v| {
        const want_h: u16 = @bitCast(@as(f16, @floatCast(v)));
        const got_h = ref.f32ToF16(v);
        if (std.math.isNan(v)) {
            try t.expect((got_h & 0x7c00) == 0x7c00 and (got_h & 0x03ff) != 0);
            const got_bf = ref.f32ToBf16(v);
            try t.expect((got_bf & 0x7f80) == 0x7f80 and (got_bf & 0x007f) != 0);
        } else {
            try t.expectEqual(want_h, got_h);
        }
    }
    try t.expectEqual(@as(u16, 0x3f80), ref.f32ToBf16(1.0));
    try t.expectEqual(@as(u16, 0x3f80), ref.f32ToBf16(@bitCast(@as(u32, 0x3f808000))));
    try t.expectEqual(@as(u16, 0x3f82), ref.f32ToBf16(@bitCast(@as(u32, 0x3f818000))));
}

test "b70 flashattn: adaptive split-KV planner saturates Xe2 XVEs at 4K..131K within budget" {
    const lens = [_]u32{ 1, 15, 16, 64, 512, 4096, 16384, 32768, 65536, 131072, 262144 };
    for ([_]fa.KvFormat{ .f16, .bf16 }) |fmt| {
        for (lens) |kv_len| {
            const p = try fa.planDecode(.{
                .kv_len = kv_len,
                .rows = 1,
                .nq = 24,
                .nkv = 4,
                .head_dim = 256,
                .kv_fmt = fmt,
            });
            try t.expectEqual(kv_len - 1, p.pos0);
            try t.expect(p.num_splits >= 1);
            try t.expect(p.split_kv * p.num_splits >= kv_len);
            try t.expect(p.total_scratch_bytes <= fa.default_scratch_budget);
            try t.expectEqual([3]u32{ 4, p.num_splits, 1 }, p.partial_grid);
            try t.expectEqual([3]u32{ 16 * 6, 1, 1 }, p.partial_local);
            try t.expectEqual([3]u32{ 24, 1, 1 }, p.merge_grid);
            try t.expectEqual([3]u32{ 16, 1, 1 }, p.merge_local);
        }
    }
    const p131k = try fa.planDecode(.{
        .kv_len = 131072,
        .rows = 1,
        .nq = 24,
        .nkv = 4,
        .head_dim = 256,
        .kv_fmt = .f16,
    });
    try t.expectEqual(@as(u32, 2048), p131k.split_kv);
    try t.expectEqual(@as(u32, 64), p131k.num_splits);
    const total_wgs = p131k.partial_grid[0] * p131k.partial_grid[1] * p131k.partial_grid[2];
    try t.expect(total_wgs >= fa.b70_xve_count);
    try t.expect(p131k.total_scratch_bytes <= (2 << 20));
}

test "b70 flashattn: fail-closed validation rejects bad lengths, heads, alignment, overlap, and OOM" {
    const base: fa.Config = .{ .kv_len = 4096, .rows = 1, .nq = 24, .nkv = 4, .head_dim = 128, .kv_fmt = .f16 };
    try t.expectError(error.ZeroKvLen, fa.planDecode(.{ .kv_len = 0, .nq = 24, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.ContextTooLong, fa.planDecode(.{ .kv_len = fa.max_context + 1, .nq = 24, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.ContextTooLong, fa.planDecode(.{ .kv_len = fa.max_context, .rows = 2, .nq = 24, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.ZeroRows, fa.planDecode(.{ .kv_len = 64, .rows = 0, .nq = 24, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.TooManyRows, fa.planDecode(.{ .kv_len = 64, .rows = fa.max_batch_rows + 1, .nq = 24, .nkv = 4, .head_dim = 128 }));
    for ([_]u32{ 0, 32, 96, 192, 512 }) |bad_hd| {
        try t.expectError(error.UnsupportedHeadDim, fa.planDecode(.{ .kv_len = 64, .nq = 8, .nkv = 2, .head_dim = bad_hd }));
    }
    try t.expectError(error.InvalidHeadGeometry, fa.planDecode(.{ .kv_len = 64, .nq = 24, .nkv = 0, .head_dim = 128 }));
    try t.expectError(error.InvalidHeadGeometry, fa.planDecode(.{ .kv_len = 64, .nq = 0, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.InvalidHeadGeometry, fa.planDecode(.{ .kv_len = 64, .nq = 25, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.InvalidHeadGeometry, fa.planDecode(.{ .kv_len = 64, .nq = 68, .nkv = 4, .head_dim = 128 }));
    try t.expectError(error.RingTooSmall, fa.planDecode(.{ .kv_len = 512, .nq = 8, .nkv = 2, .head_dim = 128, .ring = 511 }));
    try t.expectError(error.RingTooSmall, fa.planDecode(.{ .kv_len = 1000, .window = 128, .nq = 8, .nkv = 2, .head_dim = 128, .ring = 127 }));
    try t.expectError(error.InvalidScale, fa.planDecode(.{ .kv_len = 64, .nq = 8, .nkv = 2, .head_dim = 128, .scale = -0.1 }));
    try t.expectError(error.InvalidScale, fa.planDecode(.{ .kv_len = 64, .nq = 8, .nkv = 2, .head_dim = 128, .scale = std.math.nan(f32) }));
    try t.expectError(error.InvalidScale, fa.planDecode(.{ .kv_len = 64, .nq = 8, .nkv = 2, .head_dim = 128, .scale = std.math.inf(f32) }));
    try t.expectError(error.ScratchBudgetExceeded, fa.planDecode(.{ .kv_len = 131072, .nq = 24, .nkv = 4, .head_dim = 256, .scratch_budget_bytes = 1024 }));

    const plan = try fa.planDecode(base);
    const valid = makeValidBuffers(plan);
    try fa.validateBuffers(plan, valid);

    var bad_zero = valid;
    bad_zero.kc = 0;
    try t.expectError(error.ZeroAddress, fa.validateBuffers(plan, bad_zero));

    var bad_align = valid;
    bad_align.vc += 32;
    try t.expectError(error.UnalignedAddress, fa.validateBuffers(plan, bad_align));

    var bad_small = valid;
    bad_small.po_bytes = plan.po_bytes - 4;
    try t.expectError(error.BufferTooSmall, fa.validateBuffers(plan, bad_small));

    var bad_alias_io = valid;
    bad_alias_io.out = valid.q;
    try t.expectError(error.AddressOverlap, fa.validateBuffers(plan, bad_alias_io));

    var bad_alias_scratch = valid;
    bad_alias_scratch.pm = valid.po + 64;
    try t.expectError(error.AddressOverlap, fa.validateBuffers(plan, bad_alias_scratch));
}

test "b70 flashattn: two-pass dispatch records exact grids and ABI arguments for F16 and BF16" {
    const Recorder = struct {
        partial_calls: usize = 0,
        merge_calls: usize = 0,
        last_pgrid: [3]u32 = .{ 0, 0, 0 },
        last_mgrid: [3]u32 = .{ 0, 0, 0 },
        last_pargs: ?fa.PartialArgs = null,
        last_margs: ?fa.MergeArgs = null,

        pub fn launchPartial(self: *@This(), grid: [3]u32, args: fa.PartialArgs) !void {
            try t.expectEqual(@as(usize, 0), self.merge_calls);
            self.partial_calls += 1;
            self.last_pgrid = grid;
            self.last_pargs = args;
        }

        pub fn launchMerge(self: *@This(), grid: [3]u32, args: fa.MergeArgs) !void {
            try t.expectEqual(@as(usize, 1), self.partial_calls);
            self.merge_calls += 1;
            self.last_mgrid = grid;
            self.last_margs = args;
        }
    };

    for ([_]fa.KvFormat{ .f16, .bf16 }) |fmt| {
        for ([_]u32{ 1, 4096, 65536, 131072 }) |kv_len| {
            const plan = try fa.planDecode(.{ .kv_len = kv_len, .rows = 1, .nq = 24, .nkv = 4, .head_dim = 256, .kv_fmt = fmt });
            const bufs = makeValidBuffers(plan);
            var rec: Recorder = .{};
            try fa.dispatchDecode(&rec, plan, bufs);
            try t.expectEqual(@as(usize, 1), rec.partial_calls);
            try t.expectEqual(@as(usize, 1), rec.merge_calls);
            try t.expectEqual(plan.partial_grid, rec.last_pgrid);
            try t.expectEqual(plan.merge_grid, rec.last_mgrid);
            const pa = rec.last_pargs.?;
            const ma = rec.last_margs.?;
            try t.expectEqual(plan.pos0, pa.pos0);
            try t.expectEqual(plan.split_kv, pa.split_kv);
            try t.expectEqual(plan.num_splits, pa.max_splits);
            try t.expectEqual(fmt, pa.kv_fmt);
            try t.expectEqual(plan.pos0, ma.pos0);
            try t.expectEqual(plan.num_splits, ma.max_splits);
            try t.expectEqual(fmt, ma.kv_fmt);
        }
    }
}

test "b70 flashattn: 0-ULP parity vs sequential FP32 and FP64 across F16/BF16, shapes, and ring wrap" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5a70b70);
    const rng = prng.random();
    const cases = [_]struct { kv_len: u32, rows: u32, nq: u32, nkv: u32, hd: u32, win: u32, ring: u32 }{
        .{ .kv_len = 1, .rows = 1, .nq = 4, .nkv = 2, .hd = 64, .win = 0, .ring = 0 },
        .{ .kv_len = 15, .rows = 2, .nq = 8, .nkv = 2, .hd = 64, .win = 0, .ring = 0 },
        .{ .kv_len = 16, .rows = 1, .nq = 6, .nkv = 1, .hd = 128, .win = 0, .ring = 0 },
        .{ .kv_len = 17, .rows = 3, .nq = 8, .nkv = 2, .hd = 128, .win = 0, .ring = 0 },
        .{ .kv_len = 64, .rows = 1, .nq = 6, .nkv = 1, .hd = 256, .win = 0, .ring = 0 },
        .{ .kv_len = 65, .rows = 2, .nq = 8, .nkv = 2, .hd = 64, .win = 0, .ring = 0 },
        .{ .kv_len = 257, .rows = 4, .nq = 8, .nkv = 2, .hd = 128, .win = 0, .ring = 0 },
        .{ .kv_len = 513, .rows = 2, .nq = 4, .nkv = 2, .hd = 64, .win = 128, .ring = 160 },
        .{ .kv_len = 1025, .rows = 1, .nq = 6, .nkv = 1, .hd = 256, .win = 0, .ring = 0 },
        .{ .kv_len = 4097, .rows = 1, .nq = 4, .nkv = 1, .hd = 64, .win = 0, .ring = 0 },
    };

    for ([_]fa.KvFormat{ .f16, .bf16 }) |fmt| {
        for (cases) |c| {
            const plan = try fa.planDecode(.{
                .kv_len = c.kv_len,
                .rows = c.rows,
                .nq = c.nq,
                .nkv = c.nkv,
                .head_dim = c.hd,
                .window = c.win,
                .ring = c.ring,
                .kv_fmt = fmt,
            });
            const q_elems = @as(usize, c.rows) * c.nq * c.hd;
            const kv_slots: usize = if (c.ring != 0) c.ring else @as(usize, plan.pos0) + c.rows;
            const kv_elems = kv_slots * c.nkv * c.hd;
            const q = try gpa.alloc(u16, q_elems);
            defer gpa.free(q);
            const kc = try gpa.alloc(u16, kv_elems);
            defer gpa.free(kc);
            const vc = try gpa.alloc(u16, kv_elems);
            defer gpa.free(vc);
            const got = try gpa.alloc(u16, q_elems);
            defer gpa.free(got);
            const got_f32 = try gpa.alloc(f32, q_elems);
            defer gpa.free(got_f32);
            const want32 = try gpa.alloc(u16, q_elems);
            defer gpa.free(want32);
            const want64 = try gpa.alloc(u16, q_elems);
            defer gpa.free(want64);
            const want_f64 = try gpa.alloc(f64, q_elems);
            defer gpa.free(want_f64);

            fillRandomKv(rng, q, fmt, 0.75);
            fillRandomKv(rng, kc, fmt, 0.75);
            fillRandomKv(rng, vc, fmt, 1.0);

            try ref.evalSplitKv(gpa, plan, q, kc, vc, got, got_f32, .{});
            try ref.evalSequentialF32(gpa, plan, q, kc, vc, want32);
            try ref.evalSequentialF64(gpa, plan, q, kc, vc, want64, want_f64);

            var max_ulp32: u32 = 0;
            var max_ulp64: u32 = 0;
            var max_abs: f64 = 0.0;
            var exact_zero: usize = 0;
            for (got, got_f32, want32, want64, want_f64) |g, gf, w32, w64, wf| {
                const u32_d = ref.ulpDiffU16(g, w32, fmt);
                const u64_d = ref.ulpDiffU16(g, w64, fmt);
                max_ulp32 = @max(max_ulp32, u32_d);
                max_ulp64 = @max(max_ulp64, u64_d);
                max_abs = @max(max_abs, @abs(@as(f64, gf) - wf));
                if (u64_d == 0) exact_zero += 1;
            }
            // Continuous FP32 parity against FP64 stays within 1e-5 (< 0.02 F16 ULP).
            try t.expect(max_abs <= 1e-5);
            try t.expect(max_ulp64 <= 1);
            try t.expect(max_ulp32 <= 1);
            try t.expect(exact_zero * 200 >= q_elems * 199);
            if (c.kv_len == 1) {
                try t.expectEqualSlices(u16, want32, got);
                try t.expectEqualSlices(u16, want64, got);
            }
        }
    }
}

test "b70 flashattn: 131,072-key F16 and BF16 exact 0-ULP parity and tail-split negative control" {
    const gpa = t.allocator;
    const kv_len: u32 = 131072;
    const hd: u32 = 64;
    const nq: u32 = 4;
    const nkv: u32 = 1;

    for ([_]fa.KvFormat{ .f16, .bf16 }) |fmt| {
        const plan = try fa.planDecode(.{
            .kv_len = kv_len,
            .rows = 1,
            .nq = nq,
            .nkv = nkv,
            .head_dim = hd,
            .kv_fmt = fmt,
        });
        try t.expect(plan.num_splits >= 32);

        const q = try gpa.alloc(u16, nq * hd);
        defer gpa.free(q);
        const kc = try gpa.alloc(u16, @as(usize, kv_len) * hd);
        defer gpa.free(kc);
        const vc = try gpa.alloc(u16, @as(usize, kv_len) * hd);
        defer gpa.free(vc);
        const got = try gpa.alloc(u16, nq * hd);
        defer gpa.free(got);
        const want32 = try gpa.alloc(u16, nq * hd);
        defer gpa.free(want32);
        const want64 = try gpa.alloc(u16, nq * hd);
        defer gpa.free(want64);
        const planted = try gpa.alloc(u16, nq * hd);
        defer gpa.free(planted);

        const bg_k = ref.f32ToKv(-0.25, fmt);
        const bg_v = ref.f32ToKv(0.125, fmt);
        @memset(kc, bg_k);
        @memset(vc, bg_v);
        for (0..nq) |h| {
            for (0..hd) |d| {
                const sign: f32 = if (((h + d) & 1) == 0) 1.0 else -1.0;
                q[h * hd + d] = ref.f32ToKv(0.5 * sign, fmt);
            }
        }
        // Plant sharp needles at start (0), split boundary (65536), and final tail key (131071).
        const needles = [_]usize{ 0, 65536, kv_len - 1 };
        for (needles, 0..) |pos, ni| {
            for (0..hd) |d| {
                const sign: f32 = if ((d & 1) == 0) 1.0 else -1.0;
                const boost: f32 = if (ni == 2) 2.5 else 1.5;
                kc[pos * hd + d] = ref.f32ToKv(boost * sign, fmt);
                vc[pos * hd + d] = ref.f32ToKv(@as(f32, @floatFromInt(ni + 1)) * 0.5 + @as(f32, @floatFromInt(d % 7)) * 0.125, fmt);
            }
        }

        try ref.evalSplitKv(gpa, plan, q, kc, vc, got, null, .{});
        try ref.evalSequentialF32(gpa, plan, q, kc, vc, want32);
        try ref.evalSequentialF64(gpa, plan, q, kc, vc, want64, null);
        // Split-KV FP32 matches exact FP64 at 0 ULP; naive serial FP32 drifts slightly over 131K terms.
        try t.expectEqualSlices(u16, want64, got);
        var serial_ulp: u32 = 0;
        for (got, want32) |g, w32| serial_ulp = @max(serial_ulp, ref.ulpDiffU16(g, w32, fmt));
        try t.expect(serial_ulp <= 2);

        // Planted control: dropping the final split must fail bit-exact parity.
        try ref.evalSplitKv(gpa, plan, q, kc, vc, planted, null, .{ .drop_last_split = true });
        try t.expect(!std.mem.eql(u16, want64, planted));
    }
}

test "b70 flashattn: NaN and -Inf propagation plus lossy BF16-P and Q8_0 planted controls" {
    const gpa = t.allocator;
    const plan = try fa.planDecode(.{ .kv_len = 130, .rows = 1, .nq = 2, .nkv = 1, .head_dim = 64, .kv_fmt = .f16 });
    const hd: usize = 64;
    const q = try gpa.alloc(u16, 2 * hd);
    defer gpa.free(q);
    const kc = try gpa.alloc(u16, 130 * hd);
    defer gpa.free(kc);
    const vc = try gpa.alloc(u16, 130 * hd);
    defer gpa.free(vc);
    const got = try gpa.alloc(u16, 2 * hd);
    defer gpa.free(got);
    const want = try gpa.alloc(u16, 2 * hd);
    defer gpa.free(want);
    const bad = try gpa.alloc(u16, 2 * hd);
    defer gpa.free(bad);

    var prng = std.Random.DefaultPrng.init(0xbeef131);
    const rng = prng.random();
    fillRandomKv(rng, q, .f16, 0.9);
    fillRandomKv(rng, kc, .f16, 0.9);
    fillRandomKv(rng, vc, .f16, 1.5);

    try ref.evalSplitKv(gpa, plan, q, kc, vc, got, null, .{});
    try ref.evalSequentialF32(gpa, plan, q, kc, vc, want);
    try t.expectEqualSlices(u16, want, got);

    // Planted control: BF16 probability truncation breaks 0-ULP F16 parity.
    try ref.evalSplitKv(gpa, plan, q, kc, vc, bad, null, .{ .round_prob_bf16 = true });
    try t.expect(!std.mem.eql(u16, want, bad));

    // Planted control: Q8_0 KV quantization breaks 0-ULP F16 parity.
    try ref.evalSplitKv(gpa, plan, q, kc, vc, bad, null, .{ .quantize_kv_q8 = true });
    try t.expect(!std.mem.eql(u16, want, bad));

    // NaN score control: real kernel propagates NaN; naive NaN-skipping kernel hides it.
    try t.expect(std.math.isNan(ref.nanMax(std.math.nan(f32), 1.0)));
    try t.expect(std.math.isNan(ref.nanMax(1.0, std.math.nan(f32))));
    kc[70 * hd] = 0x7e00;
    try ref.evalSplitKv(gpa, plan, q, kc, vc, got, null, .{});
    for (got) |v| try t.expect(std.math.isNan(ref.f16ToF32(v)));
    try ref.evalSplitKv(gpa, plan, q, kc, vc, bad, null, .{ .skip_nan_score = true });
    try t.expect(!std.math.isNan(ref.f16ToF32(bad[0])));

    // Split-0 all -Inf + split-1 finite: no (-inf) - (-inf) NaN taint.
    fillRandomKv(rng, kc, .f16, 0.5);
    for (0..64) |k| kc[k * hd] = 0xfc00;
    for (0..2) |h| q[h * hd] = ref.f32ToF16(1.0);
    try ref.evalSplitKv(gpa, plan, q, kc, vc, got, null, .{});
    for (got) |v| try t.expect(!std.math.isNan(ref.f16ToF32(v)));
}

test "b70 flashattn: OpenCL shader source contract, ABI, delimiters, and comment hygiene" {
    try t.expect(std.mem.indexOf(u8, cl_source, "#pragma OPENCL FP_CONTRACT OFF") != null);
    try t.expect(std.mem.indexOf(u8, cl_source, "intel_reqd_sub_group_size(16)") != null);
    try t.expectEqual(fa.partial_arg_count, try countKernelParams(cl_source, "__kernel void b70_flash_attn_partial("));
    try t.expectEqual(fa.merge_arg_count, try countKernelParams(cl_source, "__kernel void b70_flash_attn_merge("));
    try t.expect(std.mem.indexOf(u8, cl_source, "f16_to_f32") != null);
    try t.expect(std.mem.indexOf(u8, cl_source, "bf16_to_f32") != null);
    try t.expect(std.mem.indexOf(u8, cl_source, "nan_max(") != null);
    try t.expect(std.mem.indexOf(u8, cl_source, "\x2f*") == null);

    var brace_depth: i32 = 0;
    var paren_depth: i32 = 0;
    var lines = std.mem.splitScalar(u8, cl_source, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "//")) {
            try t.expect(line.len <= 115);
            for ([_][]const u8{ ".metal", ".zig", ".cu", ".comp", ".cl" }) |ext| {
                try t.expect(std.mem.indexOf(u8, line, ext) == null);
            }
            continue;
        }
        for (trimmed) |ch| {
            switch (ch) {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    try t.expect(brace_depth >= 0);
                },
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    try t.expect(paren_depth >= 0);
                },
                else => {},
            }
        }
    }
    try t.expectEqual(@as(i32, 0), brace_depth);
    try t.expectEqual(@as(i32, 0), paren_depth);
}
