//! Host unit tests for FITQ 2.0 grouped MoE ABI, MockEnc guards, and exact shader symbol checks.
const std = @import("std");
const moe = @import("fitq2_moe_metal.zig");
const sources = @import("kernel_sources");
const records = @import("moe_records");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

const FakeBuf = struct { id: usize, len: usize };
const FakeRef = struct { buf: FakeBuf, off: usize, len: usize };
const Grid = struct { width: u32, height: u32, depth: u32 };
const MockEnc = struct {
    calls: usize = 0,
    dispatches: usize = 0,
    last_grid: Grid = .{ .width = 0, .height = 0, .depth = 0 },
    last_tg: u32 = 0,
    last_split_k: u32 = 0,
    pub fn setPipeline(self: *@This(), _: u8) void {
        self.calls += 1;
    }
    pub fn setBuffer(self: *@This(), _: FakeBuf, _: usize, _: u32) void {
        self.calls += 1;
    }
    pub fn setValue(self: *@This(), val: anytype, _: u32) void {
        self.calls += 1;
        if (@TypeOf(val) == moe.GroupedMoeArgs) self.last_split_k = val.split_k;
    }
    pub fn dispatchGroups(self: *@This(), grid: Grid, tg: Grid) void {
        self.calls += 1;
        self.dispatches += 1;
        self.last_grid = grid;
        self.last_tg = tg.width;
    }
};

fn isIdent(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn hasExactKernelDef(src: []const u8, sym: []const u8, threads: u32) bool {
    var attr_buf: [128]u8 = undefined;
    const attr = std.fmt.bufPrint(&attr_buf, "max_total_threads_per_threadgroup({d})]]\nvoid {s}(", .{ threads, sym }) catch return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, attr)) |at| {
        if (at == 0 or !isIdent(src[at - 1])) return true;
        pos = at + 1;
    }
    return false;
}

fn hasExactSymbol(src: []const u8, sym: []const u8) bool {
    if (sym.len == 0) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, sym)) |at| {
        const end = at + sym.len;
        if ((at == 0 or !isIdent(src[at - 1])) and (end == src.len or !isIdent(src[end]))) return true;
        pos = at + 1;
    }
    return false;
}

test "FITQ2 MOE host: ABI, split-K law, pruned inter shapes, and kernel selection" {
    try equal(@as(usize, 40), @sizeOf(moe.ExpertDesc));
    try equal(@as(usize, 8), @alignOf(moe.ExpertDesc));
    try equal(@as(usize, 152), @sizeOf(moe.GroupedMoeArgs));
    try equal(@as(usize, 8), @alignOf(moe.GroupedMoeArgs));
    try equal(@as(usize, 64), @offsetOf(moe.GroupedMoeArgs, "w0_bytes"));
    try equal(@as(usize, 72), @offsetOf(moe.GroupedMoeArgs, "w1_bytes"));
    try equal(@as(usize, 80), @offsetOf(moe.GroupedMoeArgs, "s_bytes"));
    try equal(@as(usize, 88), @offsetOf(moe.GroupedMoeArgs, "sin_bytes"));
    try equal(@as(usize, 96), @offsetOf(moe.GroupedMoeArgs, "sout_bytes"));
    try equal(@as(usize, 104), @offsetOf(moe.GroupedMoeArgs, "x_bytes"));
    try equal(@as(usize, 112), @offsetOf(moe.GroupedMoeArgs, "y_bytes"));
    try equal(@as(usize, 120), @offsetOf(moe.GroupedMoeArgs, "p_bytes"));
    try equal(@as(usize, 128), @offsetOf(moe.GroupedMoeArgs, "out_bytes"));
    try equal(@as(usize, 136), @offsetOf(moe.GroupedMoeArgs, "wt_bytes"));
    try equal(@as(usize, 144), @offsetOf(moe.GroupedMoeArgs, "num_jobs"));
    try equal(@as(usize, 40), @sizeOf(moe.GroupedJob));
    try equal(@as(u32, 8), moe.chooseSplitK(7168, 1536, 10, 9));
    try equal(@as(u32, 8), moe.chooseSplitK(1536, 7168, 10, 9));
    try equal(@as(u32, 12), moe.chooseSplitK(3072, 1536, 10, 9));
    try equal(@as(u32, 24), moe.chooseSplitK(1536, 3072, 10, 9));
    try equal(@as(u32, 4), moe.chooseSplitK(5632, 7168, 10, 12));
    try equal(@as(u32, 4), moe.chooseSplitK(7168, 5632, 10, 14));
    try equal(@as(u32, 4), moe.chooseSplitK(7168, 1536, 10, 15));
    try equal(@as(u32, 8), moe.chooseSplitK(256, 128, 10, 9));
    for ([_]u32{ 1792, 2048, 3072, 4096, 5632, 6912, 7168 }) |inter| {
        const a = moe.GroupedMoeArgs{ .n = inter, .k = 1536, .rows = 1, .top_k = 10, .split_k = moe.chooseSplitK(inter, 1536, 10, 9), .code = 9, .num_experts = 16 };
        const e = try moe.gemvKernel(a);
        const g = try moe.gemvGrid(a, e.symbol);
        try expect(g[0] >= 1 and g[1] == 10 and g[2] == a.split_k);
    }
    const down_l40 = moe.GroupedMoeArgs{ .n = 1536, .k = 7168, .rows = 1, .top_k = 10, .split_k = 8, .code = 9, .num_experts = 16 };
    try expect(std.mem.eql(u8, (try moe.gemvKernel(down_l40)).symbol, "tf_fitq2_moe_gemv_fq3p5_4r_sg1"));
    try expect(std.mem.eql(u8, (try moe.groupedKernel(2, down_l40)).symbol, "tf_fitq2_moe_gemv_fq3p5_grp_b2"));
    try expect(std.mem.eql(u8, (try moe.groupedKernel(4, down_l40)).symbol, "tf_fitq2_moe_gemv_fq3p5_grp_b4"));
    var bad = down_l40;
    bad.split_k = 0;
    try std.testing.expectError(error.InvalidSplitK, moe.gemvKernel(bad));
    bad.split_k = 4;
    bad.code = 10;
    try std.testing.expectError(error.BadCode, moe.gemvKernel(bad));
    try std.testing.expectError(error.BadShape, moe.groupedKernel(3, down_l40));
}

test "FITQ2 MOE host: MockEnc rejects split_k=0, aliasing, and misaligned descriptors with zero calls" {
    const pool = FakeBuf{ .id = 777, .len = 1 << 24 };
    const w0 = FakeRef{ .buf = pool, .off = 0, .len = 114688 };
    const w1 = FakeRef{ .buf = pool, .off = 131072, .len = 114688 };
    const s = FakeRef{ .buf = pool, .off = 262144, .len = 4096 };
    const descs = FakeRef{ .buf = pool, .off = 270336, .len = 160 };
    const route = FakeRef{ .buf = pool, .off = 278528, .len = 120 };
    const x = FakeRef{ .buf = pool, .off = 286720, .len = 8192 };
    const y = FakeRef{ .buf = pool, .off = 327680, .len = 2048 };
    const p = FakeRef{ .buf = pool, .off = 360448, .len = 8192 };
    const signs = FakeRef{ .buf = pool, .off = 458752, .len = 256 };
    const wt = FakeRef{ .buf = pool, .off = 466944, .len = 8 };
    var enc = MockEnc{};
    const sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1";
    const a0 = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 0, .code = 9, .num_experts = 4 };
    try std.testing.expectError(error.InvalidSplitK, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, y, p, a0));
    try std.testing.expectError(error.InvalidSplitK, moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, x, a0));
    try std.testing.expectError(error.InvalidSplitK, moe.encodeReduceRot128(&enc, 0, p, y, signs, descs, route, y, a0));
    try equal(@as(usize, 0), enc.calls);
    const a1 = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 4 };
    try std.testing.expectError(error.AliasedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, x, p, a1));
    try std.testing.expectError(error.MisalignedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, .{ .buf = pool, .off = 270340, .len = 160 }, route, x, y, p, a1));
    try std.testing.expectError(error.MisalignedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, .{ .buf = pool, .off = 278530, .len = 8 }, x, y, p, a1));
    var a1_c12 = a1;
    a1_c12.code = 12;
    try std.testing.expectError(error.BadCode, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, y, p, a1_c12));
    try std.testing.expectError(error.BadCode, moe.encodeGemv(&enc, 0, "tf_fitq2_moe_gemv_fq3p5_grp_b2", w0, w1, s, descs, route, x, y, p, a1));
    try std.testing.expectError(error.BadCode, moe.encodeGemv(&enc, 0, "tf_fitq2_moe_mid_swiglu", w0, w1, s, descs, route, x, y, p, a1));
    try std.testing.expectError(error.AliasedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, .{ .buf = pool, .off = 28672, .len = 2048 }, p, a1));
    try std.testing.expectError(error.AliasedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, .{ .buf = pool, .off = s.off + 1024, .len = 2048 }, p, a1));
    var a_ne0 = a1;
    a_ne0.num_experts = 0;
    try std.testing.expectError(error.BadShape, moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, x, a_ne0));
    try std.testing.expectError(error.MisalignedBuffer, moe.encodeWeightedCombine(&enc, 0, .{ .buf = pool, .off = y.off + 2, .len = 2048 }, wt, x, a1));
    try std.testing.expectError(error.MisalignedBuffer, moe.encodeWeightedCombine(&enc, 0, y, .{ .buf = pool, .off = wt.off + 2, .len = 8 }, x, a1));
    try equal(@as(usize, 0), enc.calls);
    try moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, y, x, a1);
    try equal(@as(usize, 1), enc.dispatches);
    try equal(Grid{ .width = 8, .height = 2, .depth = 1 }, enc.last_grid);
    try equal(@as(u32, 32), enc.last_tg);
    try equal(@as(u32, 1), enc.last_split_k);
    const a4 = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 4, .code = 9, .num_experts = 4 };
    const before_bad = enc.calls;
    try std.testing.expectError(error.AliasedBuffer, moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, y, x, a4));
    try std.testing.expectError(error.AliasedBuffer, moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, p, a4));
    try std.testing.expectError(error.AliasedBuffer, moe.encodeReduceRot128(&enc, 0, p, y, signs, descs, route, p, a4));
    try std.testing.expectError(error.AliasedBuffer, moe.encodeWeightedCombine(&enc, 0, y, wt, y, a4));
    try equal(before_bad, enc.calls);
    try moe.encodeGemv(&enc, 0, sym, w0, w1, s, descs, route, x, x, p, a4);
    try equal(@as(usize, 2), enc.dispatches);
    try equal(Grid{ .width = 8, .height = 2, .depth = 4 }, enc.last_grid);
    try equal(@as(u32, 4), enc.last_split_k);
    try moe.encodeGroupedGemv(&enc, 0, 2, w0, w1, s, descs, route, 3, x, x, p, a4);
    try equal(@as(usize, 3), enc.dispatches);
    try equal(Grid{ .width = 1, .height = 3, .depth = 4 }, enc.last_grid);
    try equal(@as(u32, 128), enc.last_tg);
    try moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, x, a4);
    try equal(@as(usize, 4), enc.dispatches);
    try equal(Grid{ .width = 1, .height = 2, .depth = 1 }, enc.last_grid);
    try moe.encodeWeightedCombine(&enc, 0, y, wt, x, a4);
    try equal(@as(usize, 5), enc.dispatches);
    try equal(Grid{ .width = 2, .height = 1, .depth = 1 }, enc.last_grid);
    const before_ovf = enc.calls;
    var a_bad_act = a4;
    a_bad_act.act_kind = 2;
    try std.testing.expectError(error.BadCode, moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, x, a_bad_act));
    var a_gn_ovf = a4;
    a_gn_ovf.act_kind = 1;
    a_gn_ovf.n = 0x80000000;
    try std.testing.expectError(error.Overflow, moe.encodeMidEpilogue(&enc, 0, p, y, signs, descs, descs, route, x, a_gn_ovf));
    var a_sl_ovf = a4;
    a_sl_ovf.rows = 0x10000;
    a_sl_ovf.top_k = 0x10000;
    try std.testing.expectError(error.Overflow, moe.encodeReduceRot128(&enc, 0, p, y, signs, descs, route, x, a_sl_ovf));
    try std.testing.expectError(error.Overflow, moe.encodeWeightedCombine(&enc, 0, y, wt, x, a_sl_ovf));
    var a_tot_ovf = a4;
    a_tot_ovf.rows = 0x100000;
    a_tot_ovf.n = 0x1000;
    try std.testing.expectError(error.Overflow, moe.encodeWeightedCombine(&enc, 0, y, wt, x, a_tot_ovf));
    try equal(before_ovf, enc.calls);
}

test "FITQ2 MOE host: MockEnc rejects truncated spans, overflowing offsets, and split_k=1 BF16 intermediates with zero calls" {
    const big = FakeBuf{ .id = 1, .len = 1 << 24 };
    const tiny = FakeBuf{ .id = 2, .len = 1 };
    const R = struct {
        fn at(b: FakeBuf, off: usize) FakeRef {
            return .{ .buf = b, .off = off, .len = if (off <= b.len) b.len - off else 0 };
        }
    };
    const B = R.at(big, 0);
    const T = R.at(tiny, 0);
    var enc = MockEnc{};
    const sym = "tf_fitq2_moe_gemv_fq3p5_ns_sg1";
    const ga = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 4 };
    const ma = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 4, .has_in_signs = 1, .has_out_signs = 1 };
    const ca = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 4 };
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, T, B, B, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, T, B, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, T, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, B, T, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, B, B, T, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, T, B, B, 1, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, T, B, 1, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, B, T, 1, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, B, B, 1, T, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, B, B, 1, B, T, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, T, B, B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, T, B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, B, T, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, B, B, T, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, B, B, B, T, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, B, B, B, B, T, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, T, B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, B, T, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, B, B, T, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, B, B, B, T, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, B, B, B, B, T, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeWeightedCombine(&enc, 0, T, B, B, ca));
    try std.testing.expectError(error.ShortBuffer, moe.encodeWeightedCombine(&enc, 0, B, T, B, ca));
    try std.testing.expectError(error.ShortBuffer, moe.encodeWeightedCombine(&enc, 0, B, B, T, ca));
    const a64 = moe.GroupedMoeArgs{ .n = 16, .k = 16, .rows = 1, .top_k = 1, .split_k = 1, .code = 9, .num_experts = 1, .out_f32 = 1 };
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, B, B, T, B, a64));
    const huge = std.math.maxInt(u64) - 4;
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, B, B, R.at(big, huge), B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, B, R.at(big, huge), 1, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, R.at(big, huge), B, B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, R.at(big, huge), B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeWeightedCombine(&enc, 0, B, B, R.at(big, huge), ca));
    var ma0 = ma;
    ma0.out_f32 = 0;
    try std.testing.expectError(error.NonFp32Intermediate, moe.encodeMidEpilogue(&enc, 0, B, B, B, B, B, B, B, ma0));
    try std.testing.expectError(error.NonFp32Intermediate, moe.encodeReduceRot128(&enc, 0, B, B, B, B, B, B, ma0));
    const V1 = FakeRef{ .buf = big, .off = 0, .len = 1 };
    const V2 = FakeRef{ .buf = big, .off = big.len - 4, .len = 64 };
    const a64f = moe.GroupedMoeArgs{ .n = 16, .k = 16, .rows = 1, .top_k = 1, .split_k = 1, .code = 9, .num_experts = 1, .out_f32 = 1 };
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, B, B, B, B, V1, B, a64f));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, B, B, V1, B, B, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, B, B, B, B, V1, 1, B, B, B, ga));
    try std.testing.expectError(error.ShortBuffer, moe.encodeMidEpilogue(&enc, 0, B, B, V1, B, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeReduceRot128(&enc, 0, B, B, V1, B, B, B, ma));
    try std.testing.expectError(error.ShortBuffer, moe.encodeWeightedCombine(&enc, 0, B, V1, B, ca));
    try std.testing.expectError(error.ShortBuffer, moe.encodeGemv(&enc, 0, sym, V2, B, B, B, B, B, B, B, ga));
    try equal(@as(usize, 0), enc.calls);
    const w_one: usize = @intCast(try moe.payloadBytes(256, 256, 9));
    const w0s = FakeRef{ .buf = FakeBuf{ .id = 3, .len = w_one }, .off = 0, .len = w_one };
    const w1s = FakeRef{ .buf = FakeBuf{ .id = 4, .len = w_one }, .off = 0, .len = w_one };
    const pos = FakeBuf{ .id = 5, .len = 1 << 20 };
    const ps = FakeRef{ .buf = pos, .off = 0, .len = 4096 };
    const pd = FakeRef{ .buf = pos, .off = 8192, .len = 256 };
    const pr = FakeRef{ .buf = pos, .off = 16384, .len = 256 };
    const px = FakeRef{ .buf = pos, .off = 32768, .len = 4096 };
    const py = FakeRef{ .buf = pos, .off = 65536, .len = 4096 };
    const pp = FakeRef{ .buf = pos, .off = 131072, .len = 65536 };
    const po = FakeRef{ .buf = pos, .off = 262144, .len = 4096 };
    const ga2 = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 2 };
    const g4 = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 4, .code = 9, .num_experts = 2 };
    var ok = MockEnc{};
    try moe.encodeGemv(&ok, 0, sym, w0s, w1s, ps, pd, pr, px, py, T, ga2);
    try moe.encodeGemv(&ok, 0, sym, w0s, w1s, ps, pd, pr, px, T, pp, g4);
    try moe.encodeMidEpilogue(&ok, 0, T, py, ps, pd, pd, pr, po, ga2);
    try moe.encodeReduceRot128(&ok, 0, T, py, ps, pd, pr, po, ga2);
    try moe.encodeMidEpilogue(&ok, 0, pp, T, ps, pd, pd, pr, po, g4);
    try moe.encodeReduceRot128(&ok, 0, pp, T, ps, pd, pr, po, g4);
    try equal(@as(usize, 6), ok.dispatches);
}

test "FITQ2 MOE host: grouped per_slot_x validates the per-slot X span" {
    const pool = FakeBuf{ .id = 42, .len = 1 << 20 };
    const w0 = FakeRef{ .buf = pool, .off = 0, .len = 114688 };
    const w1 = FakeRef{ .buf = pool, .off = 131072, .len = 114688 };
    const s = FakeRef{ .buf = pool, .off = 262144, .len = 4096 };
    const descs = FakeRef{ .buf = pool, .off = 270336, .len = 160 };
    const jobs = FakeRef{ .buf = pool, .off = 278528, .len = 40 };
    const x_rows_only = FakeRef{ .buf = pool, .off = 286720, .len = 1024 };
    const x_slots = FakeRef{ .buf = pool, .off = 286720, .len = 2048 };
    const y = FakeRef{ .buf = pool, .off = 327680, .len = 2048 };
    const p = FakeRef{ .buf = pool, .off = 360448, .len = 65536 };
    var enc = MockEnc{};
    const a = moe.GroupedMoeArgs{ .n = 256, .k = 256, .rows = 1, .top_k = 2, .split_k = 1, .code = 9, .num_experts = 4, .per_slot_x = 1 };
    try std.testing.expectError(error.ShortBuffer, moe.encodeGroupedGemv(&enc, 0, 2, w0, w1, s, descs, jobs, 1, x_rows_only, y, p, a));
    try equal(@as(usize, 0), enc.calls);
    try moe.encodeGroupedGemv(&enc, 0, 2, w0, w1, s, descs, jobs, 1, x_slots, y, p, a);
    try equal(@as(usize, 1), enc.dispatches);
}

test "FITQ2 MOE host: exact shader symbols, record metadata, and broken mutation rejections" {
    const src = sources.core_fitq2_moe_gemv;
    try equal(moe.entries.len, records.metal.len);
    for (moe.entries, records.metal) |entry, launch| {
        try expect(std.mem.startsWith(u8, launch.name, "Metal FITQ2 "));
        try expect(std.mem.startsWith(u8, launch.name["Metal FITQ2 ".len..], "tf_fitq2_moe_"));
        try expect(std.mem.endsWith(u8, launch.name, entry.symbol));
        try equal(entry.threads, launch.threads);
        try equal(entry.threads, launch.reserved);
        try equal(entry.tg_bytes, launch.tg_memory);
        try expect(launch.offline);
        try expect(entry.tg_bytes == 0);
        try expect(hasExactKernelDef(src, entry.symbol, entry.threads));
        var mut_buf: [96]u8 = undefined;
        const broken = try std.fmt.bufPrint(&mut_buf, "{s}_broken", .{entry.symbol});
        const mutated = try std.mem.replaceOwned(u8, std.testing.allocator, src, entry.symbol, broken);
        defer std.testing.allocator.free(mutated);
        try expect(!hasExactKernelDef(mutated, entry.symbol, entry.threads));
        try expect(!hasExactSymbol(mutated, entry.symbol));
    }
    try expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);
    try expect(std.mem.indexOf(u8, src, "#pragma clang fp reassociate(off)") != null);
    try expect(std.mem.indexOf(u8, src, "TF_FQ2_MOE_CTL_BAD_REPEAT") != null);
    try expect(std.mem.indexOf(u8, src, "TF_FQ2_MOE_CTL_MUTATE_IN") != null);
    try expect(std.mem.indexOf(u8, src, "TF_FQ2_MOE_CTL_FLUSH_NF") != null);
    try expect(std.mem.indexOf(u8, src, "TF_FQ2_MOE_CTL_F16_ACC") != null);
    const bad_macro = try std.mem.replaceOwned(u8, std.testing.allocator, src, "TF_FQ2_MOE_SIG", "TF_FQ2_MOE_SIG_broken");
    defer std.testing.allocator.free(bad_macro);
    try expect(!hasExactSymbol(bad_macro, "TF_FQ2_MOE_SIG"));
}
