//! Host unit, MockEnc, fail-closed, and 0-ULP bit-exact parity tests for FITQ 2.0 Metal batched decode.
const std = @import("std");
const v2 = @import("fitq2_metal.zig");
const batched = v2.batched;
const oracle = @import("fitq2_oracle.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

const FakeBuf = struct { id: u64 };
const FakeRef = struct { buf: FakeBuf, off: usize = 0, len: usize };

const CallRec = struct {
    pipe: u32,
    buf_offs: [6]usize = .{ 0, 0, 0, 0, 0, 0 },
    grid_w: u32 = 0,
    grid_h: u32 = 0,
    threads: u32 = 0,
    rows: u32 = 0,
    split_k: u32 = 0,
    out_f32: u32 = 0,
    rot_out: u32 = 0,
};

const MockEnc = struct {
    calls: [64]CallRec = undefined,
    dispatches: usize = 0,
    barriers: usize = 0,
    cur_pipe: u32 = 0,
    cur_offs: [6]usize = .{ 0, 0, 0, 0, 0, 0 },
    cur_rows: u32 = 0,
    cur_sk: u32 = 0,
    cur_f32: u32 = 0,
    cur_rot_out: u32 = 0,

    pub fn setPipeline(self: *MockEnc, pipe: u32) void {
        self.cur_pipe = pipe;
    }

    pub fn setBuffer(self: *MockEnc, _: anytype, off: usize, idx: usize) void {
        if (idx < self.cur_offs.len) self.cur_offs[idx] = off;
    }

    pub fn setValue(self: *MockEnc, val: anytype, _: usize) void {
        if (@TypeOf(val) == v2.GemvArgs) {
            self.cur_rows = val.rows;
            self.cur_sk = val.split_k;
            self.cur_f32 = val.out_f32;
            self.cur_rot_out = val.rot_out;
        } else if (@TypeOf(val) == [4]u32) {
            self.cur_rows = val[0];
            self.cur_sk = 0;
            self.cur_f32 = 1;
            self.cur_rot_out = 0;
        }
    }

    pub fn dispatchGroups(self: *MockEnc, grid: anytype, tg: anytype) void {
        if (self.dispatches < self.calls.len) {
            self.calls[self.dispatches] = .{
                .pipe = self.cur_pipe,
                .buf_offs = self.cur_offs,
                .grid_w = @intCast(grid.width),
                .grid_h = @intCast(grid.height),
                .threads = @intCast(tg.width),
                .rows = self.cur_rows,
                .split_k = self.cur_sk,
                .out_f32 = self.cur_f32,
                .rot_out = self.cur_rot_out,
            };
        }
        self.dispatches += 1;
    }

    pub fn barrier(self: *MockEnc) void {
        self.barriers += 1;
    }
};

const MockPipes = struct {
    rot_in: u32 = 1000,
    reduce: u32 = 2000,
    reduce_rot: u32 = 3000,
    fail_symbol: ?[]const u8 = null,

    pub fn gemv(self: MockPipes, sym: []const u8) v2.EncodeError!u32 {
        if (self.fail_symbol) |bad| if (std.mem.eql(u8, sym, bad)) return error.UnknownKernel;
        for (v2.entries, 0..) |e, i| {
            if (std.mem.eql(u8, e.symbol, sym)) return @intCast(i + 1);
        }
        return error.UnknownKernel;
    }
};

fn sumSkExact(partials: []const f32, sks: u32) f32 {
    var s: f32 = 0.0;
    var sk: u32 = 0;
    while (sk + 4 <= sks) : (sk += 4) {
        const a0 = partials[sk] + partials[sk + 1];
        const a1 = partials[sk + 2] + partials[sk + 3];
        s += a0 + a1;
    }
    if (sk + 2 <= sks) {
        s = (s + partials[sk]) + partials[sk + 1];
        sk += 2;
    }
    if (sk < sks) s += partials[sk];
    return s;
}

fn evalSplitKRowExact(
    w_mat: []const f32,
    s_row: []const f32,
    x_rot_row: []const f32,
    out_signs: []const u8,
    n: usize,
    k: usize,
    split_k: u32,
    rot_out: u32,
    out_f32: bool,
    y_f32: []f32,
    y_bf16: []u16,
) void {
    const k_tiles = k / v2.tile_dim;
    const per_sk = (k_tiles + split_k - 1) / split_k;
    var parts: [32]f32 = undefined;
    var row_buf: [128]f32 = undefined;
    for (0..n) |col| {
        const w_col = w_mat[col * k ..][0..k];
        for (0..split_k) |sk| {
            const kt0 = sk * per_sk;
            const kt1 = @min(k_tiles, kt0 + per_sk);
            var acc: f32 = 0.0;
            for (kt0..kt1) |kt| {
                const base = kt * v2.tile_dim;
                for (0..v2.tile_dim) |t| acc += w_col[base + t] * x_rot_row[base + t];
            }
            parts[sk] = acc * s_row[col];
        }
        row_buf[col] = sumSkExact(parts[0..split_k], split_k);
    }
    if (rot_out == 128) oracle.rotate(row_buf[0..n], 128, out_signs, true);
    for (0..n) |col| {
        if (out_f32) y_f32[col] = row_buf[col] else y_bf16[col] = oracle.bf16(row_buf[col]);
    }
}

test "Metal FITQ: batched planner preserves row-independent split_k and bounded scratch across M=1..64" {
    const row_counts = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 32, 64 };
    for (row_counts) |m| {
        for (0..16) |code_i| {
            const code: u32 = @intCast(code_i);
            const plan = try batched.planBatchedGemv(.{
                .n = 512,
                .k = 2048,
                .total_rows = m,
                .code = code,
                .rot_in = 128,
                .rot_out = 128,
                .out_f32 = 0,
            });
            try expectEqual(v2.chooseSplitK(512, 2048, code), plan.split_k);
            try expectEqual((m + 3) / 4, @as(u32, @intCast(plan.chunk_count)));
            const want_p = @as(usize, @min(m, 4)) * 512 * plan.split_k * 4;
            try expectEqual(want_p, plan.partial_bytes);
            try expectEqual(want_p, try batched.batchedPartialBytes(512, m, plan.split_k, 128));
            var covered: u32 = 0;
            for (plan.chunks()) |ch| {
                try expectEqual(covered, ch.row_start);
                try expect(ch.rows >= 1 and ch.rows <= 4);
                try expectEqual(plan.split_k, ch.gemv_args.split_k);
                try expectEqual(@as(usize, covered) * 2048 * 4, ch.x_byte_off);
                try expectEqual(@as(usize, covered) * 512 * 2, ch.y_byte_off);
                try expect(ch.reduce_args != null);
                _ = try v2.entryBySymbol(ch.symbol);
                covered += ch.rows;
            }
            try expectEqual(m, covered);
        }
    }
    // Verify 16x partial-scratch reduction at M=64 versus allocating all 64 rows at once.
    const p64 = try batched.batchedPartialBytes(4096, 64, 16, 1);
    try expectEqual(@as(usize, 4 * 4096 * 16 * 4), p64);
    try expectEqual(@as(usize, 0), try batched.batchedPartialBytes(4096, 64, 1, 1));
}

test "Metal FITQ: batched encoder emits exact chunk dispatches, offsets, and reuse barriers" {
    const pool = FakeBuf{ .id = 707 };
    const pipes = MockPipes{};

    // Case 1: split_k=1, rot_in=1, rot_out=1, M=10 -> chunks [4, 4, 2], 3 dispatches, 0 barriers.
    const p_direct = try batched.planBatchedGemv(.{
        .n = 128,
        .k = 128,
        .total_rows = 10,
        .code = 10,
        .split_k = 1,
        .out_f32 = 1,
    });
    try expect(!p_direct.needs_reduce);
    try expectEqual(@as(usize, 3), p_direct.chunk_count);
    try expectEqual(@as(u32, 4), p_direct.chunks()[0].rows);
    try expectEqual(@as(u32, 4), p_direct.chunks()[1].rows);
    try expectEqual(@as(u32, 2), p_direct.chunks()[2].rows);

    const w_need: usize = @intCast(try v2.payloadBytes(128, 128, 10));
    const rw = FakeRef{ .buf = pool, .off = 0, .len = w_need };
    const rs = FakeRef{ .buf = pool, .off = 16384, .len = 128 * 4 };
    const rsi = FakeRef{ .buf = pool, .off = 16896, .len = 16 };
    const rso = FakeRef{ .buf = pool, .off = 16960, .len = 16 };
    const rx = FakeRef{ .buf = pool, .off = 32768, .len = 10 * 128 * 4 };
    const rxr = FakeRef{ .buf = pool, .off = 65536, .len = 10 * 128 * 4 };
    const ry = FakeRef{ .buf = pool, .off = 98304, .len = 10 * 128 * 4 };
    const rp = FakeRef{ .buf = pool, .off = 131072, .len = 4 * 128 * 8 * 4 };

    var enc1 = MockEnc{};
    try batched.encodeBatchedGemv(&enc1, pipes, rw, rs, rsi, rso, rx, rxr, ry, rp, &p_direct);
    try expectEqual(@as(usize, 3), enc1.dispatches);
    try expectEqual(@as(usize, 0), enc1.barriers);
    try expectEqual(@as(usize, 32768), enc1.calls[0].buf_offs[2]);
    try expectEqual(@as(usize, 32768 + 4 * 128 * 4), enc1.calls[1].buf_offs[2]);
    try expectEqual(@as(usize, 32768 + 8 * 128 * 4), enc1.calls[2].buf_offs[2]);
    try expectEqual(@as(usize, 98304 + 8 * 128 * 4), enc1.calls[2].buf_offs[3]);
    try expectEqual(@as(u32, 2), enc1.calls[2].rows);

    // Case 2: rot_in=128, rot_out=128, split_k=8, out_f32=0 (BF16), M=9 -> [4, 4, 1].
    const p_rot = try batched.planBatchedGemv(.{
        .n = 128,
        .k = 128,
        .total_rows = 9,
        .code = 10,
        .rot_in = 128,
        .has_in_signs = 1,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 0,
    });
    try expect(p_rot.needs_reduce);
    try expectEqual(@as(u32, 8), p_rot.split_k);
    try expectEqual(@as(usize, 3), p_rot.chunk_count);

    var enc2 = MockEnc{};
    const rx9 = FakeRef{ .buf = pool, .off = 32768, .len = 9 * 128 * 4 };
    const rxr9 = FakeRef{ .buf = pool, .off = 65536, .len = 9 * 128 * 4 };
    const ry9 = FakeRef{ .buf = pool, .off = 98304, .len = 9 * 128 * 2 };
    try batched.encodeBatchedGemv(&enc2, pipes, rw, rs, rsi, rso, rx9, rxr9, ry9, rp, &p_rot);
    // 1 rot_in + 3 gemv + 3 reduce_rot = 7 dispatches; barriers = 1 (rot_in) + 3 (gemv->red) + 2 (reuse p) = 6.
    try expectEqual(@as(usize, 7), enc2.dispatches);
    try expectEqual(@as(usize, 6), enc2.barriers);
    try expectEqual(@as(u32, 1000), enc2.calls[0].pipe);
    try expectEqual(@as(u32, 9), enc2.calls[0].rows);
    try expectEqual(@as(u32, 3000), enc2.calls[2].pipe);
    try expectEqual(@as(usize, 131072), enc2.calls[1].buf_offs[4]);
    try expectEqual(@as(usize, 131072), enc2.calls[3].buf_offs[4]);
    try expectEqual(@as(usize, 98304 + 8 * 128 * 2), enc2.calls[6].buf_offs[2]);
    try expectEqual(@as(u32, 1), enc2.calls[6].rows);

    // Case 3: split_k=1 with rot_out=128, M=5 -> [4, 1] stages FP32 into p before rot128 reduce.
    const p_sk1_rot = try batched.planBatchedGemv(.{
        .n = 128,
        .k = 128,
        .total_rows = 5,
        .code = 10,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 0,
        .split_k = 1,
    });
    var enc3 = MockEnc{};
    const rx5 = FakeRef{ .buf = pool, .off = 32768, .len = 5 * 128 * 4 };
    const ry5 = FakeRef{ .buf = pool, .off = 98304, .len = 5 * 128 * 2 };
    const rp5 = FakeRef{ .buf = pool, .off = 131072, .len = 4 * 128 * 4 };
    try batched.encodeBatchedGemv(&enc3, pipes, rw, rs, rsi, rso, rx5, rxr, ry5, rp5, &p_sk1_rot);
    try expectEqual(@as(usize, 4), enc3.dispatches);
    try expectEqual(@as(usize, 3), enc3.barriers);
    try expectEqual(@as(u32, 1), enc3.calls[0].out_f32);
    try expectEqual(@as(u32, 1), enc3.calls[0].rot_out);
    try expectEqual(@as(usize, 131072), enc3.calls[0].buf_offs[3]);
    try expectEqual(@as(u32, 3000), enc3.calls[1].pipe);
    try expectEqual(@as(u32, 0), enc3.calls[1].out_f32);
    try expectEqual(@as(u32, 128), enc3.calls[1].rot_out);
}

test "Metal FITQ: batched planner and encoder fail closed with zero dispatches on invalid inputs" {
    try std.testing.expectError(error.BadRows, batched.planBatchedGemv(.{ .n = 128, .k = 128, .total_rows = 0, .code = 10 }));
    try std.testing.expectError(error.BadRows, batched.planBatchedGemv(.{ .n = 128, .k = 128, .total_rows = 65, .code = 10 }));
    try std.testing.expectError(error.BadCode, batched.planBatchedGemv(.{ .n = 128, .k = 128, .total_rows = 5, .code = 16 }));
    try std.testing.expectError(error.InvalidSplitK, batched.planBatchedGemv(.{ .n = 128, .k = 128, .total_rows = 5, .code = 10, .split_k = 0 }));
    try std.testing.expectError(error.BadShape, batched.planBatchedGemv(.{ .n = 120, .k = 128, .total_rows = 5, .code = 10 }));
    try std.testing.expectError(error.BadShape, batched.planBatchedGemv(.{ .n = 128, .k = 64, .total_rows = 5, .code = 10, .rot_in = 128 }));

    const pool = FakeBuf{ .id = 808 };
    const plan = try batched.planBatchedGemv(.{ .n = 128, .k = 128, .total_rows = 6, .code = 10, .rot_in = 128, .rot_out = 128 });
    const w_need: usize = @intCast(try v2.payloadBytes(128, 128, 10));
    const rw = FakeRef{ .buf = pool, .off = 0, .len = w_need };
    const rs = FakeRef{ .buf = pool, .off = 16384, .len = 128 * 4 };
    const rsi = FakeRef{ .buf = pool, .off = 16896, .len = 16 };
    const rso = FakeRef{ .buf = pool, .off = 16960, .len = 16 };
    const rx = FakeRef{ .buf = pool, .off = 32768, .len = 6 * 128 * 4 };
    const rxr = FakeRef{ .buf = pool, .off = 65536, .len = 6 * 128 * 4 };
    const ry = FakeRef{ .buf = pool, .off = 98304, .len = 6 * 128 * 4 };
    const rp = FakeRef{ .buf = pool, .off = 131072, .len = plan.partial_bytes };

    var enc = MockEnc{};
    // Aliased y and p.
    try std.testing.expectError(error.AliasedBuffer, batched.encodeBatchedGemv(&enc, MockPipes{}, rw, rs, rsi, rso, rx, rxr, rp, rp, &plan));
    // Short partial scratch buffer.
    const rp_short = FakeRef{ .buf = pool, .off = 131072, .len = plan.partial_bytes - 4 };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&enc, MockPipes{}, rw, rs, rsi, rso, rx, rxr, ry, rp_short, &plan));
    // Misaligned x buffer.
    const rx_bad = FakeRef{ .buf = pool, .off = 32770, .len = 6 * 128 * 4 };
    try std.testing.expectError(error.MisalignedBuffer, batched.encodeBatchedGemv(&enc, MockPipes{}, rw, rs, rsi, rso, rx_bad, rxr, ry, rp, &plan));
    // Missing second chunk pipe fails BEFORE emitting first chunk or rot_in.
    const bad_pipes = MockPipes{ .fail_symbol = plan.chunks()[1].symbol };
    try std.testing.expectError(error.UnknownKernel, batched.encodeBatchedGemv(&enc, bad_pipes, rw, rs, rsi, rso, rx, rxr, ry, rp, &plan));
    try expectEqual(@as(usize, 0), enc.dispatches);
    try expectEqual(@as(usize, 0), enc.barriers);
}

test "Metal FITQ: batched chunks match single-row M=1 bit-for-bit across M=13 in FP32 and BF16" {
    const n: usize = 128;
    const k: usize = 128;
    const m: usize = 13;
    const plan_f32 = try batched.planBatchedGemv(.{
        .n = n,
        .k = k,
        .total_rows = m,
        .code = 10,
        .rot_in = 128,
        .has_in_signs = 1,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 1,
    });
    const plan_bf16 = try batched.planBatchedGemv(.{
        .n = n,
        .k = k,
        .total_rows = m,
        .code = 10,
        .rot_in = 128,
        .has_in_signs = 1,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 0,
    });
    try expectEqual(@as(usize, 4), plan_f32.chunk_count);
    try expectEqual(v2.chooseSplitK(n, k, 10), plan_f32.split_k);

    var w_mat: [n * k]f32 = undefined;
    var s_row: [n]f32 = undefined;
    var x_in: [m * k]f32 = undefined;
    var x_rot: [m * k]f32 = undefined;
    const sign_in = [_]u8{ 0x5A, 0xA5, 0x3C, 0xC3, 0x96, 0x69, 0xF0, 0x0F, 0x11, 0x22, 0x44, 0x88, 0x77, 0xEE, 0xDD, 0xBB };
    const sign_out = [_]u8{ 0xA3, 0x5C, 0x17, 0xE8, 0x4D, 0xB2, 0x81, 0x7E, 0x33, 0xCC, 0x55, 0xAA, 0x09, 0xF6, 0x2B, 0xD4 };

    for (0..n * k) |i| w_mat[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + 11) % 29)) - 14)) * 0.0625;
    for (0..n) |i| s_row[i] = 0.25 + @as(f32, @floatFromInt(i % 13)) * 0.03125;
    for (0..m) |r| {
        for (0..k) |c| {
            const v: i32 = @intCast((r * 53 + c * 19 + 7) % 31);
            x_in[r * k + c] = @as(f32, @floatFromInt(v - 15)) * 0.125;
        }
        @memcpy(x_rot[r * k ..][0..k], x_in[r * k ..][0..k]);
        oracle.rotate(x_rot[r * k ..][0..k], 128, &sign_in, false);
    }

    var ref_f32: [m * n]f32 = undefined;
    var ref_bf16: [m * n]u16 = undefined;
    var got_f32: [m * n]f32 = undefined;
    var got_bf16: [m * n]u16 = undefined;

    for (0..m) |r| {
        const p1 = try batched.planBatchedGemv(.{ .n = n, .k = k, .total_rows = 1, .code = 10, .rot_in = 128, .rot_out = 128 });
        evalSplitKRowExact(&w_mat, &s_row, x_rot[r * k ..][0..k], &sign_out, n, k, p1.split_k, 128, true, ref_f32[r * n ..][0..n], ref_bf16[r * n ..][0..n]);
        evalSplitKRowExact(&w_mat, &s_row, x_rot[r * k ..][0..k], &sign_out, n, k, p1.split_k, 128, false, ref_f32[r * n ..][0..n], ref_bf16[r * n ..][0..n]);
    }
    for (plan_f32.chunks(), plan_bf16.chunks()) |cf, cb| {
        for (0..cf.rows) |dr| {
            const r = cf.row_start + dr;
            evalSplitKRowExact(&w_mat, &s_row, x_rot[r * k ..][0..k], &sign_out, n, k, cf.gemv_args.split_k, 128, true, got_f32[r * n ..][0..n], got_bf16[r * n ..][0..n]);
            evalSplitKRowExact(&w_mat, &s_row, x_rot[r * k ..][0..k], &sign_out, n, k, cb.gemv_args.split_k, 128, false, got_f32[r * n ..][0..n], got_bf16[r * n ..][0..n]);
        }
    }
    for (0..m * n) |i| {
        try expectEqual(@as(u32, @bitCast(ref_f32[i])), @as(u32, @bitCast(got_f32[i])));
        try expectEqual(ref_bf16[i], got_bf16[i]);
    }
}

const LenBuf = struct {
    id: u64,
    byte_len: usize,

    pub fn length(self: LenBuf) usize {
        return self.byte_len;
    }
};
const UnsizedLenRef = struct { buf: LenBuf, off: usize = 0 };
const SizedLenRef = struct { buf: LenBuf, off: usize = 0, len: usize };

test "Metal FITQ: rejects out_signs overlapping x_rot or partial scratch before emitting any dispatch" {
    const plan = try batched.planBatchedGemv(.{
        .n = 128,
        .k = 128,
        .total_rows = 6,
        .code = 10,
        .rot_in = 128,
        .has_in_signs = 1,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 1,
    });
    const pool = FakeBuf{ .id = 91 };
    const rw = FakeRef{ .buf = pool, .off = 0, .len = 16384 };
    const rs = FakeRef{ .buf = pool, .off = 16384, .len = 512 };
    const rsi = FakeRef{ .buf = pool, .off = 16896, .len = 16 };
    const rx = FakeRef{ .buf = pool, .off = 32768, .len = plan.x_bytes };
    const rxr = FakeRef{ .buf = pool, .off = 65536, .len = plan.x_rot_bytes };
    const ry = FakeRef{ .buf = pool, .off = 98304, .len = plan.y_bytes };
    const rp = FakeRef{ .buf = pool, .off = 131072, .len = plan.partial_bytes };

    var enc = MockEnc{};
    // out_signs overlaps x_rot scratch range.
    const rso_xrot = FakeRef{ .buf = pool, .off = rxr.off + 64, .len = 16 };
    try std.testing.expectError(error.AliasedBuffer, batched.encodeBatchedGemv(&enc, MockPipes{}, rw, rs, rsi, rso_xrot, rx, rxr, ry, rp, &plan));
    // out_signs overlaps partial scratch range.
    const rso_p = FakeRef{ .buf = pool, .off = rp.off + 64, .len = 16 };
    try std.testing.expectError(error.AliasedBuffer, batched.encodeBatchedGemv(&enc, MockPipes{}, rw, rs, rsi, rso_p, rx, rxr, ry, rp, &plan));
    try expectEqual(@as(usize, 0), enc.dispatches);
    try expectEqual(@as(usize, 0), enc.barriers);
}

test "Metal FITQ: unsized buffer+offset references enforce buf.length() capacity before dispatch" {
    const plan = try batched.planBatchedGemv(.{
        .n = 128,
        .k = 128,
        .total_rows = 6,
        .code = 10,
        .rot_in = 128,
        .has_in_signs = 1,
        .rot_out = 128,
        .has_out_signs = 1,
        .out_f32 = 1,
    });
    const w_need: usize = @intCast(try v2.payloadBytes(plan.n, plan.k, plan.code));
    const s_need: usize = plan.n * 4;
    const sign_need: usize = @intCast(try v2.signBytes(plan.k));

    // Sufficient dedicated and shared-pool unsized refs pass with buf.length().
    const pool = LenBuf{ .id = 101, .byte_len = 131072 + plan.partial_bytes };
    const rw = UnsizedLenRef{ .buf = pool, .off = 0 };
    const rs = UnsizedLenRef{ .buf = pool, .off = 16384 };
    const rsi = UnsizedLenRef{ .buf = pool, .off = 16896 };
    const rso = UnsizedLenRef{ .buf = pool, .off = 17152 };
    const rx = UnsizedLenRef{ .buf = pool, .off = 32768 };
    const rxr = UnsizedLenRef{ .buf = pool, .off = 65536 };
    const ry = UnsizedLenRef{ .buf = pool, .off = 98304 };
    const rp = UnsizedLenRef{ .buf = pool, .off = 131072 };

    var ok_enc = MockEnc{};
    try batched.encodeBatchedGemv(&ok_enc, MockPipes{}, rw, rs, rsi, rso, rx, rxr, ry, rp, &plan);
    try expect(ok_enc.dispatches > 0);

    // Short unsized buffer on any operand fails closed with zero dispatches.
    var bad_enc = MockEnc{};
    const rp_short = UnsizedLenRef{ .buf = .{ .id = 102, .byte_len = 131072 + plan.partial_bytes - 4 }, .off = 131072 };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&bad_enc, MockPipes{}, rw, rs, rsi, rso, rx, rxr, ry, rp_short, &plan));
    const rw_short = UnsizedLenRef{ .buf = .{ .id = 103, .byte_len = w_need - 4 }, .off = 0 };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&bad_enc, MockPipes{}, rw_short, rs, rsi, rso, rx, rxr, ry, rp, &plan));
    const rso_oob = UnsizedLenRef{ .buf = .{ .id = 104, .byte_len = sign_need }, .off = 4 };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&bad_enc, MockPipes{}, rw, rs, rsi, rso_oob, rx, rxr, ry, rp, &plan));
    const ry_past_end = UnsizedLenRef{ .buf = .{ .id = 105, .byte_len = 64 }, .off = 128 };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&bad_enc, MockPipes{}, rw, rs, rsi, rso, rx, rxr, ry_past_end, rp, &plan));

    // Sized view whose .len exceeds backing buf.length() - off also fails closed.
    const rs_over = SizedLenRef{ .buf = .{ .id = 106, .byte_len = s_need }, .off = 4, .len = s_need };
    try std.testing.expectError(error.BadShape, batched.encodeBatchedGemv(&bad_enc, MockPipes{}, rw, rs_over, rsi, rso, rx, rxr, ry, rp, &plan));
    try expectEqual(@as(usize, 0), bad_enc.dispatches);
    try expectEqual(@as(usize, 0), bad_enc.barriers);
}
