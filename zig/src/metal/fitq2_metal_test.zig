//! Host planner, dispatch selection, and MockEnc single-source-of-truth tests for Dense FITQ 2.0 Apex.
const std = @import("std");
const v2 = @import("fitq2_metal.zig");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

const FakeBuf = struct { id: usize };
const FakeRef = struct { buf: FakeBuf, off: usize };
const MockEnc = struct {
    dispatches: usize = 0,
    last_width: u32 = 0,
    last_height: u32 = 0,
    last_threads: u32 = 0,
    last_split_k: u32 = 0,
    pub fn setPipeline(_: *@This(), _: u8) void {}
    pub fn setBuffer(_: *@This(), _: FakeBuf, _: usize, _: u32) void {}
    pub fn setValue(self: *@This(), val: anytype, _: u32) void {
        if (@TypeOf(val) == v2.GemvArgs) self.last_split_k = val.split_k;
    }
    pub fn dispatchGroups(self: *@This(), grid: anytype, tg: anytype) void {
        self.dispatches += 1;
        self.last_width = grid.width;
        self.last_height = grid.height;
        self.last_threads = tg.width;
    }
};

test "Metal FITQ: v2 chooseSplitK and gemvKernel cover all 16 codes and shapes" {
    const shapes = [_][2]u32{
        .{ 256, 5632 },  .{ 1024, 5632 },  .{ 1536, 5632 },  .{ 2560, 5632 },
        .{ 5120, 5632 }, .{ 5632, 2560 },  .{ 5632, 5632 },  .{ 5632, 22528 },
        .{ 7168, 5632 }, .{ 15360, 5632 }, .{ 22528, 5632 }, .{ 262144, 5632 },
        .{ 256, 128 },
    };
    for (shapes) |sh| {
        const n = sh[0];
        const k = sh[1];
        for (0..16) |ci| {
            const code: u32 = @intCast(ci);
            const sk = v2.chooseSplitK(n, k, code);
            try expect(sk >= 1 and sk <= k / 16);
            try equal(sk, v2.chooseSplitK(n, k, code));
            try equal(sk, v2.chooseSplitKForRows(n, k, 2, code));
            try equal(sk, v2.chooseSplitKForRows(n, k, 4, code));
            for ([_]u32{ 1, 2, 4 }) |rows| {
                const args = v2.GemvArgs{
                    .n = n,
                    .k = k,
                    .rows = rows,
                    .rot_out = 1,
                    .has_out_signs = 0,
                    .out_f32 = 1,
                    .split_k = v2.chooseSplitKForRows(n, k, rows, code),
                    .code = code,
                };
                const sym = try v2.gemvKernel(args);
                const entry = try v2.entryBySymbol(sym);
                const gx = try v2.gemvGridX(args, sym);
                try expect(gx >= 1);
                try expect(entry.threads == 32 or entry.threads == 64 or entry.threads == 128);
            }
        }
    }
    try equal(@as(u32, 12), v2.chooseSplitK(22528, 5632, v2.plain8_code_id));
    try equal(@as(u32, 16), v2.chooseSplitK(5632, 5632, v2.plain8_code_id));
    try equal(@as(u32, 12), v2.chooseSplitK(262144, 5632, 14));
    try equal(@as(u32, 16), v2.chooseSplitK(15360, 5632, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(5632, 2560, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(5632, 22528, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(7168, 5632, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(8192, 5632, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(5120, 5632, 12));
    try equal(@as(u32, 16), v2.chooseSplitK(2560, 5632, 12));
    try equal(@as(u32, 24), v2.chooseSplitK(1536, 5632, 12));
    const mk = struct {
        fn a(n: u32, k: u32, rows: u32, sk: u32, code: u32) v2.GemvArgs {
            return .{ .n = n, .k = k, .rows = rows, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = sk, .code = code };
        }
    }.a;
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq5_1_sg1", try v2.gemvKernel(mk(15360, 5632, 1, 16, 12))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq5_1_sg2", try v2.gemvKernel(mk(5632, 22528, 1, 16, 12))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq5_1", try v2.gemvKernel(mk(1536, 5632, 1, 24, 12))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq6_1_sg2", try v2.gemvKernel(mk(262144, 5632, 1, 12, 14))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq3_1_sk1", try v2.gemvKernel(mk(22528, 5632, 1, 1, 8))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq3_1", try v2.gemvKernel(mk(22528, 5632, 1, 12, 8))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq4_1_sk1", try v2.gemvKernel(mk(22528, 5632, 1, 1, 10))));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_bw_fq4_1_sg1", try v2.gemvKernel(mk(5632, 5632, 1, 16, 10))));
    try equal(@as(u32, 1), try v2.gemvGridX(mk(512, 512, 2, 4, 6), "tf_fitq2_gemv_bw_fq2_2"));
    try equal(@as(u32, 1), try v2.gemvGridX(mk(512, 512, 4, 4, 6), "tf_fitq2_gemv_bw_fq2_4"));
    try equal(@as(u32, 1), try v2.gemvGridX(mk(512, 512, 2, 4, 8), "tf_fitq2_gemv_bw_fq3_2"));
    try equal(@as(u32, 1), try v2.gemvGridX(mk(512, 512, 4, 4, 8), "tf_fitq2_gemv_bw_fq3_4"));
    try equal(@as(u32, 1), try v2.gemvGridX(mk(512, 512, 4, 4, 10), "tf_fitq2_gemv_bw_fq4_4"));
    try equal(@as(u32, 4), try v2.gemvGridX(mk(512, 512, 2, 4, 10), "tf_fitq2_gemv_bw_fq4_2"));
    try equal(@as(u32, 4), try v2.gemvGridX(mk(512, 512, 2, 4, 9), "tf_fitq2_gemv_bw_fq3p5_2"));
    try equal(@as(u32, 4), try v2.gemvGridX(mk(512, 512, 4, 4, 9), "tf_fitq2_gemv_bw_fq3p5_4"));
    try equal(@as(u32, 4), try v2.gemvGridX(mk(512, 512, 2, 4, 12), "tf_fitq2_gemv_bw_fq5_2"));
    try equal(@as(u32, 4), try v2.gemvGridX(mk(512, 512, 4, 4, 12), "tf_fitq2_gemv_bw_fq5_4"));
    try expect(std.mem.eql(u8, "tf_fitq2_gemv_plain8_2", try v2.gemvKernel(mk(22528, 5632, 2, 1, 15))));
}

test "Metal FITQ: v2 chooseSplitK preserves the b89423d7c3 base schedule for every code" {
    try equal(@as(u32, 8), v2.chooseSplitK(256, 512, 12));
    try equal(@as(u32, 8), v2.chooseSplitK(256, 512, v2.plain8_code_id));
    for (0..16) |ci| {
        const code: u32 = @intCast(ci);
        try equal(@as(u32, 8), v2.chooseSplitK(256, 512, code));
        try equal(@as(u32, 24), v2.chooseSplitK(1536, 5632, code));
        try equal(@as(u32, 16), v2.chooseSplitK(5632, 5632, code));
        try equal(@as(u32, 16), v2.chooseSplitK(5632, 22528, code));
        try equal(@as(u32, 12), v2.chooseSplitK(22528, 5632, code));
        try equal(@as(u32, 12), v2.chooseSplitK(262144, 5632, code));
        for ([_]u32{ 1, 2, 4 }) |rows| {
            try equal(v2.chooseSplitK(256, 512, code), v2.chooseSplitKForRows(256, 512, rows, code));
            try equal(v2.chooseSplitK(22528, 5632, code), v2.chooseSplitKForRows(22528, 5632, rows, code));
        }
    }
}

test "Metal FITQ: v2 planner refuses bad shapes codes layouts rotations and buffer aliasing" {
    const mk = struct {
        fn a(n: u32, k: u32, rows: u32, sk: u32, code: u32) v2.GemvArgs {
            return .{ .n = n, .k = k, .rows = rows, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = sk, .code = code };
        }
    }.a;
    try std.testing.expectError(error.BadShape, v2.validateShape(12, 128, 1, 1));
    try std.testing.expectError(error.BadRotation, v2.validateShape(128, 128, 64, 1));
    try std.testing.expectError(error.BadRotation, v2.validateShape(64, 128, 1, 128));
    try std.testing.expectError(error.BadCode, v2.payloadBytes(128, 128, 16));
    try std.testing.expectError(error.BadCode, v2.gemvKernel(mk(128, 128, 1, 1, 16)));
    try std.testing.expectError(error.BadRows, v2.gemvKernel(mk(128, 128, 0, 1, 10)));
    try std.testing.expectError(error.BadRows, v2.gemvKernel(mk(128, 128, 5, 1, 10)));
    try std.testing.expectError(error.BadShape, v2.gemvKernel(mk(120, 128, 1, 1, 10)));
    try std.testing.expectError(error.InvalidSplitK, v2.gemvKernel(mk(128, 128, 1, 0, 10)));
    const need_w = try v2.payloadBytes(128, 128, 10);
    try v2.validateLayout(128, 128, 10, need_w, 128 * 4, 16, 16, 128, 128);
    try std.testing.expectError(error.ShortWeights, v2.validateLayout(128, 128, 10, need_w - 1, 128 * 4, 0, 0, 1, 1));
    try std.testing.expectError(error.ShortScales, v2.validateLayout(128, 128, 10, need_w, 128 * 4 - 1, 0, 0, 1, 1));
    try std.testing.expectError(error.BadSigns, v2.validateLayout(128, 128, 10, need_w, 128 * 4, 12, 16, 128, 128));
    try std.testing.expectError(error.BadSigns, v2.validateLayout(128, 128, 10, need_w, 128 * 4, 16, 12, 128, 128));
    const p8_w = try v2.payloadBytes(128, 128, v2.plain8_code_id);
    try equal(@as(u64, 128 * 128), p8_w);
    try v2.validateLayout(128, 128, v2.plain8_code_id, p8_w, 128 * 4, 0, 0, 1, 1);
    const b1 = FakeBuf{ .id = 101 };
    const b2 = FakeBuf{ .id = 202 };
    try v2.validateNoAlias(b1, 0, 128, b2, 0, 128);
    try v2.validateNoAlias(b1, 0, 128, b1, 128, 128);
    try v2.validateNoAlias(b1, 128, 128, b1, 0, 128);
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 0, 128, b1, 0, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 0, 129, b1, 128, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 64, 16, b1, 32, 64));
}

test "Metal FITQ: v2 encoders enforce single source of truth alignment and zero-call rejections" {
    const pool = FakeBuf{ .id = 303 };
    const rw = FakeRef{ .buf = pool, .off = 0 };
    const rs = FakeRef{ .buf = pool, .off = 8192 };
    const rx = FakeRef{ .buf = pool, .off = 8704 };
    const rx_ov = FakeRef{ .buf = pool, .off = 8960 };
    const rx_bad = FakeRef{ .buf = pool, .off = 8706 };
    const ry = FakeRef{ .buf = pool, .off = 16384 };
    const rp = FakeRef{ .buf = pool, .off = 24576 };
    var enc = MockEnc{};
    const ga0 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 0, .code = 10 };
    try std.testing.expectError(error.InvalidSplitK, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx, ry, rp, ga0));
    try std.testing.expectError(error.InvalidSplitK, v2.encodeReduce(&enc, 0, 0, rp, rs, ry, ga0));
    const ga1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    try std.testing.expectError(error.UnknownKernel, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq5_1_sg1", rw, rs, rx, ry, rp, ga1));
    try std.testing.expectError(error.MisalignedBuffer, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx_bad, ry, rp, ga1));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx, rx, rp, ga1));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx, rx_ov, rp, ga1));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeRot128In(&enc, 0, rx, rs, rx, 1, 128, 0));
    try equal(@as(usize, 0), enc.dispatches);
    try v2.encodeGemvG1(&enc, 0, try v2.gemvKernel(ga1), rw, rs, rx, ry, rx, ga1);
    try equal(@as(usize, 1), enc.dispatches);
    try equal(@as(u32, 4), enc.last_width);
    try equal(@as(u32, 1), enc.last_height);
    try equal(@as(u32, 32), enc.last_threads);
    try equal(@as(u32, 1), enc.last_split_k);
    const ga2 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 10 };
    try std.testing.expectError(error.UnknownKernel, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sk1", rw, rs, rx, ry, rp, ga2));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx, ry, rx, ga2));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq4_1_sg1", rw, rs, rx, ry, rx_ov, ga2));
    try equal(@as(usize, 1), enc.dispatches);
    try v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq5_1_sg2", rw, rs, rx, rx, rp, .{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 12 });
    try equal(@as(usize, 2), enc.dispatches);
    try equal(@as(u32, 2), enc.last_width);
    try equal(@as(u32, 2), enc.last_height);
    try equal(@as(u32, 64), enc.last_threads);
    try equal(@as(u32, 2), enc.last_split_k);
    try v2.encodeGemvG1(&enc, 0, "tf_fitq2_gemv_bw_fq5_1", rw, rs, rx, rx, rp, .{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 12 });
    try equal(@as(u32, 1), enc.last_width);
    try equal(@as(u32, 128), enc.last_threads);
    try std.testing.expectError(error.AliasedBuffer, v2.encodeReduce(&enc, 0, 0, rp, rs, rp, ga2));
    try equal(@as(usize, 3), enc.dispatches);
    try v2.encodeReduce(&enc, 0, 0, rp, rs, ry, ga2);
    try equal(@as(usize, 4), enc.dispatches);
    try equal(@as(u32, 1), enc.last_height);
    try equal(@as(u32, 128), enc.last_threads);
    try equal(@as(u32, 2), enc.last_split_k);
    const gr = v2.GemvArgs{ .n = 1536, .k = 5632, .rows = 2, .rot_out = 128, .has_out_signs = 1, .out_f32 = 0, .split_k = 12, .code = 12 };
    const rp_r = FakeRef{ .buf = pool, .off = 65536 };
    const ry_r = FakeRef{ .buf = pool, .off = 262144 };
    try v2.encodeReduce(&enc, 0, 0, rp_r, rs, ry_r, gr);
    try equal(@as(usize, 5), enc.dispatches);
    try equal(@as(u32, 2 * (1536 / 128)), enc.last_width);
    try equal(@as(u32, 1), enc.last_height);
    try equal(@as(u32, 128), enc.last_threads);
    try equal(@as(u32, 12), enc.last_split_k);
}
