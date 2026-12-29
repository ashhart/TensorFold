//! FITQ 2.0 Metal dispatch safety: independent byte extents, aliases, inactive bindings and arguments.
const std = @import("std");
const v2 = @import("fitq2_metal.zig");
const plan2 = @import("fitq2_plan.zig");
const testing = std.testing;
const expect = testing.expect;
const equal = testing.expectEqual;

const Buf = struct { id: usize };
const Ref = struct { buf: Buf, off: usize = 0 };

const Bound = struct { used: bool = false, id: usize = 0, off: usize = 0 };

const Rec = struct {
    pipeline: ?u32 = null,
    buffers: [8]Bound = @splat(.{}),
    values: [8][64]u8 = undefined,
    value_lens: [8]usize = @splat(0),
    dispatches: usize = 0,
    grid: [3]u32 = @splat(0),
    block: [3]u32 = @splat(0),

    pub fn setPipeline(self: *Rec, p: u32) void {
        self.pipeline = p;
    }
    pub fn setBuffer(self: *Rec, b: Buf, off: usize, at: u32) void {
        self.buffers[at] = .{ .used = true, .id = b.id, .off = off };
    }
    pub fn setValue(self: *Rec, val: anytype, at: u32) void {
        var copy = val;
        const bytes = std.mem.asBytes(&copy);
        const n = @min(bytes.len, 64);
        @memcpy(self.values[at][0..n], bytes[0..n]);
        self.value_lens[at] = bytes.len;
    }
    pub fn dispatchGroups(self: *Rec, grid: anytype, block: anytype) void {
        self.dispatches += 1;
        self.grid = .{ grid.width, grid.height, grid.depth };
        if (@typeInfo(@TypeOf(block)) == .@"struct") {
            self.block = .{ block.width, block.height, block.depth };
        } else {
            self.block = .{ @intCast(block), 1, 1 };
        }
    }
    fn bound(self: *const Rec, at: usize, ref: Ref) !void {
        try expect(self.buffers[at].used);
        try equal(ref.buf.id, self.buffers[at].id);
        try equal(ref.off, self.buffers[at].off);
    }
    fn value(self: *const Rec, comptime T: type, at: usize) T {
        return std.mem.bytesToValue(T, self.values[at][0..@sizeOf(T)]);
    }
};

const Ext = struct { w: u64, s: u64, x: u64, y: u64, p: u64, sign_in: u64, sign_out: u64 };

fn wideMul(a: u128, b: u128) !u64 {
    const r = a * b;
    if (r > std.math.maxInt(u64)) return error.Overflow;
    return @intCast(r);
}

fn payloadExtent(n: u32, k: u32, code: u32) !u64 {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.BadShape;
    if (code == v2.plain8_code_id) return wideMul(n, k);
    if (code >= v2.specs.len) return error.BadCode;
    const tiles = try wideMul(n / 16, k / 16);
    return wideMul(tiles, @as(u64, v2.specs[code].W) * 4);
}

fn signExtent(n: u32) !u64 {
    return (@as(u64, n) + 31) / 32 * 4;
}

fn extent(args: v2.GemvArgs) !Ext {
    const w = try payloadExtent(args.n, args.k, args.code);
    const s = try wideMul(args.n, 4);
    const x = try wideMul(try wideMul(args.rows, args.k), 4);
    const elem: u64 = if (args.out_f32 != 0) 4 else 2;
    const y = try wideMul(try wideMul(args.rows, args.n), elem);
    const p = try wideMul(try wideMul(try wideMul(args.split_k, args.rows), args.n), 4);
    const si = if (args.rot_out != 0) try signExtent(args.n) else 0;
    return .{ .w = w, .s = s, .x = x, .y = y, .p = p, .sign_in = 0, .sign_out = si };
}

fn halfOpenOverlap(a_off: usize, a_len: u64, b_off: usize, b_len: u64) bool {
    if (a_len == 0 or b_len == 0) return false;
    const a0: u128 = a_off;
    const b0: u128 = b_off;
    return a0 < b0 + b_len and b0 < a0 + a_len;
}

fn expectOverlapRefusal(a: Ref, a_len: u64, b: Ref, b_len: u64) !void {
    const same = a.buf.id == b.buf.id;
    const want = same and halfOpenOverlap(a.off, a_len, b.off, b_len);
    if (want) {
        try testing.expectError(error.AliasedBuffer, v2.validateNoAlias(a.buf, a.off, @intCast(a_len), b.buf, b.off, @intCast(b_len)));
    } else {
        try v2.validateNoAlias(a.buf, a.off, @intCast(a_len), b.buf, b.off, @intCast(b_len));
    }
}

fn splitOracle(n: u32, k: u32) u32 {
    const kt = @max(1, k / 16);
    const raw: u32 = if (k <= 1536) 8 else if (n <= 1536) 24 else if (k >= 22528) 16 else if (n >= 22528) 12 else 16;
    return @min(kt, raw);
}

test "Metal FITQ: v2 chooseSplitK tile boundaries, row invariance and kernel grid mapping" {
    const shapes = [_][2]u32{
        .{ 256, 1520 },   .{ 256, 1536 },   .{ 256, 1552 },   .{ 1552, 1552 },
        .{ 1536, 1552 },  .{ 1552, 22512 }, .{ 1552, 22528 }, .{ 1552, 22544 },
        .{ 22512, 4096 }, .{ 22528, 4096 }, .{ 22544, 4096 }, .{ 22528, 22528 },
        .{ 16, 16 },      .{ 64, 112 },     .{ 64, 128 },
    };
    for (shapes) |n_k| {
        const n = n_k[0];
        const k = n_k[1];
        try equal(splitOracle(n, k), v2.chooseSplitK(n, k));
        const sk = v2.chooseSplitK(n, k);
        try expect(sk >= 1 and sk <= @max(1, k / 16));
    }
    try equal(@as(u32, 8), v2.chooseSplitK(256, 1536));
    try equal(@as(u32, 24), v2.chooseSplitK(256, 1552));
    try equal(@as(u32, 8), v2.chooseSplitK(1552, 1536));
    try equal(@as(u32, 16), v2.chooseSplitK(1552, 1552));
    try equal(@as(u32, 16), v2.chooseSplitK(22512, 4096));
    try equal(@as(u32, 12), v2.chooseSplitK(22528, 4096));
    try equal(@as(u32, 12), v2.chooseSplitK(22528, 22512));
    try equal(@as(u32, 16), v2.chooseSplitK(22528, 22528));

    const symbols = v2.entries;
    for ([_][2]u32{ .{ 6, 1 }, .{ 8, 1 }, .{ 9, 1 }, .{ 10, 1 }, .{ 12, 1 }, .{ 12, 2 }, .{ 12, 4 }, .{ 14, 1 }, .{ 14, 2 }, .{ 14, 4 }, .{ 15, 1 }, .{ 15, 2 }, .{ 15, 4 }, .{ 10, 2 }, .{ 10, 4 } }) |ck|
        for ([_]u32{ 1, 2 }) |sk| {
            const name = try v2.gemvKernel(ck[0], ck[1], sk);
            var found = false;
            for (symbols) |entry| if (std.mem.eql(u8, entry.symbol, name)) {
                found = true;
                break;
            };
            try expect(found);
        };
    try testing.expectError(error.InvalidSplitK, v2.gemvKernel(10, 1, 0));
    try testing.expectError(error.BadRows, v2.gemvKernel(10, 0, 1));
    try testing.expectError(error.BadRows, v2.gemvKernel(10, 5, 1));
    try testing.expectError(error.BadCode, v2.gemvKernel(16, 1, 1));
    for ([_]u32{ 16, 128, 256, 1024 }) |n| for ([_]u32{ 1, 2, 4 }) |rows| for ([_]u32{ 6, 8, 9, 10, 12, 14, 15 }) |code| {
        const nt = n / 16;
        const want: u32 = if (code == v2.plain8_code_id) (n + 3) / 4 else blk: {
            const tg: u32 = if (rows == 1 or code == 9 or code == 12 or code == 14 or (code != 6 and code != 8 and code != 10)) 8 else 32;
            break :blk (nt + tg - 1) / tg;
        };
        try equal(want, v2.gemvGridX(n, rows, code));
    };
}

test "Metal FITQ: v2 encoders preserve valid arguments, grids, offsets and inactive bindings" {
    var rec: Rec = .{};
    const n_list = [_]u32{ 128, 256 };
    var buf_id: usize = 10;
    for (n_list) |n| for ([_]u32{ 1, 2, 4 }) |rows| for ([_][]const u8{ "split1_bf16", "split1_f32", "split2_bf16", "split2_f32" }) |tag| for ([_]u32{ 1, 128 }) |rot_out| for ([_]u32{ 0, 1 }) |has_signs| {
        if (rot_out != 128 and has_signs != 0) continue;
        const split: u32 = if (tag[5] == '1') 1 else 2;
        const out_f32: u32 = if (std.mem.endsWith(u8, tag, "f32")) 1 else 0;
        const args = v2.GemvArgs{ .n = n, .k = 256, .rows = rows, .rot_out = rot_out, .has_out_signs = has_signs, .out_f32 = out_f32, .split_k = split, .code = 10 };
        const ex = try extent(args);
        // Independent widened extents and the half-open half-space decisions.
        try equal(@as(u64, n) * 256 / 16 / 16 * 32 * 4, ex.w);
        try equal(@as(u64, n) * 4, ex.s);
        try equal(@as(u64, rows) * 256 * 4, ex.x);
        try equal(@as(u64, rows) * n * (if (out_f32 != 0) @as(u64, 4) else 2), ex.y);
        try equal(@as(u64, split) * rows * n * 4, ex.p);
        const w = Ref{ .buf = .{ .id = buf_id }, .off = 64 };
        const s = Ref{ .buf = .{ .id = buf_id + 1 }, .off = 128 };
        const x = Ref{ .buf = .{ .id = buf_id + 2 }, .off = 32 };
        const y = Ref{ .buf = .{ .id = buf_id + 3 }, .off = 16 };
        const p = Ref{ .buf = .{ .id = buf_id + 4 }, .off = 48 };
        const signs = Ref{ .buf = .{ .id = buf_id + 5 }, .off = 24 };
        buf_id += 8;
        rec = .{};
        try v2.encodeGemvG1(&rec, 0x11, w, s, x, y, p, args, 7, 128);
        try equal(@as(usize, 1), rec.dispatches);
        try equal(@as(?u32, 0x11), rec.pipeline);
        try rec.bound(0, w);
        try rec.bound(1, s);
        try rec.bound(2, x);
        try rec.bound(3, y);
        try rec.bound(4, p);
        const got = rec.value(v2.GemvArgs, 5);
        try equal(args, got);
        try equal([3]u32{ 7, split, 1 }, rec.grid);
        try equal(@as(u32, 128), rec.block[0]);

        const need_post = split > 1 or args.rot_out == 128;
        if (need_post) {
            try v2.encodeReduce(&rec, 0x21, 0x22, p, signs, y, args, 128);
            try equal(@as(usize, 2), rec.dispatches);
            try equal(@as(?u32, if (args.rot_out == 128) 0x22 else 0x21), rec.pipeline);
            try rec.bound(0, p);
            if (args.rot_out == 128) {
                try rec.bound(1, signs);
                try rec.bound(2, y);
                try equal(args, rec.value(v2.GemvArgs, 3));
                try equal([3]u32{ (rows * (n / 128) + 3) / 4, 1, 1 }, rec.grid);
            } else {
                try rec.bound(1, y);
                try equal(args, rec.value(v2.GemvArgs, 2));
                try equal([3]u32{ (rows * n + 127) / 128, 1, 1 }, rec.grid);
            }
        }
    };
    // Rotation input validates its buffer arguments and capture geometry across rows, k and signs.
    for ([_]u32{ 128, 256 }) |k| for ([_]u32{ 1, 2, 4 }) |rows| for ([_]u32{ 0, 1 }) |has_sign_in| {
        rec = .{};
        const x = Ref{ .buf = .{ .id = 501 }, .off = 8 };
        const si = Ref{ .buf = .{ .id = 502 }, .off = 16 };
        const out = Ref{ .buf = .{ .id = 503 }, .off = 24 };
        try v2.encodeRot128In(&rec, 0x31, x, si, out, rows, k, has_sign_in, 128);
        try equal(@as(usize, 1), rec.dispatches);
        try equal(@as(?u32, 0x31), rec.pipeline);
        try rec.bound(0, x);
        try rec.bound(1, si);
        try rec.bound(2, out);
        try equal([4]u32{ rows, k, has_sign_in, 0 }, rec.value([4]u32, 3));
        try equal([3]u32{ (k / 128 + 3) / 4, rows, 1 }, rec.grid);
    };
}

test "Metal FITQ: v2 encoders guard aliases, extents, alignment and inactive bindings before dispatch" {
    var rec: Rec = .{};
    const pool: Buf = .{ .id = 303 };
    const args1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    const args2 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 10 };
    const ex1 = try extent(args1);
    const w = Ref{ .buf = pool, .off = 0 };
    const s = Ref{ .buf = pool, .off = ex1.w };
    const x = Ref{ .buf = pool, .off = s.off + ex1.s };
    const y = Ref{ .buf = pool, .off = x.off + ex1.x };
    const p = Ref{ .buf = pool, .off = y.off + ex1.y };

    // Valid adjacent ranges dispatch once; equal offsets on another buffer identity do not alias.
    try v2.encodeGemvG1(&rec, 1, w, s, x, y, p, args1, 1, 128);
    try equal(@as(usize, 1), rec.dispatches);
    const w2 = Ref{ .buf = .{ .id = 901 }, .off = 0 };
    const s2 = Ref{ .buf = .{ .id = 902 }, .off = 0 };
    const x2 = Ref{ .buf = .{ .id = 903 }, .off = 0 };
    const y2 = Ref{ .buf = .{ .id = 904 }, .off = 0 };
    const p2 = Ref{ .buf = .{ .id = 905 }, .off = 0 };
    try v2.encodeGemvG1(&rec, 1, w2, s2, x2, y2, p2, args1, 1, 128);
    try equal(@as(usize, 2), rec.dispatches);

    // One-byte overlap and identical starts refuse before any dispatch.
    const y_bad = Ref{ .buf = pool, .off = x.off };
    const before = recState(&rec);
    try testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&rec, 1, w, s, x, y_bad, p, args1, 1, 128));
    try expectRecState(&rec, before);
    const x_overlap = Ref{ .buf = pool, .off = y.off + ex1.y - 1 };
    try testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&rec, 1, w, s, x_overlap, y, p, args1, 1, 128));
    try expectOverlapRefusal(y, ex1.y, x_overlap, ex1.x);
    const adjacent = Ref{ .buf = pool, .off = y.off + ex1.y };
    try v2.encodeGemvG1(&rec, 1, w, s, x, adjacent, p, args1, 1, 128);
    try equal(@as(usize, 3), rec.dispatches);
    const same_w = Ref{ .buf = pool, .off = x.off };
    try testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&rec, 1, w, s, x, same_w, p, args1, 1, 128));
    try equal(@as(usize, 3), rec.dispatches);

    // Split 1: p is inactive, so its overlap does not refuse; split 2: p is active, y is inactive.
    try v2.encodeGemvG1(&rec, 1, w, s, x, y, y, args1, 1, 128);
    try equal(@as(usize, 4), rec.dispatches);
    try v2.encodeGemvG1(&rec, 1, w, s, x, w, p, args2, 1, 128);
    try equal(@as(usize, 5), rec.dispatches);
    try testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&rec, 1, w, s, x, y, x, args2, 1, 128));
    try equal(@as(usize, 5), rec.dispatches);

    // Overflowing offset + length is refused for the same backing buffer.
    const overflow_ref = Ref{ .buf = pool, .off = std.math.maxInt(usize) - 3 };
    try testing.expectError(error.AliasedBuffer, v2.validateNoAlias(pool, overflow_ref.off, 8, pool, 0, 16));
    try testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&rec, 1, w, s, x, overflow_ref, p, args1, 1, 128));
    try equal(@as(usize, 5), rec.dispatches);

    // Reduction extents and active/inactive signs: signs refuse y overlap only when enabled.
    const args_rot = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 128, .has_out_signs = 1, .out_f32 = 1, .split_k = 1, .code = 10 };
    const ex_rot = try extent(args_rot);
    const ry = Ref{ .buf = pool, .off = 1000 };
    const rp = Ref{ .buf = pool, .off = 1000 + ex_rot.y + 8 };
    const signs = Ref{ .buf = pool, .off = 1000 };
    const no_signs = blk: {
        var a = args_rot;
        a.has_out_signs = 0;
        break :blk a;
    };
    try testing.expectError(error.AliasedBuffer, v2.encodeReduce(&rec, 1, 2, rp, signs, ry, args_rot, 128));
    try equal(@as(usize, 5), rec.dispatches);
    try v2.encodeReduce(&rec, 1, 2, rp, signs, ry, no_signs, 128);
    try equal(@as(usize, 6), rec.dispatches);
    try v2.encodeReduce(&rec, 1, 2, rp, rp, ry, args_rot, 128);
    try equal(@as(usize, 7), rec.dispatches);
    try equal(@as(?u32, 2), rec.pipeline);

    // Rotation input output extent, signs active/inactive, and its dispatch geometry.
    const xf = Ref{ .buf = pool, .off = 2000 };
    const out = Ref{ .buf = pool, .off = 2000 + 128 * 4 + 8 };
    const si = Ref{ .buf = pool, .off = 2000 };
    try v2.encodeRot128In(&rec, 3, xf, si, out, 1, 128, 0, 128);
    try equal(@as(usize, 8), rec.dispatches);
    try equal([3]u32{ 1, 1, 1 }, rec.grid);
    try rec.bound(0, xf);
    try rec.bound(1, si);
    try rec.bound(2, out);
    try equal([4]u32{ 1, 128, 0, 0 }, rec.value([4]u32, 3));
    const out_ov = Ref{ .buf = pool, .off = 2000 };
    try testing.expectError(error.AliasedBuffer, v2.encodeRot128In(&rec, 3, xf, si, out_ov, 1, 128, 0, 128));
    try equal(@as(usize, 8), rec.dispatches);
    try testing.expectError(error.AliasedBuffer, v2.encodeRot128In(&rec, 3, xf, si, out_ov, 1, 128, 1, 128));
    try v2.encodeRot128In(&rec, 3, xf, si, out, 1, 128, 1, 128);
    try equal(@as(usize, 9), rec.dispatches);

    // Alignment refusal (descriptor offsets) is distinct from an aligned alias refusal.
    const pbytes = try plan2.payloadBytes(10, 128, 128);
    const sbytes = @as(u64, 128) * 4;
    const base: plan2.Desc = .{
        .payload_off = 0,
        .s_row_off = pbytes,
        .sign_in_off = 0,
        .sign_out_off = 0,
        .n = 128,
        .k = 128,
        .code = 10,
        .rot_in = 1,
        .rot_out = 1,
        .unit = 0.03125,
        .flags = 0,
        .pad = 0,
    };
    _ = try plan2.validateDesc(base, pbytes + sbytes);
    var bad = base;
    bad.s_row_off += 2;
    try testing.expectError(error.MisalignedBuffer, plan2.validateDesc(bad, pbytes + sbytes + 64));
    var aligned_overlap = base;
    aligned_overlap.s_row_off = 0;
    // validateDesc only checks extents; the encoder's alias guard is the aligned overlap control.
    _ = try plan2.validateDesc(aligned_overlap, pbytes + sbytes);
    try testing.expectError(error.AliasedBuffer, v2.encodeReduce(&rec, 1, 2, ry, rp, ry, args_rot, 128));
}

const RecState = struct {
    pipeline: ?u32,
    buffers: [8]Bound,
    values: [8][64]u8,
    value_lens: [8]usize,
    dispatches: usize,
    grid: [3]u32,
    block: [3]u32,
};
fn recState(r: *const Rec) RecState {
    return .{ .pipeline = r.pipeline, .buffers = r.buffers, .values = r.values, .value_lens = r.value_lens, .dispatches = r.dispatches, .grid = r.grid, .block = r.block };
}
fn expectRecState(r: *const Rec, before: RecState) !void {
    try equal(before.pipeline, r.pipeline);
    try equal(before.dispatches, r.dispatches);
    try equal(before.grid, r.grid);
    try equal(before.block, r.block);
    try testing.expectEqualSlices(usize, &before.value_lens, &r.value_lens);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&before.values), std.mem.asBytes(&r.values));
    for (before.buffers, r.buffers) |a, b| {
        try equal(a.used, b.used);
        try equal(a.id, b.id);
        try equal(a.off, b.off);
    }
}
test "Metal FITQ: v2 invalid split and malformed extents fail before encoder activity" {
    var rec: Rec = .{};
    const pool: Buf = .{ .id = 404 };
    const w = Ref{ .buf = pool, .off = 0 };
    const s = Ref{ .buf = pool, .off = 4096 };
    const x = Ref{ .buf = pool, .off = 8192 };
    const y = Ref{ .buf = pool, .off = 12288 };
    const p = Ref{ .buf = pool, .off = 16384 };
    const args0 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 0, .code = 10 };
    var before = recState(&rec);
    try testing.expectError(error.InvalidSplitK, v2.encodeGemvG1(&rec, 1, w, s, x, y, p, args0, 1, 128));
    try expectRecState(&rec, before);
    before = recState(&rec);
    try testing.expectError(error.InvalidSplitK, v2.encodeReduce(&rec, 1, 1, p, s, y, args0, 128));
    try expectRecState(&rec, before);
    try equal(@as(usize, 0), rec.dispatches);
    try testing.expectError(error.BadShape, v2.payloadBytes(0, 128, 10));
    try testing.expectError(error.BadShape, v2.payloadBytes(128, 130, 10));
    try testing.expectError(error.BadCode, v2.payloadBytes(128, 128, 15 + 1));
    try equal(@as(u64, @intCast((@as(u128, 0xFFFFFFF0 / 16) * (@as(u128, 0xFFFFFFF0 / 16))) * @as(u128, v2.specs[0].W) * 4)), try v2.payloadBytes(0xFFFFFFF0, 0xFFFFFFF0, 0));
    // Valid launch control must alter the recorded state; rejected launches above must not.
    const args1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    before = recState(&rec);
    try v2.encodeGemvG1(&rec, 1, w, s, x, y, p, args1, 1, 128);
    try expect(!std.meta.eql(before.pipeline, rec.pipeline));
    try equal(@as(usize, 1), rec.dispatches);
}
