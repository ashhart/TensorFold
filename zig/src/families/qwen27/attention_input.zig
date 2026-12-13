//! The attention projection stage writes K/V interleaved; the consumers read that layout directly.
pub fn project(k: anytype, e: anytype, weights: anytype, f: anytype, sums: anytype, rows: u32, t0: u32) !void {
    var q_sums = sums;
    if (@typeInfo(@TypeOf(sums)) == .optional) {
        if (q_sums) |*sum| sum.offset += @as(usize, t0) * 4;
    } else {
        q_sums.ref.offset += @as(usize, t0) * 4;
    }
    const q_in: @TypeOf(f.get(.input)) = .{ .buffer = f.get(.input).buffer, .offset = f.get(.input).offset + @as(usize, t0) * weights.q.k * 2 };
    const q_out: @TypeOf(f.get(.q_gate)) = .{ .buffer = f.get(.q_gate).buffer, .offset = f.get(.q_gate).offset + @as(usize, t0) * weights.q.n * 2 };
    var q_fused = false;
    var kv_fused = false;
    // A deferred input norm (tf_sq_nrm) stages into q and kv directly; t0's row tail shifts H, R and HO.
    if (comptime @typeInfo(@TypeOf(f)) == .pointer and @hasField(@TypeOf(f.*), "nrm_ctx")) {
        if (f.nrm_ctx) |nc| {
            f.nrm_ctx = null;
            const t0b = @as(usize, t0) * nc.width * 2;
            const Nref = @TypeOf(nc.h);
            q_fused = try k.nrmQuant(e, weights.q, .{ .buffer = nc.h.buffer, .offset = nc.h.offset + t0b }, if (nc.r) |r| Nref{ .buffer = r.buffer, .offset = r.offset + t0b } else null, nc.wt, nc.eps, .{ .buffer = nc.ho.buffer, .offset = nc.ho.offset + t0b }, q_out, nc.width, rows - t0, nc.shift);
            kv_fused = try k.nrmQuant(e, weights.kv, nc.h, nc.r, nc.wt, nc.eps, nc.ho, f.get(.mixed), nc.width, rows, nc.shift);
            if (!q_fused or !kv_fused) {
                try k.normShift(e, nc.h, nc.r, nc.wt, nc.eps, f.get(.dims), nc.ho, f.get(.input), f.get(.sums), nc.width, nc.rows, nc.shift);
                e.barrier();
            }
        }
    }
    if (!q_fused) try k.quant(e, weights.q, q_in, q_sums, f.get(.dims), q_out, rows - t0);
    if (!kv_fused) try k.quant(e, weights.kv, f.get(.input), sums, f.get(.dims), f.get(.mixed), rows);
    e.barrier();
}

const std = @import("std");
const Field = enum { input, dims, q_gate, mixed, key, value, sums };
const Ref = struct { buffer: Field, offset: usize = 0 };
const Sums = struct { ref: Ref, stride: u32 = 0 };
const Weight = struct { n: u32 = 1, k: u32 = 1 };
const Recording = struct {
    calls: [6][]const u8 = undefined,
    n: usize = 0,
    fn add(r: *Recording, name: []const u8) void {
        r.calls[r.n] = name;
        r.n += 1;
    }
    pub fn quant(r: *Recording, _: *@This(), weight: anytype, _: Ref, _: Sums, _: Ref, out: Ref, _: u32) !void {
        _ = weight;
        r.add(if (out.buffer == .q_gate) "q" else "kv");
    }
    pub fn unstack(r: *Recording, _: *@This(), _: Field, _: Field) !void {
        r.add("q27_slice");
    }
    pub fn barrier(r: *Recording) void {
        r.add("barrier");
    }
    pub fn get(_: *const Recording, f: Field) Ref {
        return .{ .buffer = f };
    }
};
test "qwen27 mixed: attentionForward projection stage has no q27_slice" {
    for ([_]u32{ 1, 16, 2048 }) |rows| {
        var record = Recording{};
        try project(&record, &record, .{ .q = Weight{}, .kv = Weight{} }, &record, Sums{ .ref = .{ .buffer = .sums } }, rows, 0);
        try std.testing.expectEqual(@as(usize, 3), record.n);
        for (record.calls[0..record.n], [_][]const u8{ "q", "kv", "barrier" }) |got, want|
            try std.testing.expectEqualStrings(want, got);
    }
}
