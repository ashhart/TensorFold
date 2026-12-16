//! Christopher Owen's DeepSeek V4.1 Flash sink heuristic, applied only to greedy verification chains.
const std = @import("std");
const cuda = @import("cuda");
const Segment = @import("draft/iface.zig").Segment;
const Forward = @import("forward.zig").Forward;
const lp = @import("logprob_gpu.zig");

const column = 2455;
const max_rows: usize = @intCast(@import("block_wide.zig").max_rows);

const Target = @import("target.zig").GpuTarget;
const policy = @import("draft/sink_rejection.zig");

pub fn check(t: *Target, s: Segment, picks: []u32) !void {
    const n = s.tokens.len;
    if (n < 2 or n > max_rows or n != picks.len or t.f.cfg.hidden <= column) return error.SinkRows;
    if (s.parents != null or !@import("grammar_gpu.zig").allowsAll(s.masks) or s.logprobs != null or
        @import("sampling_pipe.zig").sampled(s.sampling)) return error.SinkUnsupported;
    var flags: [max_rows]bool = undefined;
    try inspect(t.f, flags[0..n]);
    const bounds = s.sink orelse return error.SinkUnsupported;
    const stop = policy.Stops{ .model = t.f.cfg.eos, .extra = bounds.eos };
    const count: usize = @intCast(@min(n - 1, bounds.limit -| s.draws[0]));
    const i = policy.parent(s.tokens[0 .. count + 1], picks, flags[0..n], stop) orelse return;
    var probe = Probe{ .t = t, .s = s };
    try policy.replace(&probe, i, s.tokens[i + 1], &picks[i], stop);
}

const Probe = struct {
    t: *Target,
    s: Segment,

    pub fn scores(p: Probe, i: usize) ![]const f32 {
        try lp.capture(p.t.f, @intCast(i), 1);
        return p.t.f.logprobs.captured.values.items;
    }

    // Keep the same admitted width and only change one row. Lanes keeps the original prefix.
    fn replay(p: Probe, ids: []const u32) !void {
        try p.t.f.engramCheck();
        try p.t.dropWindow(p.s.slot);
        if (p.t.rows) |b| {
            try b.window(&.{.{ .slot = p.s.slot, .start = p.s.start, .rows = @intCast(ids.len) }}, ids, false);
        } else try p.t.f.window(ids);
    }

    pub fn restore(p: Probe) !void {
        try p.replay(p.s.tokens);
        try p.t.f.runner.stream.synchronize();
        try p.t.f.engramCheck();
    }

    pub fn sunk(p: Probe, row: usize, token: u32) !bool {
        var ids: [max_rows]u32 = undefined;
        const n = p.s.tokens.len;
        @memcpy(ids[0..n], p.s.tokens);
        ids[row] = token;
        try p.replay(ids[0..n]);
        var flags: [max_rows]bool = undefined;
        try inspect(p.t.f, flags[0..n]);
        return flags[row];
    }
};

fn flagged(bits: u16) !bool {
    const v: f32 = @bitCast(@as(u32, bits) << 16);
    if (!std.math.isFinite(v)) return error.NonFiniteResidual;
    return @abs(v) > 85_000;
}

/// Read only the sink column from the last mHC collapse, before RMSNorm.
fn inspect(f: *Forward, flags: []bool) !void {
    const n = flags.len;
    const r = f.runner;
    const residual = r.addressOf("L.mhc.c") orelse return error.Unbound;
    if (f.sink_host == null) f.sink_host = try cuda.HostBuffer.alloc(r.d, 2 * max_rows);
    const host = f.sink_host.?.bytes[0 .. 2 * n];
    const copy: cuda.abi.Memcpy2D = .{
        .src = residual + 2 * column,
        .src_pitch = 2 * f.cfg.hidden,
        .dst_type = 1, // CU_MEMORYTYPE_HOST
        .dst_host = host.ptr,
        .dst = 0,
        .dst_pitch = 2,
        .width = 2,
        .height = n,
    };
    try r.d.check(r.d.api.cuMemcpy2DAsync_v2(&copy, r.stream.handle), "cuMemcpy2DAsync");
    try r.stream.synchronize();
    const values: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, host));
    for (values, flags) |value, *flag| flag.* = try flagged(value);
}

test "sink threshold on adjacent bf16 magnitudes, both signs" {
    try std.testing.expect(!try flagged(0x47a6)); // 84,992
    try std.testing.expect(!try flagged(0xc7a6));
    try std.testing.expect(try flagged(0x47a7)); // 85,504
    try std.testing.expect(try flagged(0xc7a7));
    try std.testing.expectError(error.NonFiniteResidual, flagged(0x7fc0));
    try std.testing.expectError(error.NonFiniteResidual, flagged(0xff80));
}
