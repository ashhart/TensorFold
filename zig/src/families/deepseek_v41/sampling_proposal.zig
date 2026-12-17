//! Rank-agreed device proposals with authoritative host sampling for exact full-vocabulary decisions.
const std = @import("std");
const Sampling = @import("dsv41_serve").sampling.Sampling;

pub fn key(value: f32, id: u32) u64 {
    const bits: u32 = @bitCast(value + 0.0);
    const mono = if (bits & 0x8000_0000 == 0) bits | 0x8000_0000 else ~bits;
    return @as(u64, mono) << 32 | (0xFFFF_FFFF - id);
}

pub fn token(k: u64) u32 {
    return 0xFFFF_FFFF - @as(u32, @truncate(k));
}

pub fn better(score: f64, order: u64, best_score: f64, best_order: u64) bool {
    return order != 0 and !std.math.isNan(score) and (best_order == 0 or score > best_score or
        (score == best_score and order > best_order));
}

pub fn choose(p: anytype, dev: anytype, lg: u64, n: usize, requested: Sampling, positions: ?[]const u64, out: []u32) !void {
    const vt = dev.vtable;
    const world = p.comm.world();
    const words = n + 2;
    const send = try vt.scratch(dev.ptr, 4, 8 * words);
    const recv = try vt.scratch(dev.ptr, 5, 8 * world * words);
    const host = try p.hostBytes(8 * world * words);
    const meta: []u64 = @alignCast(std.mem.bytesAsSlice(u64, host));
    @memset(meta, 0);
    meta[0] = @intFromBool(vt.gumbel != null);
    if (p.comm.rank() == 0) {
        meta[1] = requested.seed;
        for (0..n) |r| meta[2 + r] = if (positions) |ps| ps[r] else 0;
    }
    try vt.upload(dev.ptr, host[0 .. 8 * words], send);
    try p.comm.allGather(send, recv, words, .f64, vt.stream(dev.ptr));
    try vt.download(dev.ptr, recv, host);
    var common = true;
    for (0..world) |rank| common = common and meta[rank * words] == 1;
    var sampling = requested;
    sampling.seed = meta[1];
    try p.positions.resize(p.gpa, n);
    @memcpy(p.positions.items, meta[2..][0..n]);
    if (common and std.math.isFinite(sampling.temperature)) {
        const local = try vt.scratch(dev.ptr, 2, 16 * n);
        const gathered = try vt.scratch(dev.ptr, 3, 16 * world * n);
        const id0 = p.lo orelse @as(u32, @intCast(p.comm.rank() * p.V));
        try vt.gumbel.?(dev.ptr, lg, n, p.V, id0, recv + 8, sampling.temperature, local);
        try p.comm.allGather(local, gathered, 2 * n, .f64, vt.stream(dev.ptr));
        const bytes = try p.hostBytes(16 * world * n);
        try vt.download(dev.ptr, gathered, bytes);
        const all: []const u64 = @alignCast(std.mem.bytesAsSlice(u64, bytes));
        for (0..n) |r| {
            var score = -std.math.inf(f64);
            var order: u64 = 0;
            var valid = true;
            for (0..world) |rank| {
                const at = 2 * (rank * n + r);
                const candidate_score: f64 = @bitCast(all[at]);
                const candidate_key = all[at + 1];
                valid = valid and candidate_key != 0 and token(candidate_key) < p.vocab and
                    std.math.isFinite(candidate_score);
                if (better(candidate_score, candidate_key, score, order)) {
                    score = candidate_score;
                    order = candidate_key;
                }
            }
            p.picks.items[r] = if (valid) .{ .token = token(order) } else .full_row;
        }
    } else for (p.picks.items) |*pick| pick.* = .full_row;
    p.full.clearRetainingCapacity();
    for (0..n) |r| try p.full.append(p.gpa, @intCast(r));
    try p.wholeRows(dev, lg, sampling, p.vocab, p.positions.items, out);
    if (common and std.math.isFinite(sampling.temperature)) for (p.picks.items, out[0..n]) |pick, exact| {
        p.proposal_checks += 1;
        p.proposal_corrections += @intFromBool(pick != .token or pick.token != exact);
    };
}
