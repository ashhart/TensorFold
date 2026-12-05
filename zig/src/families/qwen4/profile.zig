//! TF_QWEN4_PROFILE: decode-token GPU and host-encode times per layer part; it splits command buffers, never kernels.
const std = @import("std");
pub const Group = enum { embed, ple, hc_attention, gdn, qsa, hc_mlp, router, shared_expert, experts, readout, head, draw };
const groups = @typeInfo(Group).@"enum".field_names.len;
/// TF_QWEN4_PROFILE's decode tokens between reports, or null (off); the startup check refuses bad text.
pub fn requested() ?u64 {
    return every(@import("sys").environment.read(u64, "TF_QWEN4_PROFILE", 0) catch return null);
}
/// TF_QWEN4_PROFILE's tokens between reports: 0 is off, 1 is every 64, N is every N.
pub fn every(n: u64) ?u64 {
    return switch (n) {
        0 => null,
        1 => 64,
        else => n,
    };
}
pub const Profile = struct {
    every: u64,
    current: ?Group = null,
    since: f64 = 0,
    spans: [groups]u64 = @splat(0),
    gpu: [groups]f64 = @splat(0),
    host: [groups]f64 = @splat(0),
    tokens: u64 = 0,
    wall: f64 = 0, // seconds between consecutive profiled tokens' first encodes
    gaps: u64 = 0,
    last: ?f64 = null,
    /// A part's first operation closes the previous part: `g` commits that buffer, waits, and opens the next one.
    pub fn enter(p: *Profile, g: anytype, group: Group) !void {
        if (p.current == group) return;
        try p.close(g);
        const now = g.profileNow();
        if (group == .embed) {
            if (p.last) |last| {
                p.wall += now - last;
                p.gaps += 1;
            }
            p.last = now;
        }
        p.current = group;
        p.since = now;
        if (comptime @hasDecl(@TypeOf(g.*), "profileStart")) try g.profileStart();
    }
    fn close(p: *Profile, g: anytype) !void {
        const group = p.current orelse return;
        const i = @backingInt(group);
        const host = g.profileNow() - p.since;
        const gpu = try g.profileCut();
        p.host[i] += host;
        p.gpu[i] += gpu;
        p.spans[i] += 1;
        p.current = null;
    }
    /// The token's last part closes before the caller submits; every `every` tokens the totals go to the log.
    pub fn token(p: *Profile, g: anytype) !void {
        try p.close(g);
        p.tokens += 1;
        if (p.every > 0 and p.tokens % p.every == 0) p.report();
    }
    /// Abandons an open part after a failed forward; its partial times are not counted.
    pub fn drop(p: *Profile) void {
        p.current = null;
        p.last = null;
    }
    pub fn report(p: *const Profile) void {
        if (p.tokens == 0) return;
        const n: f64 = @floatFromInt(p.tokens);
        var gpu: f64 = 0;
        var host: f64 = 0;
        for (p.gpu, p.host) |x, y| {
            gpu += x;
            host += y;
        }
        const wall = if (p.gaps == 0) 0 else p.wall * 1e3 / @as(f64, @floatFromInt(p.gaps));
        std.log.info("qwen4 profile: {d} decode tokens, gpu {d:.3} ms/token, host encode {d:.3} ms/token, profiled wall {d:.3} ms/token", .{ p.tokens, gpu * 1e3 / n, host * 1e3 / n, wall });
        for (std.enums.values(Group), 0..) |group, i| {
            if (p.spans[i] == 0) continue;
            std.log.info("qwen4 profile: {s:<14} {d:>6.1} spans/token gpu {d:>8.3} ms/token host {d:>8.3} ms/token", .{ @tagName(group), @as(f64, @floatFromInt(p.spans[i])) / n, p.gpu[i] * 1e3 / n, p.host[i] * 1e3 / n });
        }
    }
};
