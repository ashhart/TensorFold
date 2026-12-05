//! Optional host-wall timing of successful handoffs, separate from GPU timestamps and served token rates.
const std = @import("std");

pub const Kind = enum { exchange, reduce, pick, send, wait };
pub const Span = struct {
    last: ?u64,
    ns: [4]u64 = @splat(0),

    pub fn begin(comptime Clock: type, enabled: bool) Span {
        return .{ .last = if (enabled) Clock.now() catch null else null };
    }

    pub fn mark(s: *Span, comptime Clock: type, stage: usize) void {
        const last = s.last orelse return;
        const next = Clock.now() catch {
            s.last = null;
            return;
        };
        if (next < last) {
            s.last = null;
            return;
        }
        s.ns[stage] = next - last;
        s.last = next;
    }
};

pub const Bucket = struct { calls: u64 = 0, ns: [4]u64 = @splat(0), max_ns: u64 = 0 };
pub const Stats = struct {
    calls: u64 = 0,
    kinds: [5]Bucket = @splat(.{}),

    pub fn record(s: *Stats, kind: Kind, span: Span) void {
        if (span.last == null) return;
        s.calls +|= 1;
        const b = &s.kinds[@backingInt(kind)];
        b.calls +|= 1;
        var total: u64 = 0;
        for (span.ns, 0..) |ns, i| {
            b.ns[i] +|= ns;
            total +|= ns;
        }
        b.max_ns = @max(b.max_ns, total);
    }

    pub fn report(s: *const Stats, rank: u32) void {
        if (s.calls == 0 or s.calls % 4096 != 0) return;
        for (s.kinds, 0..) |b, k| {
            if (b.calls == 0) continue;
            var us: [4]f64 = undefined;
            for (b.ns, 0..) |ns, i| us[i] = @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(b.calls)) / 1000;
            const kind: Kind = @fromBackingInt(@intCast(k));
            std.log.info("TP host sync rank{d} {s} n={d} mean_us producer={d:.3} relay_flush={d:.3} peer={d:.3} resume={d:.3} max_us={d:.3}", .{ rank, @tagName(kind), b.calls, us[0], us[1], us[2], us[3], @as(f64, @floatFromInt(b.max_ns)) / 1000 });
        }
    }
};
