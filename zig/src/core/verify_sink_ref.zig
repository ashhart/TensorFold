//! A host reference verify step over the four pools: each row writes where the map says and reads its own slot only.
const std = @import("std");
const vs = @import("verify_sink.zig");
const audit = @import("verify_sink_audit.zig");

/// A planted defect in the step's writes or reads, for the audit's tests; `none` is the step itself.
pub const Fault = enum { none, padding_slot0, shared_sink_index, cross_lane, sink_alias_live, reads_sink, real_into_sink, past_committed };

/// Pools' buffers, the audit when TF_VERIFY_SINK_AUDIT is on (null: no fill, hash or check), and a planted fault.
pub const Engine = struct {
    pools: vs.Pools,
    mem: [vs.kinds][]f32,
    audit: ?audit.Audit = null,
    fault: Fault = .none,
    fault_pool: ?vs.Kind = null, // the one pool a planted fault touches (null: every pool it names)

    pub fn init(a: std.mem.Allocator, pools: vs.Pools, audited: bool) !Engine {
        try vs.validate(&pools);
        var e: Engine = .{ .pools = pools, .mem = undefined };
        var made: usize = 0;
        errdefer for (e.mem[0..made]) |m| a.free(m);
        for (&e.mem, pools) |*m, p| {
            m.* = try a.alloc(f32, try p.floats());
            @memset(m.*, 0);
            made += 1;
        }
        if (audited) e.audit = try .init(a, &e.pools);
        return e;
    }
    pub fn deinit(e: *Engine, a: std.mem.Allocator) void {
        if (e.audit) |*x| x.deinit(a);
        for (e.mem) |m| a.free(m);
    }

    /// One verify step: `tokens[r]` for each real row (padding reads token 0), `out[r]` each row's logit stand-in.
    pub fn step(e: *Engine, lanes: []const vs.Lane, m: *const vs.Map, tokens: []const u32, out: []f32) vs.Error!void {
        if (e.audit) |*x| try x.before(&e.pools, &e.mem, lanes, m);
        for (0..m.bucket) |r| {
            out[r] = 0;
            const token: u32 = if (m.owner[r] != null) tokens[r] else 0;
            for (e.pools, e.mem, 0..) |p, buf, k| {
                const v = try e.row(p, buf, e.target(lanes, m, k, r), m.owner[r], lanes, k, m.pos[r], token);
                if (m.owner[r]) |li| if (lanes[li].slots[k] != null) {
                    out[r] += v;
                };
            }
        }
        if (e.audit) |*x| try x.after(&e.pools, &e.mem);
    }

    /// Where row `r` writes in pool `k`: the map's target unless a planted fault redirects it.
    fn target(e: *const Engine, lanes: []const vs.Lane, m: *const vs.Map, k: usize, r: usize) vs.Target {
        const p = e.pools[k];
        const t = m.to[k][r];
        if (e.fault_pool) |only| if (only != p.kind) return t;
        const own = if (m.owner[r]) |li| lanes[li].slots[k] else null;
        const first_lane = m.owner[r] != null and m.owner[r].? == 0;
        return switch (e.fault) {
            .padding_slot0 => if (own == null) .{ .slot = 0, .row = t.row } else t,
            .shared_sink_index => if (own == null) .{ .slot = e.pools[@backingInt(vs.Kind.drafter_kv)].sink(), .row = t.row } else t,
            .cross_lane => if (m.owner[r] != null and m.owner[r].? == 1 and own != null) .{ .slot = lanes[0].slots[k].?, .row = t.row } else t,
            .sink_alias_live => if (own == null) .{ .slot = p.live - 1, .row = t.row } else t,
            .real_into_sink => if (first_lane and own != null and p.kind == .full_kv) .{ .slot = p.sink(), .row = t.row } else t,
            .past_committed => if (first_lane and own != null and p.kind == .full_kv) .{ .slot = t.slot, .row = t.row + 1 } else t,
            .none, .reads_sink => t,
        };
    }

    /// Writes one row and returns its first value: KV rows read the slot's earlier rows, a state its last value.
    fn row(e: *const Engine, p: vs.Pool, buf: []f32, to: vs.Target, owner: ?u32, lanes: []const vs.Lane, k: usize, pos: u32, token: u32) vs.Error!f32 {
        const from = if (e.fault == .reads_sink and owner != null and owner.? == 0 and p.kind == .full_kv and lanes[0].slots[k] != null) p.sink() else to.slot;
        const dst = try p.at(buf, to.slot, to.row);
        const tf: f32 = @floatFromInt(token);
        const pf: f32 = @floatFromInt(pos);
        var context: f32 = 0;
        if (p.kind != .recurrent) {
            const seen = if (p.kind == .swa_kv) @min(pos, p.window) else pos;
            for (0..seen) |back| {
                const q = pos - 1 - @as(u32, @intCast(back));
                const read = if (p.kind == .swa_kv) q % p.rows else q;
                if (read < p.rows) context += (try p.at(buf, from, read))[0] * 0.125;
            }
        }
        for (dst, 0..) |*d, j| {
            const jf: f32 = @floatFromInt(j);
            d.* = if (p.kind == .recurrent) d.* * 0.5 + tf * 0.25 + jf else tf * 0.5 + pf * 0.25 + jf + context;
        }
        return dst[0];
    }
};
