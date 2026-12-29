//! Learn the next conditional rate from the target's bonus when a sampled chain runs out of priced rows.
const depth = @import("depth.zig");
const Engine = @import("engine.zig").Engine;
const Plan = @import("windows.zig").Plan;

pub fn note(st: *depth.State, at: usize, accepted: bool, rate: f64) void {
    const hit: f64 = if (accepted) 1.0 else 0.0;
    if (at < st.predictors.len) {
        st.p[at] = st.predictors[at].observe(hit, rate);
        st.adjusted += 1;
    } else st.p[at] += rate * (hit - st.p[at]);
    if (at < st.seen.len) st.seen[at] = st.depth_rounds;
    if (at < st.observed.len) st.observed[at] = st.depth_rounds;
}

pub const Extra = struct { depth: u32, token: u32 };

/// Read only a draft already held for this window. A price trim marks a row seen without observing its outcome.
pub fn extra(e: *Engine, p: *const Plan, d: u32) !?Extra {
    if (d != 1 or p.stream.granted != 1 or d >= p.held) return null;
    if (p.parents != null or p.lanes != null or p.context_copy) return null;
    if (p.probe_rows != null or p.tokens.len != 0 or p.stream.grammar != null) return null;
    const st = if (p.stream.depth) |*state| state else return null;
    if (d >= st.observed.len or st.depth_rounds + 1 - st.observed[d] < e.rule.k.depth_probe_every) return null;
    const read = e.backend.vtable.held orelse return null;
    const prefix = try e.arena.allocator().alloc(u32, d + 1);
    try read(e.backend.ptr, p.stream, prefix);
    return .{ .depth = d, .token = prefix[d] };
}

/// Only a complete chain commits its last draw as the bonus. No extra row was verified or accepted.
pub fn learn(p: *const Plan, drawn: []const u32, rate: f64) void {
    const next = p.next_held orelse return;
    if (p.kind != .head or p.held != next.depth or drawn.len != next.depth + 1) return;
    note(&p.stream.depth.?, next.depth, next.token == drawn[next.depth], rate);
}
