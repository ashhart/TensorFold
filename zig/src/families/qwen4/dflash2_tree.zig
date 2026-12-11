//! Multi-branch DFlash2 tree selection with nucleus-filtered keyed Gumbel noise matching the GPU sampler.
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const selector = @import("qwen27_dflash").selector;
const dw = @import("qwen27_dflash").weights;

pub const default_tree_nodes: u32 = 7;
pub const default_tree_children: u32 = 4;
pub const greedy_temp: f64 = 0.35;
pub const tau: f64 = 1.0;
pub const edge: f64 = 0.6;
pub const noise_weight: f64 = 1.0;
pub const top_p_slack: f64 = 0.03;

pub const fixed_prior = [_]f64{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
pub const default_prior = [_]f64{ 0.84, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60, 0.56, 0.52, 0.48, 0.44, 0.40, 0.36, 0.32, 0.28 };

pub fn windowCosts(comptime Cost: type) [16]Cost {
    return .{
        .{ .width = 1, .ms = 6.0 },
        .{ .width = 2, .ms = 8.4 },
        .{ .width = 3, .ms = 9.0 },
        .{ .width = 4, .ms = 9.5 },
        .{ .width = 5, .ms = 9.9 },
        .{ .width = 6, .ms = 10.3 },
        .{ .width = 7, .ms = 10.7 },
        .{ .width = 8, .ms = 11.1 },
        .{ .width = 9, .ms = 11.4 },
        .{ .width = 10, .ms = 11.7 },
        .{ .width = 11, .ms = 12.0 },
        .{ .width = 12, .ms = 12.3 },
        .{ .width = 13, .ms = 12.6 },
        .{ .width = 14, .ms = 12.9 },
        .{ .width = 15, .ms = 13.2 },
        .{ .width = 16, .ms = 13.5 },
    };
}

/// Nucleus-filtered keyed Gumbel draw matching the GPU sampler's uniform24 stream.
pub fn GumbelCtx(comptime L: type) type {
    return struct {
        const Self = @This();
        seed: u64 = 0,
        first_pos: u64 = 0,
        depth: usize = 0,
        topk: usize = 0,
        candidates: []const u32 = &.{},
        in_nucleus: [16]u16 = @splat(0xFFFF),

        pub fn initNucleus(self: *Self, lattice: op.Lattice, first_pos: u64, smp: L.Sampling) void {
            self.first_pos = first_pos;
            self.depth = @min(@as(usize, lattice.depth), 16);
            self.topk = @min(@as(usize, lattice.topk), 16);
            self.candidates = lattice.candidates;
            if (self.topk == 0 or smp.temperature <= 0.0) {
                self.in_nucleus = @splat(0xFFFF);
                return;
            }
            const inv_t = 1.0 / smp.temperature;
            const eff_top_p = if (smp.top_p > 0.0 and smp.top_p < 1.0) @min(1.0, smp.top_p + top_p_slack) else 1.0;
            const min_log = smp.minLog();
            for (0..self.depth) |d| {
                const row = d * @as(usize, lattice.topk);
                var ord: [16]u8 = undefined;
                var zs: [16]f64 = undefined;
                for (0..self.topk) |i| {
                    ord[i] = @intCast(i);
                    zs[i] = @as(f64, lattice.unary[row + i]) * inv_t;
                }
                for (1..self.topk) |i| {
                    const oi = ord[i];
                    const zi = zs[oi];
                    var j = i;
                    while (j > 0 and zi > zs[ord[j - 1]]) : (j -= 1) ord[j] = ord[j - 1];
                    ord[j] = oi;
                }
                var keep: usize = self.topk;
                if (smp.top_k > 0 and smp.top_k < keep) keep = smp.top_k;
                const z0 = zs[ord[0]];
                if (eff_top_p < 1.0) {
                    var w: [16]f64 = undefined;
                    var total: f64 = 0.0;
                    for (0..keep) |j| {
                        w[j] = @exp(zs[ord[j]] - z0);
                        total += w[j];
                    }
                    if (total > 0.0 and std.math.isFinite(total)) {
                        var cum: f64 = 0.0;
                        var below: usize = 0;
                        for (0..keep) |j| {
                            cum += w[j] / total;
                            if (cum < eff_top_p) below += 1;
                        }
                        keep = @min(keep, below + 1);
                    }
                }
                if (std.math.isFinite(min_log)) {
                    const fl = z0 + min_log;
                    var m: usize = 0;
                    for (0..keep) |j| {
                        if (zs[ord[j]] >= fl) m += 1 else break;
                    }
                    keep = @max(1, m);
                }
                var mask: u16 = 0;
                for (0..keep) |j| mask |= (@as(u16, 1) << @intCast(ord[j]));
                self.in_nucleus[d] = mask;
            }
        }

        pub fn draw(ptr: *anyopaque, pos: u64, token: u32) anyerror!f64 {
            const self: *const Self = @ptrCast(@alignCast(ptr));
            if (pos >= self.first_pos) {
                const d: usize = @intCast(pos - self.first_pos);
                if (d < self.depth) {
                    const row = d * self.topk;
                    for (0..self.topk) |i| {
                        if (self.candidates[row + i] == token) {
                            if ((self.in_nucleus[d] & (@as(u16, 1) << @intCast(i))) == 0) return 0.0;
                            break;
                        }
                    }
                }
            }
            const u_raw = L.gpu_rule.uniform24(self.seed, @intCast(pos), token);
            const max_u: f32 = @bitCast(@as(u32, 0x3F7FFFFF));
            const u: f64 = @as(f64, @min(u_raw, max_u));
            return -@log(-@log(u));
        }
    };
}

pub const Selection = struct {
    count: u32 = 0,
    is_tree: bool = false,
    probs_valid: bool = false,
};

pub fn select(
    comptime L: type,
    gpa: std.mem.Allocator,
    graph: *const dw.Graph,
    lattice: op.Lattice,
    pending: u32,
    position: u64,
    n: u32,
    max_depth: u32,
    sampling: ?L.Sampling,
    use_tree: bool,
    out_held: *[15]u32,
    out_parents: *[15]i32,
    out_probs: *[15]f64,
) !Selection {
    const nodes = if (use_tree) @min(@max(n, default_tree_nodes), @as(u32, 15)) else @min(n, max_depth);
    var gctx: GumbelCtx(L) = .{};
    var opts: selector.Options = .{
        .nodes = nodes,
        .children = if (use_tree) default_tree_children else 1,
        .tau = tau,
        .edge = edge,
        .noise_weight = noise_weight,
    };
    var is_greedy = true;
    if (sampling) |smp| {
        if (smp.temperature > 0) {
            is_greedy = false;
            opts.temperature = smp.temperature;
            if (comptime @hasDecl(L, "gpu_rule") and @hasDecl(L.gpu_rule, "uniform24")) {
                gctx.seed = smp.seed;
                gctx.initNucleus(lattice, position, smp);
                opts.noise = .{ .ptr = &gctx, .draw = GumbelCtx(L).draw };
            }
        }
    }
    if (is_greedy and use_tree) opts.temperature = greedy_temp;

    var proposed = try selector.propose(gpa, graph, lattice, pending, position, opts);
    defer proposed.deinit();

    var sel: Selection = .{ .is_tree = use_tree };
    if (use_tree) {
        for (proposed.tokens, proposed.parents, proposed.scores, 0..) |token, parent, score, i| {
            if (i >= out_held.len) break;
            out_held[i] = token;
            out_parents[i] = parent;
            out_probs[i] = @exp(score);
            sel.count += 1;
        }
        if (sel.count == 0 and lattice.candidates.len > 0) {
            out_held[0] = lattice.candidates[0];
            out_parents[0] = -1;
            out_probs[0] = 0.5;
            sel.count = 1;
        }
        sel.probs_valid = sel.count > 0;
    } else {
        for (proposed.tokens, proposed.parents, proposed.scores, 0..) |token, parent, score, i| {
            if (parent != @as(i32, @intCast(i)) - 1) break;
            out_held[i] = token;
            out_parents[i] = parent;
            out_probs[i] = @exp(score);
            sel.count += 1;
        }
        sel.probs_valid = sel.count > 0;
    }
    return sel;
}
