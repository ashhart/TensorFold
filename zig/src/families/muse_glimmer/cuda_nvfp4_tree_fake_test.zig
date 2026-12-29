//! A host GPU for Muse-Glimmer draft rounds: each KV row holds its token and position, and attention reads them back.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const fwd = @import("cuda_forward.zig");
const pair = @import("cuda_df2_pair.zig");
const tree = @import("cuda_tree.zig");
const base = @import("cuda_q4_fake_gpu_test.zig");
const fk = @import("cuda_q4_fake_kernels_test.zig");

const abi = cuda.abi;
const Rows = [*]u16;

/// The kernels this GPU runs or records, by symbol; any other launch does nothing.
pub const Op = enum(usize) { other = 1, embed, rope, kv_rows, attention, compact, argmax, walk, tree_walk, taps_compact, taps, lane, context };
const known = [_]struct { []const u8, Op, usize }{
    .{ "tf_mg_embed_nvfp4", .embed, 6 },
    .{ "tf_mg_rope_neox_kv_write", .rope, 15 },
    .{ "tf_mg_kv_rows_write", .kv_rows, 8 },
    .{ "tf_mg_gqa_flash_mma", .attention, 18 },
    .{ "tf_mg_kv_compact_path", .compact, 6 },
    .{ "tf_mg_argmax_f32", .argmax, 4 },
    .{ "tf_mg_df_walk", .walk, 11 },
    .{ "tf_mg_df_tree_walk", .tree_walk, 13 },
    .{ "tf_mg_df_taps_compact", .taps_compact, 4 },
    .{ "tf_mg_post_norm_residual_fused", .taps, 18 },
    .{ "tf_qmmf", .lane, 1 },
    .{ "tf_mg_df_qk_norm_rope_kv", .context, 16 },
};

/// One launch with its argument values, so a captured graph replays what it recorded.
pub const Call = struct {
    op: Op,
    grid_x: usize,
    args: [18]u64 = @splat(0),

    pub fn int(c: Call, i: usize) i32 {
        return @bitCast(@as(u32, @truncate(c.args[i])));
    }

    pub fn float(c: Call, i: usize) f32 {
        return @bitCast(@as(u32, @truncate(c.args[i])));
    }

    fn size(c: Call, i: usize) usize {
        return @intCast(c.int(i));
    }

    fn rows(c: Call, i: usize) Rows {
        return fk.ptrAs(u16, c.args[i]);
    }
};

/// What the tree walk grows from the stream's true continuation.
pub const Shape = enum { branches, chain, short_chain, nothing, mixed };
pub const Walk = struct { max_nodes: usize, got: usize };

const unrotated: u16 = 0xffff;
/// A drafter context row nobody wrote.
pub const empty: u16 = 0xffff;

fn mix(h: u64, v: u64) u64 {
    const x = (h ^ v) *% 0x9E3779B97F4A7C15;
    return x ^ (x >> 29);
}

/// The model this GPU computes: the next token hashes each layer's visible tokens, a sliding layer's only its window.
pub fn nextToken(cfg: *const cfg_mod.Config, tokens: []const u32) u32 {
    var state: u64 = 0;
    for (0..cfg.layers) |li| {
        const lo = if (cfg.isFull(li)) 0 else tokens.len -| cfg.sliding_window;
        var h: u64 = 7;
        for (tokens[lo..]) |tok| h = mix(h, tok);
        state = mix(state, h);
    }
    return @intCast(state % cfg.vocab);
}

pub const Gpu = struct {
    gpa: std.mem.Allocator,
    host: *base.Q4FakeGpu,
    cfg: *const cfg_mod.Config = undefined,
    sc: ?*const fwd.Scratch = null,
    pos0_dev: u64 = 0,
    /// A shared draft pass's inputs (cuda_df2_pair.zig Inputs), whose walks take their own stream's position.
    pair_in: u64 = 0,
    shared_walks: usize = 0,
    shared_trees: usize = 0, // of `walks`, those of a shared pass
    pass_rows: usize = 0,
    state: [1024]u64 = undefined,
    refs: [4][]const u32 = @splat(&.{}),
    taps: ?struct { at: u64, rows: usize, elems: usize } = null, // the drafter's tap rows, each its token and position
    tapped: u64 = 0, // the tap rows the drafter projects next
    context: [4][4096]u16 = @splat(@splat(empty)), // the tokens each slot's drafter context holds, by its ring's rows
    shape: Shape = .branches,
    odds: f64 = 0, // the chance each candidate walk gives its likeliest token, which lands as often (0: `shape` rules)
    barren: u32 = 0, // walks from a pending token this divides give no node (0: none)
    chains: bool = false, // no walk of a shared pass gives a node, so its streams take chains
    corrupt: usize = 0,
    uploads: std.ArrayList(struct { at: [*]const u8, len: usize, was: u64 }) = .empty, // async copies no wait has ended
    waits: usize = 0,
    fail_in: ?usize = null, // async uploads and launches until one fails (as not ready, which logs nothing)
    overwritten: usize = 0, // host staging changed before such a wait
    linear_walks: usize = 0,
    walks: std.ArrayList(Walk) = .empty,
    log: std.ArrayList(Call) = .empty,
    capture: ?std.ArrayList(Call) = null,
    graphs: std.ArrayList(std.ArrayList(Call)) = .empty,
    upload: @FieldType(cuda.abi.Api, "cuMemcpyHtoDAsync_v2") = undefined,
    wait: @FieldType(cuda.abi.Api, "cuStreamSynchronize") = undefined,

    var active: ?*Gpu = null;

    pub fn init(gpa: std.mem.Allocator) !*Gpu {
        const g = try gpa.create(Gpu);
        errdefer gpa.destroy(g);
        g.* = .{ .gpa = gpa, .host = try base.Q4FakeGpu.init(gpa) };
        const api = &g.host.drv.api;
        api.cuModuleGetFunction = getFunction;
        api.cuLaunchKernel = launchKernel;
        g.upload = api.cuMemcpyHtoDAsync_v2;
        g.wait = api.cuStreamSynchronize;
        api.cuMemcpyHtoDAsync_v2 = uploadAsync;
        api.cuStreamSynchronize = synchronize;
        api.cuStreamBeginCapture_v2 = beginCapture;
        api.cuStreamEndCapture = endCapture;
        api.cuGraphInstantiateWithFlags = instantiate;
        api.cuGraphDestroy = destroyGraph;
        api.cuGraphExecDestroy = destroyExec;
        api.cuGraphLaunch = launchGraph;
        active = g;
        return g;
    }

    pub fn deinit(g: *Gpu) void {
        for (g.graphs.items) |*list| list.deinit(g.gpa);
        g.graphs.deinit(g.gpa);
        g.walks.deinit(g.gpa);
        g.uploads.deinit(g.gpa);
        g.log.deinit(g.gpa);
        g.host.deinit();
        active = null;
        g.gpa.destroy(g);
    }

    /// Launches of `op` that ran, replays included.
    pub fn ran(g: *const Gpu, op: Op) usize {
        var n: usize = 0;
        for (g.log.items) |c| n += @intFromBool(c.op == op);
        return n;
    }

    fn uploadAsync(dst: abi.DevicePtr, src: ?*const anyopaque, n: usize, s: abi.Stream) callconv(.c) abi.Result {
        const g = active.?;
        if (g.fails()) return 600;
        const at: [*]const u8 = @ptrCast(src.?);
        g.uploads.append(g.gpa, .{ .at = at, .len = n, .was = std.hash.Wyhash.hash(0, at[0..n]) }) catch return 2;
        return g.upload(dst, src, n, s);
    }

    fn fails(g: *Gpu) bool {
        const left = g.fail_in orelse return false;
        g.fail_in = if (left == 0) null else left - 1;
        return left == 0;
    }

    fn synchronize(s: abi.Stream) callconv(.c) abi.Result {
        const g = active.?;
        g.waits += 1;
        for (g.uploads.items) |u| g.overwritten += @intFromBool(std.hash.Wyhash.hash(0, u.at[0..u.len]) != u.was);
        g.uploads.clearRetainingCapacity();
        return g.wait(s);
    }

    fn getFunction(out: *abi.Function, _: abi.Module, cname: [*:0]const u8) callconv(.c) abi.Result {
        const name = std.mem.span(cname);
        const op: Op = for (known) |k| {
            if (std.mem.eql(u8, name, k[0])) break k[1];
        } else .other;
        out.* = @ptrFromInt(@backingInt(op));
        return 0;
    }

    fn launchKernel(f: abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const g = active.?;
        const op: Op = @fromBackingInt(@intCast(@intFromPtr(f)));
        if (g.fails()) return 600;
        if (op == .other) return 0;
        var c: Call = .{ .op = op, .grid_x = gx };
        const count = for (known) |k| {
            if (k[1] == op) break k[2];
        } else unreachable;
        for (c.args[0..count], 0..) |*a, i| a.* = @as(*align(1) const u64, @ptrCast(params.?[i].?)).*;
        if (g.capture) |*list| {
            list.append(g.gpa, c) catch return 2;
            return 0;
        }
        return g.exec(c);
    }

    fn beginCapture(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        active.?.capture = .empty;
        return 0;
    }

    fn endCapture(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
        const g = active.?;
        g.graphs.append(g.gpa, g.capture.?) catch return 2;
        g.capture = null;
        out.* = @ptrFromInt(g.graphs.items.len);
        return 0;
    }

    fn instantiate(out: *abi.GraphExec, graph: abi.Graph, _: c_ulonglong) callconv(.c) abi.Result {
        out.* = @ptrFromInt(@intFromPtr(graph));
        return 0;
    }

    fn destroyGraph(_: abi.Graph) callconv(.c) abi.Result {
        return 0;
    }

    fn destroyExec(_: abi.GraphExec) callconv(.c) abi.Result {
        return 0;
    }

    fn launchGraph(exec_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        const g = active.?;
        for (g.graphs.items[@intFromPtr(exec_) - 1].items) |c| {
            const rc = g.exec(c);
            if (rc != 0) return rc;
        }
        return 0;
    }

    fn exec(g: *Gpu, c: Call) abi.Result {
        switch (c.op) {
            .taps, .lane, .context => {},
            else => g.log.append(g.gpa, c) catch return 2,
        }
        switch (c.op) {
            .embed => g.embed(c),
            .rope => rope(c),
            .kv_rows => kvRows(c),
            .attention => g.attention(c),
            .compact => compact(c),
            .argmax => {
                const from = g.pass_rows - c.grid_x;
                for (0..c.grid_x) |r| {
                    fk.ptrAs(u32, c.args[1])[r] = @intCast(g.state[from + r] % g.cfg.vocab);
                    fk.ptrAs(u32, c.args[2])[r] = 0;
                    // the pick, then each id after it a step less likely
                    for (0..g.cfg.vocab) |id| {
                        const steps = (id + g.cfg.vocab - g.state[from + r] % g.cfg.vocab) % g.cfg.vocab;
                        fk.ptrAs(f32, c.args[0])[r * g.cfg.vocab + id] = -@as(f32, @floatFromInt(steps));
                    }
                }
            },
            .taps => g.writeTaps(c),
            .taps_compact => for (1..c.size(2)) |i| {
                const src: usize = @intCast((c.args[1] >> @intCast(i * 4)) & 15);
                const n = c.size(3);
                if (src != i) @memcpy(c.rows(0)[i * n ..][0..n], c.rows(0)[src * n ..][0..n]);
            },
            .lane => if (g.taps) |tp| {
                if (c.args[0] >= tp.at and c.args[0] < tp.at + tp.rows * tp.elems * 2) g.tapped = c.args[0];
            },
            .context => g.absorb(c),
            .walk => g.walk(c),
            .tree_walk => g.treeWalk(c) catch return 2,
            .other => {},
        }
        return 0;
    }

    /// The target's embedding starts a pass: its projections would give each row's Q, K and V, unrotated.
    fn embed(g: *Gpu, c: Call) void {
        const sc = g.sc orelse return;
        if (c.args[0] != sc.ids) return;
        const q_row = g.cfg.heads * g.cfg.head_dim;
        const kv_row = g.cfg.kv_heads * g.cfg.head_dim;
        g.pass_rows = c.grid_x;
        for (0..c.grid_x) |r| {
            const tok: u16 = @intCast(fk.ptrAs(u32, sc.ids)[r]);
            for ([_]u64{ sc.q, sc.k, sc.v }, [_]usize{ q_row, kv_row, kv_row }) |p, n| {
                const row = fk.ptrAs(u16, p)[r * n ..][0..n];
                @memset(row, tok);
                row[1] = unrotated;
            }
            g.state[r] = 0;
        }
    }

    fn writeTaps(g: *Gpu, c: Call) void {
        const tp = g.taps orelse return;
        if (c.args[5] == 0) return;
        if (c.args[5] != tp.at) g.corrupt += 1;
        for (0..c.grid_x) |r| {
            const row = c.rows(5)[r * tp.elems ..];
            row[0] = @intCast(fk.ptrAs(u32, g.sc.?.ids)[r]);
            row[1] = @intCast(fk.ptrAs(i64, g.sc.?.positions)[r]);
        }
    }

    /// The drafter's context rows; a tap written at another position than it is stored at is corrupt.
    fn absorb(g: *Gpu, c: Call) void {
        const tp = g.taps orelse return;
        if (c.int(13) != 0) return; // a draft block's own rows
        for (0..c.size(8)) |r| {
            const tap = fk.ptrAs(u16, g.tapped)[r * tp.elems ..];
            const pos: usize = @intCast(fk.ptrAs(i64, c.args[7])[r]);
            if (tap[1] != pos) g.corrupt += 1;
            g.context[c.size(11)][pos % c.size(12)] = tap[0];
        }
    }

    /// tf_mg_rope_neox_kv_write: Q rows rotated in place, K rows rotated into the cache at their position's slot.
    fn rope(c: Call) void {
        const hd = c.size(8);
        const q_row = c.size(6) * hd;
        const kv_row = c.size(7) * hd;
        const slots: i64 = @bitCast(c.args[9]);
        for (0..c.grid_x) |r| {
            const pos = fk.ptrAs(i64, c.args[5])[r];
            if (pos < 0 or slots <= 0) continue;
            const slot = if (c.int(10) > 0) @mod(pos, slots) else pos;
            if (slot >= slots) continue;
            if (q_row > 0) c.rows(0)[r * q_row + 1] = @truncate(@as(u64, @bitCast(pos)));
            if (kv_row == 0) continue;
            const at = @as(usize, @intCast(slot)) * kv_row;
            @memcpy(c.rows(3)[at..][0..kv_row], c.rows(1)[r * kv_row ..][0..kv_row]);
            @memcpy(c.rows(4)[at..][0..kv_row], c.rows(2)[r * kv_row ..][0..kv_row]);
            c.rows(3)[at + 1] = @truncate(@as(u64, @bitCast(pos)));
        }
    }

    fn kvRows(c: Call) void {
        const first = fk.ptrAs(i64, c.args[4])[0];
        const slots: i64 = @bitCast(c.args[5]);
        const n = c.size(7);
        for (0..c.grid_x) |r| {
            if (first < 0 or slots <= 0) return;
            const pos = first + @as(i64, @intCast(r));
            const slot = if (c.int(6) > 0) @mod(pos, slots) else pos;
            if (slot >= slots) continue;
            const at = @as(usize, @intCast(slot)) * n;
            @memcpy(c.rows(2)[at..][0..n], c.rows(0)[r * n ..][0..n]);
            @memcpy(c.rows(3)[at..][0..n], c.rows(1)[r * n ..][0..n]);
        }
    }

    /// Each row folds the tokens it sees, in position order; a row read at the wrong position or unrotated is corrupt.
    fn attention(g: *Gpu, c: Call) void {
        const hd = 128;
        const q_row = c.size(12) * hd;
        const kv_row = c.size(13) * hd;
        const slots: i64 = @bitCast(c.args[14]);
        const window = c.int(15);
        // a shared round's windows follow each other in the pass
        const row0: usize = @intCast((c.args[0] - g.sc.?.q) / (q_row * 2));
        for (0..c.size(11)) |r| {
            const pos = fk.ptrAs(i64, c.args[8])[r];
            if (c.rows(0)[r * q_row + 1] != @as(u16, @truncate(@as(u64, @bitCast(pos))))) g.corrupt += 1;
            var ancestors: [16]i64 = undefined;
            var n: usize = 0;
            var first: i64 = pos + 1;
            if (c.args[9] != 0) {
                first = fk.ptrAs(i64, c.args[10])[0];
                for (0..16) |j| if (fk.ptrAs(u16, c.args[9])[r] >> @intCast(j) & 1 != 0) {
                    ancestors[n] = first + @as(i64, @intCast(j));
                    n += 1;
                };
                if (first + @as(i64, @intCast(n)) != pos + 1) g.corrupt += 1;
            }
            var h: u64 = 7;
            var p: i64 = if (window > 0) @max(0, pos + 1 - window) else 0;
            while (p <= pos) : (p += 1) {
                if (p - first >= @as(i64, @intCast(n))) {
                    g.corrupt += 1; // its mask or base is another window's
                    break;
                }
                const at_pos = if (p < first) p else ancestors[@intCast(p - first)];
                const slot = if (window > 0) @mod(at_pos, slots) else at_pos;
                const at = @as(usize, @intCast(slot)) * kv_row;
                const k = c.rows(1)[at..][0..kv_row];
                const v = c.rows(2)[at..][0..kv_row];
                const same = k[0] == v[0] and k[kv_row - 1] == k[0] and v[kv_row - 1] == v[0];
                if (!same or k[1] != @as(u16, @truncate(@as(u64, @bitCast(p))))) g.corrupt += 1;
                h = mix(h, k[0]);
            }
            g.state[row0 + r] = mix(g.state[row0 + r], h);
        }
    }

    fn compact(c: Call) void {
        const n = c.size(5);
        for (fk.ptrAs(tree.KvLayerDesc, c.args[1])[0..c.grid_x]) |d| {
            for (1..c.size(4)) |i| {
                const src: i64 = @intCast((c.args[3] >> @intCast(i * 4)) & 15);
                for ([_]u64{ d.k_off, d.v_off }) |off| {
                    const cache = fk.ptrAs(u16, c.args[0] + off);
                    var slots: [2]usize = undefined;
                    for (&slots, [_]i64{ src, @intCast(i) }) |*s, row| {
                        const pos = @as(i64, @bitCast(c.args[2])) + row;
                        s.* = @intCast(if (d.ring_window > 0) @mod(pos, d.kv_slots) else pos);
                    }
                    if (slots[0] != slots[1]) @memcpy(cache[slots[1] * n ..][0..n], cache[slots[0] * n ..][0..n]);
                }
            }
        }
    }

    /// The reply's own token `ahead` places after the pending token at `pos0`, for whichever stream holds it there.
    fn truth(g: *const Gpu, pos0: usize, pending: u32, ahead: usize) u32 {
        for (g.refs) |ref| if (pos0 < ref.len and ref[pos0] == pending) {
            return if (pos0 + ahead < ref.len) ref[pos0 + ahead] else 0;
        };
        return 0;
    }

    fn wrong(g: *const Gpu, tok: u32) u32 {
        return (tok + 1) % @as(u32, @intCast(g.cfg.vocab));
    }

    /// Whether a walk is a shared pass's: it reads its pending token from that pass's inputs.
    pub fn isShared(g: *const Gpu, c: Call) bool {
        const anchors = g.pair_in + @offsetOf(pair.Inputs, "anchor");
        return g.pair_in != 0 and c.args[5] >= anchors and c.args[5] < anchors + pair.width * 4;
    }

    fn walk(g: *Gpu, c: Call) void {
        const anchors = g.pair_in + @offsetOf(pair.Inputs, "anchor");
        const shared = g.isShared(c);
        if (shared) g.shared_walks += 1 else g.linear_walks += 1;
        const at = if (shared) g.pair_in + (c.args[5] - anchors) * 2 else g.pos0_dev;
        const pos0: usize = @intCast(fk.ptrAs(i64, at)[0]);
        const right = 2 + pos0 % 7;
        for (0..c.size(7)) |i| {
            const tok = g.truth(pos0, fk.ptrAs(u32, c.args[5])[0], i + 1);
            if (g.odds > 0) {
                fk.ptrAs(u32, c.args[6])[i] = g.candidate(pos0 + i + 1, tok, 0);
                continue;
            }
            fk.ptrAs(u32, c.args[6])[i] = if (i < right) tok else g.wrong(tok);
        }
    }

    /// Under `odds`, a candidate's chance by rank: each after the first has half the one before, within what is left.
    fn chance(g: *const Gpu, rank: usize) f64 {
        return if (rank == 0) g.odds else @min(g.odds, 1 - g.odds) * std.math.pow(f64, 0.5, @floatFromInt(rank));
    }

    /// The candidate of `rank` for the text's token at `pos`: that token itself as often as the rank's chance says.
    fn candidate(g: *const Gpu, pos: usize, tok: u32, rank: usize) u32 {
        var u = @as(f64, @floatFromInt(mix(mix(5, pos), tok) >> 11)) / (1 << 53);
        for (0..rank) |r| u -= g.chance(r);
        const lands = u >= 0 and u < g.chance(rank);
        return if (lands) tok else (tok + 1 + @as(u32, @intCast(rank))) % @as(u32, @intCast(g.cfg.vocab));
    }

    /// tf_mg_df_tree_walk's growth over those candidates: the likeliest open node next, its children behind it.
    fn bestFirst(g: *const Gpu, pos0: usize, pending: u32, most: usize, pr: tree.TreeParams, toks: [*]u32, parents: [*]i32) usize {
        const Node = struct { chance: f64, level: usize, parent: i32, tok: u32 };
        var open: [80]Node = undefined;
        var len: usize = 0;
        var from: Node = .{ .chance = 1, .level = 0, .parent = -1, .tok = pending };
        var n: usize = 0;
        while (n < most) : (n += 1) {
            const kids: usize = @intCast(if (n == 0) pr.root_branch else pr.deep_branch);
            const tok = g.truth(pos0, pending, from.level + 1);
            for (0..kids) |rank| {
                const p = from.chance * g.chance(rank);
                if (from.level >= 15 or (p < pr.min_prob and (n > 0 or rank > 0))) break;
                // a node off the text has no right child, whatever its token: the verify stops at it
                open[len] = .{ .chance = p, .level = from.level + 1, .parent = @as(i32, @intCast(n)) - 1, .tok = g.candidate(pos0 + from.level + 1, tok, rank) };
                len += 1;
            }
            if (len == 0) break;
            var best: usize = 0;
            for (open[0..len], 0..) |x, i| if (x.chance > open[best].chance or (x.chance == open[best].chance and x.level < open[best].level)) {
                best = i;
            };
            from = open[best];
            len -= 1;
            open[best] = open[len];
            toks[n] = from.tok;
            parents[n] = from.parent;
        }
        return n;
    }

    fn treeWalk(g: *Gpu, c: Call) !void {
        if (g.isShared(c)) {
            g.shared_trees += 1;
            if (g.chains) {
                fk.ptrAs(i32, c.args[8])[15] = 0;
                return g.walks.append(g.gpa, .{ .max_nodes = @intCast(fk.ptrAs(tree.TreeParams, c.args[6])[0].max_nodes), .got = 0 });
            }
        }
        const pr = fk.ptrAs(tree.TreeParams, c.args[6])[0];
        const pending = fk.ptrAs(u32, c.args[5])[0];
        const pos0: usize = @intCast(pr.pos0);
        const most: usize = @intCast(@min(pr.max_nodes, c.int(9)));
        const toks = fk.ptrAs(u32, c.args[7]);
        const parents = fk.ptrAs(i32, c.args[8]);
        if (g.odds > 0) {
            const n = g.bestFirst(pos0, pending, most, pr, toks, parents);
            parents[15] = @intCast(n);
            return g.walks.append(g.gpa, .{ .max_nodes = @intCast(pr.max_nodes), .got = n });
        }
        const shape: Shape = if (g.barren != 0 and pending % g.barren == 0) .nothing else if (g.shape != .mixed) g.shape else switch (pos0 % 4) {
            0, 1 => .branches,
            2 => .chain,
            else => if (pos0 % 8 == 3) .short_chain else .nothing,
        };
        const right = 3 + pos0 % 6; // levels the walk gets right
        var n: usize = 0;
        var parent: i32 = -1;
        var level: usize = 0;
        const levels: usize = switch (shape) {
            .nothing => 0,
            .short_chain => 1,
            else => most,
        };
        while (level < levels and n < most) : (level += 1) {
            const tok = g.truth(pos0, pending, level + 1);
            if (shape == .branches and level % 2 == 0 and n + 1 < most) {
                toks[n] = g.wrong(tok);
                parents[n] = parent;
                n += 1;
            }
            toks[n] = if (level < right) tok else g.wrong(tok);
            parents[n] = parent;
            parent = @intCast(n);
            n += 1;
        }
        parents[15] = @intCast(n);
        try g.walks.append(g.gpa, .{ .max_nodes = @intCast(pr.max_nodes), .got = n });
    }
};
