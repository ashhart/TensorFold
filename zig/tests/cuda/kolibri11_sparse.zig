//! Kolibri 1.1's indexed layers on the checkpoint: picks vs core, selection vs every key, chunked vs serial.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");

const fwd = kolibri1.forward;
const sparse = kolibri1.sparse;
const indexed = kolibri1.indexed;
const si = core.sparse_index;
const Gpu = check.Gpu;

fn bf(x: u16) f64 {
    return @as(f32, @bitCast(@as(u32, x) << 16));
}

/// The checkpoint's own config, parsed apart from the loaded model (a planted policy cannot move the reference's).
fn pinned(gpu: Gpu, model: []const u8) !kolibri1.Config {
    const path = try std.fmt.allocPrint(gpu.gpa, "{s}/config.json", .{model});
    defer gpu.gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(1 << 20));
    defer gpu.gpa.free(text);
    var why: kolibri1.config.Why = .{};
    return kolibri1.config.parse(gpu.gpa, text, &why);
}

/// Layers 0-4 past the capacity: layer 4's picks equal core sparse_index.select's, swaps only at fp32 ties (counted).
pub fn selection(gpu: Gpu, model: []const u8, ids_file: []const u8) !void {
    const ids = try lt.readIds(gpu, ids_file);
    defer gpu.gpa.free(ids);
    if (ids.len < 6000) return error.ShortIds; // the run below reads 6,000 IDs
    var rig: lt.Rig = undefined;
    indexed.keep_picks = true; // every row's picks read back below
    defer indexed.keep_picks = false;
    try rig.init(gpu, model, 5, 16384, 1, fwd.prompt_rows);
    defer rig.deinit();
    const c = rig.m.c;
    const ix = rig.m.ix orelse return error.NoSelection;
    const want_p = sparse.policy(try pinned(gpu, model)); // the rule from config.json, apart from the model's own
    const n = 6000;
    const logits = try rig.prompt(0, ids[0..n]);
    gpu.gpa.free(logits);
    const h = c.heads;
    const dh = c.head_dim;
    if (dh != core.index_rows.dim) return error.HeadDim; // the exact rule's rows are 128 wide
    const a = gpu.gpa;
    const q = try a.alloc(u16, n * h * dh);
    defer a.free(q);
    try cuda.memory.download(gpu.d, rig.m.s.q, std.mem.sliceAsBytes(q));
    const kc = try a.alloc(u16, n * c.kv_heads * dh);
    defer a.free(kc);
    try cuda.memory.download(gpu.d, rig.m.k[4], std.mem.sliceAsBytes(kc));
    const k = ix.p.topk;
    const top = try a.alloc(i32, n * k);
    defer a.free(top);
    try cuda.memory.download(gpu.d, ix.top[4], std.mem.sliceAsBytes(top));
    const picked = try a.alloc(i32, n);
    defer a.free(picked);
    try cuda.memory.download(gpu.d, ix.picked[4], std.mem.sliceAsBytes(picked));
    const keys = try a.alloc(f64, n * dh);
    defer a.free(keys);
    for (0..n) |p| for (0..dh) |e| {
        keys[p * dh + e] = bf(kc[p * c.kv_heads * dh + e]); // key head 0
    };
    const heads = try sparse.indexHeads(c);
    const qf = try a.alloc(f64, heads * dh);
    defer a.free(qf);
    const rows = [_]usize{ 2182, 2183, 2184, 2185, 2300, 3000, 4095, 5000, n - 2, n - 1 };
    var swapped: usize = 0;
    var bad: usize = 0;
    for (rows) |t| {
        var q32: [12 * 128]f32 = undefined; // the routing query as the scores kernel rounds it (NVFP4, T2 L162)
        for (q32[0 .. heads * dh], 0..) |*v, e| v.* = @floatCast(bf(q[t * h * dh + e]));
        core.nvfp4_round.roundRow(q32[0 .. heads * dh]);
        for (0..heads * dh) |e| qf[e] = q32[e];
        const query: si.Query = .{ .q = qf, .heads = heads, .layer = 4 };
        var sel = try si.select(a, want_p, query, .{ .k = keys[0 .. (t + 1) * dh], .dim = dh }, t, null);
        defer sel.deinit(a);
        var dev: std.ArrayList(u32) = .empty;
        defer dev.deinit(a);
        const cap = sparse.capacity(c);
        if (t + 1 <= cap) {
            for (0..t + 1) |p| try dev.append(a, @intCast(p));
        } else {
            for (0..ix.p.sink) |p| try dev.append(a, @intCast(p));
            for (top[t * k ..][0..@intCast(picked[t])]) |p| try dev.append(a, @intCast(@as(usize, @intCast(p)) + ix.p.sink));
            for (t + 1 - ix.p.local..t + 1) |p| try dev.append(a, @intCast(p));
        }
        std.mem.sort(u32, dev.items, {}, std.sort.asc(u32));
        // The decisive check: TensorFold's own rule on the same bf16 rows (fp32 fma chains, lower ID on ties).
        const exact = try a.alloc(i32, sparse.capacity(c));
        defer a.free(exact);
        const scale = 1.0 / @as(f32, @floatFromInt(heads));
        const len = try core.index_rows.exactList(a, q[t * h * dh ..][0 .. heads * dh], heads, kc, c.kv_heads * dh, t, ix.p.sink, ix.p.local, k, scale, exact);
        var same = len == dev.items.len;
        if (same) for (dev.items, exact[0..len]) |x, y| {
            same = same and x == @as(u32, @intCast(y));
        };
        if (!same) {
            std.debug.print("RESULT kolibri11 selection row {d}: the device's {d} keys are not the exact rule's {d}\n", .{ t, dev.items.len, len });
            bad += 1;
            continue;
        }
        if (dev.items.len != sel.keys.len) {
            std.debug.print("RESULT kolibri11 selection row {d}: {d} keys on the device, core {d}\n", .{ t, dev.items.len, sel.keys.len });
            bad += 1;
            continue;
        }
        // the positions each side has alone: equal in number; their scores must tie within fp32's rounding
        var only_dev: std.ArrayList(u32) = .empty;
        defer only_dev.deinit(a);
        var only_core: std.ArrayList(u32) = .empty;
        defer only_core.deinit(a);
        var i: usize = 0;
        var j: usize = 0;
        while (i < dev.items.len or j < sel.keys.len) {
            if (j >= sel.keys.len or (i < dev.items.len and dev.items[i] < sel.keys[j])) {
                try only_dev.append(a, dev.items[i]);
                i += 1;
            } else if (i >= dev.items.len or sel.keys[j] < dev.items[i]) {
                try only_core.append(a, sel.keys[j]);
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        var worst: f64 = 0;
        for (only_dev.items, only_core.items) |x, y| {
            const sx = si.score(want_p, query, keys[x * dh ..][0..dh]);
            const sy = si.score(want_p, query, keys[y * dh ..][0..dh]);
            worst = @max(worst, @abs(sx - sy) / (@abs(sx) + @abs(sy) + 1e-30));
        }
        // The float64 reference is information only: its gaps are not a tolerance for unequal picks.
        std.debug.print("RESULT kolibri11 selection row {d}: {d} keys exact; {d} differ from the float64 core (worst relative gap {e:.2})\n", .{ t, sel.keys.len, only_dev.items.len, worst });
        swapped += only_dev.items.len;
    }
    try check.expect(bad == 0, "kolibri11 selection: {d} rows whose picks are not the exact rule's", .{bad});
    check.pass("kolibri11 selection: layer 4's picks on {d} rows equal core index_rows' exact lists ({d} differ from the float64 core)", .{ rows.len, swapped });
}

/// Greedy tokens after `prompt` in chunks (serial: one-row prompt chunks, not decode rows, whose kernels differ).
fn greedy(rig: *lt.Rig, slot: usize, prompt: []const u32, steps: usize, serial: bool, out: []u32) !void {
    var last: []f32 = undefined;
    if (serial) {
        last = try rig.prompt(slot, prompt[0..1]);
        for (1..prompt.len) |p| {
            rig.gpu.gpa.free(last);
            try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = p, .tokens = prompt[p .. p + 1] }}, true, null, rig.logits.ptr);
            last = try rig.read(1);
        }
    } else last = try rig.prompt(slot, prompt);
    var p = prompt.len;
    for (out[0..steps]) |*o| {
        o.* = @intCast(std.mem.indexOfMax(f32, last));
        rig.gpu.gpa.free(last);
        last = try rig.decode(slot, p, o.*);
        p += 1;
    }
    rig.gpu.gpa.free(last);
}

/// Greedy tokens: the selection path equals every key (slice A) to 2,184; past it, chunked prompts equal serial rows.
pub fn paths(gpu: Gpu, model: []const u8, ids_file: []const u8) !void {
    const ids = try lt.readIds(gpu, ids_file);
    defer gpu.gpa.free(ids);
    var rig: lt.Rig = undefined;
    try rig.init(gpu, model, null, 16384, 2, fwd.prompt_rows);
    defer rig.deinit();
    const cap = sparse.capacity(rig.m.c);
    var dense = try fwd.Model.init(gpu.gpa, gpu.d, rig.s, &rig.w, &rig.k, cap, 1, fwd.prompt_rows, false);
    defer dense.deinit();
    try check.expect(rig.m.ix != null and dense.ix == null, "kolibri11 paths: the selection path at 16,384 and every key at {d}", .{cap});
    const steps = 184;
    const prompt = ids[0 .. cap - steps];
    var a: [steps]u32 = undefined;
    var b: [steps]u32 = undefined;
    try greedy(&rig, 0, prompt, steps, false, &a);
    std.mem.swap(fwd.Model, &rig.m, &dense);
    const ran = greedy(&rig, 0, prompt, steps, false, &b);
    std.mem.swap(fwd.Model, &rig.m, &dense);
    try ran;
    const first = std.mem.indexOfDiff(u32, &a, &b);
    std.debug.print("RESULT kolibri11 paths: {d} greedy tokens to position {d}, selection vs every key: {s}\n", .{ steps, cap - 1, if (first != null) "DIFFER" else "equal" });
    if (first) |f| std.debug.print("RESULT kolibri11 paths: first difference at token {d}: {d} vs {d}\n", .{ f, a[f], b[f] });
    // chunked against serial past the capacity (rows 0..2,999 in one chunk, then decode)
    const long = ids[0..3000];
    var c1: [32]u32 = undefined;
    var c2: [32]u32 = undefined;
    try greedy(&rig, 0, long, 32, false, &c1);
    try greedy(&rig, 1, long, 32, true, &c2);
    const second = std.mem.indexOfDiff(u32, &c1, &c2);
    std.debug.print("RESULT kolibri11 paths: 32 greedy tokens after 3,000, chunked vs one row at a time: {s}\n", .{if (second) |_| "DIFFER" else "equal"});
    try check.expect(first == null and second == null, "kolibri11 paths: tokens differ (every key {?d}, serial {?d})", .{ first, second });
    check.pass("kolibri11 paths: selection == every key to {d} keys; chunked == serial past it", .{cap});
}

/// The first `layers` layers (0: all) at a `context`-position model: one prompt of `n` rows, then 8 decode rows.
pub fn run(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 5) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const context = try std.fmt.parseInt(usize, rest[2], 10);
    const layers = try std.fmt.parseInt(usize, rest[3], 10);
    const n = try std.fmt.parseInt(usize, rest[4], 10);
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], if (layers == 0) null else layers, context, 1, fwd.prompt_rows);
    defer rig.deinit();
    var out: [8]u32 = undefined;
    try greedy(&rig, 0, ids[0..n], 8, false, &out);
    std.debug.print("RESULT kolibri11 run: context {d}, {d} layers, prompt {d}: 8 tokens {any}\n", .{ context, rig.m.c.layers, n, out });
    check.pass("kolibri11 run: context {d}, prompt {d} and 8 decode rows without a fault", .{ context, n });
}

/// Diagnostic: `n` prompt rows chunked (slot 0) vs one at a time (slot 1) over `layers` layers; last logits bitwise.
pub fn diverge(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 5) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const layers = try std.fmt.parseInt(usize, rest[2], 10);
    const n = try std.fmt.parseInt(usize, rest[3], 10);
    const context = try std.fmt.parseInt(usize, rest[4], 10);
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], if (layers == 0) null else layers, context, 2, fwd.prompt_rows);
    defer rig.deinit();
    const a = try rig.prompt(0, ids[0..n]);
    defer gpu.gpa.free(a);
    const rows = rest.len > 5 and std.mem.eql(u8, rest[5], "prompt-rows"); // serial through the prompt path
    var b = try rig.prompt(1, ids[0..1]);
    for (ids[1..n], 1..) |t, p| {
        gpu.gpa.free(b);
        if (rows) {
            try rig.m.forward(rig.ops(), &.{.{ .slot = 1, .p0 = p, .tokens = ids[p .. p + 1] }}, true, null, rig.logits.ptr);
            b = try rig.read(1);
        } else b = try rig.decode(1, p, t);
    }
    defer gpu.gpa.free(b);
    var differ: usize = 0;
    var worst: f32 = 0;
    for (a, b) |x, y| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
        differ += 1;
        worst = @max(worst, @abs(x - y));
    };
    std.debug.print("RESULT kolibri11 diverge ({s}): {d} layers, context {d}, prompt {d}: {d} of {d} last-row logits differ (worst {e:.3}), top {d} vs {d}\n", .{ if (rows) "prompt rows" else "decode rows", rig.m.c.layers, context, n, differ, a.len, worst, std.mem.indexOfMax(f32, a), std.mem.indexOfMax(f32, b) });
}

/// Diagnostic: per index owner, how many needle positions [at, at + len) the last rows' lists hold, and the best pick.
pub fn picks(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const at = try std.fmt.parseInt(usize, rest[2], 10);
    const len = try std.fmt.parseInt(usize, rest[3], 10);
    indexed.keep_picks = true; // every row's picks read back below
    defer indexed.keep_picks = false;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, 16384, 1, fwd.prompt_rows);
    defer rig.deinit();
    const ix = rig.m.ix orelse return error.NoSelection;
    const n = ids.len;
    if (n > fwd.prompt_rows) return error.OneChunkOnly; // the picks of one chunk's rows stay in the buffers
    gpu.gpa.free(try rig.prompt(0, ids));
    const k = ix.p.topk;
    const a = gpu.gpa;
    const top = try a.alloc(i32, n * k);
    defer a.free(top);
    const picked = try a.alloc(i32, n);
    defer a.free(picked);
    for (ix.roles, 0..) |e, i| if (indexed.scores(e, i)) {
        try cuda.memory.download(gpu.d, ix.top[i], std.mem.sliceAsBytes(top));
        try cuda.memory.download(gpu.d, ix.picked[i], std.mem.sliceAsBytes(picked));
        for ([_]usize{ n - 16, n - 4, n - 1 }) |t| {
            var held: usize = 0;
            var best: ?usize = null;
            for (top[t * k ..][0..@intCast(picked[t])], 0..) |p, r| {
                const pos = @as(usize, @intCast(p)) + ix.p.sink;
                if (pos >= at and pos < at + len) {
                    held += 1;
                    if (best == null) best = r;
                }
            }
            for (0..ix.p.sink) |pos| held += @intFromBool(pos >= at and pos < at + len);
            for (t + 1 - ix.p.local..t + 1) |pos| held += @intFromBool(pos >= at and pos < at + len);
            std.debug.print("RESULT kolibri11 picks layer {d} row {d}: {d} of {d} needle positions listed ({d} picks; first needle pick at place {?d})\n", .{ i, t, held, len, picked[t], best });
        }
    };
}

fn logSoftmaxAt(row: []const f32, id: usize) struct { lp: f64, rank: usize, top: usize, margin: f64 } {
    var mx: f32 = row[0];
    var top: usize = 0;
    for (row, 0..) |x, i| if (x > mx) {
        mx = x;
        top = i;
    };
    var sum: f64 = 0;
    for (row) |x| sum += @exp(@as(f64, x - mx));
    var rank: usize = 1;
    for (row) |x| rank += @intFromBool(x > row[id]);
    var second: f32 = -std.math.inf(f32);
    for (row, 0..) |x, i| if (i != id and x > second) {
        second = x;
    };
    return .{ .lp = @as(f64, row[id] - mx) - @log(sum), .rank = rank, .top = top, .margin = @as(f64, row[id] - second) };
}

/// Diagnostic: a gold answer from `from` on: each token's rank, log-prob and margin, as prompt rows then decode rows.
pub fn forced(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 3) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const from = try std.fmt.parseInt(usize, rest[2], 10);
    if (from == 0 or from >= ids.len or ids.len > fwd.prompt_rows) return error.BadForcedSplit;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, 16384, 2, fwd.prompt_rows);
    defer rig.deinit();
    const v = rig.m.c.vocab;
    const a = gpu.gpa;
    const rows = try a.alloc(usize, ids.len - from);
    defer a.free(rows);
    for (rows, 0..) |*r, i| r.* = from - 1 + i;
    try rig.m.forward(rig.ops(), &.{.{ .slot = 0, .p0 = 0, .tokens = ids }}, true, rows, rig.logits.ptr);
    const all = try rig.read(rows.len);
    defer a.free(all);
    for (rows, 0..) |r, i| {
        const g = logSoftmaxAt(all[i * v ..][0..v], ids[r + 1]);
        std.debug.print("RESULT kolibri11 forced prompt row {d}: gold {d} rank {d} logprob {d:.3} margin {d:.3} top {d}\n", .{ r, ids[r + 1], g.rank, g.lp, g.margin, g.top });
    }
    var last = try rig.prompt(1, ids[0..from]);
    for (from..ids.len) |p| {
        const g = logSoftmaxAt(last, ids[p]);
        std.debug.print("RESULT kolibri11 forced decode row {d}: gold {d} rank {d} logprob {d:.3} margin {d:.3} top {d}\n", .{ p - 1, ids[p], g.rank, g.lp, g.margin, g.top });
        a.free(last);
        last = try rig.decode(1, p, ids[p]);
    }
    a.free(last);
}
