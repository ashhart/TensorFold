//! The forward's bar on a card: windows = steps, resumed = fresh, concurrent = solo, and top-1 against the HF refs.
const std = @import("std");
const r = @import("inkling2_run");

const Out = struct {
    hidden: []u8,
    top: []i32,
    val: []f32,

    fn init(gpa: std.mem.Allocator, n: usize, h: usize) !Out {
        return .{ .hidden = try gpa.alloc(u8, n * h * 2), .top = try gpa.alloc(i32, n), .val = try gpa.alloc(f32, n) };
    }

    fn deinit(o: *Out, gpa: std.mem.Allocator) void {
        gpa.free(o.hidden);
        gpa.free(o.top);
        gpa.free(o.val);
    }
};

/// The prompt's ids, a numpy int32 vector, from `ref/prompt/ids.npy`.
pub fn readIds(gpa: std.mem.Allocator, io: std.Io, ref: []const u8, prompt: []const u8) ![]i32 {
    return npyI32(gpa, io, ref, prompt, "ids.npy");
}

fn npyBytes(gpa: std.mem.Allocator, io: std.Io, ref: []const u8, prompt: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ ref, prompt, name });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
}

fn dataOffset(raw: []const u8) usize {
    if (raw[6] == 1) return 10 + std.mem.readInt(u16, raw[8..10], .little);
    return 12 + std.mem.readInt(u32, raw[8..12], .little);
}

fn npyI32(gpa: std.mem.Allocator, io: std.Io, ref: []const u8, prompt: []const u8, name: []const u8) ![]i32 {
    const raw = try npyBytes(gpa, io, ref, prompt, name);
    defer gpa.free(raw);
    const body = raw[dataOffset(raw)..];
    const out = try gpa.alloc(i32, body.len / 4);
    for (out, 0..) |*v, i| v.* = std.mem.readInt(i32, body[4 * i ..][0..4], .little);
    return out;
}

fn npyF32(gpa: std.mem.Allocator, io: std.Io, ref: []const u8, prompt: []const u8, name: []const u8) ![]f32 {
    const raw = try npyBytes(gpa, io, ref, prompt, name);
    defer gpa.free(raw);
    const head = raw[0..dataOffset(raw)];
    const body = raw[head.len..];
    const out = try gpa.alloc(f32, body.len / 4);
    for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, body[4 * i ..][0..4], .little));
    if (std.mem.indexOf(u8, head, "'fortran_order': True") == null) return out;
    // column-major (rows, cols): the references' hidden states are stored so; return them row-major
    const open = std.mem.indexOf(u8, head, "'shape': (").? + "'shape': (".len;
    const comma = std.mem.indexOfScalarPos(u8, head, open, ',').?;
    const close = std.mem.indexOfScalarPos(u8, head, comma, ')').?;
    const rows = try std.fmt.parseInt(usize, head[open..comma], 10);
    const cols = try std.fmt.parseInt(usize, std.mem.trim(u8, head[comma + 1 .. close], " "), 10);
    const flat = try gpa.alloc(f32, out.len);
    for (0..rows) |rr| for (0..cols) |cc| {
        flat[rr * cols + cc] = out[cc * rows + rr];
    };
    gpa.free(out);
    return flat;
}

/// What a run needs: F the forward, S the state, L its loaded weights.
pub fn Rig(comptime F: type, comptime S: type, comptime L: type) type {
    return struct {
        gpa: std.mem.Allocator,
        stream: @import("xpu").Stream,
        ctx: *const @import("xpu").Context,
        loaded: L,
        k: *const F.Kernels,
        x: *const r.forward.Scratch,
        ex: r.forward.Experts,
        pool: *S,
        state: *const r.forward.State,
        rows: u32,
        hidden: u32,
        slots: u32,
    };
}

/// One teacher-forced pass: stream A's ids (and B's in slot 1 when given) in windows of `sizes` rows, cycled.
fn pass(rg: anytype, F: type, a: []const u32, b: ?[]const u32, sizes: []const u32, outs: [2]*Out) !void {
    for (0..@as(usize, if (b != null) 2 else 1)) |slot| try rg.pool.reset(@intCast(slot));
    const h: usize = rg.hidden;
    var off: usize = 0;
    var w: usize = 0;
    while (off < a.len) : (w += 1) {
        const streams: u32 = if (b != null) 2 else 1;
        const n: u32 = @intCast(@min(@as(usize, sizes[w % sizes.len]), a.len - off));
        var chains: [2]r.forward.Chain = .{
            .{ .slot = 0, .p0 = @intCast(off), .tokens = a[off..][0..n] },
            .{ .slot = 1, .p0 = @intCast(off), .tokens = if (b) |bb| bb[off..][0..n] else &.{} },
        };
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, chains[0..streams], .{ .heads = n * streams });
        try rg.stream.synchronize();
        var top: [64]i32 = undefined;
        var val: [64]f32 = undefined;
        if (n * streams > top.len) return error.WindowTooWide;
        try rg.stream.copy(&top, rg.x.top_id, 4 * n * streams);
        try rg.stream.copy(&val, rg.x.top_v, 4 * n * streams);
        try rg.stream.synchronize(); // the copies are queued: the ids and values are on the host only now
        for (0..streams) |s| {
            const o = outs[s];
            try rg.stream.copy(o.hidden[(off) * h * 2 ..].ptr, @ptrFromInt(@intFromPtr(rg.x.hidden) + s * n * h * 2), n * h * 2);
            @memcpy(o.top[off..][0..n], top[s * n ..][0..n]);
            @memcpy(o.val[off..][0..n], val[s * n ..][0..n]);
        }
        try rg.stream.synchronize();
        off += n;
    }
}

fn firstDiff(h: usize, a: *const Out, b: *const Out) ?usize {
    for (0..a.top.len) |p| if (!std.mem.eql(u8, a.hidden[p * h * 2 ..][0 .. h * 2], b.hidden[p * h * 2 ..][0 .. h * 2]) or a.top[p] != b.top[p] or @as(u32, @bitCast(a.val[p])) != @as(u32, @bitCast(b.val[p]))) return p;
    return null;
}

fn verdict(name: []const u8, h: usize, a: *const Out, b: *const Out) bool {
    if (firstDiff(h, a, b)) |p| {
        std.debug.print("BAR {s}: DIFFERS at position {d} (top {d} against {d})\n", .{ name, p, a.top[p], b.top[p] });
        return false;
    }
    std.debug.print("BAR {s}: {d} positions byte-identical (hidden rows, top ids, top values)\n", .{ name, a.top.len });
    return true;
}

/// The residual stream before visit `v` of a one-window run, against the reference's `hidden_visit{v}_in`.
pub fn trace(rg: anytype, io: std.Io, ref: []const u8, prompt: []const u8, ids: []const i32) !void {
    const F = r.forward.Forward(r.dev);
    const gpa = rg.gpa;
    const n = ids.len;
    const h: usize = rg.hidden;
    if (n > rg.rows) return error.TraceWindow;
    const a = try gpa.alloc(u32, n);
    defer gpa.free(a);
    for (a, ids) |*x, v| x.* = @intCast(v);
    const host = try gpa.alloc(u8, n * h * 2);
    defer gpa.free(host);
    var vis: usize = 0;
    while (vis <= 48) : (vis += 1) {
        var name_buf: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "hidden_visit{d:0>2}_in.npy", .{vis}) catch unreachable;
        const want = npyF32(gpa, io, ref, prompt, name) catch continue;
        defer gpa.free(want);
        try rg.pool.reset(0);
        const chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = 0, .tokens = a }};
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, &chain, .{ .stop = @intCast(vis + 1) });
        try rg.stream.synchronize();
        try rg.stream.copy(host.ptr, rg.x.hidden, n * h * 2);
        try rg.stream.synchronize();
        var worst: f32 = 0;
        var worst_ref: f32 = 0;
        var bad: usize = 0;
        for (0..n * h) |i| {
            const got: f32 = @bitCast(@as(u32, std.mem.readInt(u16, host[2 * i ..][0..2], .little)) << 16);
            const d = @abs(got - want[i]);
            if (d != 0) bad += 1;
            if (d > worst) {
                worst = d;
                worst_ref = want[i];
            }
        }
        std.debug.print("TRACE visit {d}: {d} of {d} elements differ, worst {d} (ref {d})\n", .{ vis, bad, n * h, worst, worst_ref });
    }
}

/// A prompt's four tap planes, row by row on the host, in windows of `size` rows (G4's source).
fn tapsOf(rg: anytype, a: []const u32, size: u32, base: u64, plane: usize, out: [4][]u8) !void {
    const F = r.forward.Forward(r.dev);
    const h: usize = rg.hidden;
    try rg.pool.reset(0);
    var off: usize = 0;
    while (off < a.len) {
        const n: u32 = @intCast(@min(@as(usize, size), a.len - off));
        const chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(off), .tokens = a[off..][0..n] }};
        const tp: r.forward.Taps = .{ .base = base, .plane = plane, .rows = 64, .visits = .{ 5, 23, 41 } };
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, &chain, .{ .taps = tp });
        try rg.stream.synchronize();
        for (0..4) |t| try rg.stream.copy(out[t][off * h * 2 ..].ptr, @ptrFromInt(base + t * plane), n * h * 2);
        try rg.stream.synchronize();
        off += n;
    }
}

/// G4: the four taps of every prompt row against the reference's dumps (rms relative error), and windows = steps.
pub fn taps(rg: anytype, io: std.Io, ref: []const u8, prompt: []const u8, ids: []const i32) !void {
    const gpa = rg.gpa;
    const n = ids.len;
    const h: usize = rg.hidden;
    const plane: usize = 64 * h * 2;
    const dev = try @import("xpu").DeviceBuffer.alloc(rg.ctx, 4 * plane);
    var buf = dev;
    defer buf.free();
    const a = try gpa.alloc(u32, n);
    defer gpa.free(a);
    for (a, ids) |*x, v| x.* = @intCast(v);
    var win: [4][]u8 = undefined;
    var one: [4][]u8 = undefined;
    for (&win, &one) |*w, *o| {
        w.* = try gpa.alloc(u8, n * h * 2);
        o.* = try gpa.alloc(u8, n * h * 2);
    }
    defer for (win, one) |w, o| {
        gpa.free(w);
        gpa.free(o);
    };
    try tapsOf(rg, a, 64, @intFromPtr(buf.ptr), plane, win);
    try tapsOf(rg, a, 1, @intFromPtr(buf.ptr), plane, one);
    const names = [4][]const u8{ "hidden_visit05_in.npy", "hidden_visit23_in.npy", "hidden_visit41_in.npy", "hidden_final_norm_out.npy" };
    var same = true;
    for (0..4) |t| {
        const want = try npyF32(gpa, io, ref, prompt, names[t]);
        defer gpa.free(want);
        var num: f64 = 0;
        var den: f64 = 0;
        var worst: f64 = 0;
        for (0..n) |row| {
            var rn: f64 = 0;
            var rd: f64 = 0;
            for (0..h) |c| {
                const got: f32 = @bitCast(@as(u32, std.mem.readInt(u16, win[t][(row * h + c) * 2 ..][0..2], .little)) << 16);
                const d: f64 = got - want[row * h + c];
                rn += d * d;
                rd += @as(f64, want[row * h + c]) * want[row * h + c];
            }
            num += rn;
            den += rd;
            if (rd > 0) worst = @max(worst, @sqrt(rn / rd));
        }
        const eq = std.mem.eql(u8, win[t], one[t]);
        same = same and eq;
        std.debug.print("G4 {s} tap {d}: rms relative error {d:.4}, worst row {d:.4}; windows of 64 = steps of 1: {s}\n", .{ prompt, t, @sqrt(num / den), worst, if (eq) "byte-identical" else "DIFFER" });
    }
    if (!same) return error.TapsDiffer;
    // OPEN-1: each of our taps against every dump there is; the tap's own must be clearly the closest
    const all = [_][]const u8{ "hidden_visit00_in.npy", "hidden_visit05_in.npy", "hidden_visit06_in.npy", "hidden_visit17_in.npy", "hidden_visit18_in.npy", "hidden_visit23_in.npy", "hidden_visit41_in.npy", "hidden_visit47_in.npy", "hidden_final_norm_out.npy" };
    var placed = true;
    for (0..4) |t| {
        std.debug.print("G4 {s} our tap {d} against:", .{ prompt, t });
        var own: f64 = std.math.inf(f64);
        var other: f64 = std.math.inf(f64);
        for (all) |nm| {
            const want = npyF32(gpa, io, ref, prompt, nm) catch continue;
            defer gpa.free(want);
            var num: f64 = 0;
            var den: f64 = 0;
            for (0..n * h) |i| {
                const got: f32 = @bitCast(@as(u32, std.mem.readInt(u16, win[t][2 * i ..][0..2], .little)) << 16);
                const d: f64 = got - want[i];
                num += d * d;
                den += @as(f64, want[i]) * want[i];
            }
            const err = @sqrt(num / den);
            if (std.mem.eql(u8, nm, names[t])) own = err else other = @min(other, err);
            std.debug.print(" {s} {d:.3}", .{ nm["hidden_".len .. nm.len - 4], err });
        }
        std.debug.print("\n", .{});
        if (!(own < other)) {
            std.debug.print("G4 {s} our tap {d}: its own dump {d:.3} is not the strictly closest ({d:.3})\n", .{ prompt, t, own, other });
            placed = false;
        }
    }
    if (!placed) return error.TapPlacement;
}

pub fn run(rg: anytype, io: std.Io, ref: []const u8, prompt: []const u8, ids: []const i32) !void {
    const F = r.forward.Forward(r.dev);
    const gpa = rg.gpa;
    const n = ids.len;
    const h: usize = rg.hidden;
    const a = try gpa.alloc(u32, n);
    defer gpa.free(a);
    const b = try gpa.alloc(u32, n);
    defer gpa.free(b);
    for (a, ids) |*x, v| x.* = @intCast(v);
    for (b, 0..) |*x, i| x.* = a[(i + 7) % n];
    var fresh = try Out.init(gpa, n, h);
    defer fresh.deinit(gpa);
    var steps = try Out.init(gpa, n, h);
    defer steps.deinit(gpa);
    var odd = try Out.init(gpa, n, h);
    defer odd.deinit(gpa);
    var solo_b = try Out.init(gpa, n, h);
    defer solo_b.deinit(gpa);
    var duo_a = try Out.init(gpa, n, h);
    defer duo_a.deinit(gpa);
    var duo_b = try Out.init(gpa, n, h);
    defer duo_b.deinit(gpa);
    std.debug.print("BAR prompt {s}: {d} tokens\n", .{ prompt, n });
    try pass(rg, F, a, null, &.{rg.rows}, .{ &fresh, &fresh });
    try pass(rg, F, a, null, &.{1}, .{ &steps, &steps });
    try pass(rg, F, a, null, &.{ 17, 1, 40, 3, 29, 2 }, .{ &odd, &odd });
    var ok = verdict("windows = steps", h, &fresh, &steps);
    ok = verdict("resumed = fresh", h, &fresh, &odd) and ok;
    if (rg.slots >= 2) {
        try pass(rg, F, b, null, &.{rg.rows / 4}, .{ &solo_b, &solo_b });
        try pass(rg, F, a, b, &.{rg.rows / 4}, .{ &duo_a, &duo_b });
        var fresh32 = try Out.init(gpa, n, h);
        defer fresh32.deinit(gpa);
        try pass(rg, F, a, null, &.{rg.rows / 4}, .{ &fresh32, &fresh32 });
        ok = verdict("concurrent = solo (stream A)", h, &fresh32, &duo_a) and ok;
        ok = verdict("concurrent = solo (stream B)", h, &solo_b, &duo_b) and ok;
    }
    try fidelity(gpa, io, ref, prompt, &fresh);
    std.debug.print("BAR {s}: {s}\n", .{ prompt, if (ok) "PATHS EQUAL" else "PATHS DIFFER" });
    if (!ok) return error.BarFailed;
}

/// Top-1 against the HF reference's top-20 at each position: agreement, and the margin of each disagreement.
fn fidelity(gpa: std.mem.Allocator, io: std.Io, ref: []const u8, prompt: []const u8, o: *const Out) !void {
    const ids = try npyI32(gpa, io, ref, prompt, "top20_ids.npy");
    defer gpa.free(ids);
    const vals = try npyF32(gpa, io, ref, prompt, "top20_values.npy");
    defer gpa.free(vals);
    const n = o.top.len;
    if (ids.len != n * 20) return error.RefShape;
    var agree: usize = 0;
    var worst_gap: f32 = 0;
    var worst_dv: f32 = 0;
    var shown: usize = 0;
    var in_top20: usize = 0;
    for (0..n) |p| {
        const row = ids[p * 20 ..][0..20];
        const v = vals[p * 20 ..][0..20];
        for (row, 0..) |id, j| if (id == o.top[p]) {
            in_top20 += 1;
            worst_dv = @max(worst_dv, @abs(v[j] - o.val[p]));
        };
        if (row[0] == o.top[p]) {
            agree += 1;
            continue;
        }
        const gap = v[0] - o.val[p];
        worst_gap = @max(worst_gap, @abs(gap));
        if (shown < 12) std.debug.print("BAR diff at {d}: ours {d} ({d}), ref {d} ({d}), ref margin {d}\n", .{ p, o.top[p], o.val[p], row[0], v[0], v[0] - v[1] });
        shown += 1;
    }
    std.debug.print("BAR fidelity {s}: top-1 agrees at {d} of {d}; ours inside the ref top-20 at {d}; worst |value - ref value| {d}; worst gap on disagreements {d}\n", .{ prompt, agree, n, in_top20, worst_dv, worst_gap });
}

fn now(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

/// One timing: the prompt in 64-row windows (prefill), then one-row steps (decode), each synchronized.
pub fn timing(rg: anytype, F: type, io: std.Io, ids: []const i32) !void {
    const toks = try rg.gpa.alloc(u32, ids.len);
    defer rg.gpa.free(toks);
    for (toks, ids) |*t, i| t.* = @intCast(i);
    try rg.pool.reset(0);
    var off: usize = 0;
    const t0 = now(io);
    while (off < toks.len) {
        const n: u32 = @intCast(@min(@as(usize, rg.rows), toks.len - off));
        var chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(off), .tokens = toks[off..][0..n] }};
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, &chain, .{ .heads = 1 });
        try rg.stream.synchronize();
        off += n;
    }
    const t1 = now(io);
    const steps: usize = 32;
    for (0..steps) |i| {
        var chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(toks.len + i), .tokens = toks[i..][0..1] }};
        try F.run(rg.k, rg.stream, rg.loaded, rg.state, rg.x, rg.ex, &chain, .{ .heads = 1 });
        try rg.stream.synchronize();
    }
    const t2 = now(io);
    const pre: f64 = @floatFromInt(t1 - t0);
    const dec: f64 = @floatFromInt(t2 - t1);
    std.debug.print("TIME prefill {d} tokens in {d:.1} ms: {d:.1} tok/s\n", .{ toks.len, pre / 1e6, @as(f64, @floatFromInt(toks.len)) / (pre / 1e9) });
    std.debug.print("TIME decode {d} steps in {d:.1} ms: {d:.2} tok/s, {d:.1} ms/token\n", .{ steps, dec / 1e6, @as(f64, @floatFromInt(steps)) / (dec / 1e9), dec / 1e6 / @as(f64, @floatFromInt(steps)) });
}
