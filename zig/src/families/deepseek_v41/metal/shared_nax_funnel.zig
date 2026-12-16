//! Opt-in dormant decode funnel for DeepSeek V4.1 Metal: 2-8 row dense FP8 launches as shared dispatch windows.
const std = @import("std");

/// Rows a decode launch the funnel takes: multi-stream and draft verify rounds of 2 to 8 rows.
pub const min_rows = 2;
pub const max_rows = 8;
/// Rows one exact row-kernel launch holds (`fp8_rows.max_rows`, `fp8_tile.max_rows`).
pub const exact_rows = 16;
/// The M5 NAX tile width: every member's columns start on a tile boundary and a window's columns end on one.
pub const nax_tile = 64;
/// The widest K the decode row kernels split into at most 32 tiles (`fp8_rows.check`).
pub const max_k: u32 = 32768;
pub const max_launches = 256;

pub const Error = error{
    BadRows,
    BadGeometry,
    BadInput,
    Duplicate,
    InexactArithmetic,
    UnsupportedWindow,
    TooManyLaunches,
    StagingExceeded,
    Overflow,
} || std.mem.Allocator.Error;

/// How a window sums an output: the decode chain and pair tree, or the prompt NAX path's 8-group blocks.
pub const Arith = enum { chain_tree, nax_blocked };

/// A dense FP8 projection: W [n][k] E4M3, S [n/32][k/32] E8M0; `id` names its weights.
pub const Proj = struct { id: u32, k: u32, n: u32 };

/// One launch of main's decode: `rows` rows of activation `input` (one stream's buffer) through `proj`.
pub const Launch = struct { input: u32, rows: u32, proj: Proj };

pub const Input = struct {
    /// opt-in: false always plans main's order, one dispatch a launch
    enabled: bool = false,
    launches: []const Launch,
    /// only chain_tree is exact against the single-row serial kernel; nax_blocked is refused
    arith: Arith = .chain_tree,
    /// rows a window stacks at most, from max_rows to exact_rows
    window_rows: u32 = exact_rows,
    /// bytes the largest window's staged inputs and fp32 outputs may take
    staging_bytes: u64 = std.math.maxInt(u64),
};

/// Launch `launch` sits at rows [row, row + rows) and columns [col, col + n) of window `window`.
pub const Member = struct { launch: u32, window: u32, row: u32, col: u32 };

/// One dispatch: members [first, first + count) over `rows` x `cols` (columns padded to `nax_tile`).
pub const Window = struct { k: u32, rows: u32, cols: u32, inputs: u32, first: u32, count: u32 };

pub const Plan = struct {
    windows: []Window,
    members: []Member,
    launches: u32,
    dispatches: u32,
    /// weight and scale bytes read: one launch at a time, and one window at a time
    launch_weight_bytes: u64,
    weight_bytes: u64,
    /// the largest window's staged rows (bf16, more than one input) and joined fp32 outputs (more than one member)
    staging: u64,

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        a.free(p.windows);
        a.free(p.members);
        p.* = undefined;
    }
};

/// Bytes a projection's weights and scales take.
pub fn weightBytes(p: Proj) Error!u64 {
    const w = try mul(p.n, p.k);
    return add(w, try mul(p.n / 32, p.k / 32));
}

/// A launch the decode row kernels run: 2-8 rows, whole 32 x 32 scale blocks, K within 32 tiles.
pub fn checkLaunch(l: Launch) Error!void {
    if (l.rows < min_rows or l.rows > max_rows) return error.BadRows;
    const p = l.proj;
    if (p.k == 0 or p.k % 32 != 0 or p.k > max_k or p.n == 0 or p.n % 32 != 0) return error.BadGeometry;
}

/// The windows of `in`'s launches; main's order (a window a launch) unless enabled.
pub fn plan(a: std.mem.Allocator, in: Input) Error!Plan {
    const ls = in.launches;
    if (ls.len > max_launches) return error.TooManyLaunches;
    if (in.arith != .chain_tree) return error.InexactArithmetic;
    if (in.window_rows < max_rows or in.window_rows > exact_rows) return error.UnsupportedWindow;
    for (ls, 0..) |l, i| {
        try checkLaunch(l);
        for (ls[0..i]) |o| {
            if (o.input == l.input and o.proj.id == l.proj.id) return error.Duplicate;
            if (o.input == l.input and (o.rows != l.rows or o.proj.k != l.proj.k)) return error.BadInput;
            if (o.proj.id == l.proj.id and (o.proj.k != l.proj.k or o.proj.n != l.proj.n)) return error.BadGeometry;
        }
    }
    var serial_bytes: u64 = 0;
    for (ls) |l| serial_bytes = try add(serial_bytes, try weightBytes(l.proj));
    var windows: std.ArrayList(Window) = .empty;
    defer windows.deinit(a);
    var members: std.ArrayList(Member) = .empty;
    defer members.deinit(a);
    if (in.enabled) try funnel(a, ls, in.window_rows, &windows, &members) else for (ls, 0..) |l, i| {
        try windows.append(a, .{ .k = l.proj.k, .rows = l.rows, .cols = l.proj.n, .inputs = 1, .first = @intCast(i), .count = 1 });
        try members.append(a, .{ .launch = @intCast(i), .window = @intCast(i), .row = 0, .col = 0 });
    }
    var bytes: u64 = 0;
    var staging: u64 = 0;
    for (windows.items) |w| {
        const ms = members.items[w.first..][0..w.count];
        for (ms) |m| {
            if (m.row == 0) bytes = try add(bytes, try weightBytes(ls[m.launch].proj));
        }
        const x = if (w.inputs > 1) try mul(try mul(w.rows, w.k), 2) else 0;
        const y = if (w.count > 1) try mul(try mul(w.rows, w.cols), 4) else 0;
        staging = @max(staging, try add(x, y));
    }
    if (staging > in.staging_bytes) return error.StagingExceeded;
    const ws = try windows.toOwnedSlice(a);
    errdefer a.free(ws);
    return .{
        .windows = ws,
        .members = try members.toOwnedSlice(a),
        .launches = @intCast(ls.len),
        .dispatches = @intCast(ws.len),
        .launch_weight_bytes = serial_bytes,
        .weight_bytes = bytes,
        .staging = staging,
    };
}

/// Inputs with the same K and projection set, in first-appearance order, stacked up to `cap` rows a window.
fn funnel(a: std.mem.Allocator, ls: []const Launch, cap: u32, windows: *std.ArrayList(Window), members: *std.ArrayList(Member)) Error!void {
    var inputs: [max_launches]u32 = undefined;
    var ni: usize = 0;
    for (ls) |l| {
        if (std.mem.indexOfScalar(u32, inputs[0..ni], l.input) == null) {
            inputs[ni] = l.input;
            ni += 1;
        }
    }
    var placed: [max_launches]bool = @splat(false);
    for (0..ni) |i| {
        if (placed[i]) continue;
        var rows: u32 = 0;
        var w: Window = .{ .k = 0, .rows = 0, .cols = 0, .inputs = 0, .first = @intCast(members.items.len), .count = 0 };
        for (i..ni) |j| {
            if (placed[j] or !sameSet(ls, inputs[i], inputs[j])) continue;
            const r = rowsOf(ls, inputs[j]);
            if (rows + r > cap) {
                try close(a, ls, inputs[i], &w, rows, windows, members);
                rows = 0;
                w = .{ .k = 0, .rows = 0, .cols = 0, .inputs = 0, .first = @intCast(members.items.len), .count = 0 };
            }
            try place(a, ls, inputs[i], inputs[j], rows, @intCast(windows.items.len), members);
            placed[j] = true;
            w.inputs += 1;
            rows += r;
        }
        try close(a, ls, inputs[i], &w, rows, windows, members);
    }
}

/// The members of `input`'s rows at `row`, columns in ascending projection id, each from a tile boundary.
fn place(a: std.mem.Allocator, ls: []const Launch, lead: u32, input: u32, row: u32, window: u32, members: *std.ArrayList(Member)) Error!void {
    var col: u32 = 0;
    var last: ?u32 = null;
    while (nextId(ls, lead, last)) |id| : (last = id) {
        const li = find(ls, input, id).?;
        try members.append(a, .{ .launch = li, .window = window, .row = row, .col = col });
        col = try alignTile(try add32(col, ls[li].proj.n));
    }
}

fn close(a: std.mem.Allocator, ls: []const Launch, lead: u32, w: *Window, rows: u32, windows: *std.ArrayList(Window), members: *std.ArrayList(Member)) Error!void {
    var cols: u32 = 0;
    var last: ?u32 = null;
    while (nextId(ls, lead, last)) |id| : (last = id) cols = try alignTile(try add32(cols, ls[find(ls, lead, id).?].proj.n));
    w.k = ls[find(ls, lead, nextId(ls, lead, null).?).?].proj.k;
    w.rows = rows;
    w.cols = cols;
    w.count = @as(u32, @intCast(members.items.len)) - w.first;
    try windows.append(a, w.*);
}

/// The smallest projection id of `input` above `after`.
fn nextId(ls: []const Launch, input: u32, after: ?u32) ?u32 {
    var best: ?u32 = null;
    for (ls) |l| {
        if (l.input != input) continue;
        if (after) |x| if (l.proj.id <= x) continue;
        if (best == null or l.proj.id < best.?) best = l.proj.id;
    }
    return best;
}

fn find(ls: []const Launch, input: u32, id: u32) ?u32 {
    for (ls, 0..) |l, i| if (l.input == input and l.proj.id == id) return @intCast(i);
    return null;
}

fn rowsOf(ls: []const Launch, input: u32) u32 {
    for (ls) |l| if (l.input == input) return l.rows;
    unreachable;
}

/// Whether two inputs run the same projections (so the same K).
fn sameSet(ls: []const Launch, x: u32, y: u32) bool {
    for (ls) |l| {
        if (l.input == x and find(ls, y, l.proj.id) == null) return false;
        if (l.input == y and find(ls, x, l.proj.id) == null) return false;
    }
    return true;
}

fn alignTile(v: u32) Error!u32 {
    return std.mem.alignForward(u32, try add32(v, 0), nax_tile);
}

fn add32(x: u32, y: u32) Error!u32 {
    const s = std.math.add(u32, x, y) catch return error.Overflow;
    if (s > std.math.maxInt(u32) - nax_tile) return error.Overflow;
    return s;
}

fn add(x: u64, y: u64) Error!u64 {
    return std.math.add(u64, x, y) catch error.Overflow;
}

fn mul(x: u64, y: u64) Error!u64 {
    return std.math.mul(u64, x, y) catch error.Overflow;
}
