//! Flash Next TFQ3 fn_pw_dedup_par against fn_pw_route_dedup's expert lists, on the picks route_dedup made.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const tfq3 = tf.flashnext_replay.tfq3;

const topk = tfq3.topk;
const slots = tfq3.max_decode_slots;
const experts = tfq3.num_experts;
/// Router logits a row as route_dedup reads them: the experts and the shared expert's gate.
const stride = 513;
/// Both kernels' outputs start as this byte: 0xff would read as the -1 a list's tail holds.
const poison = 0xa5;

/// The shipped kernel, or a planted control: an edit of its source that some served window must catch.
pub const Control = enum { none, expert_order, no_tail, window_rows, first_member, past_window };

const Edit = struct { from: []const u8, to: []const u8 };

fn edit(control: Control) ?Edit {
    return switch (control) {
        .none => null,
        .expert_order => .{ .from = "t < i; ++t) u += int(opens[t]);", .to = "t < i; ++t) u += int(opens[t] != 0 && pk[t] < pk[i]);" },
        .no_tail => .{ .from = "for (; m < 16; ++m) umem[u * 16 + m] = -1;", .to = "" },
        .window_rows => .{ .from = "const int S = metal::min(metal::max(R, 0) * 10, 160);", .to = "const int S = int(d.rows) * 10;" },
        .first_member => .{ .from = "if (pk[t] == pk[i]) umem[u * 16 + m++] = t;", .to = "if (pk[t] == pk[i] && t == i) umem[u * 16 + m++] = t;" },
        .past_window => .{ .from = "const int R = metal::min(int(d.rows), rows_buf[0]);", .to = "const int R = rows_buf[0];" },
    };
}

pub fn name(control: Control) []const u8 {
    return switch (control) {
        .none => "flashnext tfq3 fn_pw_dedup_par",
        .expert_order => "control: flashnext tfq3 fn_pw_dedup_par, lists in expert order",
        .no_tail => "control: flashnext tfq3 fn_pw_dedup_par, no -1 tail",
        .window_rows => "control: flashnext tfq3 fn_pw_dedup_par, window rows, not live rows",
        .first_member => "control: flashnext tfq3 fn_pw_dedup_par, members past the first dropped",
        .past_window => "control: flashnext tfq3 fn_pw_dedup_par, live rows past the window kept",
    };
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// The gate a planted control must turn red; null for the shipped kernel.
pub fn gate(control: Control) ?g.Gate {
    return if (control == .none) null else .shapes;
}

pub fn spec(control: Control) c.Spec {
    return .{
        .name = name(control),
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .replaces = "fn_pw_route_dedup's uids, umem and ucount on the same picks",
        .nan = .{ .stated = "it reads expert ids only; route_dedup skips NaN logits and ranks infinities, and its lists of those picks are matched byte for byte" },
        .served = &served,
        .sums = .{ .why = "no sums: it compares and moves expert ids" },
    };
}

/// rows: the decode window (d.rows); n: picks a row; k: live rows (rows_buf): the window, one short, 1, 0 and 3 past.
const served = blk: {
    var out: [74]c.Shape = undefined;
    out[0] = .{ .rows = 16, .n = topk, .k = 16 };
    var i: usize = 1;
    for (2..16) |b| {
        out[i] = .{ .rows = b, .n = topk, .k = b };
        i += 1;
    }
    for (2..17) |b| {
        out[i] = .{ .rows = b, .n = topk, .k = b - 1 };
        i += 1;
    }
    for (2..17) |b| for ([_]usize{ 1, 0 }) |live| {
        if (live == b - 1) continue;
        out[i] = .{ .rows = b, .n = topk, .k = live };
        i += 1;
    };
    for (2..17) |b| {
        out[i] = .{ .rows = b, .n = topk, .k = b + 3 };
        i += 1;
    }
    if (i != out.len) @compileError("served shapes miscounted");
    break :blk out;
};

pub const Dedup = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    control: Control,
    route: mtl.Pipeline,
    par: mtl.Pipeline,
    dims: tfq3.Dims = undefined,
    rows: rig_.Ref = undefined,
    pick: rig_.Ref = undefined,
    outs: [3]rig_.Ref = undefined,
    base: std.ArrayList(u8) = .empty,
    planted: usize = 0,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: Control) !Dedup {
        const src = try tfq3.buildSource(a, device.tensorUnits());
        defer a.free(src);
        const text = if (edit(control)) |e| blk: {
            if (std.mem.count(u8, src, e.from) != 1) return error.ControlEditNotFound;
            break :blk try std.mem.replaceOwned(u8, a, src, e.from, e.to);
        } else src;
        defer if (text.ptr != src.ptr) a.free(text);
        // Every edit is inside fn_pw_dedup_par, so route_dedup from the same library is the shipped one.
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const route = try mtl.Pipeline.init(device, lib, "fn_pw_route_dedup", false);
        errdefer route.deinit();
        const par = try mtl.Pipeline.init(device, lib, "fn_pw_dedup_par", false);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .control = control, .route = route, .par = par };
    }

    pub fn deinit(p: *Dedup) void {
        p.rig.deinit();
        p.base.deinit(p.a);
        p.route.deinit();
        p.par.deinit();
    }

    pub fn kernel(p: *Dedup) g.Kernel {
        return .{ .ctx = p, .vt = &vt, .control = gate(p.control), .spec = spec(p.control) };
    }

    const vt = g.hooks(Dedup);

    /// The route suite's logits (each window meets all five patterns); route_dedup makes the picks and the lists.
    pub fn prepare(p: *Dedup, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > tfq3.max_decode_rows or shape.n != topk) return false;
        p.rig.reset();
        p.base.clearRetainingCapacity();
        const window = shape.rows;
        const live = @min(window, shape.k);
        const lg = try p.a.alloc(f32, tfq3.max_decode_rows * stride);
        defer p.a.free(lg);
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        for (lg) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        for (0..window) |r| {
            const row = lg[r * stride ..][0..stride];
            switch (pattern(window, shape.k)) {
                0 => {}, // independent rows: few shared experts
                1 => for (0..12) |k| { // every row's top experts one set, in a different order a row
                    row[(k * 37 + 5) % experts] = 9.0 - @as(f32, @floatFromInt((k + r) % 12)) * 0.25;
                },
                2 => for (0..topk) |k| { // ties broken by expert id
                    row[(k * 51 + r * 3) % experts] = 7.5;
                },
                3 => for (0..topk) |k| { // rows in pairs: row r shares its picks with row r ^ 1
                    row[((r >> 1) * 29 + k * 7) % experts] = 8.0 + @as(f32, @floatFromInt(k)) * 0.125;
                },
                else => { // three finite logits: the rest of the top 10 repeats an id
                    @memset(row, -std.math.inf(f32));
                    for (0..3) |k| row[(k * 97 + r * 11) % experts] = 1.0 + @as(f32, @floatFromInt(k));
                },
            }
        }
        p.planted = 0;
        if (fill == .nonfinite) {
            // Each row's would-be first pick turns NaN (row 0, 2) or -Inf (row 1); rows 1 and 2 gain a +Inf.
            const nan = std.math.nan(f32);
            const inf = std.math.inf(f32);
            const put = [_]struct { f32, ?usize }{ .{ nan, null }, .{ -inf, 40 }, .{ nan, 300 } };
            for (put, 0..) |x, r| if (r < window) {
                const row = lg[r * stride ..][0..experts];
                row[std.mem.indexOfMax(f32, row)] = x[0];
                if (x[1]) |at| row[at] = inf;
                if (r < live) p.planted += 1;
            };
        }
        p.dims = .{ .rows = @intCast(window), .slots = @intCast(window * topk), .topk = topk, .experts = experts, .flags = 4 };
        const live_i: i32 = @intCast(shape.k);
        p.rows = try p.rig.input(std.mem.asBytes(&live_i));
        const logits = try p.rig.scratch(lg.len * 4);
        @memcpy(p.rig.bytes(logits, lg.len * 4), std.mem.sliceAsBytes(lg));
        var made: [5]rig_.Ref = undefined;
        const lens = [5]usize{ slots * 4, slots * 4, slots * 4, slots * 16 * 4, 4 };
        for (&made, lens) |*r, n| {
            r.* = try p.rig.scratch(n);
            @memset(p.rig.bytes(r.*, n), poison);
        }
        const pass = p.rig.begin();
        pass.e.setPipeline(p.route);
        pass.e.setBuffer(logits.buf, logits.off, 0);
        pass.e.setBuffer(p.rows.buf, p.rows.off, 1);
        for (made, 0..) |r, j| pass.e.setBuffer(r.buf, r.off, 2 + j);
        pass.e.setValue(p.dims, 7);
        pass.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
        try p.rig.finish(pass);
        for (made[2..], lens[2..]) |r, n| try p.base.appendSlice(p.a, p.rig.bytes(r, n));
        p.pick = try p.rig.input(p.rig.bytes(made[0], lens[0]));
        for (&p.outs, lens[2..]) |*r, n| {
            r.* = try p.rig.output(n);
            @memset(p.rig.bytes(r.*, n), poison);
        }
        return true;
    }

    /// 0 to 4 by the live count's place among a window's served counts, turned by the window.
    fn pattern(window: usize, k: usize) usize {
        const place: usize = if (k == window) 0 else if (k + 1 == window) 1 else if (k == 1) 2 else if (k == 0) 3 else 4;
        return (place + window) % 5;
    }

    pub fn run(p: *Dedup) !void {
        const pass = p.rig.begin();
        pass.e.setPipeline(p.par);
        pass.e.setBuffer(p.pick.buf, p.pick.off, 0);
        pass.e.setBuffer(p.rows.buf, p.rows.off, 1);
        for (p.outs, 0..) |r, j| pass.e.setBuffer(r.buf, r.off, 2 + j);
        pass.e.setValue(p.dims, 5);
        pass.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(slots, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(_: *Dedup) usize {
        return slots * 4 + slots * 16 * 4 + 4;
    }

    pub fn reference(_: *Dedup, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// The lists' bytes against route_dedup's; at the non-finite gate, planted rows must have been live.
    pub fn check(p: *Dedup, at: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, p.base.items)) |i| return try std.fmt.bufPrint(&p.msg, "lists differ from route_dedup's from byte {d}", .{i});
        if (at == .nonfinite and p.planted == 0) return "no row holding NaN or an infinity was live: no proof";
        return null;
    }

    pub fn replaced(p: *Dedup) ![]const u8 {
        return p.base.items;
    }
};
