//! Inkling 2's XPU glue under the contract: the short convs of two streams' rows, and the rewind of their state.
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const ref = k_.ref;
const Xg = @import("inkling2_xpu").glue;

const ulp: f64 = 0x1p-7;
const floor: f64 = 0x1p-133;
const sqrt5: f64 = 2.2360679774997896;

/// What a shape's k names: key and value convs with static (sliding) or dynamic (global) taps, attention, mlp.
const Kind = enum(usize) { kv_static, kv_dynamic, attention, mlp };

fn shp(rows: usize, n: usize, kind: Kind) c.Shape {
    return .{ .rows = rows, .n = n, .k = @backingInt(kind) };
}

const mini_kv = 1024;
const mini_h = 2304;
const conv_mini = [_]c.Shape{
    shp(8, mini_kv, .kv_static),  shp(8, mini_h, .attention), shp(1, mini_kv, .kv_static), shp(8, mini_kv, .kv_static), shp(24, mini_kv, .kv_dynamic), shp(32, mini_h, .mlp),
    shp(8, mini_kv, .kv_dynamic), shp(1, mini_h, .attention), shp(5, mini_h, .mlp),        shp(32, mini_h, .attention), shp(96, mini_kv, .kv_static),  shp(96, mini_kv, .kv_dynamic),
    shp(70, mini_h, .attention),  shp(100, mini_h, .mlp),
};
const conv_tiny = [_]c.Shape{
    shp(8, 256, .attention),  shp(8, 256, .kv_static), shp(24, 256, .kv_dynamic), shp(32, 256, .mlp),
    shp(70, 256, .attention), shp(100, 256, .mlp),     shp(1, 256, .kv_dynamic),
};
const keep_mini = [_]c.Shape{ .{ .rows = 5, .n = mini_h, .k = 0 }, .{ .rows = 0, .n = mini_h, .k = 0 }, .{ .rows = 16, .n = mini_h, .k = 0 }, .{ .rows = 8, .n = mini_h, .k = 0 } };
const keep_tiny = [_]c.Shape{ .{ .rows = 5, .n = 256, .k = 0 }, .{ .rows = 0, .n = 256, .k = 0 }, .{ .rows = 16, .n = 256, .k = 0 } };

pub const conv = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &conv_tiny else &conv_mini;
    }

    const Dims = struct { kind: Kind, w: usize, kvh: usize };

    fn dims(s: *const Case) Dims {
        return .{ .kind = @fromBackingInt(@intCast(s.shape.k)), .w = s.shape.n, .kvh = s.geo.kv_heads };
    }

    fn pair(kind: Kind) bool {
        return kind == .kv_static or kind == .kv_dynamic;
    }

    /// Two streams: the first takes the larger half, the second the rest.
    fn segs(R: usize) [2]Xg.ConvSeg {
        const n0 = if (R == 1) 1 else (R + 1) / 2;
        return .{ .{ .row0 = 0, .n = @intCast(n0), .slot = 0 }, .{ .row0 = @intCast(n0), .n = @intCast(R - n0), .slot = 1 } };
    }

    fn nseg(R: usize) u32 {
        return if (R == 1) 1 else 2;
    }

    fn maxRows(R: usize) u32 {
        const sg = segs(R);
        return @intCast(@max(sg[0].n, sg[1].n));
    }

    // Host slots: x k, x v, taps k, taps v, dyn k, dyn v, state k, state v, base, expert outputs, weights, residual in.
    pub fn prepare(s: *Case) !bool {
        const d = dims(s);
        const R = s.shape.rows;
        const W = d.w;
        const kk = s.geo.topk;
        if (R == 0 or W != (if (pair(d.kind)) s.geo.kvWidth() else s.geo.hidden)) return false;
        const rng = s.rand();
        const x0 = try s.keep(u16, R * W);
        const x1 = try s.keep(u16, if (pair(d.kind)) R * W else 1);
        const w0 = try s.keep(u16, 4 * W);
        const w1 = try s.keep(u16, if (pair(d.kind)) 4 * W else 1);
        const dy0 = try s.keep(u16, R * d.kvh * 4);
        const dy1 = try s.keep(u16, R * d.kvh * 4);
        const st0 = try s.keep(u16, 2 * 3 * W);
        const st1 = try s.keep(u16, if (pair(d.kind)) 2 * 3 * W else 1);
        const base = try s.keep(u16, if (d.kind == .attention) R * W else 1);
        const eo = try s.keep(u16, if (d.kind == .mlp) R * kk * W else 1);
        const ew = try s.keep(f32, if (d.kind == .mlp) R * kk else 1);
        const rin = try s.keep(f32, if (d.kind == .mlp) R * W else 1);
        for ([_][]u16{ x0, x1, st0, st1, base, eo }) |v| for (v) |*e| {
            e.* = Case.bits(rng.floatNorm(f64));
        };
        for ([_][]u16{ w0, w1 }) |v| for (v) |*e| {
            e.* = Case.bits(0.5 * rng.floatNorm(f64));
        };
        for ([_][]u16{ dy0, dy1 }) |v| for (v) |*e| {
            e.* = Case.bits(0.25 * rng.floatNorm(f64));
        };
        for (ew) |*e| e.* = @floatCast(rng.float(f64));
        for (rin) |*e| e.* = @floatCast(rng.floatNorm(f64));
        if (s.fill == .nonfinite) {
            x0[3] = c.toBf16(std.math.nan(f32));
            if (R > 1) x0[W + 5] = c.toBf16(std.math.inf(f32));
            if (R > 2 and pair(d.kind)) x1[2 * W + 1] = c.toBf16(-std.math.inf(f32));
            if (d.kind == .mlp) ew[1] = std.math.nan(f32);
            if (d.kind == .attention and R > 2) base[2 * W] = c.toBf16(std.math.inf(f32));
        }
        const sg = segs(R);
        if (pair(d.kind)) {
            try s.uploadPair(0, x0, x1);
            try s.uploadPair(2, w0, w1);
            try s.uploadPair(4, dy0, dy1);
        } else {
            try s.upload(0, x0);
            try s.upload(2, w0);
        }
        try s.upload(6, base);
        try s.upload(7, eo);
        try s.upload(8, ew);
        try s.upload(9, rin);
        try s.upload(10, &sg);
        // the exact windows' log, when the streams' rows fit it (the windowed path writes none)
        s.extra[0] = @intFromBool(!pair(d.kind) and maxRows(R) <= Xg.log_window and s.o.mode != .paths);
        if (s.extra[0] == 1) try s.output(.bf16, 2 * Xg.log_rows * W);
        switch (d.kind) {
            .kv_static, .kv_dynamic => {
                try s.outputPair(R * W);
                try s.outputPair(2 * 3 * W);
            },
            .attention => {
                try s.output(.f32, R * W);
                try s.output(.bf16, 2 * 3 * W);
            },
            .mlp => {
                try s.output(.bf16, R * W);
                try s.output(.bf16, 2 * 3 * W);
            },
        }
        return true;
    }

    /// The slot of the first conv state in the output list: after the log (if any) and the rows.
    fn stateSlot(s: *const Case) usize {
        return s.extra[0] + (if (pair(dims(s).kind)) @as(usize, 2) else 1);
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        const d = dims(s);
        const R = s.shape.rows;
        const W = d.w;
        const st = stateSlot(s);
        try s.rig.put(dst[st], s.host[6]);
        if (pair(d.kind)) try s.rig.put(dst[st + 1], s.host[7]);
        const logs = s.extra[0] == 1;
        if (logs) try s.zeroed(dst[0], s.len[0]);
        const o: usize = s.extra[0];
        const lg: Ptr = if (logs) dst[0] else null;
        const ns = nseg(R);
        const mr = maxRows(R);
        switch (d.kind) {
            .kv_static, .kv_dynamic => try G.convKV(k, s.stream(), .{
                .x = .{ s.in[0], s.in[1] },
                .w = .{ s.in[2], s.in[3] },
                .dyn = if (d.kind == .kv_dynamic) .{ s.in[4], s.in[5] } else .{ null, null },
                .state = .{ dst[st], dst[st + 1] },
                .out = .{ dst[0], dst[1] },
                .segs = s.in[10],
                .n_segs = ns,
                .max_rows = mr,
            }),
            .attention => try G.conv(k, s.stream(), .{ .mode = .attention, .width = @intCast(W), .x = s.in[0], .w = s.in[2], .state = dst[st], .base = s.in[6], .resid = dst[o], .segs = s.in[10], .n_segs = ns, .max_rows = mr, .log = lg }),
            .mlp => try G.conv(k, s.stream(), .{ .mode = .mlp, .width = @intCast(W), .x = null, .w = s.in[2], .state = dst[st], .resid = s.in[9], .out = dst[o], .eo = s.in[7], .ew = s.in[8], .segs = s.in[10], .n_segs = ns, .max_rows = mr, .log = lg }),
        }
    }

    /// Each stream alone, its rows in windows of 8 with the state carried, the key and value on their own launches.
    pub fn apart(s: *Case) !void {
        const d = dims(s);
        const R = s.shape.rows;
        const W = d.w;
        const st = stateSlot(s);
        for (s.alt[0..s.nout], s.len[0..s.nout]) |p, l| try s.poison(p, l);
        try s.rig.put(s.alt[st], s.host[6]);
        if (pair(d.kind)) try s.rig.put(s.alt[st + 1], s.host[7]);
        const sg = segs(R);
        const o: usize = s.extra[0];
        for (sg[0..nseg(R)], 0..) |one, i| {
            var at: i32 = 0;
            while (at < one.n) : (at += 8) {
                const cut = [1]Xg.ConvSeg{.{ .row0 = one.row0 + at, .n = @min(8, one.n - at), .slot = @intCast(i) }};
                const seg_p = try s.rig.input(std.mem.sliceAsBytes(&cut));
                const n: u32 = @intCast(cut[0].n);
                switch (d.kind) {
                    .kv_static, .kv_dynamic => for (0..2) |v| {
                        const dyn = d.kind == .kv_dynamic;
                        try G.conv(&s.kern, s.stream(), .{ .mode = .kv, .width = @intCast(W), .x = s.in[v], .w = s.in[2 + v], .dyn = if (dyn) s.in[4 + v] else null, .state = s.alt[st + v], .out = s.alt[v], .segs = seg_p, .n_segs = 1, .max_rows = n });
                    },
                    .attention => try G.conv(&s.kern, s.stream(), .{ .mode = .attention, .width = @intCast(W), .x = s.in[0], .w = s.in[2], .state = s.alt[st], .base = s.in[6], .resid = s.alt[o], .segs = seg_p, .n_segs = 1, .max_rows = n }),
                    .mlp => try G.conv(&s.kern, s.stream(), .{ .mode = .mlp, .width = @intCast(W), .x = null, .w = s.in[2], .state = s.alt[st], .resid = s.in[9], .out = s.alt[o], .eo = s.in[7], .ew = s.in[8], .segs = seg_p, .n_segs = 1, .max_rows = n }),
                }
            }
        }
        try s.rig.dev.s.synchronize();
        try s.gatherAlt();
    }

    const Walk = struct { v: []f64, m: []f64, xi: []f64, last: [3]f64 = undefined, first: [3]f64 = undefined };

    /// One column of one stream in float64: the taps, the state and the inputs, as the kernel's chain runs them.
    fn column(s: *const Case, out: *Walk, j: usize, which: usize, sgm: Xg.ConvSeg) void {
        const d = dims(s);
        const W = d.w;
        const x = std.mem.bytesAsSlice(u16, s.host[which]);
        const w = std.mem.bytesAsSlice(u16, s.host[2 + which]);
        const dy = std.mem.bytesAsSlice(u16, s.host[4 + which]);
        const st = std.mem.bytesAsSlice(u16, s.host[6 + which]);
        const base = std.mem.bytesAsSlice(u16, s.host[8]);
        const eo = std.mem.bytesAsSlice(u16, s.host[9]);
        const ew = std.mem.bytesAsSlice(f32, s.host[10]);
        const rin = std.mem.bytesAsSlice(f32, s.host[11]);
        const kk = s.geo.topk;
        const sl: usize = @intCast(sgm.slot);
        var h = [3]f64{ Case.bf(st[(sl * 3 + 0) * W + j]), Case.bf(st[(sl * 3 + 1) * W + j]), Case.bf(st[(sl * 3 + 2) * W + j]) };
        out.first = h;
        var t: usize = @intCast(sgm.row0);
        while (t < @as(usize, @intCast(sgm.row0 + sgm.n))) : (t += 1) {
            var xi: f64 = undefined;
            if (d.kind == .mlp) {
                var acc: f64 = 0;
                for (0..kk) |q| acc += @as(f64, ew[t * kk + q]) * Case.bf(eo[(t * kk + q) * W + j]);
                xi = ref.rn(acc);
            } else xi = Case.bf(x[t * W + j]);
            var y: f64 = undefined;
            var mag: f64 = undefined;
            if (d.kind == .kv_dynamic) {
                const dd = dy[(t * d.kvh + j / (W / d.kvh)) * 4 ..][0..4];
                const tp = [4]f64{ Case.bf(w[j]) + Case.bf(dd[0]), Case.bf(w[W + j]) + Case.bf(dd[1]), Case.bf(w[2 * W + j]) + Case.bf(dd[2]), Case.bf(w[3 * W + j]) + Case.bf(dd[3]) };
                y = tp[0] * xi + tp[1] * h[2] + tp[2] * h[1] + tp[3] * h[0];
                mag = @abs(tp[0] * xi) + @abs(tp[1] * h[2]) + @abs(tp[2] * h[1]) + @abs(tp[3] * h[0]);
                y = (y + xi) / 3;
                mag = (mag + @abs(xi)) / 3;
            } else {
                const tp = [4]f64{ Case.bf(w[j * 4]), Case.bf(w[j * 4 + 1]), Case.bf(w[j * 4 + 2]), Case.bf(w[j * 4 + 3]) };
                y = tp[0] * h[0] + tp[1] * h[1] + tp[2] * h[2] + tp[3] * xi;
                mag = @abs(tp[0] * h[0]) + @abs(tp[1] * h[1]) + @abs(tp[2] * h[2]) + @abs(tp[3] * xi);
                y = (y + xi) / sqrt5;
                mag = (mag + @abs(xi)) / sqrt5;
            }
            const q = ref.rn(y);
            const extra: f64 = switch (d.kind) {
                .attention => Case.bf(base[t * W + j]),
                .mlp => rin[t * W + j],
                else => 0,
            };
            const res: f64 = if (d.kind == .mlp) ref.rn(extra + q) else extra + q;
            out.v[t] = res;
            out.xi[t] = xi;
            out.m[t] = ulp * (@abs(res) + mag + @abs(extra)) + floor;
            h = .{ h[1], h[2], xi };
        }
        out.last = h;
    }

    pub fn refCheck(s: *Case, gate: c.Gate) !?[]const u8 {
        const d = dims(s);
        const R = s.shape.rows;
        const W = d.w;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const st = stateSlot(s);
        const o: usize = s.extra[0];
        const sg = segs(R);
        const nw: usize = if (pair(d.kind)) 2 else 1;
        const buf = try a.alloc(f64, 3 * R + 2 * (2 * 3 * W) + 2 * R * W + 2 * (2 * Xg.log_rows * W));
        defer a.free(buf);
        const col_v = buf[0..R];
        const col_m = buf[R .. 2 * R];
        const col_x = buf[2 * R .. 3 * R];
        const want = buf[3 * R ..][0 .. R * W];
        const allow = buf[3 * R + R * W ..][0 .. R * W];
        const wst = buf[3 * R + 2 * R * W ..][0 .. 6 * W];
        const ast = buf[3 * R + 2 * R * W + 6 * W ..][0 .. 6 * W];
        const wlg = buf[3 * R + 2 * R * W + 12 * W ..][0 .. 2 * Xg.log_rows * W];
        const alg = buf[3 * R + 2 * R * W + 12 * W + 2 * Xg.log_rows * W ..][0 .. 2 * Xg.log_rows * W];
        for (0..nw) |which| {
            @memset(wlg, 0);
            @memset(alg, 0);
            const init = std.mem.bytesAsSlice(u16, s.host[6 + which]);
            for (init, 0..) |v, i| { // a slot no stream uses keeps its state
                wst[i] = Case.bf(v);
                ast[i] = 0;
            }
            for (0..W) |j| {
                for (sg[0..nseg(R)]) |one| {
                    var w: Walk = .{ .v = col_v, .m = col_m, .xi = col_x };
                    column(s, &w, j, which, one);
                    const sl: usize = @intCast(one.slot);
                    const r0: usize = @intCast(one.row0);
                    const n: usize = @intCast(one.n);
                    for (r0..r0 + n) |t| {
                        want[t * W + j] = col_v[t];
                        allow[t * W + j] = col_m[t];
                        if (s.extra[0] == 0) continue;
                        wlg[(sl * Xg.log_rows + 3 + t - r0) * W + j] = col_x[t];
                        alg[(sl * Xg.log_rows + 3 + t - r0) * W + j] = if (d.kind == .mlp) ulp * @abs(col_x[t]) + floor else 0;
                    }
                    for (0..3) |r| {
                        wst[(sl * 3 + r) * W + j] = w.last[r];
                        ast[(sl * 3 + r) * W + j] = ulp * @abs(w.last[r]) + floor;
                        if (s.extra[0] == 1) wlg[(sl * Xg.log_rows + r) * W + j] = w.first[r];
                    }
                }
            }
            if (s.compare(out, (if (pair(d.kind)) 0 else o) + which, want, allow, gate, "conv")) |why| return why;
            if (s.compare(out, st + which, wst, ast, gate, "conv state")) |why| return why;
            if (s.extra[0] == 1) if (s.compare(out, 0, wlg, alg, gate, "conv log")) |why| return why;
        }
        return null;
    }
};

pub const keep = struct {
    const visits = 4;
    const slots = 3;

    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &keep_tiny else &keep_mini;
    }

    fn widths(s: *const Case) [4]usize {
        return .{ s.geo.kvWidth(), s.geo.kvWidth(), s.geo.hidden, s.geo.hidden };
    }

    // host slot 0: the log [visit * 4 + conv][slot][19 rows][hidden]; the outputs: the four conv states
    pub fn prepare(s: *Case) !bool {
        const C = s.geo.hidden;
        if (s.shape.n != C or s.shape.rows > Xg.log_window) return false;
        const rng = s.rand();
        const log = try s.keep(u16, visits * 4 * slots * Xg.log_rows * C);
        for (log) |*v| v.* = Case.bits(rng.floatNorm(f64));
        if (s.fill == .nonfinite) {
            log[(((1 * 4 + 0) * slots + 1) * Xg.log_rows + s.shape.rows) * C + 4] = c.toBf16(std.math.nan(f32));
            log[(((2 * 4 + 3) * slots + 1) * Xg.log_rows + s.shape.rows + 1) * C + 9] = c.toBf16(std.math.inf(f32));
        }
        try s.upload(0, log);
        for (widths(s)) |w| try s.output(.bf16, visits * slots * 3 * w);
        return true;
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        for (dst[0..4], s.len[0..4]) |p, l| try s.poison(p, l);
        try G.convKeep(k, s.stream(), s.in[0], .{ dst[0], dst[1], dst[2], dst[3] }, 1, slots, visits, @intCast(s.shape.rows));
    }

    /// The rewind's rule: slot 1 of each visit is the log's rows c, c + 1, c + 2; the other slots stay poisoned.
    fn expect(s: *Case) !void {
        const a = s.rig.a;
        const log = std.mem.bytesAsSlice(u16, s.host[0]);
        const C = s.geo.hidden;
        var total: usize = 0;
        for (s.len[0..4]) |l| total += l;
        try s.cat.resize(a, total);
        @memset(s.cat.items, 0xff);
        var off: usize = 0;
        for (widths(s), 0..) |w, kind| {
            for (0..visits) |v| for (0..3) |j| for (0..w) |col| {
                const src = log[(((v * 4 + kind) * slots + 1) * Xg.log_rows + s.shape.rows + j) * C + col];
                std.mem.writeInt(u16, s.cat.items[off + ((v * slots + 1) * 3 + j) * w * 2 + col * 2 ..][0..2], src, .little);
            };
            off += visits * slots * 3 * w * 2;
        }
    }

    pub fn apart(s: *Case) !void {
        try expect(s);
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        try expect(s);
        const out = try s.rig.outputBytes();
        if (!std.mem.eql(u8, out, s.cat.items)) return s.fail("the rewound states differ from the log's rows {d}.. from byte {d}", .{ s.shape.rows, std.mem.indexOfDiff(u8, out, s.cat.items).? });
        return null;
    }
};
