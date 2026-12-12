//! Inkling 2's XPU glue under the contract: the embedding norm and the block attention residual with its norm.
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const g = k_.g;
const ref = k_.ref;
const Xg = @import("inkling2_xpu").glue;

const eps: f64 = 1e-6;

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

fn nan16() u16 {
    return c.toBf16(std.math.nan(f32));
}

fn inf16() u16 {
    return c.toBf16(std.math.inf(f32));
}

/// A row's sum of squares in `ink2_embed` and `ink2_mix_norm`: 256 items, 16 sub-groups reduced, 16 partials in order.
fn normSum(row: []const f32) f32 {
    var part: [16]f32 = undefined;
    for (&part, 0..) |*p, sg| {
        var lanes: [16]f32 = undefined;
        for (&lanes, 0..) |*l, lane| {
            var a: f32 = 0;
            var col = sg * 16 + lane;
            while (col < row.len) : (col += 256) a += row[col] * row[col];
            l.* = a;
        }
        p.* = Case.reduce16(lanes);
    }
    var t: f32 = 0;
    for (part) |p| t += p;
    return t;
}

/// The argument of the norm's `rsqrt`: the mean square and the epsilon, the divide correctly rounded.
fn normArg(row: []const f32) f32 {
    return normSum(row) / @as(f32, @floatFromInt(row.len)) + @as(f32, @floatCast(eps));
}

/// `ink2_mix`'s squares and query products of a state: 8 columns a lane, then its 8, then 16 lanes reduced.
fn mixSums(x: []const f32, q: []const f32) [2]f32 {
    var lanes: [2][16]f32 = undefined;
    for (0..16) |lane| {
        var v: [2][8]f32 = @splat(@splat(0));
        for (0..x.len / 128) |u| for (0..8) |e| {
            const col = u * 128 + lane * 8 + e;
            v[0][e] += x[col] * x[col];
            v[1][e] += x[col] * q[col];
        };
        for (0..2) |i| {
            var a = v[i][0];
            for (v[i][1..]) |t| a += t;
            lanes[i][lane] = a;
        }
    }
    return .{ Case.reduce16(lanes[0]), Case.reduce16(lanes[1]) };
}

const table_rows = 64;
const embed_mini = [_]c.Shape{ shp(8, 2304, table_rows), shp(1, 2304, table_rows), shp(5, 2304, table_rows), shp(33, 2304, table_rows), shp(300, 2304, table_rows) };
const embed_tiny = [_]c.Shape{ shp(8, 256, table_rows), shp(1, 256, table_rows), shp(33, 256, table_rows), shp(300, 256, table_rows) };

pub const embed = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &embed_tiny else &embed_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        if (s.shape.n != C or R == 0) return false;
        const rng = s.rand();
        const ids = try s.keep(i32, R);
        const table = try s.keep(u16, table_rows * C);
        const w = try s.keep(u16, C);
        for (table) |*v| v.* = Case.bits(rng.floatNorm(f64));
        for (w) |*v| v.* = Case.bits(0.5 + 1.5 * rng.float(f64));
        for (ids, 0..) |*v, r| v.* = @intCast((r * 7 + 3) % table_rows);
        if (s.fill == .nonfinite) {
            table[0 * C + 3] = nan16();
            table[1 * C + 5] = inf16();
            w[7] = inf16();
            ids[0] = 0;
            if (R > 1) ids[1] = 1;
        }
        try s.upload(0, ids);
        try s.upload(1, table);
        try s.upload(2, w);
        try s.output(.bf16, R * C);
        return true;
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        try G.embed(k, s.stream(), @intCast(s.shape.rows), s.in[0], s.in[1], s.in[2], dst[0], @floatCast(eps));
    }

    /// Each row on its own launch: a row's bits do not depend on the rows beside it.
    pub fn apart(s: *Case) !void {
        const C = s.geo.hidden;
        try s.poison(s.alt[0], s.len[0]);
        for (0..s.shape.rows) |r| try G.embed(&s.kern, s.stream(), 1, Xg.at(s.in[0], r * 4), s.in[1], s.in[2], Xg.at(s.alt[0], r * C * 2), @floatCast(eps));
        try s.rig.dev.s.synchronize();
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const ids = std.mem.bytesAsSlice(i32, s.host[0]);
        const table = std.mem.bytesAsSlice(u16, s.host[1]);
        const w = std.mem.bytesAsSlice(u16, s.host[2]);
        const want = try a.alloc(f64, R * C);
        defer a.free(want);
        const row = try a.alloc(f32, C);
        defer a.free(row);
        const arg = try a.alloc(f32, R);
        defer a.free(arg);
        const inv = try a.alloc(f32, R);
        defer a.free(inv);
        for (arg, 0..) |*v, r| {
            for (table[@as(usize, @intCast(ids[r])) * C ..][0..C], row) |e, *x| x.* = Case.bf32(e);
            v.* = normArg(row);
        }
        try k_.probe.runIn(&s.rig, .probe_glue, .rsqrt, arg, inv); // the card's own rsqrt of each row's argument
        for (0..R) |r| {
            for (table[@as(usize, @intCast(ids[r])) * C ..][0..C], row) |e, *x| x.* = Case.bf32(e);
            for (0..C) |j| want[r * C + j] = Case.bf32(Case.toBf(Case.bf32(w[j]) * (row[j] * inv[r])));
        }
        return s.exact(out, 0, want, "embed");
    }
};

/// The mix's shape code: blocks, a fp32 partial (else bf16), queries, and the norm alone (no mix).
pub fn mixCode(nblk: usize, p32: bool, nq: usize, only: bool) usize {
    return nblk | (@as(usize, @intFromBool(p32)) << 4) | (nq << 8) | (@as(usize, @intFromBool(only)) << 12);
}

const mix_mini = [_]c.Shape{
    shp(8, 2304, mixCode(3, false, 3, false)), shp(1, 2304, mixCode(2, false, 1, false)),  shp(5, 2304, mixCode(4, true, 1, false)),
    shp(9, 2304, mixCode(0, false, 3, false)), shp(33, 2304, mixCode(1, false, 3, false)), shp(40, 2304, mixCode(4, true, 3, false)),
    shp(8, 2304, mixCode(0, true, 3, true)),   shp(33, 2304, mixCode(0, true, 1, true)),
    // Mini's 48 layers in blocks of 6: eight completed blocks and the partial, nine states
      shp(8, 2304, mixCode(8, false, 3, false)),
    shp(1, 2304, mixCode(8, true, 1, false)),
};
const mix_tiny = [_]c.Shape{
    shp(8, 256, mixCode(3, false, 3, false)),  shp(1, 256, mixCode(2, false, 1, false)), shp(9, 256, mixCode(4, true, 1, false)),
    shp(33, 256, mixCode(1, false, 3, false)), shp(8, 256, mixCode(0, true, 3, true)),
};

pub const mix = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &mix_tiny else &mix_mini;
    }

    const Dims = struct { nblk: usize, p32: bool, nq: usize, only: bool };

    fn dims(s: *const Case) Dims {
        const k = s.shape.k;
        return .{ .nblk = k & 15, .p32 = (k >> 4) & 1 == 1, .nq = (k >> 8) & 15, .only = (k >> 12) & 1 == 1 };
    }

    // host slots: blocks, bf16 partial, fp32 partial, query, norm weights; device: blocks, partial, query, norm weights
    pub fn prepare(s: *Case) !bool {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        const d = dims(s);
        if (s.shape.n != C or R == 0 or d.nq == 0 or d.nq > 3 or d.nblk > 8) return false;
        const rng = s.rand();
        const blocks = try s.keep(u16, @max(d.nblk * R * C, 1));
        const p16 = try s.keep(u16, if (d.p32) 1 else R * C * (if (d.only) d.nq else 1));
        const p32 = try s.keep(f32, if (d.p32) R * C * (if (d.only) d.nq else 1) else 1);
        const query = try s.keep(f32, d.nq * C);
        const nw = try s.keep(u16, d.nq * C);
        for (blocks) |*v| v.* = Case.bits(rng.floatNorm(f64));
        for (p16) |*v| v.* = Case.bits(rng.floatNorm(f64));
        for (p32) |*v| v.* = @floatCast(rng.floatNorm(f64));
        for (query) |*v| v.* = @floatCast(0.5 * rng.floatNorm(f64));
        for (nw) |*v| v.* = Case.bits(0.5 + 1.5 * rng.float(f64));
        if (s.fill == .nonfinite) {
            if (d.nblk > 0) blocks[3] = nan16() else if (d.p32) p32[3] = std.math.nan(f32) else p16[3] = nan16();
            if (R > 1) {
                if (d.p32) p32[C + 5] = std.math.inf(f32) else p16[C + 5] = inf16();
            }
            nw[1] = inf16();
        }
        if (d.nblk > 0) try s.upload(0, blocks);
        if (d.p32) try s.upload(1, p32) else try s.upload(1, p16);
        if (!d.only) try s.upload(2, query);
        try s.upload(3, nw);
        s.extra[0] = @intFromBool(d.only);
        if (!d.only) try s.output(.f32, d.nq * R * C);
        try s.output(.bf16, d.nq * R * C);
        try s.output(.f32, d.nq * R);
        return true;
    }

    fn spec(s: *const Case, dst: [6]Ptr, rows: u32, blocks: Ptr, part: Ptr, norm: Ptr, h: Ptr) Xg.Mix {
        const d = dims(s);
        const o: usize = if (d.only) 0 else 1;
        return .{
            .rows = rows,
            .blocks = @intCast(d.nblk),
            .states = blocks,
            .p16 = if (d.p32) null else part,
            .p32 = if (d.p32) part else null,
            .query = if (d.only) null else s.in[2],
            .queries = @intCast(d.nq),
            .h = h,
            .norm_w = norm,
            .norm_stride = s.geo.hidden,
            .out = dst[o],
            .rinv = dst[o + 1],
        };
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        const d = dims(s);
        try G.mix(k, s.stream(), spec(s, dst, @intCast(s.shape.rows), s.in[0], s.in[1], s.in[3], if (d.only) null else dst[0]));
    }

    /// Each row alone, its blocks and partial as one-row buffers; its outputs land where the grouped call's do.
    pub fn apart(s: *Case) !void {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        const d = dims(s);
        const a = s.rig.a;
        const blocks = std.mem.bytesAsSlice(u16, s.host[0]);
        const w: usize = if (d.p32) 4 else 2;
        const part = if (d.p32) s.host[2] else s.host[1];
        try s.cat.resize(a, 0);
        var total: usize = 0;
        for (s.len[0..s.nout]) |l| total += l;
        try s.cat.resize(a, total);
        @memset(s.cat.items, 0xff);
        const per = d.nq * C;
        const h1 = try s.rig.scratch(per * 4);
        const o1 = try s.rig.scratch(per * 2);
        const r1 = try s.rig.scratch(d.nq * 4);
        const buf = try a.alloc(u16, @max(d.nblk * C, 1));
        defer a.free(buf);
        const o: usize = if (d.only) 0 else 1;
        for (0..R) |r| {
            for (0..d.nblk) |j| @memcpy(buf[j * C ..][0..C], blocks[(j * R + r) * C ..][0..C]);
            const bp: Ptr = if (d.nblk > 0) try s.rig.input(std.mem.sliceAsBytes(buf[0 .. d.nblk * C])) else null;
            // the partial, a slice a query when the norm stands alone
            const pbuf = try a.alloc(u8, (if (d.only) d.nq else 1) * C * w);
            defer a.free(pbuf);
            for (0..(if (d.only) d.nq else 1)) |q| @memcpy(pbuf[q * C * w ..][0 .. C * w], part[(q * R + r) * C * w ..][0 .. C * w]);
            const pp = try s.rig.input(pbuf);
            const dst = [6]Ptr{ if (d.only) o1 else h1, if (d.only) r1 else o1, if (d.only) null else r1, null, null, null };
            try G.mix(&s.kern, s.stream(), spec(s, dst, 1, bp, pp, s.in[3], if (d.only) null else h1));
            try s.rig.dev.s.synchronize();
            var off: usize = 0;
            const outs = [3]struct { p: Ptr, l: usize, elem: usize }{
                .{ .p = h1, .l = per * 4, .elem = 4 * C },
                .{ .p = o1, .l = per * 2, .elem = 2 * C },
                .{ .p = r1, .l = d.nq * 4, .elem = 4 },
            };
            for (outs, 0..) |x, slot| {
                if (d.only and slot == 0) continue;
                const got = try s.rig.bytes(x.p, x.l);
                for (0..d.nq) |q| @memcpy(s.cat.items[off + (q * R + r) * x.elem ..][0..x.elem], got[q * x.elem ..][0..x.elem]);
                off += d.nq * R * x.elem;
            }
        }
        _ = o;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        const d = dims(s);
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const blocks = std.mem.bytesAsSlice(u16, s.host[0]);
        const p16 = std.mem.bytesAsSlice(u16, s.host[1]);
        const p32 = std.mem.bytesAsSlice(f32, s.host[2]);
        const query = std.mem.bytesAsSlice(f32, s.host[3]);
        const nw = std.mem.bytesAsSlice(u16, s.host[4]);
        const n = d.nq * R * C;
        const wh = try a.alloc(f64, n);
        defer a.free(wh);
        const wo = try a.alloc(f64, n);
        defer a.free(wo);
        const wr = try a.alloc(f64, d.nq * R);
        defer a.free(wr);
        const xs = try a.alloc(f32, (d.nblk + 1) * C);
        defer a.free(xs);
        const dh = try a.alloc(f32, C);
        defer a.free(dh);
        const fc32: f32 = @floatFromInt(C);
        var rs_c: [1]f32 = undefined;
        try k_.probe.runIn(&s.rig, .probe_glue, .rsqrt, &.{fc32}, &rs_c); // the score's rsqrt(C), the card's
        for (0..R) |r| {
            if (d.only) {
                for (0..d.nq) |q| for (wh[(q * R + r) * C ..][0..C], 0..) |*v, j| {
                    v.* = if (d.p32) p32[(q * R + r) * C + j] else Case.bf32(p16[(q * R + r) * C + j]);
                };
                continue;
            }
            const n_st = d.nblk + 1;
            for (0..n_st) |j| for (0..C) |i| {
                xs[j * C + i] = if (j < d.nblk) Case.bf32(blocks[(j * R + r) * C + i]) else if (d.p32) p32[r * C + i] else Case.bf32(p16[r * C + i]);
            };
            // each state's norm: one rsqrt of the card's, then per query the scores, the softmax and the weighted sum
            var arg: [9]f32 = undefined;
            var rr: [9]f32 = undefined;
            var dots: [3][9]f32 = undefined;
            for (0..n_st) |j| {
                for (0..d.nq) |q| {
                    const t = mixSums(xs[j * C ..][0..C], query[q * C ..][0..C]);
                    arg[j] = t[0] / fc32 + 1e-6;
                    dots[q][j] = t[1];
                }
            }
            try k_.probe.runIn(&s.rig, .probe_glue, .rsqrt, arg[0..n_st], rr[0..n_st]);
            for (0..d.nq) |q| {
                var sc: [9]f32 = undefined;
                var ex: [9]f32 = undefined;
                var m: f32 = -std.math.inf(f32);
                for (0..n_st) |j| {
                    sc[j] = dots[q][j] * rr[j] * rs_c[0];
                    m = @max(m, sc[j]);
                }
                for (0..n_st) |j| sc[j] -= m;
                try k_.probe.runIn(&s.rig, .probe_glue, .exp, sc[0..n_st], ex[0..n_st]);
                var t: f32 = 0;
                for (ex[0..n_st]) |e| t += e;
                for (0..C) |i| {
                    var x0: f32 = 0;
                    for (0..n_st) |j| x0 += ex[j] / t * (xs[j * C + i] * rr[j]);
                    wh[(q * R + r) * C + i] = x0;
                }
            }
        }
        if (!d.only) if (s.exact(out, 0, wh, "h")) |why| return why;
        // the norms read the card's own h, which is the model's: one rsqrt of the card's for each row and query
        const args = try a.alloc(f32, d.nq * R);
        defer a.free(args);
        const invs = try a.alloc(f32, d.nq * R);
        defer a.free(invs);
        for (0..d.nq * R) |i| {
            for (dh, wh[i * C ..][0..C]) |*v, f| v.* = @floatCast(f);
            args[i] = normArg(dh);
        }
        try k_.probe.runIn(&s.rig, .probe_glue, .rsqrt, args, invs);
        for (0..d.nq * R) |i| {
            const q = i / R;
            for (dh, wh[i * C ..][0..C]) |*v, f| v.* = @floatCast(f);
            wr[i] = invs[i];
            for (0..C) |j| wo[i * C + j] = Case.bf32(Case.toBf(Case.bf32(nw[q * C + j]) * (dh[j] * invs[i])));
        }
        const o: usize = if (d.only) 0 else 1;
        if (s.exact(out, o, wo, "normed row")) |why| return why;
        return s.exact(out, o + 1, wr, "1 / rms");
    }
};
