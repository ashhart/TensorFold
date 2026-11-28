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
const ulp: f64 = 0x1p-7; // one bf16 ulp relative to the value, the least that bounds an fp32 step's flip of a rounding
const floor: f64 = 0x1p-133;

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

fn nan16() u16 {
    return c.toBf16(std.math.nan(f32));
}

fn inf16() u16 {
    return c.toBf16(std.math.inf(f32));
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

    pub fn refCheck(s: *Case, gate: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const ids = std.mem.bytesAsSlice(i32, s.host[0]);
        const table = std.mem.bytesAsSlice(u16, s.host[1]);
        const w = std.mem.bytesAsSlice(u16, s.host[2]);
        const want = try a.alloc(f64, R * C);
        defer a.free(want);
        const allow = try a.alloc(f64, R * C);
        defer a.free(allow);
        for (0..R) |r| {
            const e = table[@as(usize, @intCast(ids[r])) * C ..][0..C];
            var ss: f64 = 0;
            for (e) |v| ss += Case.bf(v) * Case.bf(v);
            const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(C)) + eps);
            for (0..C) |j| {
                want[r * C + j] = ref.rn(Case.bf(w[j]) * (Case.bf(e[j]) * inv));
                allow[r * C + j] = ulp * @abs(want[r * C + j]) + floor;
            }
        }
        return s.compare(out, 0, want, allow, gate, "embed");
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

    pub fn refCheck(s: *Case, gate: c.Gate) !?[]const u8 {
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
        const ah = try a.alloc(f64, n);
        defer a.free(ah);
        const wo = try a.alloc(f64, n);
        defer a.free(wo);
        const ao = try a.alloc(f64, n);
        defer a.free(ao);
        const wr = try a.alloc(f64, d.nq * R);
        defer a.free(wr);
        const ar = try a.alloc(f64, d.nq * R);
        defer a.free(ar);
        const x = try a.alloc(f64, (d.nblk + 1) * C);
        defer a.free(x);
        const fc: f64 = @floatFromInt(C);
        for (0..R) |r| {
            for (0..d.nq) |q| {
                const hq = wh[(q * R + r) * C ..][0..C];
                const mag = ah[(q * R + r) * C ..][0..C];
                if (d.only) {
                    for (0..C) |j| hq[j] = if (d.p32) p32[(q * R + r) * C + j] else Case.bf(p16[(q * R + r) * C + j]);
                    @memset(mag, 0);
                } else {
                    for (0..d.nblk + 1) |j| for (0..C) |i| {
                        x[j * C + i] = if (j < d.nblk) Case.bf(blocks[(j * R + r) * C + i]) else if (d.p32) p32[r * C + i] else Case.bf(p16[r * C + i]);
                    };
                    var sc: [9]f64 = undefined;
                    var rr: [9]f64 = undefined;
                    for (0..d.nblk + 1) |j| {
                        var ss: f64 = 0;
                        var dot: f64 = 0;
                        for (0..C) |i| {
                            ss += x[j * C + i] * x[j * C + i];
                            dot += x[j * C + i] * query[q * C + i];
                        }
                        rr[j] = 1 / @sqrt(ss / fc + eps);
                        sc[j] = dot * rr[j] / @sqrt(fc);
                    }
                    var m: f64 = -std.math.inf(f64);
                    for (sc[0 .. d.nblk + 1]) |v| m = @max(m, v);
                    var t: f64 = 0;
                    for (sc[0 .. d.nblk + 1]) |v| t += @exp(v - m);
                    for (0..C) |i| {
                        var acc: f64 = 0;
                        var am: f64 = 0;
                        for (0..d.nblk + 1) |j| {
                            const wj = @exp(sc[j] - m) / t;
                            acc += wj * (x[j * C + i] * rr[j]);
                            am += @abs(x[j * C + i] * rr[j]);
                        }
                        hq[i] = acc;
                        mag[i] = am;
                    }
                }
                // fp32 sums of 2,304 squares and an exp and a divide a weight: 2e-4 of the terms' magnitude bounds h
                for (0..C) |i| ah[(q * R + r) * C + i] = 2e-4 * mag[i] + 1e-6 * @abs(hq[i]) + floor;
                var ss: f64 = 0;
                for (hq) |v| ss += v * v;
                const inv = 1 / @sqrt(ss / fc + eps);
                wr[q * R + r] = inv;
                ar[q * R + r] = 4e-4 * @abs(inv) + floor;
                for (0..C) |i| {
                    wo[(q * R + r) * C + i] = ref.rn(Case.bf(nw[q * C + i]) * (hq[i] * inv));
                    ao[(q * R + r) * C + i] = (ulp + 6e-4) * @abs(wo[(q * R + r) * C + i]) + @abs(Case.bf(nw[q * C + i])) * inv * ah[(q * R + r) * C + i] + floor;
                }
            }
        }
        if (!d.only) if (s.compare(out, 0, wh, ah, gate, "h")) |why| return why;
        const o: usize = if (d.only) 0 else 1;
        if (s.compare(out, o, wo, ao, gate, "normed row")) |why| return why;
        return s.compare(out, o + 1, wr, ar, gate, "1 / rms");
    }
};
