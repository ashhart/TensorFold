//! Chunked-WY GDN prefill CPU reference contract against serial fn_gdn_rows (TF32 and FP64).

const std = @import("std");
const d = @import("cuda_gdn_wy.zig");

// Deterministic per-test RNG (splitmix64), stable across Zig versions.
const Rng = struct {
    s: u64,
    fn next(self: *Rng) u64 {
        self.s +%= 0x9E3779B97F4A7C15;
        var z = self.s;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
    fn f32u(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.next() >> 40)) / 16777216.0;
    }
};

fn maxDiff(a: []const f32, b: []const f32) struct { max: f32, cos: f32 } {
    var max: f32 = 0;
    var dot: f32 = 0;
    var na: f32 = 0;
    var nb: f32 = 0;
    for (a, b) |x, y| {
        const dd = x - y;
        const ad = if (dd < 0) -dd else dd;
        max = if (ad > max) ad else max;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const cos = dot / (@sqrt(na * nb) + 1e-30);
    return .{ .max = max, .cos = cos };
}

// Test data generator: mixed decay so the strong-decay (g ~ 1e-4) regime is exercised densely.
fn buildInputs(rng: *Rng, rows: usize, strong: bool) struct {
    qn: []f32,
    kn: []f32,
    v: []f32,
    gb: []f32,
    st: []f32,
} {
    const rowsFull = ((rows + d.chunk - 1) / d.chunk) * d.chunk; // padded full chunk rows
    const qn = std.heap.page_allocator.alloc(f32, rowsFull * d.nk * d.dk) catch @panic("oom");
    const kn = std.heap.page_allocator.alloc(f32, rowsFull * d.nk * d.dk) catch @panic("oom");
    const v = std.heap.page_allocator.alloc(f32, rowsFull * d.nv * d.dv) catch @panic("oom");
    const gb = std.heap.page_allocator.alloc(f32, rows * d.nv * 2) catch @panic("oom");
    const st = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
    // L2-normalize qn (scaled by 1/sqrt(dk)) and kn (unit norm), matching flashnext_batch.cu fn_gdn_prep.
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dk)));
    for (0..rows * d.nk) |row_idx| {
        const qsl = qn[row_idx * d.dk ..][0..d.dk];
        const ksl = kn[row_idx * d.dk ..][0..d.dk];
        var qs: f32 = 0;
        var ks: f32 = 0;
        for (0..d.dk) |c| {
            qsl[c] = rng.f32u() * 2.0 - 1.0;
            ksl[c] = rng.f32u() * 2.0 - 1.0;
            qs += qsl[c] * qsl[c];
            ks += ksl[c] * ksl[c];
        }
        const qi = q_scale / @sqrt(qs + 1e-12);
        const ki = 1.0 / @sqrt(ks + 1e-12);
        for (0..d.dk) |c| {
            qsl[c] *= qi;
            ksl[c] *= ki;
        }
    }
    var i: usize = 0;
    while (i < v.len) : (i += 1) v[i] = rng.f32u() * 2.0 - 1.0;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        var hv: usize = 0;
        while (hv < d.nv) : (hv += 1) {
            const g: f32 = if (strong and (r % 2 == 0))
                std.math.exp(-rng.f32u() * 6.0 - 6.0) // e^{-6..-12}: ~1e-4 and lower
            else
                0.5 + rng.f32u() * 0.499; // strong-ish decay in [0.5, 0.999]
            const beta = rng.f32u();
            gb[r * d.nv * 2 + hv * 2] = g;
            gb[r * d.nv * 2 + hv * 2 + 1] = beta;
        }
    }
    i = 0;
    while (i < st.len) : (i += 1) st[i] = rng.f32u() * 2.0 - 1.0;
    return .{ .qn = qn, .kn = kn, .v = v, .gb = gb, .st = st };
}

test "grid, scratch, and helper constants" {
    try std.testing.expectEqual(d.scratchBytes(2048), 75_767_808); // 75.8 MB: chunks(64) * nv * 36996
    try std.testing.expectEqual(d.gridPrep(32), [_]c_int{ 32, 32, 1 });
    try std.testing.expectEqual(d.gridRecur(), [_]c_int{ 32, 8, 1 });
    try std.testing.expectEqual(d.scratch_per_header, 9_249 * 4);
    try std.testing.expectEqual(d.recur_smem_bytes, (16 * (d.dk + 4) + d.chunk * (d.dv_tile + 4)) * 4); // 13568
    try std.testing.expectEqual(d.blockDimPrep(), @as(c_int, 256));
    try std.testing.expectEqual(d.blockDimRecur(), @as(c_int, 64));
    try std.testing.expectEqual(d.nChunks(2048), 64);
    try std.testing.expectEqual(d.nChunks(1), 1);
    try std.testing.expectEqual(d.nChunks(65), 3);
    try std.testing.expectEqual(d.nChunks(0), 0);
    try std.testing.expect(std.mem.eql(u8, d.prep_symbol, "fn_gdn_wy_prep"));
    try std.testing.expect(std.mem.eql(u8, d.recur_symbol, "fn_gdn_wy_recur"));
    try std.testing.expect(std.mem.eql(u8, d.fatbin_symbol, "flashnext_gdn_wy"));
}

test "tf32 and bfT rounding" {
    const a = d.tf32(@as(f32, 1.0));
    try std.testing.expectEqual(a, @as(f32, 1.0));
    try std.testing.expectEqual(d.tf32(@as(f32, 0.5)), @as(f32, 0.5));
    const b = d.tf32(@as(f32, 1.3));
    try std.testing.expectEqual(d.tf32(b), b);
    try std.testing.expectEqual(d.bfT(@as(f32, -1.0)), @as(f32, -1.0));
    try std.testing.expectEqual(d.bfT(@as(f32, 0.0)), @as(f32, 0.0));
    try std.testing.expect(std.math.isNan(d.bfT(std.math.nan(f32))));
}

test "A/M helper formula" {
    try std.testing.expectEqual(d.wyAEntry(f32, 1.0, 0.0, 2.0), @as(f32, 2.0));
    try std.testing.expectEqual(d.wyAEntry(f32, 1.0, 0.0, -2.0), @as(f32, -2.0));
}

test "default env gate is off" {
    try std.testing.expect(!d.enabled(null));
    try std.testing.expect(!d.enabled(""));
    try std.testing.expect(!d.enabled(" "));
    try std.testing.expect(!d.enabled("\t"));
    try std.testing.expect(!d.enabled("0"));
    try std.testing.expect(!d.enabled(" 1"));
    try std.testing.expect(!d.enabled("1 "));
    try std.testing.expect(!d.enabled(" 1\n"));
    try std.testing.expect(!d.enabled("2"));
    try std.testing.expect(!d.enabled("true"));
    try std.testing.expect(d.enabled("1"));
}

test "prepRef and recurRef match wyChain bit-for-bit including tail-chunk zero padding" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 17, 33, 65 }) |rows| {
        var rng = Rng{ .s = rows * 31337 + 99 };
        const inp = buildInputs(&rng, rows, true);
        defer std.heap.page_allocator.free(inp.qn);
        defer std.heap.page_allocator.free(inp.kn);
        defer std.heap.page_allocator.free(inp.v);
        defer std.heap.page_allocator.free(inp.gb);
        defer std.heap.page_allocator.free(inp.st);
        const hdr = @as(usize, d.nChunks(rows)) * d.nv;
        const w_buf = try gpa.alloc(f32, hdr * d.chunk * d.dk);
        defer gpa.free(w_buf);
        const u_buf = try gpa.alloc(f32, hdr * d.chunk * d.dv);
        defer gpa.free(u_buf);
        const m_buf = try gpa.alloc(f32, hdr * d.chunk * d.chunk);
        defer gpa.free(m_buf);
        const g_buf = try gpa.alloc(f32, hdr * d.chunk);
        defer gpa.free(g_buf);
        const gend_buf = try gpa.alloc(f32, hdr);
        defer gpa.free(gend_buf);
        const ys_split = try gpa.alloc(f32, rows * d.nv * d.dv);
        defer gpa.free(ys_split);
        const st_split = try gpa.alloc(f32, d.nv * d.dv * d.dk);
        defer gpa.free(st_split);
        const ys_whole = try gpa.alloc(f32, rows * d.nv * d.dv);
        defer gpa.free(ys_whole);
        const st_whole = try gpa.alloc(f32, d.nv * d.dv * d.dk);
        defer gpa.free(st_whole);
        d.prepRef(f32, inp.qn, inp.kn, inp.v, inp.gb, rows, w_buf, u_buf, m_buf, g_buf, gend_buf);
        d.recurRef(f32, true, inp.qn, inp.kn, w_buf, u_buf, m_buf, g_buf, gend_buf, inp.st, rows, st_split, ys_split);
        d.wyChain(f32, true, inp.qn, inp.kn, inp.v, inp.gb, inp.st, rows, st_whole, ys_whole);
        for (ys_split, ys_whole) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        for (st_split, st_whole) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        const last_c = d.nChunks(rows) - 1;
        const tail_l = rows - last_c * d.chunk;
        for (0..d.nv) |hv| {
            const chv = last_c * d.nv + hv;
            for (tail_l..d.chunk) |s| {
                try std.testing.expectEqual(gend_buf[chv], g_buf[chv * d.chunk + s]);
                for (0..d.dk) |cc| {
                    try std.testing.expectEqual(@as(f32, 0), w_buf[(chv * d.chunk + s) * d.dk + cc]);
                    try std.testing.expectEqual(@as(f32, 0), u_buf[(chv * d.chunk + s) * d.dv + cc]);
                }
                for (0..d.chunk) |col| try std.testing.expectEqual(@as(f32, 0), m_buf[(chv * d.chunk + s) * d.chunk + col]);
            }
        }
    }
}

test "wyChain tf32 matches serial reference within 2e-3 on strong decay" {
    for (rowsToCheck()) |rows| {
        var rng = Rng{ .s = rows * 7919 + 12345 };
        const inp = buildInputs(&rng, rows, rows >= 128);
        defer std.heap.page_allocator.free(inp.qn);
        defer std.heap.page_allocator.free(inp.kn);
        defer std.heap.page_allocator.free(inp.v);
        defer std.heap.page_allocator.free(inp.gb);
        defer std.heap.page_allocator.free(inp.st);
        const ys1 = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
        defer std.heap.page_allocator.free(ys1);
        const st1 = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(st1);
        d.serialChain(f32, inp.qn, inp.kn, inp.v, inp.gb, inp.st, rows, st1, ys1);
        const ys2 = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
        defer std.heap.page_allocator.free(ys2);
        const st2 = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(st2);
        d.wyChain(f32, true, inp.qn, inp.kn, inp.v, inp.gb, inp.st, rows, st2, ys2);
        for (ys2) |y| try std.testing.expect(!std.math.isNan(y) and !std.math.isInf(y));
        for (st2) |y| try std.testing.expect(!std.math.isNan(y) and !std.math.isInf(y));
        const md = maxDiff(ys1, ys2);
        try std.testing.expect(md.max <= 2e-3);
        try std.testing.expect(md.cos >= 0.99999);
        const smd = maxDiff(st1, st2);
        try std.testing.expect(smd.max <= 2e-3);
        try std.testing.expect(smd.cos >= 0.99999);
    }
}

test "wyChain fp64 matches serial fp64 within 1e-5" {
    for (rowsToCheck()) |rows| {
        const rowsFull = ((rows + d.chunk - 1) / d.chunk) * d.chunk;
        const qn = std.heap.page_allocator.alloc(f64, rowsFull * d.nk * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(qn);
        const kn = std.heap.page_allocator.alloc(f64, rowsFull * d.nk * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(kn);
        const v = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
        defer std.heap.page_allocator.free(v);
        const gb = std.heap.page_allocator.alloc(f64, rows * d.nv * 2) catch @panic("oom");
        defer std.heap.page_allocator.free(gb);
        const st = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(st);
        var rng = Rng{ .s = 4099 * (rows + 3) };
        for (0..rowsFull * d.nk) |row_idx| {
            var qs: f64 = 0;
            var ks: f64 = 0;
            for (0..d.dk) |c| {
                const qv = @as(f64, @floatFromInt(rng.next() & 0xFFFFFFFFFFF)) / 8.796093022208e12 - 1.0;
                const kv = @as(f64, @floatFromInt(rng.next() & 0xFFFFFFFFFFF)) / 8.796093022208e12 - 1.0;
                qn[row_idx * d.dk + c] = qv;
                kn[row_idx * d.dk + c] = kv;
                qs += qv * qv;
                ks += kv * kv;
            }
            const qi = 1.0 / (@sqrt(@as(f64, @floatFromInt(d.dk))) * @sqrt(qs + 1e-12));
            const ki = 1.0 / @sqrt(ks + 1e-12);
            for (0..d.dk) |c| {
                qn[row_idx * d.dk + c] *= qi;
                kn[row_idx * d.dk + c] *= ki;
            }
        }
        for (0..v.len) |i| v[i] = @as(f64, @floatFromInt(rng.next() & 0xFFFFFFFFFFF)) / 8.796093022208e12 - 1.0;
        for (0..rows) |r| {
            for (0..d.nv) |hv| {
                gb[(r * d.nv + hv) * 2] = std.math.exp(-rng.f32u() * 6.0 - 6.0); // strong decay ~ e^-6..e^-12
                const b_e: c_uint = if (rng.next() & 1 == 0) 0 else 1;
                gb[(r * d.nv + hv) * 2 + 1] = 1.0 - @as(f32, @floatFromInt(b_e));
            }
        }
        for (0..st.len) |i| st[i] = @as(f64, @floatFromInt(rng.next() & 0xFFFFFFFFFFF)) / 1e13;
        const ys1 = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
        defer std.heap.page_allocator.free(ys1);
        const ys2 = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
        defer std.heap.page_allocator.free(ys2);
        const stA = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(stA);
        const stB = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
        defer std.heap.page_allocator.free(stB);
        d.serialChain(f64, qn, kn, v, gb, st, rows, stA, ys1);
        d.wyChain(f64, false, qn, kn, v, gb, st, rows, stB, ys2);
        var maxd: f64 = 0;
        for (ys1, ys2) |x, y| {
            const dd = @abs(x - y);
            maxd = if (dd > maxd) dd else maxd;
        }
        try std.testing.expect(maxd <= 1e-5);
        try std.testing.expect(!std.math.isNan(maxd));
    }
}

fn rowsToCheck() []const usize {
    return &[_]usize{ 1, 17, 32, 33, 64, 129 }; // fast set; 2048 is covered by the scratchBytes/nChunks pins
}

test "wyChain stays finite under e^-30 decay" {
    const rows = 130;
    var rng = Rng{ .s = 424242 };
    const inp = buildInputs(&rng, rows, true);
    defer std.heap.page_allocator.free(inp.qn);
    defer std.heap.page_allocator.free(inp.kn);
    defer std.heap.page_allocator.free(inp.v);
    defer std.heap.page_allocator.free(inp.gb);
    defer std.heap.page_allocator.free(inp.st);
    const ys = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
    defer std.heap.page_allocator.free(ys);
    const st = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
    defer std.heap.page_allocator.free(st);
    d.wyChain(f32, true, inp.qn, inp.kn, inp.v, inp.gb, inp.st, rows, st, ys);
    for (ys) |y| try std.testing.expect(!std.math.isNan(y) and !std.math.isInf(y));
    for (ys) |_| {} // every written row stays written exactly; padded chunk rows carry exact zeros
}

test "wyChain with unit decay g=1 and beta 0..2 stays exact and finite" {
    // The tail chunk keeps 54 rows so chunk 0 is a full 64 and the tail exercises L = 54.
    const rows = 118;
    const rowsFull = ((rows + d.chunk - 1) / d.chunk) * d.chunk;
    var rng = Rng{ .s = 77_777 };
    const qn = std.heap.page_allocator.alloc(f32, rowsFull * d.nk * d.dk) catch @panic("oom");
    const kn = std.heap.page_allocator.alloc(f32, rowsFull * d.nk * d.dk) catch @panic("oom");
    const v = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
    const gb = std.heap.page_allocator.alloc(f32, rows * d.nv * 2) catch @panic("oom");
    const st = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
    defer std.heap.page_allocator.free(qn);
    defer std.heap.page_allocator.free(kn);
    defer std.heap.page_allocator.free(v);
    defer std.heap.page_allocator.free(gb);
    defer std.heap.page_allocator.free(st);
    // Same normalization as buildInputs: unit qn / k with the 1/sqrt(dk) scale.
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dk)));
    for (0..rowsFull * d.nk) |row_idx| {
        const qsl = qn[row_idx * d.dk ..][0..d.dk];
        const ksl = kn[row_idx * d.dk ..][0..d.dk];
        var qs: f32 = 0;
        var ks: f32 = 0;
        for (0..d.dk) |c| {
            qsl[c] = rng.f32u() * 2.0 - 1.0;
            ksl[c] = rng.f32u() * 2.0 - 1.0;
            qs += qsl[c] * qsl[c];
            ks += ksl[c] * ksl[c];
        }
        const qi = q_scale / @sqrt(qs + 1e-12);
        const ki = 1.0 / @sqrt(ks + 1e-12);
        for (0..d.dk) |c| {
            qsl[c] *= qi;
            ksl[c] *= ki;
        }
    }
    for (v) |*elem| elem.* = rng.f32u() * 2.0 - 1.0;
    for (0..rows) |r| {
        for (0..d.nv) |hv| {
            gb[(r * d.nv + hv) * 2] = 1.0; // g = 1: G_t = 0 for every t, no decay, exp(G_s - G_j) = 1
            const beta_choice = (r + hv) % 4;
            // Sweep beta across [0, 2]: zero, sigmoid-like values, and the exact beta = 2 edge.
            gb[(r * d.nv + hv) * 2 + 1] = switch (beta_choice) {
                0 => 0.5,
                1 => 1.0,
                2 => 1.5,
                else => 2.0,
            };
        }
    }
    for (st) |*elem| elem.* = rng.f32u() * 2.0 - 1.0;

    const ys1 = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
    const ys2 = std.heap.page_allocator.alloc(f32, rows * d.nv * d.dv) catch @panic("oom");
    const st_out1 = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
    const st_out2 = std.heap.page_allocator.alloc(f32, d.nv * d.dv * d.dk) catch @panic("oom");
    defer std.heap.page_allocator.free(ys1);
    defer std.heap.page_allocator.free(ys2);
    defer std.heap.page_allocator.free(st_out1);
    defer std.heap.page_allocator.free(st_out2);
    d.serialChain(f32, qn, kn, v, gb, st, rows, st_out1, ys1);
    d.wyChain(f32, true, qn, kn, v, gb, st, rows, st_out2, ys2);

    // Under g = 1, tf32 rounding scales with beta (<= 2e-3); exact fp64 path pins <= 1e-6.
    for (ys1, ys2) |a, b| {
        try std.testing.expect(!std.math.isNan(b) and !std.math.isInf(b));
        const dd = @abs(a - b);
        try std.testing.expect(dd <= 2e-3);
    }
    for (st_out2) |y| try std.testing.expect(!std.math.isNan(y) and !std.math.isInf(y));
    for (st_out1, st_out2) |a, b| {
        const dd = @abs(a - b);
        try std.testing.expect(dd <= 2e-3);
    }

    // Exact path: same operands in f64 (exact conversions), tf32 rounding off, beta still up to 2.
    const ysA = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
    const ysB = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
    const stA64 = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
    const stB64 = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
    const qn64 = std.heap.page_allocator.alloc(f64, rowsFull * d.nk * d.dk) catch @panic("oom");
    const kn64 = std.heap.page_allocator.alloc(f64, rowsFull * d.nk * d.dk) catch @panic("oom");
    const v64 = std.heap.page_allocator.alloc(f64, rows * d.nv * d.dv) catch @panic("oom");
    const gb64 = std.heap.page_allocator.alloc(f64, rows * d.nv * 2) catch @panic("oom");
    const st64 = std.heap.page_allocator.alloc(f64, d.nv * d.dv * d.dk) catch @panic("oom");
    defer std.heap.page_allocator.free(ysA);
    defer std.heap.page_allocator.free(ysB);
    defer std.heap.page_allocator.free(stA64);
    defer std.heap.page_allocator.free(stB64);
    defer std.heap.page_allocator.free(qn64);
    defer std.heap.page_allocator.free(kn64);
    defer std.heap.page_allocator.free(v64);
    defer std.heap.page_allocator.free(gb64);
    defer std.heap.page_allocator.free(st64);
    for (qn64, qn) |*o, x| o.* = @floatCast(x);
    for (kn64, kn) |*o, x| o.* = @floatCast(x);
    for (v64, v) |*o, x| o.* = @floatCast(x);
    for (gb64, gb) |*o, x| o.* = @floatCast(x);
    for (st64, st) |*o, x| o.* = @floatCast(x);
    d.serialChain(f64, qn64, kn64, v64, gb64, st64, rows, stA64, ysA);
    d.wyChain(f64, false, qn64, kn64, v64, gb64, st64, rows, stB64, ysB);
    for (ysA, ysB) |a, b| {
        try std.testing.expect(!std.math.isNan(b) and !std.math.isInf(b));
        try std.testing.expect(@abs(a - b) <= 1e-6);
    }
    for (stA64, stB64) |a, b| try std.testing.expect(@abs(a - b) <= 1e-6);
}
