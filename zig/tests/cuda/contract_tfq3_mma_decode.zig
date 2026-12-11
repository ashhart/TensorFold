//! The TFQ3 MMA MoE contract's weights: the mixed 3/4/5-bit fixture decoded to FP16 exactly as the kernels decode it.
const std = @import("std");
const cuda = @import("cuda");
pub const data = @import("tfq3_test_data.zig");

const fmt = cuda.tfq3_format;
const unique = data.mixed_unique;
const mix: u32 = 0x9E3779B1;

const lut_at = [3]usize{ 64, 1088, 5184 };
const lut_len = [3]u32{ 256, 1024, 1024 };
const c64_at = [3]usize{ 9280, 9792, 10304 };

fn word(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}

fn pair(w: u32) [2]f16 {
    return .{ @bitCast(@as(u16, @truncate(w))), @bitCast(@as(u16, @truncate(w >> 16))) };
}

/// Every (c64 entry, LUT entry) value the 3/4/5-bit decoders form: __hfma2's one fp16 rounding of lut * s + t.
pub const Decoder = struct {
    q: [3][]f16 = .{ &.{}, &.{}, &.{} },

    pub fn init(a: std.mem.Allocator, tables: []const u8) !Decoder {
        var d: Decoder = .{};
        errdefer d.deinit(a);
        for (0..3) |b| {
            const n = lut_len[b];
            d.q[b] = try a.alloc(f16, 64 * n * 2);
            for (0..64) |ci| {
                const s = pair(word(tables, c64_at[b] + ci * 8));
                const t = pair(word(tables, c64_at[b] + ci * 8 + 4));
                for (0..n) |li| {
                    const l = pair(word(tables, lut_at[b] + li * 4));
                    for (0..2) |h| d.q[b][(ci * n + li) * 2 + h] = @floatCast(@as(f128, l[h]) * s[h] + t[h]);
                }
            }
        }
        return d;
    }

    pub fn deinit(d: *Decoder, a: std.mem.Allocator) void {
        for (d.q) |q| a.free(q);
        d.* = .{};
    }

    /// One 16-column step of a lane (rows home.y and home.y + 8, four columns each), as tfq3_q8_{3,4,5}b decode it.
    fn group(d: *const Decoder, bits: u32, st: *u32, sym: [4]u32, q: *[8]f16) void {
        const t = d.q[bits - 3];
        const n = lut_len[bits - 3];
        var ci: u32 = 0;
        for (sym, 0..) |s, p| {
            const h = st.* *% mix;
            if (p % 2 == 0) ci = (h >> 16) & 63;
            const li: u32 = switch (bits) {
                3 => ((s ^ ((h >> 26) & 63)) << 2) | ((h >> 24) & 3),
                4 => ((s ^ ((h >> 24) & 255)) << 2) | ((h >> 22) & 3),
                else => (s ^ (h >> 22)) & 1023,
            };
            const at = (ci * n + li) * 2;
            q[2 * p] = t[at];
            q[2 * p + 1] = t[at + 1];
            st.* = (st.* << @intCast(bits * 2)) | s;
        }
    }

    /// The r x k matrix of `bits` at word `off`, row-major: 16-row strips, each lane its fragment home's places.
    pub fn matrix(d: *const Decoder, words: []const u32, off: u64, bits: u32, r: usize, k: usize, out: []f16) void {
        const n_bc = k / 128;
        const wpb: usize = bits * 2;
        for (0..r / 16) |strip| for (0..32) |li| {
            const lane: u32 = @intCast(li);
            const base: usize = @as(usize, @intCast(off)) + strip * n_bc * wpb * 32;
            var st: u32 = 0x13579BDF ^ (lane *% mix);
            const hx: usize = ((lane & 1) + ((lane >> 3) & 1) * 2) * 4;
            const hy: usize = ((lane >> 1) & 3) + ((lane >> 4) & 1) * 4;
            for (0..n_bc) |bc| for (0..2) |h| {
                var syms: [4][4]u32 = undefined;
                switch (bits) {
                    4 => for (&syms, 0..) |*s, j| {
                        const wc = words[base + ((bc * 2 + h) * 32 + li) * 4 + j];
                        s.* = .{ wc >> 24, (wc >> 16) & 255, (wc >> 8) & 255, wc & 255 };
                    },
                    3 => {
                        const blk = base + (bc * 6 + h * 3) * 32 + li;
                        const a0 = words[blk];
                        const a1 = words[blk + 32];
                        const a2 = words[blk + 64];
                        const m24 = [4]u32{ a0 >> 8, ((a0 << 16) | (a1 >> 16)) & 0xFFFFFF, ((a1 << 8) | (a2 >> 24)) & 0xFFFFFF, a2 & 0xFFFFFF };
                        for (&syms, m24) |*s, v| s.* = .{ (v >> 18) & 63, (v >> 12) & 63, (v >> 6) & 63, v & 63 };
                    },
                    else => {
                        const blk = base + (bc * 10 + h * 5) * 32 + li;
                        var w: [5]u32 = undefined;
                        for (&w, 0..) |*x, i| x.* = words[blk + 32 * i];
                        const hi = [4]u32{ w[0] >> 24, (w[1] >> 16) & 255, (w[2] >> 8) & 255, w[3] & 255 };
                        const lo = [4]u32{ (w[0] << 8) | (w[1] >> 24), (w[1] << 16) | (w[2] >> 16), (w[2] << 24) | (w[3] >> 8), w[4] };
                        for (&syms, hi, lo) |*s, x, y| s.* = .{ (x << 2) | (y >> 30), (y >> 20) & 1023, (y >> 10) & 1023, y & 1023 };
                    },
                }
                for (syms, 0..) |s, j| {
                    var q: [8]f16 = undefined;
                    d.group(bits, &st, s, &q);
                    const col = bc * 128 + h * 64 + j * 16 + hx;
                    const row = strip * 16 + hy;
                    @memcpy(out[row * k + col ..][0..4], q[0..4]);
                    @memcpy(out[(row + 8) * k + col ..][0..4], q[4..8]);
                }
            };
        };
    }
};

/// The mixed fixture at one dims x inter and its decoded matrices (gate, up, down a weight set), decoded on first use.
pub const Weights = struct {
    a: std.mem.Allocator,
    tables: [fmt.tables_file_bytes]u8,
    dec: Decoder,
    dims: u32 = 0,
    inter: u32 = 0,
    mixed: ?data.Mixed = null,
    mats: [unique][3]?[]f16 = @splat(@splat(null)),

    pub fn init(a: std.mem.Allocator) !Weights {
        const tables = data.tables();
        try fmt.validateTables(&tables);
        return .{ .a = a, .tables = tables, .dec = try Decoder.init(a, &tables) };
    }

    pub fn deinit(w: *Weights) void {
        w.drop();
        w.dec.deinit(w.a);
    }

    fn drop(w: *Weights) void {
        for (&w.mats) |*set| for (set) |*m| if (m.*) |x| {
            w.a.free(x);
            m.* = null;
        };
        if (w.mixed) |m| m.deinit(w.a);
        w.mixed = null;
    }

    pub fn ensure(w: *Weights, dims: u32, inter: u32) !void {
        if (w.mixed != null and w.dims == dims and w.inter == inter) return;
        w.drop();
        w.mixed = try data.Mixed.init(w.a, dims, inter);
        w.dims = dims;
        w.inter = inter;
    }

    /// Weight set u's gate (0), up (1) or down (2) matrix.
    pub fn mat(w: *Weights, u: usize, which: usize) ![]const f16 {
        if (w.mats[u][which]) |m| return m;
        const mx = &w.mixed.?;
        const r: usize = if (which < 2) w.inter else w.dims;
        const k: usize = if (which < 2) w.dims else w.inter;
        const out = try w.a.alloc(f16, r * k);
        const e = mx.metas[u];
        w.dec.matrix(mx.words, ([3]u64{ e.gate_word_off, e.up_word_off, e.down_word_off })[which], e.b_bits, r, k, out);
        w.mats[u][which] = out;
        return out;
    }

    pub fn scale(w: *const Weights, u: usize, which: usize, at: usize) f64 {
        const e = w.mixed.?.metas[u];
        const off = ([3]u32{ e.gate_sc_off, e.up_sc_off, e.down_sc_off })[which];
        return @as(f16, @bitCast(w.mixed.?.scales[off + at]));
    }
};
