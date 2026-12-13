//! Opt-in NVFP4 x NVFP4 routed-expert prompt tiles on sm_120a FP4 mma (m16n8k64, kind::mxf4nvf4).
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const completion = @import("completion.zig");
const experts = @import("experts.zig");
const grouped = @import("grouped.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;
const Plan = grouped.Plan;

pub const symbols = struct {
    pub const quant: [:0]const u8 = "tf_nvfp4_quant_act_b16";
    pub const swiglu: [:0]const u8 = "tf_nvfp4_w4a4_swiglu_sm120";
    pub const down_f32: [:0]const u8 = "tf_nvfp4_w4a4_down_f32_sm120";
};

pub const env_prefill: [:0]const u8 = "TF_FLASHNEXT_W4A4_PREFILL";
pub const env_up_only: [:0]const u8 = "TF_FLASHNEXT_W4A4_UP_ONLY";

/// Strict reader for TF_FLASHNEXT_W4A4_PREFILL (default off, refuses blank and invalid text).
pub fn prefillEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_W4A4_PREFILL", false);
}

/// Strict reader for TF_FLASHNEXT_W4A4_UP_ONLY (default off, refuses blank and invalid text).
pub fn upOnlyEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_W4A4_UP_ONLY", false);
}

/// The first SM number with the instruction (sm_120a and sm_121a).
pub const min_capability = 120;
/// Active rows from which the tiles beat the FACT tiles' weight reads.
pub const min_rows = 32;
/// A CTA's rows a pass and its column blocks of 32 (gate and up together under SwiGLU).
pub const tile_rows = 128;
pub const col_blocks = 2;
pub const threads = 256;
pub const quant_rows_per_block = 8;

pub const W4a4 = struct {
    mod: Module,
    quant: Function,
    fns: [2]Function, // SwiGLU gate-up, fp32 down
    codes: ?memory.DeviceBuffer = null, // the quantized rows, grown to the largest pass
    scales: ?memory.DeviceBuffer = null,
    inv_g: ?memory.DeviceBuffer = null,

    pub fn load(d: *const Driver) !W4a4 {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_experts_w4a4_sm120);
        errdefer mod.unload();
        return .{ .mod = mod, .quant = try mod.function(symbols.quant), .fns = .{ try mod.function(symbols.swiglu), try mod.function(symbols.down_f32) } };
    }

    pub fn unload(w: *W4a4) void {
        inline for (.{ &w.codes, &w.scales, &w.inv_g }) |b| if (b.*) |*buf| buf.free();
        w.mod.unload();
    }

    /// True when a SwiGLU or fp32-down layer on 64-input steps has enough rows for W4A4 tiles.
    pub fn takes(w: *const W4a4, capability: u32, epi: Epi, l: Layer, rows: usize) bool {
        _ = w;
        if (capability < min_capability or rows < min_rows) return false;
        if (epi == .down_bf16 or l.relu2) return false;
        const k = if (epi == .up) l.dims else l.width;
        const n = if (epi == .up) l.width else l.dims;
        return k % 64 == 0 and n % 32 == 0 and n != 0 and k != 0;
    }

    /// Row-major scratch for `rows` rows of `k` inputs; a larger pass waits for the stream, then replaces it.
    fn scratch(w: *const W4a4, s: Stream, rows: usize, k: usize) !struct { codes: u64, scales: u64, inv_g: u64 } {
        const me: *W4a4 = @constCast(w); // grown only here, between passes the stream has finished with
        const need = [3]usize{ rows * (k / 2), rows * (k / 16), rows * 4 };
        const bufs = [3]*?memory.DeviceBuffer{ &me.codes, &me.scales, &me.inv_g };
        for (bufs, need) |slot, n| {
            if (slot.*) |b| if (b.len >= n) continue;
            if (slot.*) |*b| {
                completion.drain(s.d, s, "a W4A4 scratch's pass did not drain");
                b.free();
                slot.* = null;
            }
            slot.* = try memory.DeviceBuffer.alloc(s.d, n);
        }
        return .{ .codes = me.codes.?.ptr, .scales = me.scales.?.ptr, .inv_g = me.inv_g.?.ptr };
    }

    /// Launch W4A4 SwiGLU (up) or fp32-down on `rows` rows (tokens for up, routed pairs for down).
    pub fn run(w: *const W4a4, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, rows: usize) !void {
        if (epi == .down_bf16 or l.relu2) return error.EpilogueNotBuilt;
        const gate = epi == .up;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        if (n == 0 or n % 32 != 0 or k == 0 or k % 64 != 0 or in.stride < k or in.stride % 8 != 0 or rows == 0) return error.BadExpertShape;
        if (items < 1) return;
        const sc = try w.scratch(s, rows, k);
        var q: launch_.Args = .{};
        q.add(in.x);
        q.add(@as(i32, @intCast(in.stride)));
        q.add(@as(i32, @intCast(rows)));
        q.add(@as(i32, @intCast(k)));
        q.add(sc.codes);
        q.add(sc.scales);
        q.add(sc.inv_g);
        try launch_.launch(w.quant, .{ .grid = .{ .x = @intCast((rows + quant_rows_per_block - 1) / quant_rows_per_block), .y = 1, .z = 1 }, .block = .{ .x = quant_rows_per_block * 32, .y = 1, .z = 1 } }, s, &q);
        const nb = n / 32;
        var a: launch_.Args = .{};
        a.add(sc.codes);
        a.add(sc.scales);
        a.add(sc.inv_g);
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(k / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        const groups = (nb + col_blocks - 1) / col_blocks;
        try launch_.launch(w.fns[if (gate) 0 else 1], .{ .grid = .{ .x = @intCast(items * groups), .y = 1, .z = 1 }, .block = .{ .x = threads, .y = 1, .z = 1 } }, s, &a);
    }
};

/// The kernel's arithmetic on the host: quantizer, fragments as the lanes build them, the mma's layout.
pub const reference = struct {
    /// e4m3 (finite codes 0 .. 0x7E, positive) value.
    pub fn e4m3(code: u8) f32 {
        const c: u32 = code & 0x7F;
        const ex = c >> 3;
        const man: f32 = @floatFromInt(c & 7);
        const v: f32 = if (ex == 0) man / 8.0 * 0x1p-6 else (1.0 + man / 8.0) * std.math.pow(f32, 2.0, @as(f32, @floatFromInt(@as(i32, @intCast(ex)) - 7)));
        return if (c == 0x7F) std.math.nan(f32) else v;
    }

    /// __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3) for v >= 0: nearest finite code, ties to the even code.
    pub fn e4m3Encode(v: f32) u8 {
        if (std.math.isNan(v)) return 0x7F;
        var best: u8 = 0;
        var err: f64 = std.math.inf(f64);
        for (0..0x7F) |c| {
            const d = @abs(@as(f64, e4m3(@intCast(c))) - @as(f64, v));
            if (d < err or (d == err and c & 1 == 0)) {
                err = d;
                best = @intCast(c);
            }
        }
        return best;
    }

    /// nvfp4q::e2m1: |v| to the nearest e2m1 magnitude code (ties to the even code), saturating, with v's sign.
    pub fn e2m1(v: f32) u32 {
        const a = @abs(v);
        const c: u32 = if (a <= 0.25) 0 else if (a < 0.75) 1 else if (a <= 1.25) 2 else if (a < 1.75) 3 else if (a <= 2.5) 4 else if (a < 3.5) 5 else if (a <= 5.0) 6 else 7;
        return if (v < 0.0 and c != 0) (c | 8) else c;
    }

    pub fn e2m1Value(code: u32) f32 {
        const mag = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
        const m = mag[code & 7];
        return if (code & 8 != 0) -m else m;
    }

    /// Block positions of a word's nibbles 0..7: lane tl = 0 reads {0,2,1,3,8,10,9,11}, tl = 1 {4,6,5,7,12,14,13,15}.
    pub const order = [8]usize{ 0, 2, 1, 3, 8, 10, 9, 11 };

    /// bf16 rounding of a float, back as f32.
    pub fn bf16(v: f32) f32 {
        const bits: u32 = @bitCast(v);
        const rounded = bits +% 0x7FFF +% ((bits >> 16) & 1);
        return @bitCast(rounded & 0xFFFF0000);
    }

    /// Host reference for tf_nvfp4_quant_act_b16 in input order; returns 1 / g.
    pub fn quantPlain(x: []const f32, codes: []u32, scales: []u8) f32 {
        var amax: f32 = 0;
        for (x) |v| amax = @max(amax, @abs(v));
        var g: f32 = 1.0;
        if (amax > 0 and amax <= 3.0e38) {
            const c = 2688.0 / amax;
            if (c <= 3.0e38) g = c;
        }
        for (0..x.len / 16) |b| {
            const blk = x[b * 16 ..][0..16];
            var bm: f32 = 0;
            for (blk) |v| bm = @max(bm, @abs(v));
            const sf8 = e4m3Encode(g * (bm * (1.0 / 6.0)));
            const sf = e4m3(sf8);
            const mul: f32 = if (sf != 0) g / sf else 0;
            for (blk, codes[b * 16 ..][0..16]) |v, *o| o.* = e2m1(v * mul);
            scales[b] = sf8;
        }
        return 1.0 / g;
    }

    /// Quantize one row in kernel fragment order (`codes` [k/2], `scales` [k/16]); returns 1 / g.
    pub fn quantRow(x: []const f32, codes: []u8, scales: []u8, scratch: []u32) f32 {
        const inv = quantPlain(x, scratch[0..x.len], scales);
        for (0..x.len / 16) |b| {
            const c = scratch[b * 16 ..][0..16];
            for (0..2) |tl| {
                var w: u32 = 0;
                for (order, 0..) |p, i| w |= c[p + 4 * tl] << @intCast(4 * i);
                std.mem.writeInt(u32, codes[b * 8 + 4 * tl ..][0..4], w, .little);
            }
        }
        return inv;
    }

    /// CUDA __byte_perm(x, y, sel).
    pub fn bytePerm(x: u32, y: u32, sel: u32) u32 {
        const src: u64 = (@as(u64, y) << 32) | x;
        var r: u32 = 0;
        for (0..4) |i| {
            const idx: u6 = @intCast((sel >> @intCast(4 * i)) & 7);
            const byte: u32 = @truncate((src >> (8 * idx)) & 0xFF);
            r |= byte << @intCast(8 * i);
        }
        return r;
    }

    /// clean_scales: sign bits cleared, the NaN byte 0x7F read as the largest finite 0x7E.
    pub fn cleanScales(v: u32) u32 {
        var r: u32 = 0;
        for (0..4) |i| {
            var b = (v >> @intCast(8 * i)) & 0x7F;
            if (b == 0x7F) b = 0x7E;
            r |= b << @intCast(8 * i);
        }
        return r;
    }

    /// Per-lane B registers and scales for one k64 step from two packed k32 blocks.
    pub const BFrag = struct { b: [32][4][2]u32, sb: [32][4]u32 };

    pub fn bFragments(blocks: [2][]const u32) BFrag {
        var f: BFrag = undefined;
        for (0..32) |lane| {
            const gq = lane >> 2;
            const t = lane & 3;
            const sel: u32 = if (t & 2 != 0) 0x3175 else 0x6420;
            for (0..4) |j| for (0..2) |r| {
                const w = blocks[r][lane * 4 + j];
                const peer = blocks[r][(lane ^ 2) * 4 + j];
                f.b[lane][j][r] = bytePerm(w, peer, sel);
            };
            for (0..4) |j| {
                const bp: usize = (j & 1) * 2 + (gq & 1);
                var half: [2]u32 = undefined;
                for (0..2) |r| {
                    const sc = std.mem.sliceAsBytes(blocks[r][128..]);
                    const quad = sc[(gq >> 1) * 16 ..][0..16];
                    // word (j >> 1) is block h = 0, word 2 + (j >> 1) is h = 1: byte bp of each
                    const h0 = quad[4 * (j >> 1) + bp];
                    const h1 = quad[4 * (2 + (j >> 1)) + bp];
                    half[r] = @as(u32, h0) | (@as(u32, h1) << 8);
                }
                f.sb[lane][j] = cleanScales(half[0] | (half[1] << 16));
            }
        }
        return f;
    }

    /// m16n8k64 e2m1 x e2m1 with ue4m3 scales a 16 (scale_vec::4X, selectors 0), fragments as PTX lays them out.
    pub fn mma(d: *[32][4]f32, a: [32][4]u32, sa: [32]u32, b: [32][2]u32, sb: [32]u32) void {
        var am: [16][64]f32 = undefined;
        var bm: [64][8]f32 = undefined;
        for (0..32) |lane| {
            const g = lane >> 2;
            const t = lane & 3;
            for (0..8) |i| {
                const sh: u5 = @intCast(4 * i);
                am[g][8 * t + i] = e2m1Value((a[lane][0] >> sh) & 0xF);
                am[g + 8][8 * t + i] = e2m1Value((a[lane][1] >> sh) & 0xF);
                am[g][32 + 8 * t + i] = e2m1Value((a[lane][2] >> sh) & 0xF);
                am[g + 8][32 + 8 * t + i] = e2m1Value((a[lane][3] >> sh) & 0xF);
                bm[8 * t + i][g] = e2m1Value((b[lane][0] >> sh) & 0xF);
                bm[32 + 8 * t + i][g] = e2m1Value((b[lane][1] >> sh) & 0xF);
            }
        }
        for (0..32) |lane| {
            const g = lane >> 2;
            const t = lane & 3;
            for (0..4) |q| {
                const row = g + 8 * (q >> 1);
                const col = 2 * t + (q & 1);
                const sa_lane = g * 4 + (q >> 1); // lane (g, 0) holds row g's scales, lane (g, 1) row g + 8's
                const sb_lane = col * 4; // lane (col, 0)
                var sum: f32 = 0;
                for (0..4) |kb| {
                    const sh: u5 = @intCast(8 * kb);
                    const fa = e4m3(@truncate(sa[sa_lane] >> sh));
                    const fb = e4m3(@truncate(sb[sb_lane] >> sh));
                    var dot: f32 = 0;
                    for (0..16) |kk| dot += am[row][16 * kb + kk] * bm[16 * kb + kk][col];
                    sum += dot * fa * fb;
                }
                d[lane][q] += sum;
            }
        }
    }

    /// Host tile dot for one 16x32 tile before global scales (`xc` [rows, k/2], `xs` [rows, k/16]).
    pub fn tileDot(out: *[16][32]f32, xc: []const u8, xs: []const u8, rows: usize, k: usize, packed_blocks: []const u32) void {
        out.* = std.mem.zeroes([16][32]f32);
        var acc: [4][32][4]f32 = std.mem.zeroes([4][32][4]f32);
        for (0..k / 64) |ks| {
            var a: [32][4]u32 = undefined;
            var sa: [32]u32 = undefined;
            for (0..32) |lane| {
                const g = lane >> 2;
                const t = lane & 3;
                const row0 = g;
                const row1 = g + 8;
                const word = struct {
                    fn at(c: []const u8, row: usize, rows_: usize, kk: usize, off: usize) u32 {
                        if (row >= rows_) return 0;
                        return std.mem.readInt(u32, c[row * (kk / 2) + off ..][0..4], .little);
                    }
                };
                a[lane][0] = word.at(xc, row0, rows, k, ks * 32 + 4 * t);
                a[lane][1] = word.at(xc, row1, rows, k, ks * 32 + 4 * t);
                a[lane][2] = word.at(xc, row0, rows, k, ks * 32 + 16 + 4 * t);
                a[lane][3] = word.at(xc, row1, rows, k, ks * 32 + 16 + 4 * t);
                const srow = g + 8 * (t & 1);
                sa[lane] = if (srow < rows) std.mem.readInt(u32, xs[srow * (k / 16) + ks * 4 ..][0..4], .little) else 0;
            }
            const f = bFragments(.{ packed_blocks[(2 * ks) * 144 ..][0..144], packed_blocks[(2 * ks + 1) * 144 ..][0..144] });
            for (0..4) |j| {
                var b: [32][2]u32 = undefined;
                var sb: [32]u32 = undefined;
                for (0..32) |lane| {
                    b[lane] = f.b[lane][j];
                    sb[lane] = f.sb[lane][j];
                }
                mma(&acc[j], a, sa, b, sb);
            }
        }
        for (0..4) |j| for (0..32) |lane| for (0..4) |q| {
            const g = lane >> 2;
            const t = lane & 3;
            out[g + 8 * (q >> 1)][8 * j + 2 * t + (q & 1)] = acc[j][lane][q];
        };
    }
};

test {
    _ = @import("nvfp4_w4a4_test.zig");
}
