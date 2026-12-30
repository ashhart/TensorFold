//! Mixed-rate, mixed-codebook per-expert K=2..5 CUDA decode/split-K and prefill oracle cases under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const Pair = struct { cb: utq.CodebookId, bpw_x2: u8 };

const mixed_pairs = [7]Pair{
    .{ .cb = .gauss128_i8, .bpw_x2 = 3 },
    .{ .cb = .gauss1024_i8, .bpw_x2 = 8 },
    .{ .cb = .gauss512_i8, .bpw_x2 = 9 },
    .{ .cb = .gauss128_i8, .bpw_x2 = 6 },
    .{ .cb = .gauss1024_i8, .bpw_x2 = 10 },
    // Shared pairs at distinct offsets (production shape: many experts per rate/codebook pair).
    .{ .cb = .gauss1024_i8, .bpw_x2 = 8 },
    .{ .cb = .gauss128_i8, .bpw_x2 = 3 },
};

const decode_shapes = [_]c.Shape{
    .{ .rows = 2, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 128, .k = 512 },
    .{ .rows = 5, .n = 128, .k = 512 },
};

const prefill_shapes = [_]c.Shape{
    .{ .rows = 2, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 5, .n = 128, .k = 256 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

pub const Mode = enum { decode, prefill };

/// Float64 CPU-reference contract for ragged per-expert K=2..5 mixed-codebook decode/split-K and TC prefill.
pub const PerExpertCpuRefCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    mode: Mode,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    pair_mask: u32 = 0,
    split_k: u32 = 1,
    slots: u32 = 0,
    n_tiles: u32 = 0,
    want_f64: []f64 = &.{},
    mag_f64: []f64 = &.{},
    words_ptr: u64 = 0,
    scales_ptr: u64 = 0,
    x_ptr: u64 = 0,
    eids_ptr: u64 = 0,
    tiles_ptr: u64 = 0,
    e_rate_cb_ptr: u64 = 0,
    e_word_off_ptr: u64 = 0,
    bad_word_off_ptr: u64 = 0,
    part_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *PerExpertCpuRefCase) void {
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.deinit();
    }

    const vt = g.hooks(PerExpertCpuRefCase);

    pub fn kernel(self: *PerExpertCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depthOf,
                .out = .f32,
                .nan = .propagate,
                .served = if (self.mode == .decode) &decode_shapes else &prefill_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *PerExpertCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 5 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.reset();
        self.shape = shape;

        const k_distinct = shape.rows;
        // Include 1 routed expert sharing a pair at a distinct offset + 1 unrouted expert.
        const num_experts = k_distinct + 2;
        const routed_experts = k_distinct + 1;
        const slots_per_exp: usize = 2;
        const slots = routed_experts * slots_per_exp;
        self.slots = @intCast(slots);
        self.n_tiles = @intCast(routed_experts);
        self.split_k = if (self.mode == .decode)
            (if (shape.k >= 512) 4 else if (shape.k >= 256) 2 else 1)
        else
            1;

        var prng = std.Random.DefaultPrng.init(seed ^ if (self.mode == .decode) @as(u64, 0x555451E1) else 0x555451E2);
        const r = prng.random();

        const n_rt = shape.n / 32;
        const n_cb = shape.k / 8;
        var pairs: [7]Pair = undefined;
        for (0..k_distinct) |e| pairs[e] = mixed_pairs[e];
        pairs[k_distinct] = mixed_pairs[1]; // shared pair at distinct offset
        pairs[k_distinct + 1] = .{ .cb = .gauss128_i8, .bpw_x2 = 5 }; // unrouted distinct pair (zero matching slots)
        var e_word_off: [7]u64 = @splat(0);
        var bad_word_off: [7]u64 = @splat(0);
        var e_rate_cb: [7]u8 = @splat(0);
        var total_words: usize = 0;
        var mask: u32 = 0;
        const stride0: u64 = n_rt * n_cb * utq.format.tileWords(pairs[0].bpw_x2);
        for (0..num_experts) |e| {
            const p = pairs[e];
            e_word_off[e] = total_words;
            bad_word_off[e] = @as(u64, e) * stride0; // planted uniform-stride offset bug
            e_rate_cb[e] = (@as(u8, @backingInt(p.cb)) << 4) | p.bpw_x2;
            const bit = utq.plan.pairBit(p.cb, p.bpw_x2).?;
            mask |= @as(u32, 1) << bit;
            total_words += n_rt * n_cb * utq.format.tileWords(p.bpw_x2);
        }
        self.pair_mask = mask;

        const words = try a.alloc(u32, total_words);
        defer a.free(words);
        const scales = try a.alloc(f32, num_experts * shape.n);
        defer a.free(scales);
        const x = try a.alloc(u16, slots * shape.k);
        defer a.free(x);
        const eids = try a.alloc(u32, slots);
        defer a.free(eids);
        var tiles: [7]uc.ExpertTile = undefined;
        // Interleave expert IDs in decode; reverse tile order in prefill; leave last expert unrouted.
        for (0..routed_experts) |t_i| {
            const e = routed_experts - 1 - t_i;
            tiles[t_i] = .{ .expert = @intCast(e), .m_start = @intCast(t_i * slots_per_exp), .m_cnt = @intCast(slots_per_exp), .pad = 0 };
            for (0..slots_per_exp) |s| {
                const slot = if (self.mode == .decode) (s * routed_experts + t_i) else (t_i * slots_per_exp + s);
                eids[slot] = @intCast(e);
            }
        }

        if (fill == .nonfinite) {
            @memset(words, 0xFFFF_FFFF);
            @memset(scales, 0.05);
            for (0..slots) |row| {
                const dst = x[row * shape.k ..][0..shape.k];
                if (row == 1) {
                    for (dst) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 0.5);
                    dst[0] = 0x7fc1;
                } else if (row == 2) {
                    @memset(dst, 0);
                    dst[0] = 0x7f80;
                } else if (row == 3) {
                    @memset(dst, 0);
                    dst[0] = 0xff80;
                } else {
                    for (dst) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 0.5);
                }
            }
        } else {
            for (words) |*v| v.* = r.int(u32);
            for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
            for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 1.5);
        }

        const w_f64 = try a.alloc(f64, num_experts * shape.n * shape.k);
        defer a.free(w_f64);
        for (0..num_experts) |e| {
            const p = pairs[e];
            const nw = utq.format.tileWords(p.bpw_x2);
            const lut = utq.luts.slice(p.cb);
            const base_w: usize = @intCast(e_word_off[e]);
            for (0..n_rt) |rt| {
                for (0..n_cb) |cb| {
                    const tile = words[base_w + (rt * n_cb + cb) * nw ..][0..nw];
                    for (0..32) |lane| {
                        const row = rt * 32 + lane;
                        const sc: f64 = @floatCast(scales[e * shape.n + row]);
                        const states = utq.format.unpackTileLaneStates(tile, p.bpw_x2, @intCast(lane));
                        for (0..8) |col| {
                            const q: f64 = @floatFromInt(lut[utq.format.hashIndex(states[col], p.cb)]);
                            w_f64[(e * shape.n + row) * shape.k + cb * 8 + col] = (q / 128.0) * sc;
                        }
                    }
                }
            }
        }

        self.want_f64 = try a.alloc(f64, slots * shape.n);
        self.mag_f64 = try a.alloc(f64, slots * shape.n);
        for (0..slots) |slot| {
            const e = eids[slot];
            const x_row = x[slot * shape.k ..][0..shape.k];
            for (0..shape.n) |o| {
                const wr = w_f64[(e * shape.n + o) * shape.k ..][0..shape.k];
                var s: f64 = 0;
                var m: f64 = 0;
                for (x_row, wr) |xb, wv| {
                    const prod = @as(f64, c.fromBf16(xb)) * wv;
                    s += prod;
                    m += @abs(prod);
                }
                self.want_f64[slot * shape.n + o] = s;
                self.mag_f64[slot * shape.n + o] = m;
            }
        }

        self.words_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        self.scales_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.eids_ptr = try self.rig.input(std.mem.sliceAsBytes(eids));
        self.tiles_ptr = try self.rig.input(std.mem.sliceAsBytes(tiles[0..routed_experts]));
        self.e_rate_cb_ptr = try self.rig.input(e_rate_cb[0..num_experts]);
        self.e_word_off_ptr = try self.rig.input(std.mem.sliceAsBytes(e_word_off[0..num_experts]));
        self.bad_word_off_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_word_off[0..num_experts]));
        self.part_ptr = try self.rig.scratch(@max(self.split_k * slots * shape.n * @sizeOf(f32), 64));
        self.out_ptr = try self.rig.output(slots * shape.n * @sizeOf(f32));
        return true;
    }

    pub fn run(self: *PerExpertCpuRefCase) !void {
        const w_off = if (self.control) self.bad_word_off_ptr else self.e_word_off_ptr;
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        const dst = if (self.mode == .decode and self.split_k > 1) self.part_ptr else self.out_ptr;
        var mask = self.pair_mask;
        while (mask != 0) : (mask &= mask - 1) {
            const pair = uc.valid_pairs[@ctz(mask)];
            const lut = self.lut_ptr + pair.cb.offset();
            if (self.mode == .decode) {
                try self.kernels.launchDecodeSk(
                    self.rig.s,
                    pair.cb,
                    pair.bpw_x2,
                    self.words_ptr,
                    self.scales_ptr,
                    self.x_ptr,
                    self.eids_ptr,
                    dst,
                    lut,
                    n,
                    k,
                    self.slots,
                    1,
                    self.split_k,
                    self.e_rate_cb_ptr,
                    w_off,
                );
            } else {
                try self.kernels.launchPrefillBf16(
                    self.rig.s,
                    pair.cb,
                    pair.bpw_x2,
                    self.words_ptr,
                    self.scales_ptr,
                    self.x_ptr,
                    self.tiles_ptr,
                    self.out_ptr,
                    lut,
                    n,
                    k,
                    self.n_tiles,
                    0,
                    0,
                    self.e_rate_cb_ptr,
                    w_off,
                );
            }
        }
        if (self.mode == .decode and self.split_k > 1) {
            var args: cuda.Args = .{};
            inline for (.{ self.part_ptr, self.scales_ptr, self.eids_ptr, self.out_ptr, n, self.slots, @as(u32, 1), self.split_k }) |v| args.add(v);
            try cuda.launch.launch(self.kernels.splitk_reduce, .{ .grid = .{ .x = (n + 255) / 256, .z = self.slots }, .block = .{ .x = 256 } }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *PerExpertCpuRefCase) usize {
        return self.want_f64.len;
    }

    pub fn reference(self: *PerExpertCpuRefCase, want: []f64, mag: []f64) !void {
        @memcpy(want, self.want_f64);
        @memcpy(mag, self.mag_f64);
    }

    pub fn bounds(self: *PerExpertCpuRefCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        // Prefill converts decoded weights to BF16 for Tensor Core MMA; decode stays in FP32.
        const mul: f64 = if (self.mode == .prefill) 0x1p-6 else 0x1p-12;
        const rel: f64 = if (self.mode == .prefill) 0x1p-7 else 0x1p-12;
        for (allow, want, mag) |*l, w, m| {
            l.* = mul * m + rel * @abs(w) + 1e-4;
        }
    }
};
