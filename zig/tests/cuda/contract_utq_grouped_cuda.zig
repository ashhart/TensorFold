//! Grouped multi-row mixed-rate UTQ MoE decode contract verified byte-for-byte against utq_mixed_lookup_64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const pe = @import("contract_utq_per_expert_cuda.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);
const depthOf = pe.depthOf;
const lookup_rates = pe.lookup_rates;

const grouped_shapes = blk: {
    var shapes: [8]c.Shape = undefined;
    for ([_]usize{ 16, 32, 64, 128 }, 0..) |slots, i| {
        shapes[2 * i] = .{ .rows = slots, .n = 512, .k = 2048 };
        shapes[2 * i + 1] = .{ .rows = slots, .n = 2048, .k = 512 };
    }
    break :blk shapes;
};

/// Grouped mixed-rate decode (utq_mixed_grouped_64) verified 0-ULP byte-for-byte against utq_mixed_lookup_64.
pub const MixedGroupedCase = struct {
    rig: rig_.Rig,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    control: bool,
    weights: [lookup_rates.len]uc.MoeWeight = undefined,
    bad_offsets: [lookup_rates.len]u64 = undefined,
    slots: u32 = 0,
    split: u32 = 0,
    n_tiles: u32 = 0,
    x_grouped: u64 = 0,
    x_flat: u64 = 0,
    tiles_ptr: u64 = 0,
    src_tok_ptr: u64 = 0,
    ids_flat: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    stride: usize = 0,

    const vt = g.hooks(MixedGroupedCase);

    pub fn kernel(self: *MixedGroupedCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: utq_mixed_grouped_64 uniform stride" else "utq utq_mixed_grouped_64",
                .accum = .none,
                .depth = depthOf,
                .out = .raw,
                .nan = .{ .stated = "every grouped split plane matches utq_mixed_lookup_64 byte for byte" },
                .replaces = "utq_mixed_lookup_64",
                .served = &grouped_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *MixedGroupedCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x47525034);
        const r = prng.random();
        self.slots = @intCast(shape.rows);
        self.split = if (shape.n == 512) 8 else 1;
        const routed: usize = 8;
        const rows_per_e = shape.rows / routed;
        const tiles_per_e = (shape.n / 32) * (shape.k / 8);
        const words = try a.alloc(u32, routed * tiles_per_e * utq.format.tileWords(10));
        defer a.free(words);
        r.bytes(std.mem.sliceAsBytes(words));
        const words_ptr = try self.rig.input(std.mem.sliceAsBytes(words));
        const scales = try a.alloc(f32, 256 * shape.n);
        defer a.free(scales);
        for (scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const scales_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));

        const use_gather = shape.n == 512;
        const n_toks = if (use_gather) @max(rows_per_e, 1) else shape.rows;
        const x_src = try a.alloc(u16, n_toks * shape.k);
        defer a.free(x_src);
        for (x_src) |*v| v.* = c.toBf16(r.float(f32) - 0.5);
        if (fill == .nonfinite) {
            x_src[0] = 0x7fc1;
            if (n_toks > 1) x_src[shape.k] = 0x7f80;
            if (n_toks > 2) x_src[2 * shape.k] = 0xff80;
        }
        self.x_grouped = try self.rig.input(std.mem.sliceAsBytes(x_src));

        var tiles_arr: [16]uc.ExpertTile = @splat(.{ .expert = 0, .m_start = 0, .m_cnt = 0, .pad = 0 });
        var ids_arr: [128]u32 = undefined;
        var src_arr: [128]u32 = undefined;
        const x_flat_host = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x_flat_host);
        for (0..routed) |e| {
            const off = e * rows_per_e;
            tiles_arr[e] = .{ .expert = @intCast(e), .m_start = @intCast(off), .m_cnt = @intCast(rows_per_e), .pad = 0 };
            for (0..rows_per_e) |j| {
                const slot = off + j;
                ids_arr[slot] = @intCast(e);
                const tok: usize = if (use_gather) ((j + e) % n_toks) else slot;
                src_arr[slot] = @intCast(tok);
                @memcpy(x_flat_host[slot * shape.k ..][0..shape.k], x_src[tok * shape.k ..][0..shape.k]);
            }
        }
        // Include empty tail tiles to verify early-exit guard.
        self.n_tiles = 12;
        self.tiles_ptr = try self.rig.input(std.mem.sliceAsBytes(tiles_arr[0..self.n_tiles]));
        self.src_tok_ptr = if (use_gather) try self.rig.input(std.mem.sliceAsBytes(src_arr[0..shape.rows])) else 0;
        self.ids_flat = try self.rig.input(std.mem.sliceAsBytes(ids_arr[0..shape.rows]));
        self.x_flat = try self.rig.input(std.mem.sliceAsBytes(x_flat_host));

        for (lookup_rates, &self.weights, &self.bad_offsets) |rates, *w, *bad_ptr| {
            var codes: [256]u8 = @splat(rates[0]);
            var offsets: [256]u64 = @splat(0);
            var wrong: [256]u64 = @splat(0);
            var mask: u32 = 0;
            var cursor: usize = 0;
            for (0..routed) |e| {
                const rate = rates[e % rates.len];
                const cb: utq.CodebookId = if (rate < 8) .gauss128_i8 else .gauss1024_i8;
                mask |= @as(u32, 1) << utq.plan.pairBit(cb, rate).?;
                codes[e] = (@as(u8, @backingInt(cb)) << 4) | rate;
                offsets[e] = cursor;
                wrong[e] = e * tiles_per_e * utq.format.tileWords(rates[0]);
                cursor += tiles_per_e * utq.format.tileWords(rate);
            }
            bad_ptr.* = try self.rig.input(std.mem.sliceAsBytes(&wrong));
            w.* = .{
                .words = words_ptr,
                .scales = scales_ptr,
                .signs = 0,
                .lut_i8 = self.lut_ptr + (if (rates[0] < 8) utq.CodebookId.gauss128_i8.offset() else utq.CodebookId.gauss1024_i8.offset()),
                .n = @intCast(shape.n),
                .k = @intCast(shape.k),
                .eff_n = @intCast(shape.n),
                .eff_k = @intCast(shape.k),
                .bpw_x2 = rates[0],
                .codebook = if (rates[0] < 8) .gauss128_i8 else .gauss1024_i8,
                .num_experts = 256,
                .signs_shared = true,
                .e_rate_cb = try self.rig.input(&codes),
                .e_word_off = try self.rig.input(std.mem.sliceAsBytes(&offsets)),
                .pair_mask = mask,
            };
        }
        self.stride = shape.rows * shape.n * self.split * @sizeOf(f32);
        self.out = try self.rig.output(self.count());
        self.base = try self.rig.scratch(self.count());
        return true;
    }

    pub fn run(self: *MixedGroupedCase) !void {
        for (self.weights, self.bad_offsets, 0..) |weight, wrong, i| {
            var w = weight;
            if (self.control) w.e_word_off = wrong;
            const dst = self.out + i * self.stride;
            if (!try self.kernels.tryMixedGrouped(self.rig.s, w, self.x_grouped, self.tiles_ptr, self.n_tiles, self.src_tok_ptr, dst, self.slots, self.split))
                return error.AcceleratorNotUsed;
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *MixedGroupedCase) ![]const u8 {
        for (self.weights, 0..) |w, i| {
            const dst = self.base + i * self.stride;
            if (!try self.kernels.tryMixedLookup(self.rig.s, w, self.x_flat, self.ids_flat, dst, self.slots, self.split))
                return error.AcceleratorNotUsed;
        }
        return self.rig.bytes(self.base, self.count());
    }

    pub fn check(self: *MixedGroupedCase, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, try self.rig.outputBytes(), try self.replaced())) return "grouped mixed decode changed a split plane";
        return null;
    }

    pub fn count(self: *const MixedGroupedCase) usize {
        return self.stride * lookup_rates.len;
    }

    pub fn reference(_: *MixedGroupedCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};
