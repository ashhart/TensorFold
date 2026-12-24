//! NemoChonk CUDA TP=2 contract fixtures (pack/unpack): nc_pack_bf16_f32 and nc_unpack_reduce_bf16_f32.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");
const ops = @import("contract_nemochonk_tp_ops.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Function = cuda.Function;
const launch3d = ops.launch3d;
const sameBits = ops.sameBits;
const read = ops.read;
const toBf = ops.toBf;

const paired_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 3072, .k = 512 },
    .{ .rows = 1, .n = 3072, .k = 512 },
    .{ .rows = 17, .n = 3072, .k = 512 },
    .{ .rows = 4, .n = 5632, .k = 512 },
};

/// Paired BF16+FP32 byte pack for fused single-op RoCE allGather (`nc_pack_bf16_f32`).
pub const PackBf16F32 = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    av: []u16 = &.{},
    bv: []f32 = &.{},
    dev: [2]u64 = @splat(0),
    out: u64 = 0,

    pub fn spec(self: *const PackBf16F32) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_pack_bf16_f32 zeroes first FP32 word"
        else
            "cuda nemochonk_tp nc_pack_bf16_f32 (fused BF16 + FP32 RoCE pack)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "exact byte copy of BF16 and FP32 payloads including NaN and Inf" },
            .tiles = .{ .{}, .{ .size = 512, .step = 2, .min = 2 }, .{ .size = 256, .step = 1, .min = 1 } },
            .served = &paired_shapes,
        };
    }

    pub fn control(self: *const PackBf16F32) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *PackBf16F32, a: std.mem.Allocator) void {
        a.free(self.av);
        a.free(self.bv);
        self.av = &.{};
        self.bv = &.{};
    }

    pub fn prepare(self: *PackBf16F32, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        const na = shape.rows * shape.n;
        const nb = shape.rows * shape.k;
        if (shape.rows == 0 or (na & 1) != 0 or ((na >> 1) + nb) == 0) return false;
        self.free(a);
        self.shape = shape;
        self.av = try ref.bfs(a, rng, na, -8, 8);
        self.bv = try ref.f32s(a, rng, nb, -64, 64);
        if (fill == .nonfinite) {
            for ([_]f32{ ref.nan, ref.inf, -ref.inf }, 0..) |v, i| {
                if (i < na) self.av[i] = c.toBf16(v);
                if (i < nb) self.bv[i] = v;
            }
        }
        self.dev = .{ try ref.input(rig, self.av), try ref.input(rig, self.bv) };
        self.out = try rig.output(na * 2 + nb * 4);
        return true;
    }

    pub fn run(self: *PackBf16F32, rig: *rig_.Rig) !void {
        const na: u32 = @intCast(self.shape.rows * self.shape.n);
        const nb: u32 = @intCast(self.shape.rows * self.shape.k);
        const total = (na >> 1) + nb;
        try launch3d(self.f, rig.s, (total + 255) / 256, 1, 1, 256, .{ self.out, self.dev[0], na, self.dev[1], nb });
    }

    pub fn count(self: *const PackBf16F32) usize {
        return self.shape.rows * self.shape.n * 2 + self.shape.rows * self.shape.k * 4;
    }

    pub fn check(self: *const PackBf16F32, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const a_bytes = std.mem.sliceAsBytes(self.av);
        const b_bytes = std.mem.sliceAsBytes(self.bv);
        if (!std.mem.eql(u8, got[0..a_bytes.len], a_bytes)) {
            const at = std.mem.indexOfDiff(u8, got[0..a_bytes.len], a_bytes).?;
            return try std.fmt.bufPrint(msg, "BF16 pack byte {d} differs", .{at});
        }
        if (!std.mem.eql(u8, got[a_bytes.len..][0..b_bytes.len], b_bytes)) {
            const at = std.mem.indexOfDiff(u8, got[a_bytes.len..][0..b_bytes.len], b_bytes).?;
            return try std.fmt.bufPrint(msg, "FP32 pack byte {d} differs", .{at});
        }
        return null;
    }
};

/// Fused unpack + rank-order reduction of packed BF16+FP32 buffers (`nc_unpack_reduce_bf16_f32`).
pub const UnpackReduceBf16F32 = struct {
    f: Function,
    ctl: bool = false,
    shape: c.Shape = undefined,
    packed_in: []u32 = &.{},
    dev: u64 = 0,
    out: [2]u64 = @splat(0),

    const world: u32 = 2;

    pub fn spec(self: *const UnpackReduceBf16F32) c.Spec {
        const name = if (self.ctl)
            "control: cuda nemochonk_tp nc_unpack_reduce_bf16_f32 rounds FP32 rank 1 to BF16"
        else
            "cuda nemochonk_tp nc_unpack_reduce_bf16_f32 (fused RoCE unpack + reduction)";
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "rank-order FP32 sums for BF16 and FP32 streams, NaN/Inf propagated" },
            .tiles = .{ .{}, .{ .size = 512, .step = 2, .min = 2 }, .{ .size = 256, .step = 1, .min = 1 } },
            .served = &paired_shapes,
        };
    }

    pub fn control(self: *const UnpackReduceBf16F32) ?g.Gate {
        return if (self.ctl) .shapes else null;
    }

    pub fn free(self: *UnpackReduceBf16F32, a: std.mem.Allocator) void {
        a.free(self.packed_in);
        self.packed_in = &.{};
    }

    pub fn prepare(self: *UnpackReduceBf16F32, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        const na = shape.rows * shape.n;
        const nb = shape.rows * shape.k;
        const a_u32 = na >> 1;
        const stride = a_u32 + nb;
        if (shape.rows == 0 or (na & 1) != 0 or stride == 0) return false;
        self.free(a);
        self.shape = shape;
        self.packed_in = try a.alloc(u32, world * stride);
        for (0..world) |r| {
            const base = r * stride;
            for (0..a_u32) |i| {
                const lo: u32 = c.toBf16(-16.0 + rng.float(f32) * 32.0);
                const hi: u32 = c.toBf16(-16.0 + rng.float(f32) * 32.0);
                self.packed_in[base + i] = lo | (hi << 16);
            }
            for (0..nb) |j| {
                const v: f32 = -64.0 + rng.float(f32) * 128.0;
                self.packed_in[base + a_u32 + j] = @bitCast(v);
            }
        }
        if (fill == .nonfinite and a_u32 >= 2 and nb >= 3) {
            self.packed_in[0] = @as(u32, c.toBf16(ref.nan)) | (@as(u32, c.toBf16(ref.inf)) << 16);
            self.packed_in[stride + 0] = @as(u32, c.toBf16(1.0)) | (@as(u32, c.toBf16(-ref.inf)) << 16);
            self.packed_in[1] = @as(u32, c.toBf16(-ref.inf)) | (@as(u32, c.toBf16(2.0)) << 16);
            self.packed_in[a_u32 + 0] = @bitCast(ref.nan);
            self.packed_in[stride + a_u32 + 1] = @bitCast(ref.inf);
            self.packed_in[a_u32 + 2] = @bitCast(ref.inf);
            self.packed_in[stride + a_u32 + 2] = @bitCast(-ref.inf);
        }
        self.dev = try ref.input(rig, self.packed_in);
        self.out = .{ try rig.output(na * 2), try rig.output(nb * 4) };
        return true;
    }

    pub fn run(self: *UnpackReduceBf16F32, rig: *rig_.Rig) !void {
        const na: u32 = @intCast(self.shape.rows * self.shape.n);
        const nb: u32 = @intCast(self.shape.rows * self.shape.k);
        const total = (na >> 1) + nb;
        try launch3d(self.f, rig.s, (total + 255) / 256, 1, 1, 256, .{
            self.dev, self.out[0], na, self.out[1], nb, world,
        });
    }

    pub fn count(self: *const UnpackReduceBf16F32) usize {
        return self.shape.rows * self.shape.n * 2 + self.shape.rows * self.shape.k * 4;
    }

    pub fn check(self: *const UnpackReduceBf16F32, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const na = self.shape.rows * self.shape.n;
        const nb = self.shape.rows * self.shape.k;
        const a_u32 = na >> 1;
        const stride = a_u32 + nb;
        const got_a = got[0 .. na * 2];
        const got_b = got[na * 2 ..][0 .. nb * 4];
        for (0..a_u32) |i| {
            const pk0 = self.packed_in[i];
            const pk1 = self.packed_in[stride + i];
            const w0 = toBf(c.fromBf16(@truncate(pk0)) + c.fromBf16(@truncate(pk1)));
            const w1 = toBf(c.fromBf16(@truncate(pk0 >> 16)) + c.fromBf16(@truncate(pk1 >> 16)));
            const h0 = c.fromBf16(read(u16, got_a, 2 * i));
            const h1 = c.fromBf16(read(u16, got_a, 2 * i + 1));
            if (!sameBits(f32, h0, w0) or !sameBits(f32, h1, w1)) {
                return try std.fmt.bufPrint(msg, "BF16 pair {d}: ({e},{e}) where ({e},{e}) is due", .{ i, h0, h1, w0, w1 });
            }
        }
        for (0..nb) |j| {
            const f0: f32 = @bitCast(self.packed_in[a_u32 + j]);
            const f1: f32 = @bitCast(self.packed_in[stride + a_u32 + j]);
            const want = f0 + f1;
            const have = read(f32, got_b, j);
            if (!sameBits(f32, have, want)) return try std.fmt.bufPrint(msg, "FP32 elem {d}: {e} where {e} is due", .{ j, have, want });
        }
        return null;
    }
};
