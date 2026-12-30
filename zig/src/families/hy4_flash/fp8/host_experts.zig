//! Host-side FP8 and BF16 routed expert packing helpers for Hy4-flash CUDA ranks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const names = @import("../fp8_weights.zig");
const partition = @import("partition.zig");

const Share = partition.Share;
const fp8 = cuda.fp8;
const fx8 = cuda.experts.Fp8Experts;
const fx16 = cuda.experts.Bf16Experts;
const bfr = core.bf16_round;

/// The experts of one layer as cuda/experts.zig's fp8g layer takes them, each sliced to one rank's width.
pub const HostExperts = struct {
    up: []u32, // [E][w/32][L/32][2][32][2][4]: gate and up interleaved
    down: []u32, // [E][L/32][w/32][1][32][2][4]
    up_scale: []f32, // [E][2][w/128][L/128] (gate, then up)
    down_scale: []f32, // [E][1][L/128][w/128]

    pub fn deinit(h: *HostExperts, gpa: std.mem.Allocator) void {
        gpa.free(h.up);
        gpa.free(h.down);
        gpa.free(h.up_scale);
        gpa.free(h.down_scale);
        h.* = undefined;
    }
};

pub fn bf16At(bytes: []const u8, i: usize) f32 {
    return bfr.value(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
}

/// The fused routed experts sliced by rank: gate_up_proj [E, 2w, L] stacks gate rows then up rows (chunk(2, -1)).
pub fn hostExperts(gpa: std.mem.Allocator, m: names.Moe, share: Share) !HostExperts {
    const e = m.gate_up.dim(0);
    const two = m.gate_up.dim(1);
    const l = m.gate_up.dim(2);
    const full = two / 2;
    const w = share.len;
    const b = fp8.block;
    if (w == 0 or share.lo % b != 0 or w % b != 0 or share.lo + w > full or l % b != 0) return error.SplitNotOnBlocks;
    if (m.down.dim(0) != e or m.down.dim(1) != l or m.down.dim(2) != full) return error.UnexpectedTensor;
    var h: HostExperts = .{ .up = &.{}, .down = &.{}, .up_scale = &.{}, .down_scale = &.{} };
    errdefer h.deinit(gpa);
    h.up = try gpa.alloc(u32, e * w * l / 2);
    h.down = try gpa.alloc(u32, e * w * l / 4);
    h.up_scale = try gpa.alloc(f32, e * 2 * (w / b) * (l / b));
    h.down_scale = try gpa.alloc(f32, e * (l / b) * (w / b));
    const cols = try gpa.alloc(u8, l * w);
    defer gpa.free(cols);
    const lb = l / b;
    const fb = full / b;
    for (0..e) |x| {
        const gu = m.gate_up.bytes[x * two * l ..][0 .. two * l];
        try fx8.packGateUp(gpa, h.up[x * w * l / 2 ..][0 .. w * l / 2], gu[share.lo * l ..][0 .. w * l], gu[(full + share.lo) * l ..][0 .. w * l], w, l);
        const dn = m.down.bytes[x * l * full ..][0 .. l * full];
        for (0..l) |r| @memcpy(cols[r * w ..][0..w], dn[r * full + share.lo ..][0..w]);
        fx8.packOne(h.down[x * w * l / 4 ..][0 .. w * l / 4], cols, l, w);
        // scales: gate's row blocks, then up's, each the share's blocks of the expert's [2w/128, L/128]
        const us = h.up_scale[x * 2 * (w / b) * lb ..];
        for (0..2) |half| for (0..w / b) |rb| for (0..lb) |cb| {
            const src = (x * 2 * fb + half * fb + share.lo / b + rb) * lb + cb;
            us[(half * (w / b) + rb) * lb + cb] = bf16At(m.gate_up_s.bytes, src);
        };
        const ds = h.down_scale[x * lb * (w / b) ..];
        for (0..lb) |rb| for (0..w / b) |cb| {
            ds[rb * (w / b) + cb] = bf16At(m.down_s.bytes, (x * lb + rb) * fb + share.lo / b + cb);
        };
    }
    return h;
}

/// Lossless BF16 experts packed into MMA fragment blocks for one rank's intermediate share.
pub const HostBf16Experts = struct {
    up: []u32, // [E][2][w/32][L/32][512]
    down: []u32, // [E][L/32][w/32][512]

    pub fn deinit(h: *HostBf16Experts, gpa: std.mem.Allocator) void {
        gpa.free(h.up);
        gpa.free(h.down);
        h.* = undefined;
    }
};

pub fn hostBf16Experts(gpa: std.mem.Allocator, m: names.Bf16Moe, share: Share) !HostBf16Experts {
    const e = m.gate_up.dim(0);
    const two = m.gate_up.dim(1);
    const l = m.gate_up.dim(2);
    const full = two / 2;
    const w = share.len;
    if (w == 0 or share.lo % 32 != 0 or w % 32 != 0 or share.lo + w > full or l % 32 != 0) return error.SplitNotOnBlocks;
    if (m.down.dim(0) != e or m.down.dim(1) != l or m.down.dim(2) != full) return error.UnexpectedTensor;
    const per = w * l / 2;
    var h: HostBf16Experts = .{ .up = &.{}, .down = &.{} };
    errdefer h.deinit(gpa);
    h.up = try gpa.alloc(u32, e * 2 * per);
    h.down = try gpa.alloc(u32, e * per);
    const gu_stride = two * l * 2;
    const dn_stride = l * full * 2;
    for (0..e) |x| {
        const gu = m.gate_up.bytes[x * gu_stride ..][0..gu_stride];
        fx16.packOne(h.up[(2 * x) * per ..][0..per], gu, l, share.lo, 0, w, l);
        fx16.packOne(h.up[(2 * x + 1) * per ..][0..per], gu, l, full + share.lo, 0, w, l);
        const dn = m.down.bytes[x * dn_stride ..][0..dn_stride];
        fx16.packOne(h.down[x * per ..][0..per], dn, full, 0, share.lo, l, w);
    }
    return h;
}
