//! Universal EXL3 and BF16 linear weight definitions and safetensors loading for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
pub const format = cb.exl3_format;
pub const exl3_load = cb.exl3_load;
pub const proj = cb.exl3_projection;
pub const nax = cb.exl3_nax;
const store = @import("store.zig");
const sioq_w = @import("sioq_weights.zig");

pub const Ref = store.Ref;
pub const SioqMat = sioq_w.SioqMat;

pub const NaxRepack = struct {
    kind: nax.FastKind,
    buf: mtl.Buffer,
    offset: usize,
};

pub const Exl3Mat = struct {
    mat: proj.Matrix,
    nax: ?NaxRepack = null,
    trellis_host: ?[]const u8 = null,
    trellis_is_mmap: bool = false,
    suh_host: ?[]const u8 = null,
    suh_bytes: usize = 0,

    pub fn rawTrellisBytes(self: Exl3Mat) usize {
        if (self.trellis_host) |h| return h.len;
        return self.mat.storageBytes() catch 0;
    }

    pub fn naxSlabBytes(self: Exl3Mat) ?usize {
        if (self.mat.k % 128 != 0 or self.mat.n % 32 != 0) return null;
        _ = nax.FastKind.from(self.mat.codebook, self.mat.width.halves) orelse return null;
        return (self.mat.k / 16) * (self.mat.n / 16) * @as(usize, self.mat.width.halves) * 16;
    }
};

pub const Linear = union(enum) {
    bf16: Ref,
    exl3: Exl3Mat,
    sioq: SioqMat,

    pub fn isExl3(self: Linear) bool {
        return self == .exl3;
    }

    pub fn isSioq(self: Linear) bool {
        return self == .sioq;
    }

    pub fn outDim(self: Linear, default_n: u32) u32 {
        return switch (self) {
            .bf16 => default_n,
            .exl3 => |em| @intCast(em.mat.n),
            .sioq => |sm| sm.n,
        };
    }

    pub fn bf16Ref(self: Linear) ?Ref {
        return switch (self) {
            .bf16 => |r| r,
            .exl3, .sioq => null,
        };
    }
};

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Loads a BF16 tensor zero-copy, or converts F16/F32 tensors into a resident BF16 buffer once at load.
pub fn loadBf16(
    a: std.mem.Allocator,
    device: ?mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    src: store.Source,
    name: []const u8,
    shape: []const u32,
) !Ref {
    const t = try src.getAny(name, shape);
    if (t.dtype == .bf16) return t.ref;
    if (t.dtype != .f16 and t.dtype != .f32) return error.TensorShape;
    const dev = device orelse return error.TensorShape;
    const count = t.count();
    const buf = try dev.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    const dst = buf.slice(u16, count);
    const raw = t.hostBytes();
    if (t.dtype == .f16) {
        for (dst, 0..) |*d, i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            d.* = f32ToBf16(@floatCast(h));
        }
    } else {
        for (dst, 0..) |*d, i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            d.* = f32ToBf16(v);
        }
    }
    try owned.append(a, buf);
    return .{ .buf = buf, .off = 0 };
}

fn detectCodebook(src: store.Source, prefix: []const u8) !format.Codebook {
    var book: format.Codebook = .inst3;
    var seen = false;
    var nb: [256]u8 = undefined;
    for (exl3_load.markers) |m| {
        const name = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, m.name });
        const t = (try src.getOptional(name, .i32, &.{})) orelse continue;
        if (seen or t.bytes() != 4) return error.BadExl3Marker;
        const val = std.mem.readInt(u32, t.hostBytes()[0..4], .little);
        if (val != m.value) return error.BadExl3Marker;
        book = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
        seen = true;
    }
    return book;
}

/// Loads one linear projection as EXL3 (`{prefix}.trellis`) if present, else BF16 (`{prefix}.weight`).
pub fn loadLinear(
    src: store.Source,
    prefix: []const u8,
    n: u32,
    k: u32,
    allow_exl3: bool,
    allow_padded_n: bool,
    load_bias: bool,
) !Linear {
    var nb: [256]u8 = undefined;
    if (allow_exl3) {
        const trellis_name = try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix});
        if (try src.getOptional(trellis_name, .i16, &.{})) |trellis| {
            if (trellis.rank != 3 or k % 128 != 0 or trellis.shape[0] != k / 16) return error.TensorShape;
            if (trellis.shape[2] == 0 or trellis.shape[2] % 8 != 0) return error.UnsupportedExl3Width;
            const actual_n: u32 = std.math.mul(u32, trellis.shape[1], 16) catch return error.TensorShape;
            const want_n: u32 = if (allow_padded_n) std.mem.alignForward(u32, n, 128) else n;
            if (actual_n != want_n or actual_n % 128 != 0) return error.TensorShape;
            const halves: u16 = std.math.cast(u16, trellis.shape[2] / 8) orelse return error.UnsupportedExl3Width;
            const codebook = try detectCodebook(src, prefix);

            const suh_name = try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix});
            const suh_opt = try src.getOptional(suh_name, .f16, &.{k});
            const su_packed = (suh_opt == null);
            const su_t = if (suh_opt) |t| t else blk: {
                const su_name = try std.fmt.bufPrint(&nb, "{s}.su", .{prefix});
                break :blk try src.get(su_name, .i16, &.{k / 16});
            };
            const sv_t = if (!su_packed) blk: {
                const svh_name = try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix});
                break :blk try src.get(svh_name, .f16, &.{actual_n});
            } else blk: {
                const sv_name = try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix});
                break :blk try src.get(sv_name, .i16, &.{actual_n / 16});
            };

            const bias_v: ?proj.View = if (load_bias) blk: {
                const b_name = try std.fmt.bufPrint(&nb, "{s}.bias", .{prefix});
                if (try src.getOptional(b_name, .f16, &.{actual_n})) |bt| {
                    break :blk .{ .buffer = bt.ref.buf, .offset = bt.ref.off };
                }
                break :blk null;
            } else null;

            const mat = proj.Matrix{
                .trellis = .{ .buffer = trellis.ref.buf, .offset = trellis.ref.off },
                .suh = .{ .buffer = su_t.ref.buf, .offset = su_t.ref.off },
                .svh = .{ .buffer = sv_t.ref.buf, .offset = sv_t.ref.off },
                .bias = bias_v,
                .k = k,
                .n = actual_n,
                .width = .{ .halves = halves },
                .codebook = codebook,
                .suh_format = if (su_packed) .packed_signs else .f16,
                .svh_format = if (su_packed) .packed_signs else .f16,
            };
            try mat.validate();
            const nax_rep: ?NaxRepack = if (trellis.repacked_nax) blk: {
                const kind = nax.FastKind.from(codebook, halves) orelse return error.UnsupportedExl3Width;
                break :blk .{ .kind = kind, .buf = trellis.ref.buf, .offset = trellis.ref.off };
            } else null;
            return .{ .exl3 = .{
                .mat = mat,
                .nax = nax_rep,
                .trellis_host = trellis.host,
                .trellis_is_mmap = trellis.host_is_mmap,
                .suh_host = su_t.host,
                .suh_bytes = su_t.bytes(),
            } };
        }
    }
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    const w = try src.get(w_name, .bf16, &.{ n, k });
    return .{ .bf16 = w.ref };
}

/// Returns true iff `a` and `b` are EXL3 projections with byte-identical input Hadamard scales (`suh`/`su`).
pub fn sameSuh(a: Linear, b: Linear) bool {
    const ea = switch (a) {
        .exl3 => |em| em,
        .bf16, .sioq => return false,
    };
    const eb = switch (b) {
        .exl3 => |em| em,
        .bf16, .sioq => return false,
    };
    if (ea.mat.k != eb.mat.k or ea.mat.suh_format != eb.mat.suh_format or ea.suh_bytes != eb.suh_bytes) return false;
    if (ea.suh_bytes == 0) return false;
    const ba = ea.suh_host orelse ea.mat.suh.buffer.contents()[ea.mat.suh.offset .. ea.mat.suh.offset + ea.suh_bytes];
    const bb = eb.suh_host orelse eb.mat.suh.buffer.contents()[eb.mat.suh.offset .. eb.mat.suh.offset + eb.suh_bytes];
    return std.mem.eql(u8, ba, bb);
}
