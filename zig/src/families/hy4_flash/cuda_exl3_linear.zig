//! One Hy4-flash dense linear: a full-EXL3 trellis group or a plain BF16 weight, plus the F16 router.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const exl3_weights = @import("exl3_weights.zig");

/// y's element type, as both `cuda.vit.Gemms` and `cuda.exl3.Dense` take it.
pub const OutDType = enum { bf16, f32 };

/// Bytes an output element takes, for the strided row slice's pitches.
fn elemBytes(out: OutDType) usize {
    return switch (out) {
        .bf16 => 2,
        .f32 => 4,
    };
}

/// One uploaded EXL3 group and the widths its rows are written at.
pub const Exl3 = struct { weight: cuda.exl3.Weight, out_logical: usize, out_padded: usize };

pub const Linear = union(enum) {
    /// Device pointer to [n_logical, k] BF16 for `cuda.vit.Gemms`.
    bf16: u64,
    /// The stored EXL3 group; its width may exceed the logical one (kv_a: 576 of 640).
    exl3: Exl3,

    /// Whether this projection needs the padded-to-logical slice, with its geometry checked.
    pub fn paddedSlice(self: Linear, n_logical: usize, k: usize) !bool {
        if (self == .bf16) return false;
        const e = self.exl3;
        if (e.out_logical != n_logical) return error.Exl3Shape;
        if (@as(usize, e.weight.k) != k) return error.Exl3Shape;
        if (e.out_padded != @as(usize, e.weight.n)) return error.Exl3Shape;
        if (e.out_padded < e.out_logical) return error.Exl3Shape;
        return e.out_padded != e.out_logical;
    }

    /// y [rows, n_logical] = x [rows, k]; `pad_scratch` holds rows x out_padded when the group is padded.
    pub fn run(
        self: Linear,
        d: *const cuda.Driver,
        s: cuda.Stream,
        gemm: *cuda.vit.Gemms,
        dense: *cuda.exl3.Dense,
        pad_scratch: u64,
        x: u64,
        y: u64,
        rows: usize,
        k: usize,
        n_logical: usize,
        out_dtype: OutDType,
    ) !void {
        if (self == .bf16) {
            const lt: cuda.cublaslt.DataType = switch (out_dtype) {
                .bf16 => .bf16,
                .f32 => .f32,
            };
            return gemm.run(s, x, self.bf16, y, rows, n_logical, k, lt);
        }
        const e = self.exl3;
        const padded = try self.paddedSlice(n_logical, k);
        const out: cuda.exl3.DType = switch (out_dtype) {
            .bf16 => .bf16,
            .f32 => .f32,
        };
        if (!padded) return dense.decode(s, e.weight, x, .bf16, rows, y, out);
        if (pad_scratch == 0) return error.Exl3Scratch;
        try dense.decode(s, e.weight, x, .bf16, rows, pad_scratch, out);
        const copy = sliceCopy(pad_scratch, y, rows, n_logical, e.out_padded, elemBytes(out_dtype));
        try d.check(d.api.cuMemcpy2DAsync_v2(&copy, s.handle), "cuMemcpy2DAsync");
    }

    /// Grows the dense kernel's scratch for this weight so a captured call allocates nothing.
    pub fn reserve(self: Linear, s: cuda.Stream, dense: *cuda.exl3.Dense) !void {
        if (self == .exl3) try dense.reserve(s, self.exl3.weight);
    }
};

/// The [rows, out_padded] -> [rows, out_logical] row slice as a `CUDA_MEMCPY2D` (device to device).
pub fn sliceCopy(pad_scratch: u64, y: u64, rows: usize, out_logical: usize, out_padded: usize, elem_bytes: usize) cuda.abi.Memcpy2D {
    return .{
        .src = pad_scratch,
        .src_pitch = out_padded * elem_bytes,
        .dst = y,
        .dst_pitch = out_logical * elem_bytes,
        .width = out_logical * elem_bytes,
        .height = rows,
    };
}

// Module-level spellings so both `w.run(...)` and `linear.run(w, ...)` compile for the engine's callers.
pub const paddedSlice = Linear.paddedSlice;
pub const run = Linear.run;
pub const reserve = Linear.reserve;

/// A dense projection: the `{prefix}.trellis` group when the pack is Full-EXL3, else `{prefix}.weight` as BF16.
pub fn load(owner: *cuda.exl3_upload.Uploader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, k: usize, n_logical: usize) !Linear {
    var buf: [192]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, fmt, args);
    if (exl3_weights.hasLinear(ck, prefix)) {
        const p = try exl3_weights.readLinear(ck, prefix, k, n_logical);
        // exl3_upload.Uploader.dense reads k, n, halves and codebook; halves stays a u32 for Weight.halves.
        const g = .{
            .k = k,
            .n = @as(usize, p.geometry.n()),
            .halves = p.geometry.k2(),
            .codebook = core.exl3_load.Codebook.mul1,
        };
        const w = try owner.dense(p.parts, g);
        return .{ .exl3 = .{ .weight = w, .out_logical = n_logical, .out_padded = @intCast(p.geometry.n()) } };
    }
    var wbuf: [224]u8 = undefined;
    const t = try ck.expect(try std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix}), .bf16, &.{ n_logical, k });
    return .{ .bf16 = try owner.dev(t.bytes) };
}

/// The router matrix as BF16: Full-EXL3 packs store `mlp.gate.weight` as F16, others as BF16.
pub fn loadRouter(owner: *cuda.exl3_upload.Uploader, a: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, experts: usize, hidden: usize) !u64 {
    const t = try ck.get(name);
    if (t.rank != 2 or !std.mem.eql(usize, t.shape[0..2], &.{ experts, hidden })) return error.BadHy4RouterWeight;
    if (t.dtype == .bf16) return owner.dev(t.bytes);
    if (t.dtype != .f16) return error.BadHy4RouterWeight;
    const count = try std.math.mul(usize, experts, hidden);
    const host = try a.alloc(u16, count);
    defer a.free(host);
    try f16BytesToBf16(host, t.bytes);
    return owner.dev(std.mem.sliceAsBytes(host));
}

/// One F16 value as BF16 only where widening the BF16 bits back reproduces it exactly; signed zero survives.
pub fn exactRouterBits(v: f16) !u16 {
    if (!std.math.isFinite(v)) return error.NonFiniteHy4RouterWeight;
    const bits = core.quant.convert.bf16(@floatCast(v));
    const widened: f32 = @bitCast(@as(u32, bits) << 16);
    const back: f64 = widened;
    const source: f64 = @floatCast(v);
    if (@as(u64, @bitCast(back)) != @as(u64, @bitCast(source))) return error.InexactHy4RouterWeight;
    return bits;
}

/// Little-endian F16 bytes to BF16 words: every element is validated before any word is written.
pub fn f16BytesToBf16(dst: []u16, src_f16_bytes: []const u8) !void {
    if (src_f16_bytes.len % 2 != 0 or dst.len != src_f16_bytes.len / 2) return error.BadHy4RouterWeight;
    for (0..dst.len) |i| _ = try exactRouterBits(f16At(src_f16_bytes, i));
    for (dst, 0..) |*word, i| word.* = try exactRouterBits(f16At(src_f16_bytes, i));
}

fn f16At(src_f16_bytes: []const u8, i: usize) f16 {
    return @bitCast(std.mem.readInt(u16, src_f16_bytes[i * 2 ..][0..2], .little));
}

test {
    _ = @import("cuda_exl3_linear_test.zig");
}
