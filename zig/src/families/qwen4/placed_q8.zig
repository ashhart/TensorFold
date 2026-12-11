//! TF_QWEN4_RESIDENT_Q8: large BF16 matrices held as 8- or 4-bit affine codes (opt-in, not bit-exact).
const std = @import("std");
const sys = @import("sys");
const schema = @import("weights.zig");
const wo = @import("core").weight_only;
const rf = @import("resident_file.zig");

/// TF_QWEN4_RESIDENT_Q8=1 (opt-in, off by default).
pub fn residentQ8() bool {
    return (sys.environment.read(bool, "TF_QWEN4_RESIDENT_Q8", false) catch false);
}
/// TF_QWEN4_RESIDENT_Q4=1 (opt-in, with TF_QWEN4_RESIDENT_Q8=1).
pub fn residentBits(name: []const u8) u8 {
    if (!(sys.environment.read(bool, "TF_QWEN4_RESIDENT_Q4", false) catch false)) return 8;
    const keep = (sys.environment.list("TF_QWEN4_RESIDENT_Q4_KEEP8") catch null) orelse return 4;
    var it = std.mem.tokenizeScalar(u8, keep, ',');
    while (it.next()) |part| if (std.mem.indexOf(u8, name, part) != null) return 8;
    return 4;
}
/// TF_QWEN4_RESIDENT_Q8_STEPS=N (a quality experiment, 1..255).
pub fn q8Steps() f32 {
    return @floatFromInt((sys.environment.read(u32, "TF_QWEN4_RESIDENT_Q8_STEPS", 255) catch 255));
}
pub const q8_group = 64;
const q8_min_weights = 1 << 20;
pub fn eligible(name: []const u8, want: schema.Want) bool {
    if (want.role != .matrix and want.role != .embedding) return false;
    if (want.recipe.format != .bf16 or want.shape.dims[1] % q8_group != 0) return false;
    if (want.shape.dims[0] * want.shape.dims[1] < q8_min_weights) return false;
    if (std.mem.endsWith(u8, name, ".mlp.gate") or std.mem.endsWith(u8, name, ".mlp.shared_expert_gate")) return false;
    return residentQ8();
}
fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}
/// One row-major BF16 matrix to codes, scales and biases (group-major per row, as the mlx8 kernels read).
pub fn quantizeQ8(src: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
    quantize(8, src, codes, scales, biases);
}
/// The same with `bits` per code (8, or 4: two codes a byte, the first in the low half, the mlx4 layout).
pub fn quantize(bits: u8, src: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
    const groups = scales.len;
    const top: f32 = if (bits == 4) 15 else q8Steps();
    if (bits == 4) @memset(codes, 0);
    for (0..groups) |g| {
        const w = src[g * q8_group * 2 ..][0 .. q8_group * 2];
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (0..q8_group) |i| {
            const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        // The codes are fit to the stored (BF16-rounded) bias and scale the kernel will read.
        const bias_bits = bf16Bits(lo);
        const bias = fromBf16(bias_bits);
        const scale_bits = bf16Bits(@max(hi - bias, 0) / top);
        const scale = fromBf16(scale_bits);
        scales[g] = scale_bits;
        biases[g] = bias_bits;
        for (0..q8_group) |i| {
            const v = fromBf16(std.mem.readInt(u16, w[2 * i ..][0..2], .little));
            const q = if (scale > 0) @round((v - bias) / scale) else 0;
            const code: u8 = @intFromFloat(std.math.clamp(q, 0, top));
            const at = g * q8_group + i;
            if (bits == 4) codes[at / 2] |= code << @as(u3, @intCast((at % 2) * 4)) else codes[at] = code;
        }
    }
}
pub fn take(self: anytype, name: []const u8, want: schema.Want) !void {
    const n = want.shape.dims[0];
    const k = want.shape.dims[1];
    const count = n * k;
    const groups = count / q8_group;
    const bits = residentBits(name);
    const code_bytes = count * bits / 8;
    const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = if (bits == 4) .mlx4 else .mlx8, .group = q8_group, .scale_kind = .bf16 };
    _ = try wo.validate(p);
    if (comptime @TypeOf(self.*).wraps) if (self.q8_file) return map(self, name, p, count, groups);
    if (self.dry) {
        try self.addBytes(code_bytes);
        try self.addBytes(groups * 2);
        try self.addBytes(groups * 2);
        return;
    }
    const t = try self.tensor(name, "weight");
    if (t.dtype != .bf16 or t.bytes.len != count * 2) return error.Qwen4Q8Source;
    const codes = try self.a.alloc(u8, code_bytes);
    defer self.a.free(codes);
    const scales = try self.a.alloc(u16, groups);
    defer self.a.free(scales);
    const biases = try self.a.alloc(u16, groups);
    defer self.a.free(biases);
    quantize(bits, t.bytes, codes, scales, biases);
    const weight = try self.put(codes);
    const scale = try self.put(std.mem.sliceAsBytes(scales));
    const bias = try self.put(std.mem.sliceAsBytes(biases));
    self.q8_bytes += code_bytes + 4 * groups;
    self.q8_matrices += 1;
    if (bits == 4) self.q4_matrices += 1;
    try self.matrices.put(self.storage.allocator(), try self.storage.allocator().dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = bias, .params = p });
}
/// The 8-bit matrix through the resident file.
fn map(self: anytype, name: []const u8, p: wo.Params, count: usize, groups: usize) !void {
    const t = try self.tensor(name, "weight");
    if (t.dtype != .bf16 or t.bytes.len != count * 2) return error.Qwen4Q8Source;
    // The check reads only the source's edges, so a load from the file pages in almost none of it.
    const bits: u8 = if (p.format == .mlx4) 4 else 8;
    const code_bytes = count * bits / 8;
    var h = std.hash.Wyhash.init(q8_group + @as(u64, if (bits == 4) 4 else (255 - @as(u64, @intFromFloat(q8Steps()))) << 8));
    h.update(name);
    h.update(std.mem.asBytes(&[_]u64{ @intCast(p.n), @intCast(p.k), t.bytes.len }));
    const edge = @min(t.bytes.len, 4096);
    h.update(t.bytes[0..edge]);
    h.update(t.bytes[t.bytes.len - edge ..]);
    const check = h.final();
    if (self.dry and self.q8_copy) {
        try self.addBytes(code_bytes);
        try self.addBytes(groups * 2);
        try self.addBytes(groups * 2);
    }
    const store = if (self.q8_store) |*s| s else return; // measure(): no file is opened
    const found = store.find(name, check);
    if (self.dry) {
        if (found == null) self.q8_stale = true;
        return;
    }
    const e = found orelse blk: {
        const codes = try self.a.alloc(u8, code_bytes);
        defer self.a.free(codes);
        const scales = try self.a.alloc(u16, groups);
        defer self.a.free(scales);
        const biases = try self.a.alloc(u16, groups);
        defer self.a.free(biases);
        quantize(bits, t.bytes, codes, scales, biases);
        break :blk try store.add(name, check, .{ codes, std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(biases) });
    };
    if (e.parts[0].len != code_bytes or e.parts[1].len != groups * 2 or e.parts[2].len != groups * 2) return error.Qwen4ResidentFile;
    var buffers: [rf.parts]@TypeOf(self.dummy) = undefined;
    for (&buffers, e.parts) |*buffer, part| {
        if (self.q8_copy) {
            buffer.* = try self.allocate(@intCast(part.len));
            try store.readPart(part, buffer.contents()[0..@intCast(part.len)]);
            continue;
        }
        buffer.* = try self.backend.wrap(try store.map(part));
        errdefer self.backend.release(buffer.*);
        try self.allocations.append(self.a, buffer.*);
    }
    self.q8_bytes += code_bytes + 4 * groups;
    self.q8_matrices += 1;
    if (bits == 4) self.q4_matrices += 1;
    try self.matrices.put(self.storage.allocator(), try self.storage.allocator().dupe(u8, name), .{ .weight = buffers[0], .scales = buffers[1], .biases = buffers[2], .params = p });
}
