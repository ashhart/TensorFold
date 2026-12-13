//! Bit-parity tests for `tfh8pc.zig` against golden vectors produced by
//! Refract's own compiled `packHint8PcCpu` / `dequantHint8PcCpu`
//! (CerebralCoding/refract, Apache-2.0). Packed payloads must match
//! byte-for-byte; dequant outputs must match bit-for-bit.
const std = @import("std");
const tfh8pc = @import("tfh8pc.zig");
const golden = @import("hint8pc_golden_fixture");

const Case = struct {
    rows: usize,
    cols: usize,
    seed: u32,
    weights: []const u8,
    payload: []const u8,
    dequant: []const u8,
};

const cases = [_]Case{
    .{ .rows = 4, .cols = 512, .seed = 0x52454652, .weights = golden.v1_weights, .payload = golden.v1_packed, .dequant = golden.v1_dequant },
    .{ .rows = 3, .cols = 768, .seed = 0x52454652, .weights = golden.v2_weights, .payload = golden.v2_packed, .dequant = golden.v2_dequant },
    .{ .rows = 5, .cols = 256, .seed = 0x00000000, .weights = golden.v3_weights, .payload = golden.v3_packed, .dequant = golden.v3_dequant },
};

fn loadF32(a: std.mem.Allocator, bytes: []const u8) ![]f32 {
    const n = bytes.len / 4;
    const out = try a.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. n * 4]);
    return out;
}

test "HINT8-PC: pack is byte-identical to refract" {
    const a = std.testing.allocator;
    for (cases) |c| {
        const w = try loadF32(a, c.weights);
        defer a.free(w);
        const got = try tfh8pc.pack(a, w, c.rows, c.cols, c.seed);
        defer a.free(got);
        try std.testing.expectEqualSlices(u8, c.payload, got);
    }
}

test "HINT8-PC: dequant is bit-identical to refract" {
    const a = std.testing.allocator;
    for (cases) |c| {
        const got = try tfh8pc.dequant(a, c.payload, c.rows, c.cols, c.seed);
        defer a.free(got);
        const want = try loadF32(a, c.dequant);
        defer a.free(want);
        try std.testing.expectEqualSlices(f32, want, got);
    }
}

test "HINT8-PC: codec round-trip matches refract dequant of our pack" {
    const a = std.testing.allocator;
    for (cases) |c| {
        const w = try loadF32(a, c.weights);
        defer a.free(w);
        const packed_bytes = try tfh8pc.pack(a, w, c.rows, c.cols, c.seed);
        defer a.free(packed_bytes);
        const deq = try tfh8pc.dequant(a, packed_bytes, c.rows, c.cols, c.seed);
        defer a.free(deq);
        const want = try loadF32(a, c.dequant);
        defer a.free(want);
        try std.testing.expectEqualSlices(f32, want, deq);
    }
}
