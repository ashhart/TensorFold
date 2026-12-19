//! NemoChonk's EXL3 token embedding on the host: 256-wide trellis rings, rotated back and signed (exl3_ngram_trellis).
const std = @import("std");
const core = @import("core");

const fmt = core.exl3_format;

/// The width of a ring: a row is d / group rings, stored back to back.
pub const group = 256;

/// The words of one ring at `k` bits a weight: its fp16 scale, then group * k bits of states.
pub fn ringWords(k: u8) usize {
    return 1 + group * @as(usize, k) / 16;
}

/// The bits a weight of a stored row of `words` int16 for `d` wide rows, null when no whole width fits.
pub fn bitsOf(words: usize, d: usize) ?u8 {
    if (d == 0 or d % group != 0 or words % (d / group) != 0) return null;
    const per = words / (d / group);
    if (per < 2 or (per - 1) * 16 % group != 0) return null;
    const k = (per - 1) * 16 / group;
    return if (k >= 1 and k <= 8) @intCast(k) else null;
}

/// out [d] = each ring's signs * hadamard(decode_mul1(states) * scale), in fp32 as the codec computes it.
pub fn decodeRow(row: []const i16, signs: []const f16, k: u8, out: []f32) error{BadRow}!void {
    const rings = out.len / group;
    const words = ringWords(k);
    if (out.len % group != 0 or row.len != rings * words or signs.len != out.len or k < 1 or k > 8) return error.BadRow;
    const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
    const stream_words = words - 1;
    for (0..rings) |g| {
        const ring = row[g * words ..][0..words];
        const scale: f32 = @as(f16, @bitCast(ring[0]));
        const stream = ring[1..];
        var symbols: [group]u32 = undefined;
        for (&symbols, 0..) |*sym, i| {
            const bit = i * k;
            const lo: u32 = @as(u16, @bitCast(stream[bit >> 4]));
            const hi: u32 = @as(u16, @bitCast(stream[((bit >> 4) + 1) % stream_words]));
            sym.* = ((lo | hi << 16) >> @intCast(bit & 15)) & mask;
        }
        const v = out[g * group ..][0..group];
        for (v, 0..) |*x, i| {
            // state i stacks the symbols of positions i, i - 1, ... from bit 0 up, kept to 16 bits
            var state: u32 = 0;
            var j: usize = 0;
            while (j < (15 + k) / k) : (j += 1) state |= symbols[(i + group - j) % group] << @intCast(j * k);
            x.* = @as(f32, fmt.codebookValue(.mul1, @truncate(state))) * scale;
        }
        hadamard(v);
        for (v, signs[g * group ..][0..group]) |*x, s| x.* *= @as(f32, s);
    }
}

/// The orthonormal Walsh-Hadamard transform of one ring, in the codec's butterfly order, scaled last.
fn hadamard(v: *[group]f32) void {
    var h: usize = 1;
    while (h < group) : (h *= 2) {
        var base: usize = 0;
        while (base < group) : (base += 2 * h) for (base..base + h) |i| {
            const a = v[i];
            const b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        };
    }
    for (v) |*x| x.* *= 1.0 / 16.0;
}

test "embed: a row's width gives its bits; a ring of all-zero states and scale one decodes its codebook value" {
    try std.testing.expectEqual(@as(?u8, 6), bitsOf(1164, 3072));
    try std.testing.expectEqual(@as(?u8, null), bitsOf(1165, 3072));
    try std.testing.expectEqual(@as(usize, 97), ringWords(6));
    var row: [97]i16 = @splat(0);
    row[0] = @bitCast(@as(f16, 1.0));
    var signs: [group]f16 = @splat(1.0);
    signs[1] = -1.0;
    var out: [group]f32 = undefined;
    try decodeRow(&row, &signs, 6, &out);
    // a constant ring rotates into its first element alone: 16 c, the rest zero
    const c: f32 = @as(f32, fmt.codebookValue(.mul1, 0));
    try std.testing.expectApproxEqRel(16 * c, out[0], 1e-6);
    for (out[1..]) |x| try std.testing.expectEqual(@as(f32, 0), @abs(x));
}

test "embed: real rows equal the pure-Python codec's, when TF_NEMOCHONK_EXL3 and TF_NEMOCHONK_EMBED_REF are set" {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return error.SkipZigTest);
    const ref_path = std.mem.span(std.c.getenv("TF_NEMOCHONK_EMBED_REF") orelse return error.SkipZigTest);
    if (dir.len == 0 or ref_path.len == 0) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const tr = try ck.get("model.language_model.embed_tokens.trellis");
    const sg = try ck.get("model.language_model.embed_tokens.signs");
    const d = 3072;
    const k = bitsOf(tr.shape[1], d) orelse return error.BadRow;
    const signs = try gpa.alloc(f16, d);
    defer gpa.free(signs);
    @memcpy(std.mem.sliceAsBytes(signs), sg.bytes);
    const ref_bytes = try std.Io.Dir.cwd().readFileAlloc(io, ref_path, gpa, .limited(1 << 20));
    defer gpa.free(ref_bytes);
    const tokens = [_]usize{ 0, 1, 1000, 262143 };
    const row = try gpa.alloc(i16, tr.shape[1]);
    defer gpa.free(row);
    var out: [d]f32 = undefined;
    var worst: f64 = 0;
    for (tokens, 0..) |tok, n| {
        @memcpy(std.mem.sliceAsBytes(row), tr.bytes[tok * row.len * 2 ..][0 .. row.len * 2]);
        try decodeRow(row, signs, k, &out);
        var err: f64 = 0;
        var norm: f64 = 0;
        for (out, 0..) |x, i| {
            const want: f64 = @as(f32, @bitCast(std.mem.readInt(u32, ref_bytes[(n * d + i) * 4 ..][0..4], .little)));
            err += (x - want) * (x - want);
            norm += want * want;
        }
        worst = @max(worst, @sqrt(err / norm));
    }
    std.debug.print("  embedding rows against the codec: worst relative rms error {e:.3}\n", .{worst});
    try std.testing.expect(worst < 1e-6);
}
