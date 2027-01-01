//! Production-shape mapped MLX embedding lookup versus the same resident table.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;

const vocab = 128000;
const hidden = 2048;
const group = 64;
const max_rows = 1024;
const host_guard = rig_.guard;
const guard_pattern = 0xa5;
const rows_to_check = [_]usize{ 1, 2, 16, 127, 128, 129, 1023, 1024 };

pub fn qualify(gpu: check.Gpu, stream: cuda.Stream, embed: *const cuda.embed_rows.EmbedRows, bits: u8) !void {
    if (bits != 6 and bits != 8) return error.UnsupportedWidth;
    const allocator = gpu.gpa;
    const words_len = vocab * hidden * @as(usize, bits) / 8;
    const table_len = vocab * (hidden / group) * @sizeOf(u16);
    const scales_at = std.mem.alignForward(usize, words_len, 16);
    const biases_at = std.mem.alignForward(usize, scales_at + table_len, 16);
    const payload_len = biases_at + table_len;
    const source = try allocator.alignedAlloc(u8, .@"16", payload_len);
    defer allocator.free(source);
    @memset(source, 0);

    var prng = std.Random.DefaultPrng.init(@as(u64, 0x5075_0000) + bits);
    const rng = prng.random();
    for (std.mem.bytesAsSlice(u32, source[0..words_len])) |*word| word.* = rng.int(u32);
    for (std.mem.bytesAsSlice(u16, source[scales_at..][0..table_len])) |*value|
        value.* = c.toBf16(rng.float(f32) * 0.02 + 0.001);
    for (std.mem.bytesAsSlice(u16, source[biases_at..][0..table_len])) |*value|
        value.* = c.toBf16((rng.float(f32) - 0.66) * 0.15);

    var mapped = try cuda.HostBuffer.allocMapped(gpu.d, payload_len + 2 * host_guard);
    defer mapped.free();
    @memset(mapped.bytes, guard_pattern);
    @memcpy(mapped.bytes[host_guard..][0..payload_len], source);

    var ids: [max_rows]i32 = undefined;
    for (&ids, 0..) |*id, i| {
        const token: u32 = switch (i % 8) {
            0 => 0,
            1 => vocab - 1,
            2, 3 => vocab / 2,
            else => rng.uintLessThan(u32, vocab),
        };
        id.* = @intCast(token);
    }
    const ids_bytes = std.mem.sliceAsBytes(ids[0..]);
    var rig: rig_.Rig = .{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    const ids_ptr = try rig.input(ids_bytes);
    const resident_ptr = try rig.input(source);
    const mapped_out = try rig.output(max_rows * hidden * @sizeOf(u16));
    const resident_out = try rig.output(max_rows * hidden * @sizeOf(u16));
    const mapped_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = mapped_out, .len = max_rows * hidden * @sizeOf(u16), .borrowed = true };
    const resident_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = resident_out, .len = max_rows * hidden * @sizeOf(u16), .borrowed = true };
    const mapped_base = (try mapped.device()) + @as(u64, @intCast(host_guard));
    const resident_words = resident_ptr;
    const mapped_words = mapped_base;
    const resident_scales = resident_ptr + @as(u64, @intCast(scales_at));
    const mapped_scales = mapped_base + @as(u64, @intCast(scales_at));
    const resident_biases = resident_ptr + @as(u64, @intCast(biases_at));
    const mapped_biases = mapped_base + @as(u64, @intCast(biases_at));

    for (rows_to_check) |rows| {
        const active_len = rows * hidden * @sizeOf(u16);
        try mapped_output.fill8(0xff, stream.handle);
        try embed.affine(stream, ids_ptr, mapped_words, mapped_scales, mapped_biases, mapped_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
        const mapped_bytes = try rig.bytes(mapped_out, max_rows * hidden * @sizeOf(u16));
        if (poisoned(mapped_bytes[0..active_len])) return error.MappedEmbeddingOutputWasNotFullyWritten;
        if (!all(mapped_bytes[active_len..], 0xff)) return error.MappedEmbeddingWrotePastActiveRows;
        const candidate = try allocator.dupe(u8, mapped_bytes[0..active_len]);
        defer allocator.free(candidate);
        const mapped_ids = try rig.bytes(ids_ptr, ids_bytes.len);
        if (!std.mem.eql(u8, ids_bytes, mapped_ids)) return error.MappedEmbeddingChangedTokenIds;
        if (!mappedIntact(mapped, source)) return error.MappedEmbeddingTableOrGuardCorrupt;
        if (!try rig.intact()) return error.EmbeddingOutputOrInputGuardCorrupt;

        try resident_output.fill8(0xff, stream.handle);
        try embed.affine(stream, ids_ptr, resident_words, resident_scales, resident_biases, resident_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
        const resident_bytes = try rig.bytes(resident_out, max_rows * hidden * @sizeOf(u16));
        if (poisoned(resident_bytes[0..active_len])) return error.ResidentEmbeddingOutputWasNotFullyWritten;
        if (!all(resident_bytes[active_len..], 0xff)) return error.ResidentEmbeddingWrotePastActiveRows;
        const resident_candidate = try allocator.dupe(u8, resident_bytes[0..active_len]);
        defer allocator.free(resident_candidate);
        const resident_ids = try rig.bytes(ids_ptr, ids_bytes.len);
        if (!std.mem.eql(u8, ids_bytes, resident_ids)) return error.ResidentEmbeddingChangedTokenIds;
        if (!std.mem.eql(u8, candidate, resident_candidate)) return error.MappedEmbeddingDiffersFromResidentTable;
        if (!mappedIntact(mapped, source)) return error.MappedEmbeddingTableOrGuardCorrupt;
        if (!try rig.intact()) return error.EmbeddingOutputOrInputGuardCorrupt;
    }

    const inputs = try rig.inputBytes();
    if (inputs.len != ids_bytes.len + source.len or
        !std.mem.eql(u8, ids_bytes, inputs[0..ids_bytes.len]) or
        !std.mem.eql(u8, source, inputs[ids_bytes.len..])) return error.ResidentEmbeddingInputsChanged;
    std.debug.print("PASS mapped {d}-bit LFM2 embedding gather: 8 row counts through {d} rows, boundary/repeated/dispersed IDs, resident byte parity\n", .{ bits, max_rows });
}

fn mappedIntact(mapped: cuda.HostBuffer, expected: []const u8) bool {
    return std.mem.eql(u8, expected, mapped.bytes[host_guard .. host_guard + expected.len]) and
        all(mapped.bytes[0..host_guard], guard_pattern) and
        all(mapped.bytes[host_guard + expected.len ..], guard_pattern);
}

fn all(bytes: []const u8, value: u8) bool {
    for (bytes) |byte| if (byte != value) return false;
    return true;
}

fn poisoned(bytes: []const u8) bool {
    for (0..bytes.len / 2) |i| if (std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little) == 0xffff) return true;
    return false;
}
