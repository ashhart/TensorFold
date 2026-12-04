//! Synthetic Qwen affine Q4/Q8 mapped-table parity, from a small smoke fixture to production embedding geometry.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const qwen = @import("qwen35");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const host_embed = qwen.host_embed;
const weights = qwen.weights;
const Geometry = qwen.geometry.Geometry;
const group = 64;
const smoke_rows = 129;
const production_rows = 1024;
const host_guard = rig_.guard;
const host_guard_byte = 0xa5;
const output_poison = 0xff;
const smoke_row_counts = [_]usize{ 1, 2, 16, 127, 128, smoke_rows };

pub fn run(gpu: check.Gpu) !void {
    if ((try gpu.ctx.attribute(.integrated)) != 0) {
        std.debug.print("UNQUALIFIED qwen35-host-embed: mapped embeddings require a discrete GPU\n", .{});
        return error.DiscreteGpuRequired;
    }
    if (!try canMapHostMemory(gpu)) {
        std.debug.print("UNQUALIFIED qwen35-host-embed: device cannot map host memory\n", .{});
        return error.HostMappingUnsupported;
    }
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var embed = try cuda.embed_rows.EmbedRows.load(gpu.d);
    defer embed.unload();

    for ([_]u8{ 4, 8 }) |bits| {
        try qualify(gpu, stream, &embed, bits, 256, 128, &smoke_row_counts, false);
        try qualify(gpu, stream, &embed, bits, 248320, 5120, &.{production_rows}, true);
    }
    std.debug.print("RESULT qwen35-host-embed qualified cases=4 precisions=Q4,Q8 shapes=smoke,production\n", .{});
}

fn canMapHostMemory(gpu: check.Gpu) !bool {
    // CUDA's CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY is 19; keep this test query out of the held shared ABI enum.
    const AttributeQuery = *const fn (*c_int, c_int, cuda.abi.Device) callconv(.c) cuda.abi.Result;
    const query: AttributeQuery = @ptrCast(gpu.d.api.cuDeviceGetAttribute);
    var supported: c_int = 0;
    try gpu.d.check(query(&supported, 19, gpu.ctx.device), "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)");
    return supported != 0;
}

fn fixture(hidden: usize, vocab: usize, bits: u8) Geometry {
    const production = hidden == 5120 and vocab == 248320;
    var linear: [qwen.geometry.max_layers]bool = @splat(false);
    if (production) {
        for (0..64) |layer| linear[layer] = layer % 4 != 3;
    }
    var g: Geometry = .{
        .hidden = hidden,
        .intermediate = if (production) 17408 else hidden,
        .layers = if (production) 64 else 0,
        .vocab = vocab,
        .k_heads = if (production) 16 else 1,
        .v_heads = if (production) 48 else 1,
        .q_heads = if (production) 24 else 1,
        .kv_heads = if (production) 4 else 1,
        .eps = 1e-6,
        .tied = false,
        .context = if (production) 262144 else 128,
        .linear = linear,
    };
    g.bits.embed = bits;
    return g;
}

fn qualify(gpu: check.Gpu, stream: cuda.Stream, embed: *const cuda.embed_rows.EmbedRows, bits: u8, vocab: usize, hidden: usize, row_counts: []const usize, graph_replay: bool) !void {
    const layout = weights.embedLayout(fixture(hidden, vocab, bits));
    const a = gpu.gpa;
    var mapped = try cuda.HostBuffer.allocMapped(gpu.d, layout.bytes + 2 * host_guard);
    defer mapped.free();
    @memset(mapped.bytes, host_guard_byte);
    const table = mapped.bytes[host_guard..][0..layout.bytes];
    fillTable(table, layout, 0x5073_0000 + @as(u64, bits) + @as(u64, @intCast(vocab)));
    const table_hash = std.hash.Wyhash.hash(0, table);
    const mapped_address = try mapped.device();
    if (mapped_address == 0 or mapped_address > std.math.maxInt(u64) - @as(u64, @intCast(host_guard))) return error.HostMappingFailed;
    const mapped_base = mapped_address + @as(u64, @intCast(host_guard));
    const mapped_ptrs = host_embed.affinePointers(mapped_base, layout);

    var resident = try cuda.DeviceBuffer.alloc(gpu.d, layout.bytes + 2 * host_guard);
    defer resident.free();
    var guard_bytes: [host_guard]u8 = undefined;
    @memset(&guard_bytes, host_guard_byte);
    try resident.upload(0, &guard_bytes);
    try resident.upload(host_guard, table);
    try resident.upload(host_guard + layout.bytes, &guard_bytes);
    const resident_base = resident.ptr + @as(u64, @intCast(host_guard));
    const resident_ptrs = host_embed.affinePointers(resident_base, layout);

    const max_rows = row_counts[row_counts.len - 1];
    const ids = try a.alloc(i32, max_rows);
    defer a.free(ids);
    fillIds(ids, vocab);
    var rig: rig_.Rig = .{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    errdefer cuda.completion.drain(gpu.d, stream, "Qwen mapped embedding qualification did not drain");
    const ids_ptr = try rig.input(std.mem.sliceAsBytes(ids));
    const output_bytes = max_rows * hidden * @sizeOf(u16);
    const mapped_out = try rig.output(output_bytes);
    const resident_out = try rig.output(output_bytes);
    const mapped_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = mapped_out, .len = output_bytes, .borrowed = true };
    const resident_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = resident_out, .len = output_bytes, .borrowed = true };

    for (row_counts) |rows| {
        try mapped_output.fill8(output_poison, stream.handle);
        try resident_output.fill8(output_poison, stream.handle);
        try embed.affine(stream, ids_ptr, mapped_ptrs.words, mapped_ptrs.scales, mapped_ptrs.biases, mapped_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
        try embed.affine(stream, ids_ptr, resident_ptrs.words, resident_ptrs.scales, resident_ptrs.biases, resident_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
        const active_bytes = rows * hidden * @sizeOf(u16);
        const mapped_result = try rig.bytes(mapped_out, output_bytes);
        try checkWrittenAndTail(mapped_result, active_bytes, true);
        const expected = try a.dupe(u8, mapped_result[0..active_bytes]);
        defer a.free(expected);
        const resident_result = try rig.bytes(resident_out, output_bytes);
        try checkWrittenAndTail(resident_result, active_bytes, false);
        try check.sameBytes("Qwen mapped embedding equals resident embedding", expected, resident_result[0..active_bytes]);
        if (!try rig.intact()) return error.EmbeddingAllocationGuardCorrupt;
    }

    if (graph_replay) try replayProduction(gpu, stream, embed, bits, hidden, max_rows, ids_ptr, mapped_ptrs, resident_ptrs, mapped_out, resident_out, output_bytes, &rig);

    if (!mappedIntact(mapped, layout.bytes, table_hash)) return error.MappedEmbeddingTableOrGuardCorrupt;
    try checkResidentIntact(resident, layout.bytes, guard_bytes);
    if (!try rig.intact()) return error.EmbeddingInputOrOutputGuardCorrupt;
    check.pass(
        "Qwen mapped affine {d}-bit embedding: vocab {d}, hidden {d}, {d} gathered rows, mapped/resident parity{s}",
        .{ bits, vocab, hidden, max_rows, if (graph_replay) " with repeated CUDA graph replay" else "" },
    );
}

fn replayProduction(gpu: check.Gpu, stream: cuda.Stream, embed: *const cuda.embed_rows.EmbedRows, bits: u8, hidden: usize, rows: usize, ids: u64, mapped: host_embed.AffinePointers, resident: host_embed.AffinePointers, mapped_out: u64, resident_out: u64, output_bytes: usize, rig: *rig_.Rig) !void {
    try cuda.graph.beginCapture(stream, .thread_local);
    var capturing = true;
    defer if (capturing) {
        if (cuda.graph.endCapture(stream)) |raw| {
            var graph = raw;
            graph.deinit();
        } else |_| {}
    };
    try embed.affine(stream, ids, mapped.words, mapped.scales, mapped.biases, mapped_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
    try embed.affine(stream, ids, resident.words, resident.scales, resident.biases, resident_out, rows, hidden, .{ .bits = @intCast(bits), .group = group });
    var graph = try cuda.graph.endCapture(stream);
    capturing = false;
    defer graph.deinit();
    var executable = try graph.instantiate();
    defer executable.deinit();

    var first_mapped: ?[]u8 = null;
    defer if (first_mapped) |bytes| gpu.gpa.free(bytes);
    var first_resident: ?[]u8 = null;
    defer if (first_resident) |bytes| gpu.gpa.free(bytes);
    for (0..2) |replay| {
        const mapped_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = mapped_out, .len = output_bytes, .borrowed = true };
        const resident_output: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = resident_out, .len = output_bytes, .borrowed = true };
        try mapped_output.fill8(output_poison, stream.handle);
        try resident_output.fill8(output_poison, stream.handle);
        try executable.launchOn(stream);
        const mapped_result = try rig.bytes(mapped_out, output_bytes);
        const mapped_copy = try gpu.gpa.dupe(u8, mapped_result);
        defer gpu.gpa.free(mapped_copy);
        const resident_result = try rig.bytes(resident_out, output_bytes);
        const resident_copy = try gpu.gpa.dupe(u8, resident_result);
        defer gpu.gpa.free(resident_copy);
        try checkWrittenAndTail(mapped_copy, output_bytes, true);
        try checkWrittenAndTail(resident_copy, output_bytes, false);
        try check.sameBytes("Qwen graph mapped embedding equals resident embedding", mapped_copy, resident_copy);
        if (replay == 0) {
            first_mapped = try gpu.gpa.dupe(u8, mapped_copy);
            first_resident = try gpu.gpa.dupe(u8, resident_copy);
        } else {
            try check.sameBytes("Qwen repeated identical-input mapped graph output", first_mapped.?, mapped_copy);
            try check.sameBytes("Qwen repeated identical-input resident graph output", first_resident.?, resident_copy);
        }
        if (!try rig.intact()) return error.EmbeddingAllocationGuardCorrupt;
    }
}

fn fillTable(table: []u8, layout: weights.EmbedLayout, seed: u64) void {
    @memset(table, host_guard_byte);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const words = std.mem.bytesAsSlice(u32, table[0..layout.word_bytes]);
    for (words) |*word| word.* = rng.int(u32);
    const scales = std.mem.bytesAsSlice(u16, table[layout.scale_at..][0..layout.param_bytes]);
    const biases = std.mem.bytesAsSlice(u16, table[layout.bias_at..][0..layout.param_bytes]);
    const spec = core.contract.spec;
    for (scales) |*value| value.* = spec.toBf16(rng.float(f32) * 0.02 + 0.001);
    for (biases) |*value| value.* = spec.toBf16((rng.float(f32) - 0.5) * 0.1);
}

fn fillIds(ids: []i32, vocab: usize) void {
    const production_offsets = [_]u32{ 0, 1, 65535, 65536, 131071, 131072, 196607, 196608, 248319 };
    var random_state: u32 = 0x5073_35ab;
    const vocab_u32: u32 = @intCast(vocab);
    for (ids, 0..) |*id, i| {
        random_state ^= random_state << 13;
        random_state ^= random_state >> 17;
        random_state ^= random_state << 5;
        const dispersed = random_state % vocab_u32;
        const token = if (vocab > @as(usize, production_offsets[production_offsets.len - 1])) switch (i % 16) {
            0 => production_offsets[0],
            1 => production_offsets[1],
            2, 3 => production_offsets[2],
            4 => production_offsets[3],
            5 => production_offsets[4],
            6 => production_offsets[5],
            7 => production_offsets[6],
            8 => production_offsets[7],
            9 => production_offsets[8],
            else => dispersed,
        } else switch (i % 8) {
            0 => 0,
            1 => @as(u32, @intCast(vocab - 1)),
            2, 3 => @as(u32, @intCast(vocab / 2)),
            else => @as(u32, @intCast((i * 37) % vocab)),
        };
        id.* = @intCast(token);
    }
}

fn checkWrittenAndTail(bytes: []const u8, active_bytes: usize, mapped: bool) !void {
    for (0..active_bytes / @sizeOf(u16)) |i| {
        if (std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little) == 0xffff) {
            if (mapped) return error.MappedEmbeddingOutputWasNotFullyWritten;
            return error.ResidentEmbeddingOutputWasNotFullyWritten;
        }
    }
    if (!std.mem.allEqual(u8, bytes[active_bytes..], output_poison)) {
        if (mapped) return error.MappedEmbeddingWrotePastActiveRows;
        return error.ResidentEmbeddingWrotePastActiveRows;
    }
}

fn mappedIntact(mapped: cuda.HostBuffer, bytes: usize, expected_hash: u64) bool {
    return std.mem.allEqual(u8, mapped.bytes[0..host_guard], host_guard_byte) and
        std.hash.Wyhash.hash(0, mapped.bytes[host_guard..][0..bytes]) == expected_hash and
        std.mem.allEqual(u8, mapped.bytes[host_guard + bytes ..], host_guard_byte);
}

fn checkResidentIntact(resident: cuda.DeviceBuffer, bytes: usize, expected_guard: [host_guard]u8) !void {
    var left: [host_guard]u8 = undefined;
    var right: [host_guard]u8 = undefined;
    try resident.download(0, &left);
    try resident.download(host_guard + bytes, &right);
    if (!std.mem.eql(u8, left[0..], expected_guard[0..]) or !std.mem.eql(u8, right[0..], expected_guard[0..])) return error.ResidentEmbeddingTableGuardCorrupt;
}
