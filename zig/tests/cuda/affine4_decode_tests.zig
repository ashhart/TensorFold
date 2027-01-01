//! Affine-4 decode at the Qwen3.5 shapes: every row count's bits, and the segmented launch's against decode().
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const quant_ref = @import("quant_ref_tests.zig");
const Gpu = check.Gpu;
const gemma4 = @import("gemma4_cuda");
const gemma_forward = gemma4.forward;

const qlinear = cuda.qlinear;
const Rig = quant_ref.RigT;

/// Projections of one input as the engines launch them: Qwen3.8-27B's, then Qwen3.5-35B-A3B's (n each, one k).
const Set = struct { name: []const u8, k: usize, ns: []const usize };
const sets = [_]Set{
    .{ .name = "27B delta in", .k = 5120, .ns = &.{ 10240, 6144, 48, 48 } },
    .{ .name = "27B delta out", .k = 6144, .ns = &.{5120} },
    .{ .name = "27B attention in", .k = 5120, .ns = &.{ 12288, 1024, 1024 } },
    .{ .name = "27B mlp in", .k = 5120, .ns = &.{ 17408, 17408 } },
    .{ .name = "27B mlp out", .k = 17408, .ns = &.{5120} },
    .{ .name = "27B head", .k = 5120, .ns = &.{248320} },
    .{ .name = "35B delta in", .k = 2048, .ns = &.{ 8192, 4096, 32, 32 } },
    .{ .name = "35B delta out", .k = 4096, .ns = &.{2048} },
    .{ .name = "35B attention in", .k = 2048, .ns = &.{ 8192, 512, 512 } },
    .{ .name = "35B head", .k = 2048, .ns = &.{248320} },
    .{ .name = "short K", .k = 512, .ns = &.{ 2048, 200, 64 } },
};
const row_counts = [_]usize{ 1, 2, 3, 4, 8, 16 };

/// tf_q35_sums's 64-group sums: fp32, in order.
fn sums(r: *Rig, x: []const u16, rows: usize, k: usize) ![]f32 {
    const out = try r.a.alloc(f32, rows * k / 64);
    for (0..rows) |row| for (0..k / 64) |g| {
        var s: f32 = 0;
        for (0..64) |j| s += @floatCast(quant_ref.helpers.bfOf(x[row * k + g * 64 + j]));
        out[row * (k / 64) + g] = s;
    };
    return out;
}

fn expectOverwrittenBf16(what: []const u8, bytes: []const u8, poison: u16) !void {
    std.debug.assert(bytes.len % @sizeOf(u16) == 0);
    for (0..bytes.len / @sizeOf(u16)) |i| {
        const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
        if (bits == poison) try check.expect(false, "{s}: output poison remains at BF16 element {d}", .{ what, i });
        if ((bits & 0x7f80) == 0x7f80) try check.expect(false, "{s}: non-finite bfloat16 at output element {d}", .{ what, i });
    }
}

fn expectPattern(what: []const u8, bytes: []const u8, pattern: u8) !void {
    for (bytes, 0..) |byte, i| if (byte != pattern) {
        try check.expect(false, "{s}: guard byte {d} is {x:0>2}, expected {x:0>2}", .{ what, i, byte, pattern });
        return;
    };
}

fn expectDeviceGuards(what: []const u8, storage: cuda.DeviceBuffer, payload_bytes: usize, guard_bytes: usize, pattern: u8) !void {
    var guard: [64]u8 = undefined;
    std.debug.assert(guard_bytes <= guard.len);
    try storage.download(0, guard[0..guard_bytes]);
    try expectPattern(what, guard[0..guard_bytes], pattern);
    try storage.download(guard_bytes + payload_bytes, guard[0..guard_bytes]);
    try expectPattern(what, guard[0..guard_bytes], pattern);
}

fn weight(r: *Rig, a4: *const qlinear.Affine4Kernels, n: usize, k: usize, words: u64, scales: u64, biases: u64) !qlinear.Affine4 {
    const lay = qlinear.Affine4.layout(n, k);
    const q: qlinear.Affine4 = .{ .w = try r.zeros(lay.words), .s = try r.zeros(lay.scales), .b = try r.zeros(lay.scales), .n = n, .k = k, .npad = lay.npad };
    try a4.pack(r.s, words, scales, biases, q);
    return q;
}

/// Compare the production chunked, mapped-host pack with the ordinary device pack and use both host kernels.
fn hostPackRowsParity(gpu: Gpu, r: *Rig, a4: *const qlinear.Affine4Kernels, n: usize, k: usize, chunk_rows: usize, label: []const u8) !void {
    std.debug.assert(chunk_rows > 0 and n % chunk_rows == 0 and k % gemma4.config.group == 0);
    const ids = try r.a.alloc(i32, 512);
    ids[0] = 0;
    ids[1] = @intCast(chunk_rows - 1);
    ids[2] = @intCast(chunk_rows);
    ids[3] = @intCast(n - 1);
    for (ids[4..], 4..) |*id, i| id.* = if (i % 8 == 0) ids[i - 1] else @intCast(r.rng.uintLessThan(usize, n));
    const words = try r.a.alloc(u32, n * k / 8);
    for (words) |*v| v.* = r.rng.int(u32);
    const scales = try r.a.alloc(u16, n * k / 64);
    const biases = try r.a.alloc(u16, n * k / 64);
    for (scales, biases) |*sv, *bv| {
        sv.* = quant_ref.helpers.bf16Of((r.rng.float(f32) * 0.5 + 0.1) * 0.03);
        bv.* = quant_ref.helpers.bf16Of((r.rng.float(f32) * 0.4 - 0.2) * 0.1);
    }
    const word_data = std.mem.sliceAsBytes(words);
    const scale_data = std.mem.sliceAsBytes(scales);
    const bias_data = std.mem.sliceAsBytes(biases);
    const dw = try r.dev(word_data);
    const ds = try r.dev(scale_data);
    const db = try r.dev(bias_data);
    const stage_bytes = try qlinear.Affine4Kernels.mappedRowsStageBytes(chunk_rows, k);
    const layout = qlinear.Affine4.layout(n, k);
    const table_bytes = layout.words + 2 * layout.scales;
    const guard_bytes = 64;
    const guard_pattern: u8 = 0xa7;
    const word_row_bytes = k / 2;
    const table_row_bytes = k / 64 * @sizeOf(u16);
    const word_chunk_bytes = chunk_rows * word_row_bytes;
    const table_chunk_bytes = chunk_rows * table_row_bytes;
    var stage = try cuda.HostBuffer.allocMapped(gpu.d, stage_bytes + 2 * guard_bytes);
    defer stage.free();
    @memset(stage.bytes, guard_pattern);
    const stage_data = stage.bytes[guard_bytes..][0..stage_bytes];
    var host_table = try cuda.HostBuffer.allocMapped(gpu.d, table_bytes + 2 * guard_bytes);
    defer host_table.free();
    @memset(host_table.bytes, guard_pattern);
    const host_table_data = host_table.bytes[guard_bytes..][0..table_bytes];
    const stage_device = (try stage.device()) + guard_bytes;
    const table_device = (try host_table.device()) + guard_bytes;
    const host_q: qlinear.Affine4 = .{
        .w = table_device,
        .s = table_device + @as(u64, @intCast(layout.words)),
        .b = table_device + @as(u64, @intCast(layout.words + layout.scales)),
        .n = n,
        .k = k,
        .npad = layout.npad,
    };
    var embed = try cuda.embed_rows.EmbedRows.load(gpu.d);
    defer embed.unload();
    errdefer cuda.completion.drain(gpu.d, r.s, "mapped embedding parity test did not drain");
    var name: [160]u8 = undefined;
    const device_q = try weight(r, a4, n, k, dw, ds, db);
    try a4.packMappedRows(r.s, stage_data, stage_device, word_data, scale_data, bias_data, host_q, chunk_rows);

    const packed_words: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_q.w, .len = layout.words };
    const packed_scales: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_q.s, .len = layout.scales };
    const packed_biases: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_q.b, .len = layout.scales };
    for (0..n / chunk_rows) |part| {
        const row0 = part * chunk_rows;
        const word_at = row0 * word_row_bytes;
        const table_at = row0 * table_row_bytes;
        try packed_words.download(word_at, stage_data[0..word_chunk_bytes]);
        try packed_scales.download(table_at, stage_data[word_chunk_bytes..][0..table_chunk_bytes]);
        try packed_biases.download(table_at, stage_data[word_chunk_bytes + table_chunk_bytes ..][0..table_chunk_bytes]);
        const word_name = try std.fmt.bufPrint(&name, "{s} table chunk {d} packed words", .{ label, part });
        try check.sameBytes(word_name, host_table_data[word_at..][0..word_chunk_bytes], stage_data[0..word_chunk_bytes]);
        const scale_name = try std.fmt.bufPrint(&name, "{s} table chunk {d} scales", .{ label, part });
        try check.sameBytes(scale_name, host_table_data[layout.words + table_at ..][0..table_chunk_bytes], stage_data[word_chunk_bytes..][0..table_chunk_bytes]);
        const bias_name = try std.fmt.bufPrint(&name, "{s} table chunk {d} biases", .{ label, part });
        try check.sameBytes(bias_name, host_table_data[layout.words + layout.scales + table_at ..][0..table_chunk_bytes], stage_data[word_chunk_bytes + table_chunk_bytes ..][0..table_chunk_bytes]);
    }
    try expectPattern("mapped staging prefix guard", stage.bytes[0..guard_bytes], guard_pattern);
    try expectPattern("mapped staging suffix guard", stage.bytes[guard_bytes + stage_bytes ..], guard_pattern);
    try expectPattern("mapped table prefix guard", host_table.bytes[0..guard_bytes], guard_pattern);
    try expectPattern("mapped table suffix guard", host_table.bytes[guard_bytes + table_bytes ..], guard_pattern);

    const dids = try r.dev(std.mem.sliceAsBytes(ids));
    const gathered_bytes = ids.len * k * @sizeOf(u16);
    const reference_gather = try r.zeros(gathered_bytes);
    const device_gather_storage_ptr = try r.zeros(gathered_bytes + 2 * guard_bytes);
    const host_gather_storage_ptr = try r.zeros(gathered_bytes + 2 * guard_bytes);
    const device_gather_storage: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_gather_storage_ptr, .len = gathered_bytes + 2 * guard_bytes };
    const host_gather_storage: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = host_gather_storage_ptr, .len = gathered_bytes + 2 * guard_bytes };
    const device_gather = device_gather_storage_ptr + guard_bytes;
    const host_gather = host_gather_storage_ptr + guard_bytes;
    const scale = gemma_forward.embedScale(k);
    try embed.affine(r.s, dids, dw, ds, db, reference_gather, ids.len, k, .{ .bits = 4, .group = 64, .scale = scale });
    try r.s.synchronize();
    const gather = try r.back(reference_gather, gathered_bytes);
    const device_gather_bytes = try r.a.alloc(u8, gathered_bytes);
    const host_gather_bytes = try r.a.alloc(u8, gathered_bytes);
    const device_gather_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_gather, .len = gathered_bytes };
    const host_gather_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = host_gather, .len = gathered_bytes };
    for (0..5) |repeat| {
        try device_gather_storage.fill8(guard_pattern, r.s.handle);
        try host_gather_storage.fill8(guard_pattern, r.s.handle);
        try device_gather_buffer.fill8(0x7f, r.s.handle);
        try host_gather_buffer.fill8(0xff, r.s.handle);
        try embed.tiles4(r.s, dids, device_q, device_gather, ids.len, scale);
        try embed.tiles4(r.s, dids, host_q, host_gather, ids.len, scale);
        try r.s.synchronize();
        try device_gather_buffer.download(0, device_gather_bytes);
        try host_gather_buffer.download(0, host_gather_bytes);
        const gather_name = try std.fmt.bufPrint(&name, "{s} 512-token gather repeat {d}", .{ label, repeat + 1 });
        try expectOverwrittenBf16(gather_name, device_gather_bytes, 0x7f7f);
        try expectOverwrittenBf16(gather_name, host_gather_bytes, 0xffff);
        try check.sameBytes(gather_name, device_gather_bytes, gather);
        try check.sameBytes(gather_name, host_gather_bytes, gather);
        try expectDeviceGuards("device gather output guards", device_gather_storage, gathered_bytes, guard_bytes, guard_pattern);
        try expectDeviceGuards("mapped-host gather output guards", host_gather_storage, gathered_bytes, guard_bytes, guard_pattern);
    }
    try check.sameBytes("device token IDs remain unchanged after repeated gather", try r.back(dids, ids.len * @sizeOf(i32)), std.mem.sliceAsBytes(ids));

    try r.s.synchronize();
    try device_gather_buffer.fill8(0x7f, r.s.handle);
    try host_gather_buffer.fill8(0xff, r.s.handle);
    try r.s.synchronize();
    try cuda.graph.beginCapture(r.s, .thread_local);
    try embed.tiles4(r.s, dids, device_q, device_gather, ids.len, scale);
    try embed.tiles4(r.s, dids, host_q, host_gather, ids.len, scale);
    var gather_graph = try cuda.graph.endCapture(r.s);
    defer gather_graph.deinit();
    var gather_graph_exec = try gather_graph.instantiate();
    defer gather_graph_exec.deinit();
    for (0..2) |replay| {
        try device_gather_storage.fill8(guard_pattern, r.s.handle);
        try host_gather_storage.fill8(guard_pattern, r.s.handle);
        try device_gather_buffer.fill8(0x7f, r.s.handle);
        try host_gather_buffer.fill8(0xff, r.s.handle);
        try gather_graph_exec.launchOn(r.s);
        try r.s.synchronize();
        try device_gather_buffer.download(0, device_gather_bytes);
        try host_gather_buffer.download(0, host_gather_bytes);
        const graph_name = try std.fmt.bufPrint(&name, "{s} mapped gather CUDA graph replay {d}", .{ label, replay + 1 });
        try expectOverwrittenBf16(graph_name, device_gather_bytes, 0x7f7f);
        try expectOverwrittenBf16(graph_name, host_gather_bytes, 0xffff);
        try check.sameBytes(graph_name, device_gather_bytes, gather);
        try check.sameBytes(graph_name, host_gather_bytes, gather);
        try expectDeviceGuards("device gather output guards", device_gather_storage, gathered_bytes, guard_bytes, guard_pattern);
        try expectDeviceGuards("mapped-host gather output guards", host_gather_storage, gathered_bytes, guard_bytes, guard_pattern);
    }
    try check.sameBytes("device token IDs remain unchanged after graph replay", try r.back(dids, ids.len * @sizeOf(i32)), std.mem.sliceAsBytes(ids));

    const max_rows = a4.verifyRows();
    const input_elements = max_rows * k;
    const x = try r.bfs(input_elements, 0.2);
    const dx = try r.dev(std.mem.sliceAsBytes(x));
    const dxs = try r.dev(std.mem.sliceAsBytes(try sums(r, x, max_rows, k)));
    const dx_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = dx, .len = input_elements * @sizeOf(u16) };
    const dxs_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = dxs, .len = max_rows * (k / 64) * @sizeOf(f32) };
    const candidates = [_]usize{ 1, 2, 3, 4, 8, 16, 17, 32, 33, 64, 65, 127, 128 };
    var tested: usize = 0;
    const max_output_bytes = max_rows * n * @sizeOf(u16);
    const device_storage_ptr = try r.zeros(max_output_bytes + 2 * guard_bytes);
    const host_storage_ptr = try r.zeros(max_output_bytes + 2 * guard_bytes);
    const device_storage: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_storage_ptr, .len = max_output_bytes + 2 * guard_bytes };
    const host_storage: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = host_storage_ptr, .len = max_output_bytes + 2 * guard_bytes };
    const device_logits = device_storage_ptr + guard_bytes;
    const host_logits = host_storage_ptr + guard_bytes;
    const device_bytes = try r.a.alloc(u8, max_output_bytes);
    const host_bytes = try r.a.alloc(u8, max_output_bytes);
    for (candidates) |rows| {
        if (rows > max_rows) continue;
        const bytes = rows * n * @sizeOf(u16);
        const device_width_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_logits, .len = bytes };
        const host_width_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = host_logits, .len = bytes };
        try device_storage.fill8(guard_pattern, r.s.handle);
        try host_storage.fill8(guard_pattern, r.s.handle);
        try device_width_buffer.fill8(0x7f, r.s.handle);
        try host_width_buffer.fill8(0xff, r.s.handle);
        try a4.verify(r.s, dx, dxs, device_q, device_logits, rows);
        try a4.verify(r.s, dx, dxs, host_q, host_logits, rows);
        try r.s.synchronize();
        const device_result = device_bytes[0..bytes];
        const host_result = host_bytes[0..bytes];
        try device_width_buffer.download(0, device_result);
        try host_width_buffer.download(0, host_result);
        const verify_name = try std.fmt.bufPrint(&name, "{s} verify() tied-head rows {d}", .{ label, rows });
        try expectOverwrittenBf16(verify_name, device_result, 0x7f7f);
        try expectOverwrittenBf16(verify_name, host_result, 0xffff);
        try check.sameBytes(verify_name, host_result, device_result);
        try expectDeviceGuards("device verify output guards", device_storage, bytes, guard_bytes, guard_pattern);
        try expectDeviceGuards("mapped-host verify output guards", host_storage, bytes, guard_bytes, guard_pattern);
        tested += 1;
    }

    const zero_input = try r.a.alloc(u16, input_elements);
    @memset(zero_input, 0);
    const alternating_input = try r.a.alloc(u16, input_elements);
    for (alternating_input, 0..) |*value, i| value.* = if (i % 2 == 0) 0x3f00 else 0xbf00;
    const repeat_inputs = [_][]const u16{ zero_input, alternating_input, x };
    const repeat_rows = [_]usize{ 1, @min(16, max_rows), max_rows };
    const baseline = try r.a.alloc(u8, max_output_bytes);
    for (repeat_inputs, 0..) |input, input_case| {
        const input_sums = try sums(r, input, max_rows, k);
        try dx_buffer.upload(0, std.mem.sliceAsBytes(input));
        try dxs_buffer.upload(0, std.mem.sliceAsBytes(input_sums));
        for (repeat_rows) |rows| {
            const bytes = rows * n * @sizeOf(u16);
            for (0..5) |repeat| {
                try device_storage.fill8(guard_pattern, r.s.handle);
                try host_storage.fill8(guard_pattern, r.s.handle);
                const device_width_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = device_logits, .len = bytes };
                const host_width_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = host_logits, .len = bytes };
                try device_width_buffer.fill8(0x7f, r.s.handle);
                try host_width_buffer.fill8(0xff, r.s.handle);
                try a4.verify(r.s, dx, dxs, device_q, device_logits, rows);
                try a4.verify(r.s, dx, dxs, host_q, host_logits, rows);
                try r.s.synchronize();
                const device_result = device_bytes[0..bytes];
                const host_result = host_bytes[0..bytes];
                try device_width_buffer.download(0, device_result);
                try host_width_buffer.download(0, host_result);
                const verify_name = try std.fmt.bufPrint(&name, "{s} repeat input {d} rows {d} pass {d}", .{ label, input_case, rows, repeat + 1 });
                try expectOverwrittenBf16(verify_name, device_result, 0x7f7f);
                try expectOverwrittenBf16(verify_name, host_result, 0xffff);
                try check.sameBytes(verify_name, host_result, device_result);
                if (repeat == 0) {
                    @memcpy(baseline[0..bytes], host_result);
                } else {
                    try check.sameBytes(verify_name, host_result, baseline[0..bytes]);
                }
                try expectDeviceGuards("device verify output guards", device_storage, bytes, guard_bytes, guard_pattern);
                try expectDeviceGuards("mapped-host verify output guards", host_storage, bytes, guard_bytes, guard_pattern);
            }
        }
        try check.sameBytes("device BF16 activations remain unchanged", try r.back(dx, input_elements * @sizeOf(u16)), std.mem.sliceAsBytes(input));
        try check.sameBytes("device activation sums remain unchanged", try r.back(dxs, input_sums.len * @sizeOf(f32)), std.mem.sliceAsBytes(input_sums));
    }
    for (0..n / chunk_rows) |part| {
        const row0 = part * chunk_rows;
        const word_at = row0 * word_row_bytes;
        const table_at = row0 * table_row_bytes;
        try packed_words.download(word_at, stage_data[0..word_chunk_bytes]);
        try packed_scales.download(table_at, stage_data[word_chunk_bytes..][0..table_chunk_bytes]);
        try packed_biases.download(table_at, stage_data[word_chunk_bytes + table_chunk_bytes ..][0..table_chunk_bytes]);
        try check.sameBytes("mapped packed table words remain unchanged after execution", host_table_data[word_at..][0..word_chunk_bytes], stage_data[0..word_chunk_bytes]);
        try check.sameBytes("mapped packed table scales remain unchanged after execution", host_table_data[layout.words + table_at ..][0..table_chunk_bytes], stage_data[word_chunk_bytes..][0..table_chunk_bytes]);
        try check.sameBytes("mapped packed table biases remain unchanged after execution", host_table_data[layout.words + layout.scales + table_at ..][0..table_chunk_bytes], stage_data[word_chunk_bytes + table_chunk_bytes ..][0..table_chunk_bytes]);
    }
    try expectPattern("mapped staging prefix guard after execution", stage.bytes[0..guard_bytes], guard_pattern);
    try expectPattern("mapped staging suffix guard after execution", stage.bytes[guard_bytes + stage_bytes ..], guard_pattern);
    try expectPattern("mapped table prefix guard after execution", host_table.bytes[0..guard_bytes], guard_pattern);
    try expectPattern("mapped table suffix guard after execution", host_table.bytes[guard_bytes + table_bytes ..], guard_pattern);
    check.pass("{s}: {d} chunks, scaled token gathers and {d} supported verify() widths are byte-identical for vocab {d}, hidden width {d}", .{ label, n / chunk_rows, tested, n, k });
}

fn runHostEmbeddingShape(gpu: Gpu, n: usize, k: usize, chunk_rows: usize, label: []const u8, strict_hardware: bool) !void {
    const integrated = (try gpu.ctx.attribute(.integrated)) != 0;
    const can_map = (try gpu.ctx.attribute(.can_map_host_memory)) != 0;
    if (integrated or !can_map) {
        if (integrated) {
            std.debug.print("{s}: CUDA host embedding requires separate system and device memory; this device is integrated\n", .{label});
        } else {
            std.debug.print("{s}: CUDA device cannot map pinned host memory\n", .{label});
        }
        if (strict_hardware) return error.UnsupportedHostEmbeddingHardware;
        return;
    }
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s, .rng = prng.random() };
    defer {
        for (r.bufs.items) |*b| b.free();
        r.bufs.deinit(gpu.gpa);
    }
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack };
    var mods: [images.len]cuda.Module = undefined;
    var loaded: usize = 0;
    defer for (mods[0..loaded]) |*md| md.unload();
    for (images, &mods) |img, *md| {
        md.* = try cuda.Module.load(gpu.d, img);
        loaded += 1;
    }
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    const gb10 = (try gpu.ctx.capability()) == 121;
    var a4 = try qlinear.Affine4Kernels.resolve(gpu.d, mods[0], mods[1], mods[2], mods[3], sms, gb10);
    defer a4.deinit();
    try hostPackRowsParity(gpu, &r, &a4, n, k, chunk_rows, label);
}

pub fn runHostEmbedding(gpu: Gpu) !void {
    return runHostEmbeddingShape(gpu, gemma4.config.vocab, gemma4.config.dense31b.hidden, 2048, "affine4-host-embedding", false);
}

pub fn runHostEmbeddingCommand(gpu: Gpu, cmd: []const u8) !bool {
    if (std.mem.eql(u8, cmd, "affine4-host-embedding")) {
        try runHostEmbedding(gpu);
    } else if (std.mem.eql(u8, cmd, "affine4-host-embedding-smoke")) {
        try runHostEmbeddingSmoke(gpu);
    } else if (std.mem.eql(u8, cmd, "affine4-host-embedding-qualify")) {
        try runHostEmbeddingQualify(gpu);
    } else return false;
    return true;
}

pub fn runHostEmbeddingQualify(gpu: Gpu) !void {
    return runHostEmbeddingShape(gpu, gemma4.config.vocab, gemma4.config.dense31b.hidden, 2048, "affine4-host-embedding-qualify", true);
}

pub fn runHostEmbeddingSmoke(gpu: Gpu) !void {
    return runHostEmbeddingShape(gpu, 256, 128, 128, "affine4-host-embedding-smoke", false);
}

pub fn run(gpu: Gpu) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(29);
    var r: Rig = .{ .gpu = gpu, .a = arena.allocator(), .s = s, .rng = prng.random() };
    defer {
        for (r.bufs.items) |*b| b.free();
        r.bufs.deinit(gpu.gpa);
    }
    const kk = cuda.kernels;
    const images = [_][]const u8{ kk.qmm_group, kk.qmm_prefill, kk.lane_gemv, kk.affine4_pack };
    var mods: [images.len]cuda.Module = undefined;
    var loaded: usize = 0;
    defer for (mods[0..loaded]) |*md| md.unload();
    for (images, &mods) |img, *md| {
        md.* = try cuda.Module.load(gpu.d, img);
        loaded += 1;
    }
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    var a4 = try qlinear.Affine4Kernels.resolve(gpu.d, mods[0], mods[1], mods[2], mods[3], sms, false);
    defer a4.deinit();
    var name: [160]u8 = undefined;
    const most = row_counts[row_counts.len - 1];
    const Out = qlinear.Affine4Kernels.Out;
    for (sets) |set| {
        const k = set.k;
        const mark = r.bufs.items.len;
        defer {
            for (r.bufs.items[mark..]) |*b| b.free();
            r.bufs.shrinkRetainingCapacity(mark);
        }
        const x = try r.bfs(most * k, 1.0);
        const dx = try r.dev(std.mem.sliceAsBytes(x));
        const dxs = try r.dev(std.mem.sliceAsBytes(try sums(&r, x, most, k)));
        const qs = try r.a.alloc(qlinear.Affine4, set.ns.len);
        for (set.ns, 0..) |n, p| {
            const words = try r.a.alloc(u32, n * k / 8);
            for (words) |*w| w.* = r.rng.int(u32);
            const scales = try r.a.alloc(u16, n * k / 64);
            const biases = try r.a.alloc(u16, n * k / 64);
            for (scales, biases) |*sv, *bv| {
                sv.* = quant_ref.helpers.bf16Of((r.rng.float(f32) * 0.9 + 0.1) * 0.0025);
                bv.* = quant_ref.helpers.bf16Of(-(r.rng.float(f32) * 0.4 + 0.8) * 0.02);
            }
            const dw = try r.dev(std.mem.sliceAsBytes(words));
            const ds = try r.dev(std.mem.sliceAsBytes(scales));
            const db = try r.dev(std.mem.sliceAsBytes(biases));
            qs[p] = try weight(&r, &a4, n, k, dw, ds, db);
        }
        // decode() of each projection at 16 rows: the bits every other launch and row count must give
        const want = try r.a.alloc([]u8, set.ns.len);
        for (set.ns, qs, want) |n, q, *w| {
            const o = try r.zeros(most * n * 2);
            try a4.decode(r.s, dx, dxs, q, o, most);
            w.* = try r.back(o, most * n * 2);
        }
        const outs = try r.a.alloc(Out, set.ns.len);
        for (outs, qs, set.ns) |*e, q, n| e.* = .{ .q = q, .out = try r.zeros(most * n * 2) };
        for (row_counts) |rows| {
            for (set.ns, qs, want) |n, q, w| {
                const o = try r.zeros(rows * n * 2);
                try a4.decode(r.s, dx, dxs, q, o, rows);
                try check.sameBytes(try std.fmt.bufPrint(&name, "affine-4 [{d}, {d}]: decode() at {d} rows equals its 16-row call", .{ n, k, rows }), try r.back(o, rows * n * 2), w[0 .. rows * n * 2]);
                const one = try r.zeros(rows * n * 2);
                try a4.decodeMany(r.s, dx, dxs, &.{.{ .q = q, .out = one }}, rows);
                try check.sameBytes(try std.fmt.bufPrint(&name, "affine-4 [{d}, {d}]: one segment at {d} rows equals decode()", .{ n, k, rows }), try r.back(one, rows * n * 2), w[0 .. rows * n * 2]);
            }
            for (outs) |o| try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = o.out, .len = most * o.q.n * 2 }).fill8(0xff, r.s.handle);
            try a4.decodeMany(r.s, dx, dxs, outs, rows);
            for (outs, want, set.ns) |o, w, n|
                try check.sameBytes(try std.fmt.bufPrint(&name, "{s}: [{d}, {d}] of {d} segments at {d} rows equals decode()", .{ set.name, n, k, set.ns.len, rows }), try r.back(o.out, rows * n * 2), w[0 .. rows * n * 2]);
        }
    }
    check.pass("affine4-decode: {d} sets by {d} row counts: every row count, one segment and every set's segmented launch byte-equal to decode() at 16 rows", .{ sets.len, row_counts.len });
}
