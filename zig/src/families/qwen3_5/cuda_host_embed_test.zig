//! Host-only memory-policy regressions for mapped CUDA embeddings.
const std = @import("std");
const host = @import("cuda_host_embed.zig");

test "automatic offload follows startup and speculative peaks even when offload cannot fit the whole request" {
    const with_workspace = host.requiredBytes(100, 10, 20, 30, 25, 0, 0, 0);
    try std.testing.expect(with_workspace > 100 + 10 + 20 + 25 + host.generic_overhead);
    try std.testing.expect(host.shouldMap(false, .auto, 200, with_workspace));
    const staging_peak = host.requiredBytes(100, 200, 10, 30, 1, 0, 0, 0);
    try std.testing.expectEqual(@as(u64, 300 + host.generic_overhead), staging_peak);
    try std.testing.expect(host.shouldMap(false, .auto, 299 + host.generic_overhead, staging_peak));
    const mtp_peak = host.requiredBytes(100, 10, 20, 0, 25, 0, 80, 60);
    try std.testing.expect(mtp_peak > 100 + 10 + 20 + 25 + host.generic_overhead);
    try std.testing.expect(host.shouldMap(false, .auto, 200, mtp_peak));
    try std.testing.expect(host.shouldMap(false, .auto, 1, 1000)); // host copy is useful even if this context still cannot fit
}

test "explicit affine placement admits fixed load and startup peaks without the serving-context cache" {
    const device: u64 = 100;
    const stage: u64 = 10;
    const main_pending: u64 = 20;
    const post_warm_pending: u64 = 60;
    const part: u64 = 30;
    const temporary_cache: u64 = 25;
    const recurrent_resident: u64 = 7;
    const tables: u64 = 5;
    const load = device + stage + host.generic_overhead;
    const warmup = device + main_pending + part + temporary_cache + recurrent_resident + tables + host.generic_overhead;
    const initialized = device + main_pending + post_warm_pending + part + recurrent_resident + tables + host.generic_overhead;
    try std.testing.expect(warmup + post_warm_pending > initialized); // INT8 must not overlap the temporary warm-up cache
    try std.testing.expectEqual(@max(load, warmup, initialized), host.affineLoadPeakBytes(
        device,
        stage,
        main_pending,
        post_warm_pending,
        part,
        temporary_cache,
        recurrent_resident,
        tables,
        0,
        0,
    ));

    const vision_weights: u64 = 40;
    const vision_scratch: u64 = 50;
    const with_vision = initialized + vision_weights + vision_scratch;
    try std.testing.expectEqual(@max(load, warmup, with_vision), host.affineLoadPeakBytes(
        device,
        stage,
        main_pending,
        post_warm_pending,
        part,
        temporary_cache,
        recurrent_resident,
        tables,
        vision_weights,
        vision_scratch,
    ));
}

test "affine word scale and bias rows preserve aligned layout and checkpoint bytes" {
    const weights = @import("cuda_weights.zig");
    var g: @import("cuda_geometry.zig").Geometry = .{ .hidden = 64, .intermediate = 128, .layers = 0, .vocab = 129, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 128, .linear = @splat(false) };
    for ([_]u8{ 4, 8 }) |bits| {
        g.bits.embed = bits;
        const layout = weights.embedLayout(g);
        try std.testing.expectEqual(g.vocab * g.hidden * bits / 8, layout.word_bytes);
        try std.testing.expectEqual(g.vocab * g.hidden / 64 * 2, layout.param_bytes);
        try std.testing.expectEqual(@as(usize, 0), layout.scale_at % 256);
        try std.testing.expectEqual(@as(usize, 0), layout.bias_at % 256);
        try std.testing.expectEqual(layout.bias_at + std.mem.alignForward(usize, layout.param_bytes, 256), layout.bytes);
        try std.testing.expectEqual(layout.bytes, weights.total(g) - weights.totalWithoutEmbedding(g));

        const words = try std.testing.allocator.alloc(u8, layout.word_bytes);
        defer std.testing.allocator.free(words);
        const scales = try std.testing.allocator.alloc(u8, layout.param_bytes);
        defer std.testing.allocator.free(scales);
        const biases = try std.testing.allocator.alloc(u8, layout.param_bytes);
        defer std.testing.allocator.free(biases);
        const destination = try std.testing.allocator.alloc(u8, layout.bytes);
        defer std.testing.allocator.free(destination);
        for (words, 0..) |*byte, i| byte.* = @truncate((i *% 73 + (i / 4) *% 19) ^ 0x13);
        for (scales, 0..) |*byte, i| byte.* = @truncate((i *% 31 + (i / 2) *% 7) ^ 0x2a);
        for (biases, 0..) |*byte, i| byte.* = @truncate((i *% 47 + (i / 2) *% 11) ^ 0x3c);
        @memset(destination, 0xa5);
        try host.copyAffine(destination, words, scales, biases, layout);
        try std.testing.expectEqualSlices(u8, words, destination[0..layout.word_bytes]);
        try std.testing.expectEqualSlices(u8, scales, destination[layout.scale_at..][0..layout.param_bytes]);
        try std.testing.expectEqualSlices(u8, biases, destination[layout.bias_at..][0..layout.param_bytes]);
        try std.testing.expect(std.mem.allEqual(u8, destination[layout.word_bytes..layout.scale_at], 0xa5));
        try std.testing.expect(std.mem.allEqual(u8, destination[layout.scale_at + layout.param_bytes .. layout.bias_at], 0xa5));
        try std.testing.expect(std.mem.allEqual(u8, destination[layout.bias_at + layout.param_bytes ..], 0xa5));
        try std.testing.expectEqual(@as(u64, 0x100000), host.affinePointers(0x100000, layout).words);
        try std.testing.expectEqual(@as(u64, 0x100000) + @as(u64, @intCast(layout.scale_at)), host.affinePointers(0x100000, layout).scales);
        try std.testing.expectEqual(@as(u64, 0x100000) + @as(u64, @intCast(layout.bias_at)), host.affinePointers(0x100000, layout).biases);

        @memset(destination, 0xa5);
        try std.testing.expectError(error.EmbeddingShape, host.copyAffine(destination, words[0 .. words.len - 1], scales, biases, layout));
        try std.testing.expectError(error.EmbeddingShape, host.copyAffine(destination, words, scales[0 .. scales.len - 1], biases, layout));
        try std.testing.expectError(error.EmbeddingShape, host.copyAffine(destination, words, scales, biases[0 .. biases.len - 1], layout));
        try std.testing.expectError(error.EmbeddingShape, host.copyAffine(destination[0 .. destination.len - 1], words, scales, biases, layout));
        try std.testing.expect(std.mem.allEqual(u8, destination, 0xa5));
    }
}

const MappingTest = struct {
    const Context = struct {
        address: u64 = 0x1000,
        fail_mapping: bool = false,
        frees: usize = 0,
    };
    const Host = struct {
        context: *Context,

        pub fn device(allocation: Host) error{Mapping}!u64 {
            if (allocation.context.fail_mapping) return error.Mapping;
            return allocation.context.address;
        }
        pub fn free(allocation: *Host) void {
            allocation.context.frees += 1;
            allocation.* = undefined;
        }
    };
    const Engine = struct {
        d: *Context,
        host_embed: ?Host = null,
        host_embed_device: ?u64 = null,
    };
    const Alloc = struct {
        fn mapped(context: *Context, _: usize) error{OutOfMemory}!Host {
            return .{ .context = context };
        }
        fn fail(_: *Context, _: usize) error{OutOfMemory}!Host {
            return error.OutOfMemory;
        }
    };
    const Report = struct {
        threadlocal var format: []const u8 = "";
        threadlocal var bytes: usize = 0;
        threadlocal var reason: []const u8 = "";

        fn capture(format_: []const u8, bytes_: usize, reason_: []const u8) void {
            format = format_;
            bytes = bytes_;
            reason = reason_;
        }
    };
};

test "failed pinned allocation leaves no host embedding owner behind" {
    var context: MappingTest.Context = .{};
    var fake: MappingTest.Engine = .{ .d = &context };
    const fit: host.Fit = .{ .room = null, .context = 1, .drafter = null, .residency = .host };
    try std.testing.expectError(error.EmbeddingHostAllocationFailed, host.allocateHostUsing(
        &fake,
        fit,
        4096,
        "test",
        MappingTest.Alloc.fail,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expect(fake.host_embed == null);
    try std.testing.expect(fake.host_embed_device == null);
    try std.testing.expectEqualStrings("test", MappingTest.Report.format);
    try std.testing.expectEqual(@as(usize, 4096), MappingTest.Report.bytes);
    try std.testing.expectEqualStrings("OutOfMemory", MappingTest.Report.reason);
}

test "automatic pinned allocation failure falls back without claiming host rows" {
    var context: MappingTest.Context = .{};
    var fake: MappingTest.Engine = .{ .d = &context };
    const fit: host.Fit = .{ .room = null, .context = 1, .drafter = null, .residency = .auto };
    try std.testing.expect(!try host.allocateHostUsing(
        &fake,
        fit,
        4096,
        "test",
        MappingTest.Alloc.fail,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expect(fake.host_embed == null);
    try std.testing.expect(fake.host_embed_device == null);
    try std.testing.expectEqualStrings("test", MappingTest.Report.format);
    try std.testing.expectEqual(@as(usize, 4096), MappingTest.Report.bytes);
    try std.testing.expectEqualStrings("OutOfMemory", MappingTest.Report.reason);
}

test "mapped-address failures free the pin, refuse explicit host, and let auto fall back" {
    var context: MappingTest.Context = .{ .fail_mapping = true };
    var fake: MappingTest.Engine = .{ .d = &context };
    const host_fit: host.Fit = .{ .room = null, .context = 1, .drafter = null, .residency = .host };
    const auto_fit: host.Fit = .{ .room = null, .context = 1, .drafter = null, .residency = .auto };
    try std.testing.expectError(error.EmbeddingHostMappingFailed, host.allocateHostUsing(
        &fake,
        host_fit,
        4096,
        "test",
        MappingTest.Alloc.mapped,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expectEqual(@as(usize, 1), context.frees);
    try std.testing.expect(fake.host_embed == null);
    try std.testing.expect(fake.host_embed_device == null);
    try std.testing.expectEqualStrings("Mapping", MappingTest.Report.reason);

    try std.testing.expect(!try host.allocateHostUsing(
        &fake,
        auto_fit,
        4096,
        "test",
        MappingTest.Alloc.mapped,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expectEqual(@as(usize, 2), context.frees);
    try std.testing.expect(fake.host_embed == null);
    try std.testing.expect(fake.host_embed_device == null);
    try std.testing.expectEqualStrings("Mapping", MappingTest.Report.reason);

    context.fail_mapping = false;
    context.address = 0;
    try std.testing.expectError(error.EmbeddingHostMappingFailed, host.allocateHostUsing(
        &fake,
        host_fit,
        4096,
        "test",
        MappingTest.Alloc.mapped,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expectEqual(@as(usize, 3), context.frees);
    try std.testing.expectEqualStrings("driver returned a null device address", MappingTest.Report.reason);

    context.address = 0x1234;
    try std.testing.expect(try host.allocateHostUsing(
        &fake,
        host_fit,
        4096,
        "test",
        MappingTest.Alloc.mapped,
        MappingTest.Report.capture,
        MappingTest.Report.capture,
    ));
    try std.testing.expectEqual(@as(u64, 0x1234), fake.host_embed_device.?);
    try std.testing.expect(fake.host_embed != null);
    if (fake.host_embed) |*buffer| buffer.free();
    fake.host_embed = null;
    fake.host_embed_device = null;
    try std.testing.expectEqual(@as(usize, 4), context.frees);
}
