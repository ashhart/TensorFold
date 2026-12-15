//! Host contract for the fused HC/MTP library: pinned bytes, entrypoints, argument layouts and launch admission.
const std = @import("std");
const src = @import("metal_hc_mtp_sources.zig");
const t = std.testing;

fn hex(text: []const u8) [64]u8 {
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &sum, .{});
    return std.fmt.bytesToHex(sum, .lower);
}

test "Qwen4 fused HC/MTP sources: assembled bytes match the pinned digest and splice the header once" {
    try t.expectEqualStrings(src.digest, &hex(src.source));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src.source, src.header));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, src.source, "// TF_WEIGHT_ONLY_HEADER"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src.source, "#include <metal_stdlib>"));
    var cursor: usize = 0;
    for (src.parts) |part| {
        const at = std.mem.indexOfPos(u8, src.source, cursor, part) orelse return error.TestPartMissing;
        cursor = at + part.len;
    }
    try t.expectEqual(src.source.len, cursor);
    try @import("metal_control.zig").audit(src.source);
    try t.expect(std.mem.indexOf(u8, src.source, "getenv") == null);
}

const Found = struct { function: []const u8, max_threads: u32, buffers: u32 };
fn kernelAt(text: []const u8, start: usize) !Found {
    const tag = "[[kernel]] void ";
    const line = std.mem.lastIndexOfScalar(u8, text[0..start], '\n') orelse 0;
    const attr = "[[max_total_threads_per_threadgroup(";
    const a = std.mem.indexOfPos(u8, text, line, attr) orelse return error.TestThreadsMissing;
    if (a > start) return error.TestThreadsMissing;
    const a_end = std.mem.indexOfScalarPos(u8, text, a, ')').?;
    const name_end = std.mem.indexOfScalarPos(u8, text, start, '(').?;
    const body = std.mem.indexOfPos(u8, text, name_end, ") {") orelse return error.TestSignature;
    const signature = text[name_end..body];
    var seen: u64 = 0;
    var count: u32 = 0;
    var cursor: usize = 0;
    while (std.mem.indexOfPos(u8, signature, cursor, "[[buffer(")) |b| {
        const close = std.mem.indexOfScalarPos(u8, signature, b, ')').?;
        const slot = try std.fmt.parseInt(u6, signature[b + 9 .. close], 10);
        if (seen & (@as(u64, 1) << slot) != 0) return error.TestBufferRepeated;
        seen |= @as(u64, 1) << slot;
        count += 1;
        cursor = close;
    }
    if (seen != (@as(u64, 1) << @intCast(count)) - 1) return error.TestBufferGap;
    return .{ .function = text[start + tag.len .. name_end], .max_threads = try std.fmt.parseInt(u32, text[a + attr.len .. a_end], 10), .buffers = count };
}

test "Qwen4 fused HC/MTP sources: every entrypoint, thread cap and dense buffer table is declared in order" {
    var cursor: usize = 0;
    var index: usize = 0;
    const kernels = std.enums.values(src.Kernel);
    while (std.mem.indexOfPos(u8, src.source, cursor, "[[kernel]] void ")) |at| : (index += 1) {
        const found = try kernelAt(src.source, at);
        try t.expect(index < kernels.len);
        const want = src.entry(kernels[index]);
        try t.expectEqualStrings(want.function, found.function);
        try t.expectEqual(want.max_threads, found.max_threads);
        try t.expectEqual(want.buffers, found.buffers);
        cursor = at + 1;
    }
    try t.expectEqual(kernels.len, index);
    for (kernels) |kernel| {
        const call = try std.fmt.allocPrint(t.allocator, "{s}(", .{src.entry(kernel).function});
        defer t.allocator.free(call);
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, src.source, call));
    }
}

fn layout(comptime T: type, metal: []const u8) !void {
    const open = try std.fmt.allocPrint(t.allocator, "struct {s} {{ ", .{metal});
    defer t.allocator.free(open);
    const at = std.mem.indexOf(u8, src.source, open) orelse return error.TestStructMissing;
    const end = std.mem.indexOfPos(u8, src.source, at, " };").?;
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(t.allocator);
    var kinds: std.ArrayList([]const u8) = .empty;
    defer kinds.deinit(t.allocator);
    var decls = std.mem.tokenizeScalar(u8, src.source[at + open.len .. end], ';');
    while (decls.next()) |raw| {
        const decl = std.mem.trim(u8, raw, " ");
        const space = std.mem.indexOfScalar(u8, decl, ' ').?;
        var fields = std.mem.tokenizeAny(u8, decl[space + 1 ..], ", ");
        while (fields.next()) |field| {
            try names.append(t.allocator, field);
            try kinds.append(t.allocator, decl[0..space]);
        }
    }
    const info = @typeInfo(T).@"struct";
    try t.expectEqual(info.field_names.len, names.items.len);
    inline for (info.field_names, info.field_types, 0..) |field, Field, i| {
        const want = switch (Field) {
            u32 => field,
            f32 => field,
            [16]u32 => field ++ "[16]",
            else => @compileError("unexpected fused argument field type"),
        };
        try t.expectEqualStrings(want, names.items[i]);
        try t.expectEqualStrings(if (Field == f32) "float" else "uint", kinds.items[i]);
    }
}

test "Qwen4 fused HC/MTP sources: host argument structs match the Metal field order, types and sizes" {
    try layout(src.HcNormP, "TfHcNormP");
    try layout(src.HcWbNormP, "TfHcWbNormP");
    try layout(src.HcMoeMixWbNormP, "TfHcMoeMixWbNormP");
    try layout(src.HcDownInjP, "TfHcDownInjP");
    try layout(src.HcUpMixP, "TfHcUpMixP");
    try layout(src.MtpRouteP, "TfMtpRouteP");
    try layout(src.MtpMoeP, "TfMtpMoeP");
    try layout(src.MtpEmbedNormP, "TfMtpEmbedNormP");
    try layout(src.EmbedStreamsP, "TfEmbedStreamsP");
    inline for (.{ src.HcNormP, src.MtpRouteP, src.MtpMoeP }) |T| try t.expectEqual(16, @sizeOf(T));
    inline for (.{ src.HcWbNormP, src.HcMoeMixWbNormP, src.HcDownInjP, src.HcUpMixP, src.MtpEmbedNormP }) |T| try t.expectEqual(32, @sizeOf(T));
    try t.expectEqual(96, @sizeOf(src.EmbedStreamsP));
}

fn fits(kernel: src.Kernel, launch: src.Launch) !void {
    for (launch.groups) |g| try t.expect(g > 0);
    try t.expect(launch.threads > 0 and launch.threads % 32 == 0);
    try t.expect(launch.threads <= src.entry(kernel).max_threads);
}

test "Qwen4 fused HC/MTP launch geometry: decode and verify shapes" {
    const q8: u32 = @backingInt(src.Format.q8_g64);
    const bf16: u32 = @backingInt(src.Format.bf16);
    var l = try src.hcNorm(.{ .rows = 3, .hidden = 2048, .streams = 4, .eps = 1e-6 });
    try fits(.hc_norm, l);
    try t.expectEqual([3]u32{ 4, 3, 1 }, l.groups);
    l = try src.hcWbNorm(.{ .rows = 1, .hidden = 2048, .streams = 4, .round_mid = 1, .eps = 1e-6 });
    try fits(.hc_wb_norm, l);
    try t.expectEqual(@as(u32, 512), l.threads);
    l = try src.hcWbNorm(.{ .rows = 1, .hidden = 5120, .streams = 8, .round_mid = 0, .eps = 1e-6 });
    try t.expectEqual(@as(u32, 256), l.threads);
    l = try src.hcMoeMixWbNorm(.{ .rows = 2, .hidden = 2048, .streams = 4, .top = 8, .round_mid = 0, .eps = 1e-6 });
    try fits(.hc_moe_mix_wb_norm, l);
    try t.expectEqual([3]u32{ 4, 2, 1 }, l.groups);
    l = try src.hcDownInjectAct(.{ .rows = 1, .k = 8192, .n_down = 256, .n_inj = 5, .format = q8, .streams = 4 });
    try fits(.hc_down_inject_act, l);
    try t.expectEqual([3]u32{ 131, 1, 1 }, l.groups);
    l = try src.hcDownInjectAct(.{ .rows = 5, .k = 8192, .n_down = 256, .n_inj = 4, .format = bf16, .streams = 4 });
    try t.expectEqual([3]u32{ 260, 2, 1 }, l.groups);
    l = try src.hcUpMix(.{ .rows = 1, .hidden = 2048, .k = 256, .streams = 4, .format = q8 });
    try fits(.hc_up_mix, l);
    try t.expectEqual([3]u32{ 256, 1, 1 }, l.groups);
    l = try src.hcUpMix(.{ .rows = 9, .hidden = 2050, .k = 256, .streams = 4, .format = bf16 });
    try t.expectEqual([3]u32{ 257, 3, 1 }, l.groups);
    l = try src.mtpRoute(.{ .width = 256, .top_k = 8 });
    try fits(.mtp_route, l);
    try t.expectEqual([3]u32{ 1, 1, 1 }, l.groups);
    const moe: src.MtpMoeP = .{ .k = 2048, .inter = 768, .hidden = 2048, .top_k = 8 };
    l = try src.mtpGuSwiglu(moe, 256);
    try fits(.mtp_gu_swiglu, l);
    try t.expectEqual([3]u32{ 192, 8, 1 }, l.groups);
    l = try src.mtpDownMix(moe, 256);
    try fits(.mtp_down_mix, l);
    try t.expectEqual([3]u32{ 512, 1, 1 }, l.groups);
    try src.mtpChain(.{ .width = 256, .top_k = 8 }, moe, 256);
    l = try src.mtpEmbedNorm(.{ .rows = 4, .hidden = 2048, .group = 64, .format = q8, .tok_offset = 12, .eps = 1e-6 }, 151_936);
    try fits(.mtp_embed_norm, l);
    try t.expectEqual([3]u32{ 4, 1, 1 }, l.groups);
    l = try src.embedStreams(.{ .rows = 16, .hidden = 2048, .streams = 4, .group = 64, .format = q8, .use_buf = 0, .tok_offset = 0, .vocab = 151_936 });
    try fits(.embed_streams, l);
    l = try src.bufCopy(257);
    try fits(.buf_copy, l);
    try t.expectEqual([3]u32{ 2, 1, 1 }, l.groups);
}

test "Qwen4 fused HC/MTP launch geometry: unsupported shapes and 32-bit index overflow refuse" {
    const Shape = error.Qwen4FusedShape;
    const Overflow = error.Qwen4FusedOverflow;
    const max = std.math.maxInt(u32);
    const q8: u32 = @backingInt(src.Format.q8_g64);
    try t.expectError(Shape, src.hcNorm(.{ .rows = 0, .hidden = 2048, .streams = 4, .eps = 1e-6 }));
    try t.expectError(Shape, src.hcNorm(.{ .rows = 1, .hidden = 2048, .streams = 4, .eps = std.math.nan(f32) }));
    try t.expectError(Overflow, src.hcNorm(.{ .rows = 1, .hidden = 1 << 30, .streams = 4, .eps = 1e-6 }));
    try t.expectError(Shape, src.hcWbNorm(.{ .rows = 1, .hidden = 2048, .streams = 4, .round_mid = 2, .eps = 1e-6 }));
    try t.expectError(Overflow, src.hcWbNorm(.{ .rows = 1, .hidden = 1 << 31, .streams = 2, .round_mid = 0, .eps = 1e-6 }));
    try t.expectError(Shape, src.hcMoeMixWbNorm(.{ .rows = 1, .hidden = 2048, .streams = 4, .top = 0, .round_mid = 0, .eps = 1e-6 }));
    try t.expectError(Shape, src.hcDownInjectAct(.{ .rows = 1, .k = 8192, .n_down = 256, .n_inj = 4, .format = 1, .streams = 4 }));
    try t.expectError(Shape, src.hcDownInjectAct(.{ .rows = 1, .k = 8200, .n_down = 256, .n_inj = 4, .format = q8, .streams = 4 }));
    try t.expectError(Shape, src.hcDownInjectAct(.{ .rows = 2, .k = 8196, .n_down = 256, .n_inj = 4, .format = 0, .streams = 4 }));
    try t.expectError(Shape, src.hcDownInjectAct(.{ .rows = 1, .k = 8192, .n_down = 0, .n_inj = 0, .format = q8, .streams = 4 }));
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = 1, .k = 64, .n_down = max, .n_inj = 1, .format = q8, .streams = 4 }));
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = 1, .k = 64, .n_down = max, .n_inj = 0, .format = q8, .streams = 4 }));
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = max - 1, .k = 64, .n_down = 4, .n_inj = 0, .format = q8, .streams = 4 }));
    try t.expectError(Shape, src.hcUpMix(.{ .rows = 1, .hidden = 2048, .k = 128, .streams = 4, .format = q8 }));
    try t.expectError(Overflow, src.hcUpMix(.{ .rows = 1, .hidden = max - 6, .k = 256, .streams = 1, .format = q8 }));
    try t.expectError(Overflow, src.hcUpMix(.{ .rows = 1, .hidden = 1 << 30, .k = 256, .streams = 4, .format = q8 }));
    try t.expectError(Shape, src.mtpRoute(.{ .width = 257, .top_k = 8 }));
    try t.expectError(Shape, src.mtpRoute(.{ .width = 256, .top_k = 17 }));
    try t.expectError(Shape, src.mtpRoute(.{ .width = 4, .top_k = 8 }));
    try t.expectError(Shape, src.mtpRoute(.{ .width = 256, .top_k = 0 }));
    const moe: src.MtpMoeP = .{ .k = 2048, .inter = 768, .hidden = 2048, .top_k = 8 };
    try t.expectError(Shape, src.mtpGuSwiglu(.{ .k = 2044, .inter = 768, .hidden = 2048, .top_k = 8 }, 256));
    try t.expectError(Shape, src.mtpDownMix(.{ .k = 2048, .inter = 764, .hidden = 2048, .top_k = 8 }, 256));
    try t.expectError(Shape, src.mtpGuSwiglu(moe, 4));
    try t.expectError(Overflow, src.mtpGuSwiglu(.{ .k = 2048, .inter = 1 << 31, .hidden = 2048, .top_k = 8 }, 256));
    try t.expectError(Overflow, src.mtpDownMix(.{ .k = 1 << 31, .inter = 1 << 24, .hidden = 2048, .top_k = 8 }, 256));
    try t.expectError(Shape, src.mtpChain(.{ .width = 128, .top_k = 8 }, moe, 256));
    try t.expectError(Shape, src.mtpChain(.{ .width = 256, .top_k = 4 }, moe, 256));
    try t.expectError(Shape, src.mtpEmbedNorm(.{ .rows = 1, .hidden = 2048, .group = 0, .format = q8, .tok_offset = 0, .eps = 1e-6 }, 100));
    try t.expectError(Shape, src.mtpEmbedNorm(.{ .rows = 1, .hidden = 2050, .group = 64, .format = q8, .tok_offset = 0, .eps = 1e-6 }, 100));
    try t.expectError(Overflow, src.mtpEmbedNorm(.{ .rows = 2, .hidden = 2048, .group = 64, .format = q8, .tok_offset = max - 1, .eps = 1e-6 }, 100));
    try t.expectError(Shape, src.embedStreams(.{ .rows = 17, .hidden = 2048, .streams = 4, .group = 64, .format = q8, .use_buf = 0, .tok_offset = 0, .vocab = 100 }));
    try t.expectError(Shape, src.embedStreams(.{ .rows = 1, .hidden = 2048, .streams = 4, .group = 64, .format = q8, .use_buf = 2, .tok_offset = 0, .vocab = 100 }));
    try t.expectError(Shape, src.embedStreams(.{ .rows = 1, .hidden = 2048, .streams = 4, .group = 64, .format = q8, .use_buf = 0, .tok_offset = 0, .vocab = 0 }));
    try t.expectError(Overflow, src.embedStreams(.{ .rows = 4, .hidden = 2048, .streams = 4, .group = 64, .format = q8, .use_buf = 1, .tok_offset = max - 2, .vocab = 100 }));
    try t.expectError(Shape, src.bufCopy(0));
    try t.expectError(Overflow, src.bufCopy(max - 254));
    _ = try src.bufCopy(max - 255);
}

/// Whether the text before `at` in its kernel opens a still-open block on a line that tests the Q8 format.
fn underQ8(text: []const u8, at: usize) bool {
    const kernel = std.mem.lastIndexOf(u8, text[0..at], "[[kernel]]") orelse return false;
    var depth: usize = 0;
    var i = at;
    while (i > kernel) {
        i -= 1;
        switch (text[i]) {
            '}' => depth += 1,
            '{' => if (depth > 0) {
                depth -= 1;
            } else {
                const line = std.mem.lastIndexOfScalar(u8, text[0..i], '\n') orelse 0;
                if (std.mem.indexOf(u8, text[line..i], "if (p.format == 2u)") != null) return true;
            },
            else => {},
        }
    }
    return false;
}

test "Qwen4 fused HC/MTP launch geometry: a wider BF16 embedding with group 0 never divides by its group" {
    const bf16: u32 = @backingInt(src.Format.bf16);
    for ([_]u32{ 2048, 2560, 5120 }) |hidden| {
        const l = try src.mtpEmbedNorm(.{ .rows = 1, .hidden = hidden, .group = 0, .format = bf16, .tok_offset = 0, .eps = 1e-6 }, 1);
        try fits(.mtp_embed_norm, l);
        _ = try src.embedStreams(.{ .rows = 1, .hidden = hidden, .streams = 4, .group = 0, .format = bf16, .use_buf = 0, .tok_offset = 0, .vocab = 1 });
    }
    var divisions: usize = 0;
    for (src.parts) |part| { // the fused kernels; the shared weight-only header's own helper is not one of them
        var cursor: usize = 0;
        while (std.mem.indexOfPos(u8, part, cursor, "/ p.group")) |at| : (cursor = at + 1) {
            divisions += 1;
            if (!underQ8(part, at)) {
                const line = std.mem.lastIndexOfScalar(u8, part[0..at], '\n').?;
                std.debug.print("unguarded group division: {s}\n", .{std.mem.trim(u8, part[line..at], " \n")});
                return error.TestUnguardedGroupDivision;
            }
        }
    }
    try t.expect(divisions >= 5);
    try t.expect(!underQ8("[[kernel]] void f() { const uint g = D / p.group; }", 40));
    try t.expect(underQ8("[[kernel]] void f() { if (p.format == 2u) { const uint g = D / p.group; } }", 58));
}

test "Qwen4 fused HC/MTP launch geometry: strided uint loop counters near u32 max refuse before they wrap" {
    const Overflow = error.Qwen4FusedOverflow;
    const max = std.math.maxInt(u32);
    const q8: u32 = @backingInt(src.Format.q8_g64);
    const bf16: u32 = @backingInt(src.Format.bf16);
    // The three witnesses: lane 0 reaches 4294967040 (256-step) or 4294965248 (2048-step), below the extent.
    try t.expectError(Overflow, src.hcNorm(.{ .rows = 1, .hidden = max, .streams = 1, .eps = 0 }));
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = 1, .k = max - 7, .n_down = 1, .n_inj = 0, .format = bf16, .streams = 1 }));
    try t.expectError(Overflow, src.mtpGuSwiglu(.{ .k = max - 7, .inter = 8, .hidden = 1, .top_k = 1 }, 1));
    // Each loop's largest admitted extent is u32 max less (step - 1); one step-sized unit past it refuses.
    _ = try src.hcNorm(.{ .rows = 1, .hidden = max - 255, .streams = 1, .eps = 0 });
    try t.expectError(Overflow, src.hcNorm(.{ .rows = 1, .hidden = max - 254, .streams = 1, .eps = 0 }));
    _ = try src.hcWbNorm(.{ .rows = 1, .hidden = max - 255, .streams = 1, .round_mid = 0, .eps = 0 });
    try t.expectError(Overflow, src.hcWbNorm(.{ .rows = 1, .hidden = max - 254, .streams = 1, .round_mid = 0, .eps = 0 }));
    _ = try src.hcMoeMixWbNorm(.{ .rows = 1, .hidden = max - 255, .streams = 1, .top = 1, .round_mid = 0, .eps = 0 });
    try t.expectError(Overflow, src.hcMoeMixWbNorm(.{ .rows = 1, .hidden = max - 254, .streams = 1, .top = 1, .round_mid = 0, .eps = 0 }));
    _ = try src.hcDownInjectAct(.{ .rows = 1, .k = max - 2047, .n_down = 1, .n_inj = 0, .format = bf16, .streams = 1 });
    _ = try src.hcDownInjectAct(.{ .rows = 2, .k = max - 2047, .n_down = 1, .n_inj = 0, .format = bf16, .streams = 1 });
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = 2, .k = max - 2039, .n_down = 1, .n_inj = 0, .format = bf16, .streams = 1 }));
    // Q8 on one row strides 4096 (16 codes a lane); on more rows it strides 2048 like BF16.
    _ = try src.hcDownInjectAct(.{ .rows = 2, .k = max - 2047, .n_down = 1, .n_inj = 0, .format = q8, .streams = 1 });
    try t.expectError(Overflow, src.hcDownInjectAct(.{ .rows = 1, .k = max - 2047, .n_down = 1, .n_inj = 0, .format = q8, .streams = 1 }));
    _ = try src.hcDownInjectAct(.{ .rows = 1, .k = max - 4095, .n_down = 1, .n_inj = 0, .format = q8, .streams = 1 });
    _ = try src.mtpGuSwiglu(.{ .k = max - 255, .inter = 8, .hidden = 1, .top_k = 1 }, 1);
    try t.expectError(Overflow, src.mtpDownMix(.{ .k = max - 247, .inter = 8, .hidden = 1, .top_k = 1 }, 1));
    try t.expectError(Overflow, src.mtpChain(.{ .width = 1, .top_k = 1 }, .{ .k = max - 7, .inter = 8, .hidden = 1, .top_k = 1 }, 1));
    _ = try src.mtpEmbedNorm(.{ .rows = 1, .hidden = max - 255, .group = 0, .format = bf16, .tok_offset = 0, .eps = 0 }, 1);
    try t.expectError(Overflow, src.mtpEmbedNorm(.{ .rows = 1, .hidden = max - 254, .group = 0, .format = bf16, .tok_offset = 0, .eps = 0 }, 1));
    _ = try src.embedStreams(.{ .rows = 1, .hidden = max - 255, .streams = 1, .group = 0, .format = bf16, .use_buf = 0, .tok_offset = 0, .vocab = 1 });
    try t.expectError(Overflow, src.embedStreams(.{ .rows = 1, .hidden = max - 254, .streams = 1, .group = 0, .format = bf16, .use_buf = 0, .tok_offset = 0, .vocab = 1 }));
}
