//! Host controls for Vulkan memory operands, subgroup scans and native BF16 emission.
const std = @import("std");
const spv = @import("spv.zig");
const gpu = @import("gpu.zig");
const math = @import("kernels_math.zig");
const ops = @import("kernels_ops.zig");
const ergo = @import("kernels_ergo.zig");
const ink = @import("kernels_inkling2.zig");
const t = std.testing;

fn memoryFixture() ![]u32 {
    var b = spv.Builder.init(t.allocator, 32, 1, 1);
    defer b.deinit();
    const shared = b.declareWorkgroupArray(b.typeF32(), 4);
    const src = b.loadSlot(0);
    const dst = b.loadSlot(1);
    const zero = b.constU32(0);
    b.storeWorkgroup(shared, zero, b.loadF32(src));
    b.workgroupBarrier();
    b.storeF32(dst, b.loadWorkgroup(shared, zero));
    return b.finish();
}

test "GB10 control: PSB and workgroup load/store operands are non-private" {
    const words = try memoryFixture();
    defer t.allocator.free(words);
    var pointer_types = std.AutoHashMap(u32, u32).init(t.allocator);
    defer pointer_types.deinit();
    var values = std.AutoHashMap(u32, u32).init(t.allocator);
    defer values.deinit();
    var psb: usize = 0;
    var workgroup: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        try t.expect(wc > 0 and pos + wc <= words.len);
        if (op == spv.Op.type_pointer) {
            try pointer_types.put(words[pos + 1], words[pos + 2]);
        } else if (op == spv.Op.variable or op == spv.Op.access_chain or op == spv.Op.convert_u_to_ptr) {
            try values.put(words[pos + 2], words[pos + 1]);
        } else if (op == spv.Op.load or op == spv.Op.store) {
            const is_load = op == spv.Op.load;
            const ptr = words[pos + @as(usize, if (is_load) 3 else 1)];
            if (values.get(ptr)) |ty| {
                if (pointer_types.get(ty)) |storage| {
                    if (storage == spv.StorageClass.physical_storage_buffer or storage == spv.StorageClass.workgroup) {
                        const flags: usize = if (is_load) 4 else 3;
                        try t.expect(wc > flags);
                        try t.expect((words[pos + flags] & spv.MemoryOperands.non_private_pointer) != 0);
                        if (storage == spv.StorageClass.workgroup) workgroup += 1 else psb += 1;
                    }
                }
            }
        }
        pos += wc;
    }
    try t.expectEqual(@as(usize, 2), psb);
    try t.expectEqual(@as(usize, 2), workgroup);
}

test "GB10 control: argmax has four-wide loads and subgroup scan barriers" {
    const words = try ops.buildArgmaxF32(t.allocator);
    defer t.allocator.free(words);
    var constants = std.AutoHashMap(u32, u32).init(t.allocator);
    defer constants.deinit();
    var vec4 = std.AutoHashMap(u32, void).init(t.allocator);
    defer vec4.deinit();
    var vectors: usize = 0;
    var barriers: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == spv.Op.type_vector and words[pos + 3] == 4) try vec4.put(words[pos + 1], {});
        if (op == spv.Op.constant and wc == 4) try constants.put(words[pos + 2], words[pos + 3]);
        if (op == spv.Op.load and vec4.contains(words[pos + 1])) vectors += 1;
        if (op == spv.Op.control_barrier and constants.get(words[pos + 1]) == spv.Scope.subgroup) barriers += 1;
        pos += wc;
    }
    try t.expect(vectors > 0);
    try t.expect(barriers >= 2);
}

test "GB10 control: native BF16 GEMM declares both BF16 capabilities" {
    if (comptime @hasDecl(math, "buildGemmWmmaBf16Native")) {
        const words = try math.buildGemmWmmaBf16Native(t.allocator);
        defer t.allocator.free(words);
        var bf16 = false;
        var matrix = false;
        var pos: usize = 5;
        while (pos < words.len) : (pos += words[pos] >> 16) {
            if (@as(u16, @truncate(words[pos])) == spv.Op.capability) {
                bf16 = bf16 or words[pos + 1] == 5116;
                matrix = matrix or words[pos + 1] == 5118;
            }
        }
        try t.expect(bf16 and matrix);
    } else return error.NativeBf16KernelMissing;
}

test "GB10 control: failed command buffers block dispatch and submission" {
    if (comptime @hasField(gpu.CommandBuffer, "failed") and @hasField(gpu.Encoder, "failed")) {
        var ctx: gpu.Context = undefined;
        const cb = gpu.CommandBuffer{ .ctx = &ctx, .handle = @ptrFromInt(1), .failed = true };
        var enc = cb.beginCompute();
        try t.expect(enc.failed);
        enc.setPipeline(.{ .handle = 0x9999 });
        enc.dispatchGroups(1, 1, 1);
        try t.expect(enc.failed);
        try t.expectError(error.SubmitFailed, cb.commit());
    } else return error.FailedCommandStateMissing;
}

fn exportWords(comptime name: []const u8, words: []u32) !void {
    defer t.allocator.free(words);
    try spv.validateModule(words);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(words), &digest, .{});
    std.debug.print("GB10_SHADER {s} {s}\n", .{ name, std.fmt.bytesToHex(digest, .lower) });
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = "zig-out/gb10-spv/" ++ name ++ ".spv", .data = std.mem.sliceAsBytes(words) });
}

test "GB10 export: actual shader modules before and after owner moves" {
    if (comptime @hasDecl(math, "buildGemmWmmaBf16Native") and @hasDecl(ops, "buildF32ToBf16")) {
        try std.Io.Dir.cwd().createDirPath(t.io, "zig-out/gb10-spv");
        const a = t.allocator;
        const plain = .{
            .{ "bf16-native", math.buildGemmWmmaBf16Native },          .{ "bf16-emulated", math.buildGemmWmmaBf16 },
            .{ "f16-nn", math.buildGemmWmmaF16NN },                    .{ "f16-nt", math.buildGemmWmmaF16NT },
            .{ "argmax", ops.buildArgmaxF32 },                         .{ "f32-bf16", ops.buildF32ToBf16 },
            .{ "f32-f16", ops.buildF32ToF16 },                         .{ "f16-f32", ops.buildF16ToF32 },
            .{ "ergo-rms", ergo.spvErgoRmsNormBf16 },                  .{ "ergo-residual", ergo.spvErgoResidualNorm },
            .{ "ergo-qk", ergo.spvErgoQkNormInterleavedRope },         .{ "ergo-router", ergo.spvErgoSigmoidTopkRouter },
            .{ "ergo-relu", ergo.spvErgoRelu2 },                       .{ "ergo-expert", ergo.spvErgoExpertRmsNormSum },
            .{ "ink-prefill-bn64", ink.buildInk2AttnPrefillWmmaBn64 },
        };
        inline for (plain) |entry| try exportWords(entry[0], try entry[1](a));
        inline for (.{ .f32, .f16, .bf16 }, .{ "f32", "f16", "bf16" }) |dtype, name| {
            try exportWords("rms-" ++ name, try ops.buildRmsNorm(a, dtype));
            try exportWords("add-rms-" ++ name, try ops.buildAddRmsNorm(a, dtype));
        }
        try exportWords("q4-wmma", try math.buildGemmWmmaQ4(a, 64, true));
        try exportWords("q8-wmma", try math.buildGemmWmmaQ8(a, 64, true));
        try exportWords("memory-fixture", try memoryFixture());
    } else return error.NativeBf16KernelMissing;
}
