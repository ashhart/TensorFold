//! kernels math implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_math.zig");
const buildFwht128 = module_owner.buildFwht128;
const buildGemmQ4 = module_owner.buildGemmQ4;
const buildGemmSimdF16 = module_owner.buildGemmSimdF16;
const buildGemmWmmaBf16 = module_owner.buildGemmWmmaBf16;
const buildGemmWmmaBf16Native = module_owner.buildGemmWmmaBf16Native;
const buildGemmWmmaF16 = module_owner.buildGemmWmmaF16;
const buildGemmWmmaF16NN = module_owner.buildGemmWmmaF16NN;
const buildGemmWmmaF16NT = module_owner.buildGemmWmmaF16NT;
const buildGemmWmmaQ4 = module_owner.buildGemmWmmaQ4;
const buildGemmWmmaQ8 = module_owner.buildGemmWmmaQ8;
const buildGemvBf16 = module_owner.buildGemvBf16;
const buildGemvF16 = module_owner.buildGemvF16;
const buildGemvQ4 = module_owner.buildGemvQ4;
const buildGemvQ8 = module_owner.buildGemvQ8;
const buildGemvTfq3 = module_owner.buildGemvTfq3;
const buildQ4DequantF16 = module_owner.buildQ4DequantF16;
test "validate all math kernels spirv modules" {
    const a = std.testing.allocator;
    const k1 = try buildGemvF16(a);
    defer a.free(k1);
    try spv.validateModule(k1);
    const k2 = try buildGemvBf16(a);
    defer a.free(k2);
    try spv.validateModule(k2);
    inline for (.{ 32, 64, 128 }) |gs| {
        inline for (.{ false, true }) |is_bf16| {
            const k3 = try buildGemvQ4(a, gs, is_bf16);
            defer a.free(k3);
            try spv.validateModule(k3);
            const k4 = try buildGemvQ8(a, gs, is_bf16);
            defer a.free(k4);
            try spv.validateModule(k4);
            const k5 = try buildGemmQ4(a, gs, is_bf16);
            defer a.free(k5);
            try spv.validateModule(k5);
            const k6 = try buildQ4DequantF16(a, gs, is_bf16);
            defer a.free(k6);
            try spv.validateModule(k6);
            const kwq = try buildGemmWmmaQ4(a, gs, is_bf16);
            defer a.free(kwq);
            try spv.validateModule(kwq);
            const kwq8 = try buildGemmWmmaQ8(a, gs, is_bf16);
            defer a.free(kwq8);
            try spv.validateModule(kwq8);
        }
    }
    const k7a = try buildGemmWmmaF16NN(a);
    defer a.free(k7a);
    try spv.validateModule(k7a);
    const k7b = try buildGemmWmmaF16NT(a);
    defer a.free(k7b);
    try spv.validateModule(k7b);
    const k7c = try buildGemmWmmaF16(a);
    defer a.free(k7c);
    try spv.validateModule(k7c);
    const k7d = try buildGemmWmmaBf16(a);
    defer a.free(k7d);
    try spv.validateModule(k7d);
    const k8 = try buildGemmSimdF16(a);
    defer a.free(k8);
    try spv.validateModule(k8);
    const k9 = try buildFwht128(a);
    defer a.free(k9);
    try spv.validateModule(k9);
    const k10 = try buildGemvTfq3(a);
    defer a.free(k10);
    try spv.validateModule(k10);
}

test "buildGemmWmmaBf16Native emits BFloat16CooperativeMatrixKHR and NonPrivatePointer" {
    const a = std.testing.allocator;
    const words = try buildGemmWmmaBf16Native(a);
    defer a.free(words);
    try spv.validateModule(words);
    var saw_bf16_type = false;
    var saw_bf16_cm = false;
    var saw_cm_load_np = false;
    var saw_cm_store_np = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == spv.Op.capability and wc >= 2) {
            if (words[pos + 1] == spv.Cap.bfloat16_type_khr) saw_bf16_type = true;
            if (words[pos + 1] == spv.Cap.bfloat16_coop_mat_khr) saw_bf16_cm = true;
        } else if (op == spv.Op.coop_mat_load_khr and wc >= 7) {
            if ((words[pos + 6] & spv.MemoryOperands.non_private_pointer) != 0) saw_cm_load_np = true;
        } else if (op == spv.Op.coop_mat_store_khr and wc >= 6) {
            if ((words[pos + 5] & spv.MemoryOperands.non_private_pointer) != 0) saw_cm_store_np = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_bf16_type);
    try std.testing.expect(saw_bf16_cm);
    try std.testing.expect(saw_cm_load_np);
    try std.testing.expect(saw_cm_store_np);
}
