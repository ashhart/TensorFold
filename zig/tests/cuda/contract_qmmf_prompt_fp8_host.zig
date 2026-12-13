//! Host compile, pending resource record, quantizer reference, and Gate 4 stress checks without a GPU.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const adapter = @import("contract_qmmf_prompt_fp8.zig");
const ref = @import("contract_qmmf_prompt_fp8_ref.zig");
const c = core.contract.spec;
const pf8 = cuda.qmmf_prompt_fp8;

export fn tf_compile_qmmf_prompt_fp8_contract(gpu: *const check_.Gpu, stream: *const cuda.Stream) c_int {
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = adapter.Set.init(gpu.*, stream.*, gpu.gpa, &list) catch return 1;
    set.deinit();
    return 0;
}

test "qmmf prompt fp8 contract: all five kernels are pending on every compiler with real launch geometry" {
    const t = std.testing;
    const expected = [_]struct { sym: []const u8, dyn: u32 }{
        .{ .sym = pf8.quant_x_symbol, .dyn = 0 },
        .{ .sym = pf8.mxfp8_symbols[0], .dyn = pf8.mxfp8_smem_bytes },
        .{ .sym = pf8.mxfp8_symbols[1], .dyn = pf8.mxfp8_smem_bytes },
        .{ .sym = pf8.bf16_symbols[0], .dyn = pf8.bf16_smem_bytes },
        .{ .sym = pf8.bf16_symbols[1], .dyn = pf8.bf16_smem_bytes },
    };
    for (expected) |exp| {
        var found_pending = false;
        for (core.contract.registry.cuda_pending) |r| {
            if (!std.mem.eql(u8, r.launch.symbol, exp.sym)) continue;
            found_pending = true;
            try t.expectEqual(@as(u32, 256), r.launch.threads);
            try t.expectEqual(exp.dyn, r.launch.dynamic);
            try t.expectEqual(@as(u32, 120), r.launch.min_sm);
            for ([_]?core.contract.limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |rel| {
                for (core.contract.registry.usageFor(r, rel)) |u| try t.expectEqual(@as(u32, 0), u.regs);
            }
        }
        try t.expect(found_pending);
        var found_all = false;
        for (core.contract.registry.all_cuda) |r| {
            if (std.mem.eql(u8, r.launch.symbol, exp.sym)) found_all = true;
        }
        try t.expect(found_all);
    }
}

test "qmmf prompt fp8 contract: quantXRef matches pi16 layout and NaN/Inf saturation rules" {
    const t = std.testing;
    var x: [64]u16 = @splat(c.toBf16(1.0));
    x[3] = 0x7FC0; // NaN in block 0
    x[32 + 5] = c.toBf16(std.math.inf(f32));
    x[32 + 6] = c.toBf16(-std.math.inf(f32));
    var out_fp8: [64]u8 = undefined;
    var out_sc: [2]u8 = undefined;
    ref.quantXRef(&x, 1, 64, 64, &out_fp8, &out_sc);
    // Block 0: max finite = 1.0 -> e = -8 -> scale 119; element 3 maps to pi16 slot where pi16[p] == 3 (p == 5).
    try t.expectEqual(@as(u8, 119), out_sc[0]);
    try t.expectEqual(@as(u8, 0x7F), out_fp8[5]);
    // Block 1: +/-Inf clamps e = 126 -> scale 253 (0xFD), saturates to +448 (0x7E) and -448 (0xFE).
    try t.expectEqual(@as(u8, 0xFD), out_sc[1]);
    var saw_pos = false;
    var saw_neg = false;
    for (out_fp8[32..64]) |b| {
        if (b == 0x7E) saw_pos = true;
        if (b == 0xFE) saw_neg = true;
    }
    try t.expect(saw_pos and saw_neg);
}

test "qmmf prompt fp8 contract: Gate 4 stress witness is E4M3-exact and misses FP16/BF16 >= 100x in every order" {
    const t = std.testing;
    const k: usize = 2048;
    const x = try t.allocator.alloc(u16, k);
    defer t.allocator.free(x);
    const w = try t.allocator.alloc(u16, k);
    defer t.allocator.free(w);
    ref.fillFp8Stress(x, w, 1, 1, k);

    // Verify zero E4M3 quantization loss on both X and W.
    const x_fp8 = try t.allocator.alloc(u8, k);
    defer t.allocator.free(x_fp8);
    const x_sc = try t.allocator.alloc(u8, k / 32);
    defer t.allocator.free(x_sc);
    const x_deq = try t.allocator.alloc(f64, k);
    defer t.allocator.free(x_deq);
    ref.quantXRef(x, 1, k, k, x_fp8, x_sc);
    ref.dequantRow(x_fp8, x_sc, k, x_deq);
    const w_codes = try t.allocator.alloc(u8, k);
    defer t.allocator.free(w_codes);
    const w_sc = try t.allocator.alloc(u8, k / 32);
    defer t.allocator.free(w_sc);
    const w_deq = try t.allocator.alloc(f64, k);
    defer t.allocator.free(w_deq);
    ref.quantWeightRef(w, 1, k, w_codes, w_sc, w_deq);
    for (0..k) |i| {
        try t.expectEqual(@as(f64, c.fromBf16(x[i])), x_deq[i]);
        try t.expectEqual(@as(f64, c.fromBf16(w[i])), w_deq[i]);
    }

    const terms = try t.allocator.alloc(f64, k);
    defer t.allocator.free(terms);
    for (0..k) |i| terms[i] = x_deq[i] * w_deq[i];
    const want = core.contract.rows.sumIn(.none, .sequential, terms);
    try t.expectEqual(@as(f64, -32.0), want);

    const bf16_spec: c.Spec = .{ .name = "t", .accum = .f32, .depth = struct {
        fn f(_: c.Shape) usize {
            return 1;
        }
    }.f, .ops = 1, .out = .bf16, .served = &.{} };
    const allow = c.boundExact(bf16_spec, want);
    for ([_]core.contract.rows.Order{ .sequential, .pairwise, .strided }) |order| {
        const s32 = core.contract.rows.sumIn(.f32, order, terms);
        try t.expectEqual(want, s32);
        const s16 = core.contract.rows.sumIn(.f16, order, terms);
        try t.expect(!std.math.isFinite(s16));
        const sbf = core.contract.rows.sumIn(.bf16, order, terms);
        try t.expect(@abs(sbf - want) / allow >= 100.0);
    }
}

test {
    _ = core.contract.registry;
}
