//! NemoChonk specialized branchless multi-row (M=2..8) 100% exact native BF16 Wave32 dense GEMV.
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub fn buildDenseGemvMulti(a: std.mem.Allocator, comptime M: u32, comptime out_f32: bool) ![]u32 {
    comptime std.debug.assert(M >= 2 and M <= 8);

    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const x_stride = b.loadSlotU32Lo(4);
    const y_stride = b.loadSlotU32Hi(4);
    const clamp_scale = b.loadSlotF32Lo(5);

    const lane = b.localIdX();
    const wave = b.localIdY();

    const r0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wave);
    const oob = b.ifBegin(b.uGe(r0, n_dim));
    b.ret();
    b.ifEnd(oob);

    const row_bytes = b.shlU64(b.u32ToU64(k_dim), 1);
    const w_row = b.addrOff(w_base, b.mulU64(b.u32ToU64(r0), row_bytes));

    var acc_v: [M]u32 = undefined;
    inline for (0..M) |rm| acc_v[rm] = b.declVarInit(tf32, b.constF32(0.0));

    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(k, k_dim));

    const w_raw = b.loadV4U32Nt(b.addrU16(w_row, k));
    inline for (0..M) |rm| {
        const x_raw = b.loadV4U32(b.addr2D(x_base, b.constU32(rm), x_stride, k, 1));
        var al = b.loadVar(acc_v[rm], tf32);
        inline for (0..4) |wi| {
            const xw = b.compositeExtract(tu32, x_raw, wi);
            const ww = b.compositeExtract(tu32, w_raw, wi);
            al = b.fma(b.bf16FromU32Lo(xw), b.bf16FromU32Lo(ww), al);
            al = b.fma(b.bf16FromU32Hi(xw), b.bf16FromU32Hi(ww), al);
        }
        b.storeVar(acc_v[rm], al);
    }

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(k, b.constU32(256)));
    b.loopEnd(lp);

    var sums: [M]u32 = undefined;
    inline for (0..M) |rm| sums[rm] = nc.reduceWave32Sum(&b, b.loadVar(acc_v[rm], tf32));

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const do_act = if (out_f32) 0 else b.fGt(clamp_scale, b.constF32(0.0));
    inline for (0..M) |rm| {
        if (out_f32) {
            b.storeF32(b.addr2D(y_base, b.constU32(rm), y_stride, r0, 2), sums[rm]);
        } else {
            const ov = nc.emitOptClampedRelu2(&b, sums[rm], clamp_scale, do_act);
            b.storeF32AsBf16(b.addr2D(y_base, b.constU32(rm), y_stride, r0, 1), ov);
        }
    }
    b.ifEnd(if_l0);
    return try b.finish();
}
