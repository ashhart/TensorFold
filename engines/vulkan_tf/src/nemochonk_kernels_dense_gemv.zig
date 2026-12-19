//! NemoChonk single-token 100% exact native BF16 Wave32 burst-load dense GEMV (4 rows/WG).
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub fn buildDenseGemvR1(a: std.mem.Allocator, comptime out_f32: bool) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const clamp_scale = b.loadSlotF32Lo(5);

    const lane = b.localIdX();
    const wave = b.localIdY();

    const r0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wave);
    const oob = b.ifBegin(b.uGe(r0, n_dim));
    b.ret();
    b.ifEnd(oob);

    const row_bytes = b.shlU64(b.u32ToU64(k_dim), 1);
    const w_row = b.addrOff(w_base, b.mulU64(b.u32ToU64(r0), row_bytes));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));

    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(k, k_dim));

    const w_raw = b.loadV4U32Nt(b.addrU16(w_row, k));
    const xv = nc.emitUnpackBf16x8(&b, b.loadV4U32(b.addrU16(x_base, k)));
    var al = b.loadVar(acc_v, tf32);
    inline for (0..4) |wi| {
        const ww = b.compositeExtract(tu32, w_raw, wi);
        al = b.fma(xv[wi * 2], b.bf16FromU32Lo(ww), al);
        al = b.fma(xv[wi * 2 + 1], b.bf16FromU32Hi(ww), al);
    }
    b.storeVar(acc_v, al);

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(k, b.constU32(256)));
    b.loopEnd(lp);

    const sum = nc.reduceWave32Sum(&b, b.loadVar(acc_v, tf32));

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    if (out_f32) {
        b.storeF32(b.addrF32(y_base, r0), sum);
    } else {
        const do_act = b.fGt(clamp_scale, b.constF32(0.0));
        const ov = nc.emitOptClampedRelu2(&b, sum, clamp_scale, do_act);
        b.storeF32AsBf16(b.addrU16(y_base, r0), ov);
    }
    b.ifEnd(if_l0);
    return try b.finish();
}
