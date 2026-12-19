//! NemoChonk thin-N BF16 GEMV (`N <= 16`, e.g. DSA indexer `weights_proj [4, 3072]`):
//! 1 wave32 per `(row, n)` -> 4 waves/WG along N, grid = `(rows, ceil(N/4), 1)` for full CU saturation!
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

/// Fast thin-N BF16 GEMV for small N <= 16:
/// Slots: 0=x(bf16), 1=w(bf16[N,K]), 2=y(bf16/f32), 3=(K, N), 4=(x_stride, y_stride), 5=(clamp_scale, rows).
/// Grid: (rows, ceil(N/4), 1), Local: (32, 4, 1).
pub fn buildDenseThinN(a: std.mem.Allocator, comptime out_f32: bool) ![]u32 {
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
    const rows = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const wave = b.localIdY();
    const row = b.workgroupIdX();
    const n_col = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(2)), wave);

    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.uGe(n_col, n_dim)));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_base, row, x_stride, b.constU32(0), 1);
    const w_row = b.addr2D(w_base, n_col, k_dim, b.constU32(0), 1);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));
    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    nc.loopCondDontUnroll(&b, lp, b.uLt(k, k_dim));

    const xr = b.loadV4U32(b.addrU16(x_row, k));
    const wr = b.loadV4U32(b.addrU16(w_row, k));
    var al = b.loadVar(acc_v, tf32);
    inline for (0..4) |wi| {
        const xw = b.compositeExtract(tu32, xr, wi);
        const ww = b.compositeExtract(tu32, wr, wi);
        al = b.fma(b.bf16FromU32Lo(xw), b.bf16FromU32Lo(ww), al);
        al = b.fma(b.bf16FromU32Hi(xw), b.bf16FromU32Hi(ww), al);
    }
    b.storeVar(acc_v, al);

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(k, b.constU32(256)));
    b.loopEnd(lp);

    const sum = nc.reduceWave32Sum(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    if (out_f32) {
        b.storeF32(b.addr2D(y_base, row, y_stride, n_col, 2), sum);
    } else {
        const ov = nc.emitOptClampedRelu2(&b, sum, clamp_scale, b.fGt(clamp_scale, b.constF32(0.0)));
        b.storeF32AsBf16(b.addr2D(y_base, row, y_stride, n_col, 1), ov);
    }
    b.ifEnd(if_l0);
    return try b.finish();
}
