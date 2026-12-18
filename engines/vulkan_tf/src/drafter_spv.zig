//! SPIR-V helpers the drafter kernels share: parameter loads, wave and workgroup sums and maxima, BF16 to F32.
const drafter = @import("drafter.zig");
const std = @import("std");
const Builder = drafter.Builder;

pub fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

pub fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

pub const WgSumOptions = struct {
    opt_in_sg_reduce: bool = false,
};

pub fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
    return emitWgSumWithOptions(b, val_f32, wg_size, lid, shared_buf, .{});
}

pub fn emitWgSumWithOptions(
    b: *Builder,
    val_f32: u32,
    wg_size: u32,
    lid: u32,
    shared_buf: u32,
    opts: WgSumOptions,
) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    // 0.0 + sg_sum matches the legacy ascending accumulator bit-for-bit, including signed -0.0.
    const res_v = b.declVarInit(tf32, b.fadd(b.constF32(0.0), sg_sum));
    const sg_size = b.subgroupSize();

    // Single-subgroup workgroups skip LDS traffic and barriers while matching the ascending fold bit-for-bit.
    const if_multi = b.ifBegin(b.uLt(sg_size, b.constU32(wg_size)));
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_buf, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    if (opts.opt_in_sg_reduce) {
        const if_sg0 = b.ifBegin(b.iEqual(sg_id, b.constU32(0)));
        const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
        const acc_v = b.declVarInit(tf32, b.constF32(0.0));
        const s_v = b.declVarInit(tu32, lane);
        const lp = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp, b.uLt(s, num_sg));
        b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
        b.loopContinue(lp);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), sg_size));
        b.loopEnd(lp);
        const total = b.subgroupFAdd(b.loadVar(acc_v, tf32));
        const if_w0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeWorkgroup(shared_buf, b.constU32(0), total);
        b.ifEnd(if_w0);
        b.ifEnd(if_sg0);
    } else {
        const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
        const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
        const acc_v = b.declVarInit(tf32, b.constF32(0.0));
        const s_v = b.declVarInit(tu32, b.constU32(0));
        const lp = b.loopBegin();
        const s = b.loadVar(s_v, tu32);
        b.loopCond(lp, b.uLt(s, num_sg));
        b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
        b.loopContinue(lp);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
        b.loopEnd(lp);
        b.storeWorkgroup(shared_buf, b.constU32(0), b.loadVar(acc_v, tf32));
        b.ifEnd(if_t0);
    }
    b.workgroupBarrier();

    b.storeVar(res_v, b.loadWorkgroup(shared_buf, b.constU32(0)));
    b.ifEnd(if_multi);

    return b.loadVar(res_v, tf32);
}

pub fn emitWgMax(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_max = b.subgroupFMax(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_buf, sg_id, sg_max);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fMax(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_buf, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_buf, b.constU32(0));
}

pub fn buildDflashBf16ToF32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_bf16 = b.loadSlot(0);
    const dst_f32 = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, n_elems));
    b.ret();
    b.ifEnd(oob);

    b.storeF32(b.addrF32(dst_f32, gid), b.loadBf16AsF32(b.addrU16(src_bf16, gid)));
    return try b.finish();
}
