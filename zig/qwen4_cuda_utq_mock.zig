//! Mock CUDA driver hooks for host-only Qwen4 UTQ dispatch tests.
const std = @import("std");
const family = @import("qwen4").family;
const C = @import("cuda");

const abi = C.abi;
pub var grouped: u32 = 0;
pub var prefill: u32 = 0;
pub var decode: u32 = 0;
pub var gs64: u32 = 0;
pub var rotated: u32 = 0;
pub var dense_dec1: u32 = 0;
pub var dense_dec1_gy: u32 = 0;
pub var dense_dec1_gz: u32 = 0;
pub var dense_dec1_bx: u32 = 0;
pub var fast_rot: u32 = 0;
pub var fast_rot_gy: u32 = 0;
pub var fast_rot_gz: u32 = 0;
pub var fast_swiglu: u32 = 0;
pub var fast_swiglu_gy: u32 = 0;
pub var fast_bf16_pair: u32 = 0;
pub var fast_bf16_pair_gy: u32 = 0;
pub var fast_moe: u32 = 0;
pub var fast_moe_gy: u32 = 0;
pub var mapped: bool = false;
pub var reductions: u32 = 0;
pub var ragged: u32 = 0;

pub fn resetFast() void {
    rotated = 0;
    fast_rot = 0;
    fast_rot_gy = 0;
    fast_rot_gz = 0;
    fast_swiglu = 0;
    fast_swiglu_gy = 0;
    fast_bf16_pair = 0;
    fast_bf16_pair_gy = 0;
    fast_moe = 0;
    fast_moe_gy = 0;
}

pub fn symbol(out: *abi.Function, _: abi.Module, key: [*:0]const u8) callconv(.c) abi.Result {
    const name = std.mem.span(key);
    if (std.mem.startsWith(u8, name, "utq_moe_gu_") or std.mem.startsWith(u8, name, "utq_moe_down_")) {
        out.* = @ptrFromInt(11);
        return 0;
    }
    if (std.mem.startsWith(u8, name, "utq_dense_rot1_") or std.mem.startsWith(u8, name, "utq_dense_rot2_")) {
        out.* = @ptrFromInt(12);
        return 0;
    }
    if (std.mem.eql(u8, name, "utq_dense_splitk_reduce_swiglu_bf16")) {
        out.* = @ptrFromInt(13);
        return 0;
    }
    if (std.mem.eql(u8, name, "utq_bf16_pair_m1")) {
        out.* = @ptrFromInt(14);
        return 0;
    }
    const tags = [_][]const u8{ "utq_build_expert_tiles", "utq_pre_bf16_", "utq_dec_sk_", "utq_int8_gs64_", "utq_qwen4_mix", "utq_splitk_reduce" };
    for (tags, 1..) |tag, i| {
        if (std.mem.startsWith(u8, name, tag)) {
            out.* = @ptrFromInt(i);
            return 0;
        }
    }
    if (std.mem.startsWith(u8, name, "utq_dense_dec_") and std.mem.endsWith(u8, name, "_b1")) {
        out.* = @ptrFromInt(8);
        return 0;
    }
    out.* = @ptrFromInt(@as(usize, if (std.mem.eql(u8, name, "utq_prep_dense_bf16")) 7 else 15));
    return 0;
}

pub fn launch(f: abi.Function, _: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
    const tag = @intFromPtr(f);
    if (tag == 2 or tag == 3) {
        const i: usize = if (tag == 2) 10 else 11;
        const rates = @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*;
        const offsets = @as(*const u64, @ptrCast(@alignCast(args.?[i + 1].?))).*;
        if ((rates == 0) != (offsets == 0)) return 1;
        if (rates != 0) ragged += 1;
    }
    switch (tag) {
        1 => grouped += 1,
        2 => prefill += 1,
        3 => decode += 1,
        11 => {
            decode += 1;
            fast_moe += 1;
            fast_moe_gy = gy;
        },
        4 => gs64 += 1,
        5 => mapped = @as(*const u64, @ptrCast(@alignCast(args.?[6].?))).* != 0,
        6 => reductions += 1,
        7 => rotated += 1,
        8 => {
            dense_dec1 += 1;
            dense_dec1_gy = gy;
            dense_dec1_gz = gz;
            dense_dec1_bx = bx;
        },
        12 => {
            fast_rot += 1;
            fast_rot_gy = gy;
            fast_rot_gz = gz;
        },
        13 => {
            fast_swiglu += 1;
            fast_swiglu_gy = gy;
        },
        14 => {
            fast_bf16_pair += 1;
            fast_bf16_pair_gy = gy;
        },
        else => {},
    }
    return 0;
}

pub fn buffer(d: *C.Driver, ptr: u64, len: usize) C.DeviceBuffer {
    return .{ .d = d, .ptr = ptr, .len = len, .borrowed = true };
}

pub fn tensor(d: *C.Driver, rows: usize, cols: usize, kind: family.arena.Kind) family.arena.Arena(family.cuda_storage.Backend(C)).Tensor {
    const n = rows * cols * kind.bytes();
    return .{ .buffer = buffer(d, 0x80000000, n), .rows = rows, .width = cols, .kind = kind, .offset = 0, .allocation_bytes = n };
}
