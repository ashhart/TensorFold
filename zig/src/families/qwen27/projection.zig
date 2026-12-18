//! Shared contract in `core.dflash_projection`; this shim keeps the family-local import path stable.
const shared = @import("core").dflash_projection;
const std = @import("std");
const mtl = @import("metal");
pub const Ref = shared.Ref;
pub const Linear = shared.Linear;
pub const Run = shared.Run;
pub const Triple = shared.Triple;
pub const split = shared.split;
pub const promptSplit = shared.promptSplit;
pub const laneSplit = shared.laneSplit;
/// A prompt pass's split: 8-bit g64 uses single-pass K on prompt chunks; other widths keep shared.promptSlices.
pub fn promptSlices(bits: u8, group: u32, gn: usize, k: usize, slices: u32) u32 {
    if (group == 64 and bits == 8) return 1;
    return shared.promptSlices(bits, group, gn, k, slices);
}
pub const Split = shared.Split;
pub const Member = shared.Member;
pub const packTiles = shared.packTiles;
pub const SnMat = shared.SnMat;
pub const SnRun = shared.SnRun;
pub const SnLinear = shared.SnLinear;
pub const Exlr8Weight = shared.Exlr8Weight;
pub const Exl3Bf16Mat = shared.Exl3Bf16Mat;
pub const Exl3NaxRepack = shared.Exl3NaxRepack;
pub const Exl3Entry = shared.Exl3Entry;
pub const Exl3Mat = shared.Exl3Mat;
pub const Exl3Run = shared.Exl3Run;
pub const Exl3Linear = shared.Exl3Linear;
test {
    _ = shared;
}

pub const widenCodes = shared.widenCodes;
pub const prepareBytes = shared.prepareBytes;

/// 5-bit g64 matrices as byte codes (quant_gpu byteProduct) on tensor units when TF_Q27_FIVE_BYTES=1.
fn bytesOn(device: mtl.Device, parts: []const Triple) bool {
    if (!device.tensorUnits() or parts.len == 0) return false;
    const v = (@import("sys").environment.Process{}).get("TF_Q27_FIVE_BYTES") orelse return false;
    if (!std.mem.eql(u8, v, "1")) return false;
    const k = parts[0].weight.shape[1] * 32 / 5;
    var n: usize = 0;
    for (parts) |p| {
        if (p.bits != 5 or p.group != 64 or p.weight.dtype != .u32 or p.weight.shape[1] * 32 != k * 5) return false;
        n += p.weight.shape[0];
    }
    return n % 32 == 0 and k % 64 == 0;
}

pub fn prepare(device: mtl.Device, allocator: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), parts: []const Triple, tile: u32) !Linear {
    return shared.prepareWithBytes(device, allocator, owned, parts, tile, bytesOn(device, parts));
}
pub const prepareLanes = shared.prepareLanes;
