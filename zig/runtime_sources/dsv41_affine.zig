//! DeepSeek-V4.1 affine (Metal): the main library and, with tensor units, the prompt attention and index libraries.
const mtl = @import("metal");
const ks = @import("kernel_sources");
const Set = @import("set.zig").Set;
const frags = @import("../src/core/frags.zig");
pub fn add(s: *Set, device: mtl.Device) !void {
    try s.rawFrom("deepseek-v41-affine", "main", &.{ks.deepseek_v41}, @import("../src/families/deepseek_v41_affine/library.zig").source);
    if (!device.tensorUnits()) return;
    try s.rawFrom("deepseek-v41-affine", "attend-nax", &.{ ks.deepseek_v41_attend_nax, ks.nax }, try frags.sourceMode(device, s.a, ks.deepseek_v41_attend_nax, false));
    try s.rawFrom("deepseek-v41-affine", "index-nax", &.{ ks.deepseek_v41_index_nax, ks.nax }, try frags.sourceMode(device, s.a, ks.deepseek_v41_index_nax, false));
}
