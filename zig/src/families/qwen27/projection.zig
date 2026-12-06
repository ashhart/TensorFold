//! Shared contract in `core.dflash_projection`; this shim keeps the family-local import path stable.
const shared = @import("core").dflash_projection;
pub const Ref = shared.Ref;
pub const Linear = shared.Linear;
pub const Run = shared.Run;
pub const Triple = shared.Triple;
pub const split = shared.split;
pub const promptSplit = shared.promptSplit;
pub const laneSplit = shared.laneSplit;
pub const promptSlices = shared.promptSlices;
pub const Split = shared.Split;
pub const prepare = shared.prepare;
pub const Member = shared.Member;
pub const packTiles = shared.packTiles;
pub const SnLinear = if (@hasDecl(@import("core"), "sensenova_loop")) @import("loop.zig").SnLinear else void;
test {
    _ = shared;
}
