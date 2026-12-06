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
pub const SnMat = shared.SnMat;
pub const SnRun = shared.SnRun;
pub const SnLinear = shared.SnLinear;
pub const Exlr8Weight = shared.Exlr8Weight;
test {
    _ = shared;
}
