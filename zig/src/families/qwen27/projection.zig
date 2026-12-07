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
pub const Exl3Bf16Mat = shared.Exl3Bf16Mat;
pub const Exl3NaxRepack = shared.Exl3NaxRepack;
pub const Exl3Entry = shared.Exl3Entry;
pub const Exl3Mat = shared.Exl3Mat;
pub const Exl3Run = shared.Exl3Run;
pub const Exl3Linear = shared.Exl3Linear;
test {
    _ = shared;
}
