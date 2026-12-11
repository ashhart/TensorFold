//! Shared contract in `core.dflash_affine`; this shim keeps the family-local import path stable.
const shared = @import("core").dflash_affine;
pub const Spec = shared.Spec;
pub const Formats = shared.Formats;
test {
    _ = shared;
}
