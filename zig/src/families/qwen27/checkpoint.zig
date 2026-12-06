//! Shared contract in `core.dflash_checkpoint`; this shim keeps the family-local import path stable.
const shared = @import("core").dflash_checkpoint;
pub const Tensor = shared.Tensor;
pub const DType = shared.DType;
pub const Source = shared.Source;
pub const Linear = shared.Linear;
pub const floating = shared.floating;
pub const shape = shared.shape;
pub const validate = shared.validate;
pub const linear = shared.linear;
test {
    _ = shared;
}
