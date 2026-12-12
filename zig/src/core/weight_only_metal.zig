//! Backend projection API over the shared launch adapter.
const A = @import("core").weight_only_metal_adapter(@import("core").weight_only, @import("metal"));
pub const Control = A.Control;
pub const View = A.View;
pub const Kernels = A.Kernels;
pub const names = A.names;
pub const source = A.source;
pub const fast_bases = A.fast_bases;
pub const fast_names = A.fast_names;
pub const argmax_names = A.argmax_names;
pub const Options = A.Options;
pub const Policy = A.Policy;
pub const readPolicy = A.readPolicy;
pub const Kind = A.Kind;
pub const Pick = A.Pick;
pub const policyFrom = A.policyFrom;
