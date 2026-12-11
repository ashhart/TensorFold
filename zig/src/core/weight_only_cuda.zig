//! Backend projection API over the shared launch adapter.
const A = @import("core").weight_only_cuda_adapter(@import("core").weight_only, @import("cuda"));
pub const Control = A.Control;
pub const View = A.View;
pub const Kernels = A.Kernels;
pub const names = A.names;
pub const fast_bases = A.fast_bases;
pub const fast_names = A.fast_names;
pub const argmax_names = A.argmax_names;
pub const Options = A.Options;
