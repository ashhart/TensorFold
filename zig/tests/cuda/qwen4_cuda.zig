//! CUDA surface for the Qwen4 BF16 device gate; omits optional format modules and their fatbin dependencies.
const runtime = @import("device_runtime");

pub const abi = runtime.abi;
pub const Args = runtime.Args;
pub const Config = runtime.Config;
pub const Context = runtime.Context;
pub const copy_source = runtime.copy_source;
pub const DeviceBuffer = runtime.DeviceBuffer;
pub const Driver = runtime.Driver;
pub const Event = runtime.Event;
pub const Function = runtime.Function;
pub const HostBuffer = runtime.HostBuffer;
pub const Module = runtime.Module;
pub const Stream = runtime.Stream;
pub const launch = runtime.launch;
pub const sample = runtime.sample;

pub const kernels = struct {
    pub const available = runtime.kernels.available;
    pub const flashnext_attn = runtime.kernels.flashnext_attn;
    pub const flashnext_batch = runtime.kernels.flashnext_batch;
    pub const flashnext_hc = runtime.kernels.flashnext_hc;
    pub const qwen4_gdn = runtime.kernels.qwen4_gdn;
    pub const qwen4_hc = runtime.kernels.qwen4_hc;
    pub const qwen4_ple = runtime.kernels.qwen4_ple;
    pub const qwen4_projection = runtime.kernels.qwen4_projection;
    pub const sample = runtime.kernels.sample;
    pub const torch_argmax = runtime.kernels.torch_argmax;
};
