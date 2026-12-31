//! The HIP backend as one module: runtime, the model-free kernels' launches and ops, and what an engine opens.

pub const abi = @import("abi.zig");
pub const runtime = @import("runtime.zig");
pub const Runtime = runtime.Runtime;
pub const Error = runtime.Error;
pub const Context = @import("context.zig").Context;
pub const memory = @import("memory.zig");
pub const mapped_host = @import("mapped_host.zig");
pub const DeviceBuffer = memory.DeviceBuffer;
pub const HostBuffer = memory.HostBuffer;
pub const RegisteredHost = @import("registered_host.zig").RegisteredHost;
pub const HostStage = @import("host_stage.zig").HostStage;
pub const usage = memory.usage;
/// Reserved address ranges whose pages map physical allocations (paged caches).
pub const vmm = @import("vmm.zig");
pub const Usage = memory.Usage;
pub const Stream = @import("stream.zig").Stream;
pub const Event = @import("stream.zig").Event;
pub const Module = @import("module.zig").Module;
pub const Function = @import("module.zig").Function;
pub const launch = @import("launch.zig");
pub const graph = @import("graph.zig");
pub const graph_cache = @import("graph_cache.zig");
pub const graph_split = @import("graph_split.zig");
pub const Arena = @import("arena.zig").Arena;
pub const caps = @import("caps.zig");
pub const Caps = caps.Caps;
pub const kernels = @import("kernels.zig");
pub const launches = @import("launches.zig");
pub const Launcher = launches.Launcher;
/// The stream handle a dry run passes: launches do nothing on it.
pub const counting = @import("launches/util.zig").counting;
pub const raw = @import("raw.zig");
pub const ops = @import("ops/ops.zig");
pub const blas = @import("blas.zig");
pub const blas_fixed = @import("blas_fixed.zig");
pub const convolution = @import("convolution.zig");
pub const attention_aotriton = @import("attention_aotriton.zig");
pub const columns = @import("ops/columns.zig");
pub const vision = @import("ops/vision.zig");
pub const dense_text = @import("ops/dense_text.zig");
pub const joint_schema = @import("joint_schema/joint_schema.zig");
pub const plan_ops = @import("ops/plan.zig");
pub const draft_ops = @import("ops/draft.zig");
pub const policy = @import("policy.zig");
pub const Policy = policy.Policy;
pub const admission = @import("admission.zig");
pub const Device = @import("device.zig").Device;
pub const Upload = @import("upload.zig").Upload;
pub const quant = @import("core").quant;
pub const nvfp4 = @import("launches/nvfp4.zig");
pub const nvfp4_wmma = @import("launches/nvfp4_wmma.zig");
pub const mg_prefill = @import("launches/mg_prefill.zig");
pub const mg_attention = @import("launches/mg_attention.zig");
pub const fp8 = @import("launches/fp8.zig");
pub const tfq6 = @import("launches/tfq6.zig");
pub const registry = @import("core").registry;
pub const collective = @import("collective.zig");
pub const moe = @import("moe.zig");
pub const moe_exl3 = @import("moe_exl3.zig");
pub const moe_nemotron = @import("moe_nemotron.zig");
pub const reduce = @import("reduce.zig");
/// Joins this rank's tensor-parallel group: RCCL's (comm/), behind collective.zig.
pub const joinGroup = @import("comm/group.zig").join;
pub const joinRun = @import("comm/group.zig").joinRun;
/// What this rank runs, digested for its join (executable, config.json, weights).
pub const identity = @import("comm/identity.zig");
pub const Startup = @import("startup.zig").Startup;
/// A captured round's vote: recorded without an error, gathered in buffers made at startup.
pub const vote = @import("vote.zig");
pub const Votes = vote.Votes;
/// Groups of threads joined over 127.0.0.1, for host tests of what ranks agree.
pub const loopback = @import("comm/loopback.zig");

test {
    _ = blas;
    _ = blas_fixed;
    _ = convolution;
    _ = attention_aotriton;
    _ = columns;
    _ = vision;
    _ = dense_text;
    _ = joint_schema;
    _ = policy;
    _ = vmm;
    _ = admission;
    _ = Device;
    _ = collective;
    _ = graph_cache;
    _ = graph_split;
    _ = moe;
    _ = moe_exl3;
    _ = @import("ops/exl3.zig");
    _ = moe_nemotron;
    _ = reduce;
    _ = @import("comm/rccl.zig");
    _ = @import("comm/p2p.zig");
    _ = @import("comm/link.zig");
    _ = @import("comm/link_test.zig");
    _ = @import("comm/group.zig");
    _ = @import("comm/identity.zig");
    _ = @import("agree.zig");
    _ = @import("startup.zig");
    _ = @import("vote.zig");
    _ = @import("comm/loopback.zig");
    _ = @import("tuning/search.zig");
    _ = @import("registered_host.zig");
    _ = @import("kernel_tests/affine/cells.zig");
    _ = nvfp4_wmma;
    _ = mg_prefill;
    _ = @import("ops/project.zig");
    _ = @import("launches/draft.zig");
    _ = mg_attention;
    _ = @import("host_stage.zig");
}
