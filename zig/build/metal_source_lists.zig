/// Our Metal sources, compiled into one metallib that executables embed.
pub const kernels = [_][]const u8{
    "zig/kernels/metal/runtime_tests.metal",
    "zig/kernels/metal/nemotron/expert_rows_aot.metal",
    "zig/kernels/metal/nemotron/add_norm_moe_xs.metal", // for the hand-authored <4096,512,1> (add_norm_moe_xs_bolt) instantiation
};

/// Generated Nemotron kernels, also compiled under fast math as a control.
pub const kernel_deps = [_][]const u8{
    "zig/kernels/metal/nemotron/rowdot.h",
    "zig/kernels/metal/nemotron/expert_rows.metal",
};

pub const generated = kernels[1..];

/// Kimi K3's kernels: one metallib, sharing kimi_common.h.
pub const kimi_dir = "zig/kernels/metal/kimi";
pub const kimi_kernels = [_][]const u8{ "dense.metal", "dense_mma.metal", "norms.metal", "experts.metal", "kda.metal", "mla.metal", "synth.metal" };
pub const kimi_deps = [_][]const u8{
    "zig/kernels/metal/kimi/kimi_common.h",
    "zig/kernels/metal/core/fp4_e8m0.h",
    "zig/kernels/metal/core/mxfp4_experts.h",
};

/// Packed Nemotron kernels for compilers refusing uint4b_format (one AOT unit and its templates).
pub const nemotron_packed = [_][]const u8{
    "zig/kernels/metal/nemotron/coop_packed.metal",
};
pub const nemotron_packed_deps = [_][]const u8{
    "zig/kernels/metal/nemotron/coop.metal",
    "zig/kernels/metal/nemotron/coop_sk.metal",
    "zig/kernels/metal/nemotron/up_relu2.metal",
};
