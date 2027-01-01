//! Explicit synthetic device gate over the serving CUDA engine and its embedded native images.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const check = @import("check.zig");
const G = F.cuda_gpu.Gpu(C);
const B = G.Storage;
const D = F.cuda_draw.Drawer(C, @import("lanes"), B);
pub const Loader = struct {
    pub const reference = F.device_fixture.cuda_reference;
    pub const node_reference = @import("qwen4").family.node_gate.cuda_reference;
    pub const node_profile = "CUDA scalar nodes and BF16 unnormalized exponentials";
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return loadGpu(G, a, b, c, p);
    }
    pub fn loadGpu(comptime Device: type, a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !Device {
        return Device.load(a, b, c, p, .{ .projection = C.kernels.qwen4_projection, .hc_scalar = C.kernels.qwen4_hc, .hc = C.kernels.flashnext_hc, .gdn = C.kernels.qwen4_gdn, .attention = C.kernels.flashnext_attn, .batch = C.kernels.flashnext_batch, .ple = C.kernels.qwen4_ple }, .hf);
    }
    pub fn loadWithPaging(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem, paged: bool) !G {
        return G.loadWithPaging(a, b, c, p, .{ .projection = C.kernels.qwen4_projection, .hc_scalar = C.kernels.qwen4_hc, .hc = C.kernels.flashnext_hc, .gdn = C.kernels.qwen4_gdn, .attention = C.kernels.flashnext_attn, .batch = C.kernels.flashnext_batch, .ple = C.kernels.qwen4_ple }, .hf, paged);
    }
};
pub const PagedLoader = struct {
    pub const config = F.device_fixture.paged_config;
    pub const capacity = 512;
    pub const reference = F.device_fixture.paged_cuda_reference;
    pub const node_reference = F.device_fixture.paged_node_reference;
    pub const node_profile = "CUDA paged fixture with four QSA index heads";
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return (Loader{}).load(a, b, c, p);
    }
    pub fn loadWithPaging(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem, paged: bool) !G {
        return (Loader{}).loadWithPaging(a, b, c, p, paged);
    }
};
pub const DensePagedLoader = struct {
    pub const config = F.device_fixture.paged_dense_qsa_config;
    pub const capacity = 512;
    pub const reference = F.device_fixture.paged_cuda_reference;
    pub const check_oracle = false; // this pass directly compares resident and paged on its generated dense-QSA fixture
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return (Loader{}).load(a, b, c, p);
    }
    pub fn loadWithPaging(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem, paged: bool) !G {
        return (Loader{}).loadWithPaging(a, b, c, p, paged);
    }
};
fn read(_: *B, buffer: B.Buffer, out: []u8) !void {
    try buffer.download(0, out);
}
pub fn run(gpu: check.Gpu) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    return execute(gpu, false);
}
pub fn runPaged(gpu: check.Gpu) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    return execute(gpu, true);
}
pub fn execute(gpu: check.Gpu, comptime paged: bool) !void {
    const L = if (paged) PagedLoader else Loader;
    std.debug.print("QWEN4_DEVICE cuda sm_{d}\n", .{try gpu.ctx.capability()});
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var b: B = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var d = try D.load(&b, 32, 32, 2, C.kernels.sample, C.kernels.torch_argmax);
    var closed = false;
    defer if (!closed) d.close() catch {};
    if (!paged) try @import("qwen4_hcn_upmix.zig").run(gpu.gpa, &b, Loader{});
    const nodes = if (paged)
        F.node_gate.runPaged(G, read, gpu.gpa, gpu.io, &b, L{}, .first) catch |err| {
            std.debug.print("FAIL QWEN4_PAGED_STAGE=paged-node-gate error={s}\n", .{@errorName(err)});
            return err;
        }
    else
        F.node_gate.run(G, read, gpu.gpa, gpu.io, &b, L{}, .nodes) catch |err| {
            std.debug.print("FAIL QWEN4_STAGE=resident-node-gate error={s}\n", .{@errorName(err)});
            return err;
        };
    if (nodes.different != 0) return error.Qwen4NodeMismatch;
    if (paged) {
        const resident_nodes = F.node_gate.run(G, read, gpu.gpa, gpu.io, &b, L{}, .first) catch |err| {
            std.debug.print("FAIL QWEN4_PAGED_STAGE=resident-node-control error={s}\n", .{@errorName(err)});
            return err;
        };
        if (resident_nodes.different != 0 or resident_nodes.checked != nodes.checked) return error.Qwen4ResidentPagedNodeMismatch;
    }
    const Gate = F.device_gate.Gate(G, D, @import("lanes"), read);
    if (paged) {
        Gate.runPaged(gpu.gpa, gpu.io, &b, L{}, &d) catch |err| {
            std.debug.print("FAIL QWEN4_PAGED_STAGE=sparse-qsa-gate error={s}\n", .{@errorName(err)});
            return err;
        };
        Gate.runPaged(gpu.gpa, gpu.io, &b, DensePagedLoader{}, &d) catch |err| {
            std.debug.print("FAIL QWEN4_PAGED_STAGE=dense-qsa-gate error={s}\n", .{@errorName(err)});
            return err;
        };
    } else {
        try Gate.runAll(gpu.gpa, gpu.io, &b, L{}, &d);
    }
    try d.close();
    closed = true;
}
