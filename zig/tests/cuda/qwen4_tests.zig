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
};
fn read(_: *B, buffer: B.Buffer, out: []u8) !void {
    try buffer.download(0, out);
}
fn reportGdnResources(gpu: check.Gpu) !void {
    var module = try C.Module.load(gpu.d, C.kernels.qwen4_gdn);
    defer module.unload();
    const function = try module.function("qwen4_gdn_chain");
    const active_ctas = try function.occupancy(1024, 0);
    std.debug.print(
        "QWEN4_GDN_LIVE sm_{d}: block=1024, active_ctas_per_sm={d}, registers_per_thread={d}, local_bytes_per_thread={d}, static_shared_bytes={d}, max_threads_per_block={d}\n",
        .{
            try gpu.ctx.capability(),
            active_ctas,
            try function.attribute(.num_regs),
            try function.attribute(.local_size_bytes),
            try function.attribute(.shared_size_bytes),
            try function.attribute(.max_threads_per_block),
        },
    );
}
pub fn run(gpu: check.Gpu) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    return execute(gpu);
}
pub fn execute(gpu: check.Gpu) !void {
    std.debug.print("QWEN4_DEVICE cuda sm_{d}\n", .{try gpu.ctx.capability()});
    try reportGdnResources(gpu);
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var b: B = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var d = try D.load(&b, 32, 32, 2, C.kernels.sample, C.kernels.torch_argmax);
    var closed = false;
    defer if (!closed) d.close() catch {};
    @import("qwen4_hcn_upmix.zig").run(gpu.gpa, &b, Loader{}) catch |err| {
        std.debug.print("FAIL qwen4 CUDA HCN kernel gate error={t}\n", .{err});
        return err;
    };
    const nodes = F.node_gate.run(G, read, gpu.gpa, gpu.io, &b, Loader{}, .nodes) catch |err| {
        std.debug.print("FAIL qwen4 CUDA baseline node gate error={t}\n", .{err});
        return err;
    };
    if (nodes.different != 0) return error.Qwen4NodeMismatch;
    std.debug.print("PASS qwen4 CUDA baseline node oracle: {d} storage node rows checked with frame rotation disabled\n", .{nodes.checked});
    F.device_gate.Gate(G, D, @import("lanes"), read).runAll(gpu.gpa, gpu.io, &b, Loader{}, &d) catch |err| {
        std.debug.print("FAIL qwen4 CUDA resident device gate error={t}\n", .{err});
        return err;
    };
    std.debug.print("PASS qwen4 CUDA resident device reference: frame rotation explicitly disabled\n", .{});
    F.device_gate.Gate(G, D, @import("lanes"), read).runFrameRotation(gpu.gpa, gpu.io, &b, Loader{}, &d) catch |err| {
        std.debug.print("FAIL qwen4 CUDA recurrent-frame gate error={t}\n", .{err});
        return err;
    };
    try d.close();
    closed = true;
}
