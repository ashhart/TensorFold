//! Compile the scalar Metal bodies and the reused dynamic conv for CPU arithmetic checks.
const std = @import("std");
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("DFlash2 Metal source boundaries changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_dflash2_metal_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const shared = @embedFile("../kernels/metal/core/draft_ops.metal");
    const first = std.mem.indexOf(u8, shared, "struct Conv {") orelse return error.ConvSourceChanged;
    const last = std.mem.indexOf(u8, shared, "struct Rope {") orelse return error.ConvSourceChanged;
    var text = try std.mem.concat(a, u8, &.{ @import("../src/families/qwen4/metal_dflash2_source.zig").text, "\n", shared[first..last] });
    for ([_][2][]const u8{ .{ "#include <metal_stdlib>", "" }, .{ "using namespace metal;", "using namespace metal;" }, .{ "device ", "" }, .{ "constant ", "const " }, .{ "kernel void ", "void " } }) |r| text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.MetalAttribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    for ([_][]const u8{ "simd_sum", "threadgroup_barrier", "atomic_" }) |s| if (std.mem.indexOf(u8, text, s) != null) return error.CrossThreadKernel;
    return std.mem.concat(a, u8, &.{ "#define TF_METAL_STRICT_BFLOAT 1\n#include \"hc_native_support.h\"\nnamespace dflash2 {\nusing ulong = uint64_t;\nstruct uint4 { uint x,y,z,w; };\n", text, runners });
}
const runners =
    \\} // namespace dflash2
    \\extern "C" void tf_q4d2_metal_gather(const uint16_t* src, uint16_t* dst, const dflash2::Q4D2GatherTaps* a) {
    \\  for(uint k=0;k<a->tap_count;++k)for(uint i=0;i<a->count;++i)for(uint t=0;t<256;++t)
    \\    dflash2::tf_q4d2_gather_taps(reinterpret_cast<const dflash2::uint4*>(src),reinterpret_cast<dflash2::uint4*>(dst),*a,t,uint2{k,i});
    \\}
    \\extern "C" void tf_q4d2_metal_rms(const uint16_t* x, const float* w, uint rows, uint heads, uint dim, float eps, uint16_t* y) {
    \\  const dflash2::Q4D2Norm a{rows,heads,dim,eps};
    \\  auto* inv=static_cast<float*>(malloc(rows*heads*4));
    \\  for(uint i=0;i<rows*heads;++i)dflash2::tf_q4d2_rms_sum(reinterpret_cast<const bfloat*>(x),a,inv,i);
    \\  for(uint i=0;i<rows*heads*dim;++i)dflash2::tf_q4d2_rms(reinterpret_cast<const bfloat*>(x),w,inv,a,reinterpret_cast<bfloat*>(y),i);
    \\  free(inv);
    \\}
    \\extern "C" void tf_q4d2_metal_rope(const uint16_t* x,const int32_t* pos,const float* inv,uint rows,uint heads,uint dim,uint16_t* y) {
    \\  const dflash2::Q4D2Rope a{rows,heads,dim};
    \\  for(uint i=0;i<rows*heads*dim/2;++i)dflash2::tf_q4d2_rope(reinterpret_cast<const bfloat*>(x),pos,inv,a,reinterpret_cast<bfloat*>(y),i);
    \\}
    \\extern "C" void tf_q4d2_metal_conv(const uint16_t* x,const uint16_t* dyn,const uint16_t* base,const uint16_t* res,uint rows,uint width,uint group,uint block,uint branch,uint16_t* y) {
    \\  const dflash2::Conv a{rows,width,group,block,branch,res!=nullptr,width,4*(width/group),width,0};
    \\  for(uint r=0;r<rows;++r)for(uint ch=0;ch<width;++ch)dflash2::tf_dynamic_conv2(reinterpret_cast<const bfloat*>(x),reinterpret_cast<const bfloat*>(dyn),reinterpret_cast<const bfloat*>(base),reinterpret_cast<const bfloat*>(res),a,reinterpret_cast<bfloat*>(y),uint2{ch,r});
    \\}
    \\extern "C" void tf_q4d2_metal_attention(const uint16_t* q,const uint16_t* k,const uint16_t* v,const uint16_t* rk,const uint16_t* rv,uint rows,uint cap,uint64_t begin,uint64_t end,uint window,uint causal,float scale,uint16_t* y) {
    \\  const dflash2::Q4D2Attention a{rows,cap,uint(end-begin),window,causal,scale,begin,end,16,2};
    \\  const uint n=rows*16*(a.kept+rows);
    \\  auto* scores=static_cast<float*>(malloc(n*4));
    \\  for(uint i=0;i<n;++i)dflash2::tf_q4d2_scores(reinterpret_cast<const bfloat*>(q),reinterpret_cast<const bfloat*>(k),reinterpret_cast<const bfloat*>(rk),a,scores,i);
    \\  for(uint i=0;i<rows*16*128;++i)dflash2::tf_q4d2_attention(scores,reinterpret_cast<const bfloat*>(v),reinterpret_cast<const bfloat*>(rv),a,reinterpret_cast<bfloat*>(y),i);
    \\  free(scores);
    \\}
    \\
;

/// Wire real primitive wrappers only for the native launch-body compile graph.
pub fn primitives(b: *std.Build, core: *std.Build.Module, metal: *std.Build.Module) void {
    const contract = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen4_topk_contract.zig", "const c = @import(\"owner\").bf16_topk;\npub const max_rows=c.max_rows; pub const max_k=c.max_k; pub const Row=c.Row; pub const Params=c.Params; pub const check=c.check; pub const decode=c.decode;\n"), .target = b.graph.host, .imports = &.{.{ .name = "owner", .module = core }} });
    const top_source = b.createModule(.{ .root_source_file = b.path("zig/bf16_topk_sources.zig") });
    const top = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk_gpu.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "bf16_topk", .module = contract }, .{ .name = "bf16_topk_sources", .module = top_source } } });
    const draft_source = b.createModule(.{ .root_source_file = b.path("zig/draft_ops_sources.zig") });
    const draft = b.createModule(.{ .root_source_file = b.path("zig/src/core/draft_ops.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "draft_ops_sources", .module = draft_source } } });
    core.addImport("draft_ops", draft);
    core.addImport("bf16_topk_gpu", top);
}
