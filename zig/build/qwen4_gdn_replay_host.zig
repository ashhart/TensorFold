//! Deferred DeltaNet verify and replay (gdn_fast_replay.metal) under CPU SIMD instruments, beside the split step.
const std = @import("std");
const edit = @import("../src/families/flashnext/geometry_source.zig");
const fast = @embedFile("../kernels/metal/qwen4/gdn_fast.metal");
const replay = @embedFile("../kernels/metal/qwen4/gdn_fast_replay.metal");

pub fn steps(b: *std.Build, parent: *std.Build.Step, core: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("Qwen4 deferred GDN source boundaries changed; a stale CRLF checkout can read as changed");
    const flags: []const []const u8 = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" };
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen4/gdn_replay_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    kernels.addIncludePath(b.path("zig/tests/qwen4"));
    kernels.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_gdn_replay_host.cpp", text), .flags = flags });
    const frames = b.createModule(.{ .root_source_file = b.path("zig/qwen4_gdn_replay_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const queue = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal4.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const step = b.step("test-qwen4-gdn-replay-host", "Deferred DeltaNet verify and kept-row replay bits, frames, TF_QWEN4_GDN_DEFER and Metal 4 queue queries");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kernels })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = frames, .filters = &.{"Qwen4 GDN deferred"} })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = queue, .filters = &.{ "metal 4 queries", "the follow table" } })).step);
    parent.dependOn(step);
}

/// The split step, the deferred verify and the replay as C++ coroutines, one call a kernel over its whole grid.
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const fast_end = std.mem.indexOf(u8, fast, "[[kernel") orelse return error.GdnFastSource;
    const replay_end = std.mem.indexOf(u8, replay, "[[kernel") orelse return error.GdnReplaySource;
    var text = try std.mem.concat(a, u8, &.{
        fast[0..fast_end],                                                "\n",
        replay[0..replay_end],                                            "\n",
        try edit.function(fast, "void qwen4_gdn_step_split("),            "\n",
        try edit.function(replay, "void qwen4_gdn_step_split_deferred("), "\n",
        try edit.function(replay, "void qwen4_gdn_replay_rows("),         "\n",
    });
    const replacements = [_][2][]const u8{
        .{ "#include <metal_stdlib>", "" },                                                   .{ "using namespace metal;", "" },
        .{ "const device ", "const " },                                                       .{ "device ", "" },
        .{ "constant ", "const " },                                                           .{ "threadgroup bfloat*", "bfloat*" },
        .{ "threadgroup_barrier(mem_flags::mem_threadgroup);", "co_await group_barrier();" }, .{ "threadgroup ", "static " },
        .{ "simd_sum(", "co_await simd_sum(" },                                               .{ "return;", "co_return;" },
        .{ "void qwen4_gdn_step_split(", "Task qwen4_gdn_step_split(" },                      .{ "void qwen4_gdn_step_split_deferred(", "Task qwen4_gdn_step_split_deferred(" },
        .{ "void qwen4_gdn_replay_rows(", "Task qwen4_gdn_replay_rows(" },
    };
    for (replacements) |r| text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.GdnReplayAttribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#define TF_METAL_STRICT_BFLOAT 1\n#include \"hc_native_support.h\"\nnamespace gdn_replay {\nusing uchar = unsigned char;\n");
    try out.writer.writeAll(text);
    try out.writer.writeAll(
        \\}
        \\using namespace gdn_replay;
        \\#define Q4_GDN_INPUTS const auto* p=reinterpret_cast<const bfloat*>(in[0]);const auto* cs=reinterpret_cast<const bfloat*>(in[1]); \
        \\  const auto* s=reinterpret_cast<const float*>(in[2]);const auto* cw=reinterpret_cast<const float*>(in[3]); \
        \\  const auto* alog=reinterpret_cast<const float*>(in[4]);const auto* dt=reinterpret_cast<const float*>(in[5]);
        \\extern "C" void tf_q4_gdn_replay_split_cpu(const unsigned char* const* in,unsigned char* out,unsigned char* cso,unsigned char* so,const void* args) {
        \\  const auto& a=*reinterpret_cast<const Qwen4GdnFastArgs*>(args);
        \\  Q4_GDN_INPUTS
        \\  for(uint hv=0;hv<a.nv;++hv)for(uint sub=0;sub<4;++sub){
        \\    Task tasks[256];
        \\    for(uint t=0;t<256;++t)tasks[t]=qwen4_gdn_step_split(p,cs,s,cw,alog,dt,reinterpret_cast<bfloat*>(out),reinterpret_cast<bfloat*>(cso),reinterpret_cast<float*>(so),a,uint2{hv,sub},t/32,t%32,t);
        \\    run_tasks(tasks,256);
        \\  }
        \\}
        \\extern "C" void tf_q4_gdn_replay_defer_cpu(const unsigned char* const* in,unsigned char* out,unsigned char* cso,unsigned char* rec,const void* args) {
        \\  const auto& a=*reinterpret_cast<const Qwen4GdnFastArgs*>(args);
        \\  Q4_GDN_INPUTS
        \\  for(uint hv=0;hv<a.nv;++hv)for(uint sub=0;sub<4;++sub){
        \\    Task tasks[256];
        \\    for(uint t=0;t<256;++t)tasks[t]=qwen4_gdn_step_split_deferred(p,cs,s,cw,alog,dt,reinterpret_cast<bfloat*>(out),reinterpret_cast<bfloat*>(cso),rec,a,uint2{hv,sub},t/32,t%32,t);
        \\    run_tasks(tasks,256);
        \\  }
        \\}
        \\extern "C" void tf_q4_gdn_replay_rows_cpu(unsigned char* frames,const unsigned char* rec,const void* args) {
        \\  const auto& a=*reinterpret_cast<const Qwen4GdnReplayArgs*>(args);
        \\  for(uint layer=0;layer<a.layers;++layer)for(uint hv=0;hv<a.nv;++hv)for(uint sub=0;sub<4;++sub){
        \\    Task tasks[256];
        \\    for(uint t=0;t<256;++t)tasks[t]=qwen4_gdn_replay_rows(frames,rec,a,uint3{hv,sub,layer},t/32,t%32,t);
        \\    run_tasks(tasks,256);
        \\  }
        \\}
        \\extern "C" size_t tf_q4_gdn_replay_layout(unsigned i) {
        \\  const size_t at[]={sizeof(Qwen4GdnFastArgs),offsetof(Qwen4GdnFastArgs,state_stride),sizeof(Qwen4GdnReplayArgs),
        \\    offsetof(Qwen4GdnReplayArgs,dst),offsetof(Qwen4GdnReplayArgs,layer_off),offsetof(Qwen4GdnReplayArgs,nv)};
        \\  return i<6?at[i]:0;
        \\}
        \\
    );
    return out.toOwnedSlice();
}
