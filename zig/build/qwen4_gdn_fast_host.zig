//! The actual Metal 4 prompt DeltaNet steps (gdn_fast.metal's split and one-row kernels) under CPU SIMD instruments.
const std = @import("std");
const edit = @import("../src/families/flashnext/geometry_source.zig");
const source = @embedFile("../kernels/metal/qwen4/gdn_fast.metal");

pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("Qwen4 fast GDN source boundaries changed; a stale CRLF checkout can read as changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_gdn_fast_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}

/// Kernels and their threads a threadgroup, as metal_gdn.zig dispatches them on a (value head, quarter) grid.
const kernels = [_]struct { name: []const u8, threads: u32 }{
    .{ .name = "qwen4_gdn_step_split", .threads = 256 },
    .{ .name = "qwen4_gdn_step_r1_split", .threads = 512 },
};

pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const prelude_end = std.mem.indexOf(u8, source, "[[kernel") orelse return error.GdnFastSource;
    var text = try std.mem.concat(a, u8, &.{ source[0..prelude_end], "\n" });
    for (kernels) |k| text = try std.mem.concat(a, u8, &.{ text, try edit.function(source, try std.mem.concat(a, u8, &.{ "void ", k.name, "(" })), "\n" });
    const replacements = [_][2][]const u8{
        .{ "#include <metal_stdlib>", "" },                                                   .{ "using namespace metal;", "" },
        .{ "const device ", "const " },                                                       .{ "device ", "" },
        .{ "constant ", "const " },                                                           .{ "threadgroup bfloat*", "bfloat*" },
        .{ "threadgroup_barrier(mem_flags::mem_threadgroup);", "co_await group_barrier();" }, .{ "threadgroup ", "static " },
        .{ "simd_sum(", "co_await simd_sum(" },                                               .{ "return;", "co_return;" },
        .{ "void qwen4_gdn_step_split(", "Task qwen4_gdn_step_split(" },                      .{ "void qwen4_gdn_step_r1_split(", "Task qwen4_gdn_step_r1_split(" },
    };
    for (replacements) |r| text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.GdnFastAttribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#define TF_METAL_STRICT_BFLOAT 1\n#include \"hc_native_support.h\"\nnamespace gdn_fast {\n");
    try out.writer.writeAll(text);
    try out.writer.writeAll("}\n");
    for (kernels, 0..) |k, i| try out.writer.print(
        \\extern "C" void tf_q4_gdn_fast_cpu{d}(const unsigned char* const* in,unsigned char* out,unsigned char* cso,unsigned char* so,const void* args) {{
        \\  using namespace gdn_fast;
        \\  const auto& a=*reinterpret_cast<const Qwen4GdnFastArgs*>(args);
        \\  const auto* p=reinterpret_cast<const bfloat*>(in[0]);const auto* cs=reinterpret_cast<const bfloat*>(in[1]);
        \\  const auto* s=reinterpret_cast<const float*>(in[2]);const auto* cw=reinterpret_cast<const float*>(in[3]);
        \\  const auto* alog=reinterpret_cast<const float*>(in[4]);const auto* dt=reinterpret_cast<const float*>(in[5]);
        \\  for(uint hv=0;hv<a.nv;++hv)for(uint sub=0;sub<4;++sub){{
        \\    Task tasks[{d}];
        \\    for(uint t=0;t<{d};++t)tasks[t]={s}(p,cs,s,cw,alog,dt,reinterpret_cast<bfloat*>(out),reinterpret_cast<bfloat*>(cso),reinterpret_cast<float*>(so),a,uint2{{hv,sub}},t/32,t%32,t);
        \\    run_tasks(tasks,{d});
        \\  }}
        \\}}
        \\
    , .{ i, k.threads, k.threads, k.name, k.threads });
    return out.toOwnedSlice();
}
