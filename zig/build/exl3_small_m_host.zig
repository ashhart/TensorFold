//! Compile the maintained Metal dot bodies under a CPU shuffle instrument, without a shader compiler.
const std = @import("std");
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("EXL3 row source boundary changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addIncludePath(b.path("zig/tests"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("exl3_small_m_host.cpp", text), .flags = &.{ "-std=c++20", "-O1", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}
fn translate(a: std.mem.Allocator, original: []const u8) ![]const u8 {
    var text = original;
    for ([_][2][]const u8{ .{ "#include <metal_stdlib>", "" }, .{ "using namespace metal;", "" }, .{ "const device ", "const " }, .{ "device ", "" }, .{ "constant ", "const " }, .{ "void tf_exl3_matmul_", "Task tf_exl3_matmul_" }, .{ "simd_shuffle(own[r % S], ushort(c + C * (r / S)))", "(co_await exl3_shuffle(own[r % S], ushort(c + C * (r / S))))" }, .{ "simd_shuffle(xs, ushort(r))", "(co_await exl3_shuffle(xs, ushort(r)))" } }) |pair|
        text = try std.mem.replaceOwned(u8, a, text, pair[0], pair[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.Attribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    return text;
}
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const projection = @embedFile("../kernels/metal/core/exl3_projection.metal");
    const rows = @embedFile("../kernels/metal/core/exl3_rows.metal");
    const helpers_end = std.mem.indexOf(u8, projection, "// Lane l holds") orelse return error.Boundary;
    var helpers = try translate(a, projection[0..helpers_end]);
    helpers = try std.mem.replaceOwned(u8, a, helpers, "uint x = uint(state)", "++exl3_decode_count; uint x = uint(state)");
    const row_at = std.mem.indexOf(u8, projection, "[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_matmul_row(") orelse return error.Boundary;
    const fn_end = (std.mem.indexOfPos(u8, projection, row_at, "\n}\n") orelse return error.Boundary) + 3;
    const rows_end = std.mem.indexOf(u8, rows, "#define TF_EXL3_ROWS") orelse return error.Boundary;
    const term = "low[i] += (high[i] - (next - part)) + (product - part);";
    if (std.mem.count(u8, rows[0..rows_end], term) != 1) return error.ControlNotPlanted;
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#include \"exl3_small_m_support.h\"\n");
    try out.writer.writeAll(helpers);
    try out.writer.writeAll(try translate(a, projection[row_at..fn_end]));
    for (0..3) |control| {
        var body = rows[0..rows_end];
        if (control == 1) body = try std.mem.replaceOwned(u8, a, body, term, "");
        if (control == 2) body = try std.mem.replaceOwned(u8, a, body, "if (r0 + i < a.rows) sums", "if (r0 + i + 1 < a.rows) sums");
        try out.writer.print("namespace c{d} {{\n{s}\n}}\n", .{ control, try translate(a, body) });
    }
    try out.writer.writeAll(
        \\template<uint RP,uint Q> static void tile(int control,const half* x,const uchar* w,float* y,const TfExl3Args& a,uint3 tg) {
        \\ Task tasks[32];for(uint t=0;t<32;++t){switch(control){case 0:tasks[t]=c0::tf_exl3_matmul_rows<RP,Q>(x,w,y,a,t,tg);break;case 1:tasks[t]=c1::tf_exl3_matmul_rows<RP,Q>(x,w,y,a,t,tg);break;default:tasks[t]=c2::tf_exl3_matmul_rows<RP,Q>(x,w,y,a,t,tg);}}exl3_tasks(tasks);
        \\}
        \\extern "C" unsigned long long tf_exl3_small_m_cpu(const unsigned short* input,const unsigned char* w,float* y,const void* args,int mode,int control) {
        \\ const auto& a=*static_cast<const TfExl3Args*>(args);exl3_decode_count=0;const auto* x=reinterpret_cast<const half*>(input);
        \\ if(!mode){auto one=a;one.rows=1;for(uint row=0;row<a.rows;++row)for(uint col=0;col<a.n/32;++col){Task tasks[32];for(uint t=0;t<32;++t)tasks[t]=tf_exl3_matmul_row(x+row*a.k,w,y+row*a.n,one,t,{col,0,0});exl3_tasks(tasks);}return exl3_decode_count;}
        \\ const uint q=a.rows<=2?2:a.rows<=4?4:8;const uint rp=a.rows<=8?1:a.rows<=16?2:4;
        \\ for(uint row=0;row<(a.rows+rp*q-1)/(rp*q);++row)for(uint col=0;col<a.n*q/32;++col){uint3 tg{col,row,0};if(q==2)tile<1,2>(control,x,w,y,a,tg);else if(q==4)tile<1,4>(control,x,w,y,a,tg);else if(rp==1)tile<1,8>(control,x,w,y,a,tg);else if(rp==2)tile<2,8>(control,x,w,y,a,tg);else tile<4,8>(control,x,w,y,a,tg);}return exl3_decode_count;
        \\}
    );
    return out.toOwnedSlice();
}

pub fn add(b: *std.Build) void {
    const target = b.graph.host;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("empty.zig", "pub const bytes = \"\";\n") });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"), .target = target });
    const projection = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_projection.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "core", .module = core } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/exl3_small_m_host.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "exl3_projection", .module = projection }} });
    const facade = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_metal_exports.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "core", .module = core } } });
    const fixture = b.addTest(.{ .emit_object = true, .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_exl3_small_m.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = facade }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, .ReleaseSafe) } } }) });
    _ = fixture.getEmittedBin();
    b.step("compile-exl3-small-m-contract-host", "Compile shared-row Metal contract definitions without shader/device execution").dependOn(&fixture.step);
    projection.addCSourceFile(.{ .file = b.path("zig/tests/exl3_small_m_objc.c"), .flags = &.{} });
    const stages = b.addRunArtifact(b.addTest(.{ .root_module = projection, .filters = &.{ "EXL3 small-M", "EXL3 stages", "EXL3 indexed" } }));
    b.step("test-exl3-small-m-dispatch-host", "Actual EXL3 stage recording across default/opt-in rows, routing and indexing").dependOn(&stages.step);
    wire(b, root);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.setCwd(b.path("."));
    b.step("test-exl3-small-m-host", "Maintained Metal row bodies under CPU shuffles, exact scalar oracle and live arithmetic/tail controls").dependOn(&run.step);
}
