//! Compile the production QSA prep and its TF_Q4_ROWPAR_QKN staged form on CPU, with their real reductions.
const std = @import("std");
const sources = @import("qwen4_source_modules.zig");
const gen = @import("../src/families/qwen4/metal_attention_source.zig");
const stage = @import("../src/families/qwen4/metal_attention_stage.zig");
const edit = @import("../src/families/flashnext/geometry_source.zig");
const ctl = @import("../src/families/qwen4/qsa_control_source.zig");
const geometry: @import("../src/families/qwen4/cuda_attention.zig").Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 8, .top = 128 };
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("Qwen4 QSA prep boundaries changed; a stale CRLF checkout can read as changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_qsa_stage_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const production = try gen.sourceWith(sources, a, geometry);
    const prep = try edit.function(production, "void qwen4_attn_prep(");
    const text = try cpu(a, try std.mem.concat(a, u8, &.{
        "struct TF_RotaryScalar { float frequency,angle,cosine,sine,co,si; };\n",
        try edit.function(production, "inline TF_RotaryScalar tf_rotary_scalar("),
        "\n",
        prep,
        "\n",
        try stage.fromPrepWith(sources, a, prep),
        "\n",
    }));
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#define TF_METAL_STRICT_BFLOAT 1\n#include \"hc_native_support.h\"\n");
    try out.writer.writeAll(@import("../src/families/qwen4/metal_control.zig").declaration);
    try out.writer.writeAll("namespace qs {\n");
    try out.writer.writeAll(text);
    try out.writer.writeAll(
        \\}
        \\extern "C" void tf_q4_qsa_stage_cpu(int staged,const unsigned char* const* in,unsigned char* q,unsigned char* k,unsigned char* iq,unsigned char* v,unsigned char* ik,int rows) {
        \\  const float eps=1e-6f;const auto* p=reinterpret_cast<const bfloat*>(in[0]);const auto* qw=reinterpret_cast<const float*>(in[1]);
        \\  const auto* kw=reinterpret_cast<const float*>(in[2]);const auto* iw=reinterpret_cast<const float*>(in[3]);
        \\  const auto* pos=reinterpret_cast<const int32_t*>(in[4]);const auto* rope=reinterpret_cast<const float*>(in[5]);
        \\  auto* qo=reinterpret_cast<bfloat*>(q);auto* ko=reinterpret_cast<bfloat*>(k);auto* io=reinterpret_cast<bfloat*>(iq);
        \\  const uint heads=staged?37u:32u;
        \\  for(int r=0;r<rows;++r)for(uint h=0;h<heads;++h){Task tasks[256];for(uint t=0;t<256;++t)tasks[t]=staged?
        \\    qs::qwen4_attn_prep_stage(p,pos,qw,kw,iw,&eps,rope,qo,ko,io,reinterpret_cast<bfloat*>(v),reinterpret_cast<bfloat*>(ik),t/32,t%32,{t,0,0},{0,h,uint(r)}):
        \\    qs::qwen4_attn_prep(p,pos,qw,kw,iw,&eps,rope,qo,ko,io,t/32,t%32,{t,0,0},{0,h,uint(r)});
        \\  run_tasks(tasks,256);}
        \\}
        \\
    );
    try controls(a, &out.writer);
    return out.toOwnedSlice();
}

/// Each control of the actual staged library at the contract's geometry, run over a grid of `groups` by `threads`.
fn controls(a: std.mem.Allocator, out: *std.Io.Writer) !void {
    const library = try stage.sourceWith(sources, a, geometry);
    for (std.enums.values(ctl.Control), 0..) |control, index| {
        const all = try ctl.stageWith(sources, a, library, control);
        const planted = control == .nan or control == .repeat;
        const text = try cpu(a, try std.mem.concat(a, u8, &.{
            "struct TF_RotaryScalar { float frequency,angle,cosine,sine,co,si; };\n",
            try edit.function(all, "inline TF_RotaryScalar tf_rotary_scalar("),
            "\n",
            if (planted) try edit.function(all, "inline float qwen4_qsa_control(") else "",
            "\n",
            try edit.function(all, "void " ++ stage.name ++ "("),
            "\n",
        }));
        try out.print("namespace qsc{d} {{\n{s}\n", .{ index, text });
        try out.print(
            \\static void run(const unsigned char* const* in,unsigned char* const* o,int rows,unsigned repeat,unsigned groups,unsigned threads) {{
            \\  const Qwen4Control control_params{{repeat}};const float eps=1e-6f;const auto* p=reinterpret_cast<const bfloat*>(in[0]);
            \\  const auto* qw=reinterpret_cast<const float*>(in[1]);const auto* kw=reinterpret_cast<const float*>(in[2]);
            \\  const auto* iw=reinterpret_cast<const float*>(in[3]);const auto* pos=reinterpret_cast<const int32_t*>(in[4]);
            \\  const auto* rope=reinterpret_cast<const float*>(in[5]);bfloat* b[5];for(int i=0;i<5;++i)b[i]=reinterpret_cast<bfloat*>(o[i]);
            \\  for(int r=0;r<rows;++r)for(uint h=0;h<groups;++h){{Task tasks[256];for(uint t=0;t<threads;++t)
            \\    tasks[t]=qwen4_attn_prep_stage(p,pos,qw,kw,iw,&eps,rope,b[0],b[1],b[2],b[3],b[4],{s}t/32,t%32,{{t,0,0}},{{0,h,uint(r)}});
            \\  run_tasks(tasks,threads);}}
            \\}}
            \\}}
            \\
        , .{if (control == .repeat) "control_params," else ""});
    }
    try out.writeAll("extern \"C\" void tf_q4_qsa_stage_contract_cpu(int control,const unsigned char* const* in,unsigned char* const* o,int rows,unsigned repeat,unsigned groups,unsigned threads){switch(control){\n");
    for (0..std.enums.values(ctl.Control).len) |i| try out.print("case {d}:qsc{d}::run(in,o,rows,repeat,groups,threads);return;\n", .{ i, i });
    try out.writeAll("default:std::abort();}}\n");
}

/// MSL to the host's C++: coroutines for the reductions and barriers, threadgroup arrays as statics, no attributes.
fn cpu(a: std.mem.Allocator, msl: []const u8) ![]u8 {
    var text = msl;
    const replacements = [_][2][]const u8{
        .{ "return;", "co_return;" },
        .{ "const constant ", "const " },
        .{ "constant ", "const " },
        .{ "const device ", "const " },
        .{ "device ", "" },
        .{ "threadgroup float", "static float" },
        .{ "void qwen4_attn_prep(", "Task qwen4_attn_prep(" },
        .{ "void " ++ stage.name ++ "(", "Task " ++ stage.name ++ "(" },
        .{ "simd_sum(x * x)", "(co_await simd_sum(x * x))" },
        .{ "threadgroup_barrier(mem_flags::mem_threadgroup);", "co_await group_barrier();" },
    };
    for (replacements) |r| text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.QsaAttribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    return a.dupe(u8, text);
}
