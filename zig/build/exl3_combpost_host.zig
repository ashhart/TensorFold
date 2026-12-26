//! The unchanged rot_combine and glue hc_post Metal bodies against the fused rot_combpost, compiled as host C++.
const std = @import("std");

const bf16_round = @embedFile("../kernels/metal/core/bf16_round.metal");
const epilogue = @embedFile("../kernels/metal/core/exl3_fast_epilogue.metal");
const common = @embedFile("../kernels/metal/core/exl3_fast_common.metal");
const glue = @embedFile("../kernels/metal/deepseek_v41/glue_tmp.metal");

fn translate(a: std.mem.Allocator, original: []const u8) ![]const u8 {
    var text = original;
    for ([_][2][]const u8{ .{ "const device ", "const " }, .{ "device ", "" }, .{ "constant ", "const " }, .{ "threadgroup float ", "static float " }, .{ "threadgroup uint ", "static uint " }, .{ "thread ", "" }, .{ "kernel void ", "void " } }) |pair|
        text = try std.mem.replaceOwned(u8, a, text, pair[0], pair[1]);
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.Attribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    return text;
}

/// `text` from the start of `from` up to, not including, `to`.
fn span(text: []const u8, from: []const u8, to: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, from) orelse return error.Boundary;
    const end = std.mem.indexOfPos(u8, text, at, to) orelse return error.Boundary;
    return text[at..end];
}

/// The kernel named by `head` through its closing brace at column 0.
fn kernel(text: []const u8, head: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, head) orelse return error.Boundary;
    const end = std.mem.indexOfPos(u8, text, at, "\n}\n") orelse return error.Boundary;
    return text[at .. end + 3];
}

/// Replaces the one occurrence of `term`; a control that plants nothing is refused.
fn plant(a: std.mem.Allocator, text: []const u8, term: []const u8, with: []const u8) ![]const u8 {
    if (std.mem.count(u8, text, term) != 1) return error.ControlNotPlanted;
    return std.mem.replaceOwned(u8, a, text, term, with);
}

pub fn generate(a: std.mem.Allocator, variant: []const u8) ![]const u8 {
    const fused_head = "// glue_tmp.metal's hc_post of one column";
    const fused = epilogue[(std.mem.indexOf(u8, epilogue, fused_head) orelse return error.Boundary)..];
    const glue_post = try kernel(glue, "kernel void tf_dsv41_g_hcpost(");
    const pragma = std.mem.indexOf(u8, glue, "#pragma clang fp contract(off)") orelse return error.GlueContract;
    if (pragma > std.mem.indexOf(u8, glue, glue_post).? or std.mem.indexOf(u8, glue, "fp contract(on)") != null) return error.GlueContract;
    const sum = "((c[k] * float(res[0]) + c[4 + k] * float(res[dim])) + c[8 + k] * float(res[2u * dim])) +\n                     c[12 + k] * float(res[3u * dim]);";
    const regrouped = "(c[k] * float(res[0]) + c[4 + k] * float(res[dim])) + (c[8 + k] * float(res[2u * dim]) + c[12 + k] * float(res[3u * dim]));";
    const controls = [_][]const u8{
        fused,
        try plant(a, fused, "#pragma clang fp contract(off)\n", ""),
        try plant(a, fused, sum, regrouped),
        try plant(a, fused, "const uint slot = slots[rank];", "const uint slot = rank;"),
    };
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#include \"exl3_combpost_support.h\"\nnamespace {\n");
    try out.writer.writeAll(try translate(a, try span(common, "struct TfExl3FastArgs {", "// Bit-exact register-only mul1 decode")));
    try out.writer.writeAll(try translate(a, bf16_round));
    try out.writer.writeAll(try translate(a, try span(epilogue, "inline float tf_fast_bf(ushort x)", "inline float tf_fast_clip(")));
    try out.writer.writeAll(try translate(a, try span(epilogue, "struct TfExl3RotCombine {", "[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combine(")));
    try out.writer.print("namespace rc {{\n{s}}}\n", .{try translate(a, try kernel(epilogue, "[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combine("))});
    for (controls, 0..) |body, i| try out.writer.print("namespace c{d} {{\n{s}}}\n", .{ i, try translate(a, body) });
    try out.writer.print("namespace gl {{\n#define TF_CTL 0\n#pragma clang fp contract(off)\n{s}\n{s}\n{s}\n{s}}}\n", .{
        try span(glue, "inline float tf_g_in(", "\n"),
        try span(glue, "inline float tf_g_run(", "\n"),
        try span(glue, "struct TfGHcArgs2 {", "\n\n"),
        try translate(a, glue_post),
    });
    try out.writer.writeAll("}\n");
    try out.writer.writeAll(try std.mem.replaceOwned(u8, a, entries, "@V@", variant));
    return out.toOwnedSlice();
}

const entries =
    \\struct TfCombpostCase { uint rows, n, picks, experts, has_shared, pad; const float* sums; const ushort* shared_down;
    \\  const uint* route_ids; const ushort* sv; const ushort* bias; const uint* sv_signs; const uint* has_bias;
    \\  const ushort* res; const float* post; const float* comb; ushort* y; ushort* out; };
    \\struct TfCombpostRun { const TfCombpostCase* c; const TfExl3FastExpert* desc; TfExl3RotCombine d; uint3 tg; int control; };
    \\static void tf_combine_lane(void* p, uint lane, uint sg) {
    \\  const TfCombpostRun* r = static_cast<const TfCombpostRun*>(p); const TfCombpostCase* c = r->c;
    \\  rc::tf_exl3_rot_combine(c->sums, c->shared_down, c->route_ids, r->desc, c->y, r->d, lane, sg, r->tg);
    \\}
    \\static void tf_combpost_lane(void* p, uint lane, uint sg) {
    \\  const TfCombpostRun* r = static_cast<const TfCombpostRun*>(p); const TfCombpostCase* c = r->c;
    \\  const bfloat* res = reinterpret_cast<const bfloat*>(c->res); bfloat* out = reinterpret_cast<bfloat*>(c->out);
    \\  switch (r->control) {
    \\  case 0: c0::tf_exl3_rot_combpost(c->sums, c->shared_down, c->route_ids, r->desc, c->y, r->d, res, c->post, c->comb, out, lane, sg, r->tg); break;
    \\  case 1: c1::tf_exl3_rot_combpost(c->sums, c->shared_down, c->route_ids, r->desc, c->y, r->d, res, c->post, c->comb, out, lane, sg, r->tg); break;
    \\  case 2: c2::tf_exl3_rot_combpost(c->sums, c->shared_down, c->route_ids, r->desc, c->y, r->d, res, c->post, c->comb, out, lane, sg, r->tg); break;
    \\  default: c3::tf_exl3_rot_combpost(c->sums, c->shared_down, c->route_ids, r->desc, c->y, r->d, res, c->post, c->comb, out, lane, sg, r->tg); break;
    \\  }
    \\}
    \\static void tf_grid(const TfCombpostCase* c, int control, void (*lane)(void*, uint, uint)) {
    \\  TfExl3FastExpert desc[16];
    \\  if (c->experts > 16 || c->picks == 0 || c->picks > 8 || c->n % 128) abort();
    \\  for (uint e = 0; e < c->experts; ++e) {
    \\    memset(&desc[e], 0, sizeof(desc[e]));
    \\    desc[e].sv = c->sv + ulong(e) * c->n; desc[e].bias = reinterpret_cast<const half*>(c->bias + ulong(e) * c->n);
    \\    desc[e].sv_signs = c->sv_signs[e]; desc[e].has_bias = c->has_bias[e];
    \\  }
    \\  TfCombpostRun r = {c, desc, {c->rows, c->n, c->picks, c->experts, c->n, c->n, c->has_shared, 0}, {0, 0, 0}, control};
    \\  const uint threads = 32u * (c->picks < 8 ? c->picks : 8);
    \\  for (uint row = 0; row < c->rows; ++row) for (uint x = 0; x < c->n / 128; ++x) { r.tg = {x, row, 0}; tf_run_group(threads, lane, &r); }
    \\}
    \\extern "C" void tf_combpost_base_@V@(const TfCombpostCase* c) {
    \\  tf_grid(c, 0, tf_combine_lane);
    \\  const gl::TfGHcArgs2 h = {c->n, c->rows};
    \\  const bfloat* b = reinterpret_cast<const bfloat*>(c->y); const bfloat* res = reinterpret_cast<const bfloat*>(c->res);
    \\  for (uint row = 0; row < c->rows; ++row) for (uint x = 0; x < c->n; ++x)
    \\    gl::tf_dsv41_g_hcpost(b, res, c->post, c->comb, reinterpret_cast<bfloat*>(c->out), h, uint2{x, row});
    \\}
    \\extern "C" void tf_combpost_fused_@V@(const TfCombpostCase* c, int control) { tf_grid(c, control, tf_combpost_lane); }
    \\
;

const flags_off = [_][]const u8{ "-std=c++20", "-O1", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" };
const flags_on = [_][]const u8{ "-std=c++20", "-O1", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=on", "-fno-strict-aliasing" };

/// `test-exl3-combpost-host`: Debug and ReleaseSafe, both contraction modes, plus the decode entry points.
pub fn add(b: *std.Build, family: *std.Build.Module, exl3_proj: *std.Build.Module) void {
    const files = b.addWriteFiles();
    const off = files.add("exl3_combpost_off.cpp", generate(b.allocator, "off") catch @panic("EXL3 combine source boundary changed"));
    const on = files.add("exl3_combpost_on.cpp", generate(b.allocator, "on") catch @panic("EXL3 combine source boundary changed"));
    const step = b.step("test-exl3-combpost-host", "Fused EXL3 combine and hc_post against the two unchanged launches as host C++, Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{ .root_source_file = b.path("zig/tests/exl3_combpost_host.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "exl3_proj", .module = exl3_proj }} });
        root.addIncludePath(b.path("zig/tests"));
        root.addCSourceFile(.{ .file = off, .flags = &flags_off });
        root.addCSourceFile(.{ .file = on, .flags = &flags_on });
        if (b.graph.host.result.os.tag == .linux) root.linkSystemLibrary("pthread", .{});
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    const entry = b.addWriteFiles().add("dsv41_combpost_compile.zig",
        \\const m = @import("dsv41_metal");
        \\export fn tf_dsv41_combpost_entries() usize {
        \\    return @intFromPtr(&m.moe_exl3.encode) ^ @intFromPtr(&m.pipelines.exl3.expertsFastPost) ^
        \\        @intFromPtr(&m.pipelines.exl3.moeFastDecodeRestPost) ^ @intFromPtr(&m.pipelines.exl3.expertsFast) ^
        \\        @intFromPtr(&m.pipelines.exl3.moeFastDecodeRest);
        \\}
        \\
    );
    const object = b.addObject(.{ .name = "dsv41-combpost-compile", .root_module = b.createModule(.{ .root_source_file = entry, .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "dsv41_metal", .module = family }} }) });
    step.dependOn(&object.step);
}
