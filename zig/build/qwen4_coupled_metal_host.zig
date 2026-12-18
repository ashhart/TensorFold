//! Translate the coupled-verify Metal source, and each planted fault of it, to C++ run as host threadgroups.
const std = @import("std");
const faults = @import("../src/families/qwen4/metal_coupled_faults.zig");
const source = @embedFile("../kernels/metal/qwen4/coupled_verify.metal");

pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch |e| std.debug.panic("coupled verify Metal translation: {t}", .{e});
    const flags: []const []const u8 = &.{
        "-std=c++20",
        "-fno-exceptions",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
    };
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_coupled_metal_host.cpp", text), .flags = flags });
}

/// The Metal text as C++: address spaces dropped, attributes removed, threadgroup arrays taken from the group arena.
pub fn translate(a: std.mem.Allocator, metal: []const u8) ![]const u8 {
    var text = try std.mem.replaceOwned(u8, a, metal, "#include <metal_stdlib>\n", "");
    while (std.mem.indexOf(u8, text, "[[")) |at| {
        const end = (std.mem.indexOfPos(u8, text, at, "]]") orelse return error.MetalAttribute) + 2;
        text = try std.mem.concat(a, u8, &.{ text[0..at], text[end..] });
    }
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const body = std.mem.trimStart(u8, line, " ");
        if (std.mem.startsWith(u8, body, "threadgroup ") and std.mem.endsWith(u8, body, "];")) {
            var parts = std.mem.tokenizeAny(u8, body["threadgroup ".len .. body.len - 2], " [");
            const ty = parts.next() orelse return error.ThreadgroupArray;
            const name = parts.next() orelse return error.ThreadgroupArray;
            const count = parts.next() orelse return error.ThreadgroupArray;
            try out.print(a, "{s}{s}* {s} = tg_array<{s}>({s});\n", .{
                line[0 .. line.len - body.len], ty, name, ty, count,
            });
        } else {
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }
    text = try out.toOwnedSlice(a);
    const swaps = [_][2][]const u8{
        .{ "threadgroup ", "" },
        .{ "thread const ", "const " },
        .{ "device ", "" },
        .{ "constant constexpr ", "constexpr " },
        .{ "constant ", "const " },
    };
    for (swaps) |r| text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    return text;
}

pub fn generate(a: std.mem.Allocator) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "#include \"coupled_metal_support.h\"\nnamespace q4cv_rt {\n");
    for (0..faults.variants) |v| {
        var metal: []const u8 = source;
        if (v > 0) {
            const f = faults.list[v - 1];
            if (std.mem.count(u8, metal, f.find) != 1) return error.PlantedFaultSiteChanged;
            metal = try std.mem.replaceOwned(u8, a, metal, f.find, f.put);
        }
        try out.print(a, "namespace v{d} {{\n{s}\n{s}}}\n", .{ v, try translate(a, metal), runners });
    }
    try out.appendSlice(a, "}  // namespace q4cv_rt\n");
    try out.appendSlice(a, "extern \"C\" void tf_q4cv_math(float (*e)(float), float (*l)(float)) " ++
        "{ q4cv_rt::math_exp = e; q4cv_rt::math_log = l; }\n");
    for (entries) |entry| {
        const head = "extern \"C\" int tf_q4cv_{s}(int variant, {s}) {{\n  switch (variant) {{\n";
        try out.print(a, head, .{ entry[0], entry[1] });
        const case = "    case {d}: q4cv_rt::v{d}::Run::{s}({s}); return 0;\n";
        for (0..faults.variants) |v| try out.print(a, case, .{ v, v, entry[0], entry[2] });
        try out.appendSlice(a, "    default: return -1;\n  }\n}\n");
    }
    return out.toOwnedSlice(a);
}

/// Each exported runner: its name, its C parameters, and the arguments it forwards to `Run`.
const entries = [_][3][]const u8{
    .{
        "penalties",
        "uint16_t* l, const void* e, unsigned vocab, unsigned count, unsigned grid",
        "l, e, vocab, count, grid",
    },
    .{
        "sample",
        "const uint16_t* l, const void* rows, unsigned* out, unsigned vocab, unsigned groups, unsigned tg",
        "l, rows, out, vocab, groups, tg",
    },
    .{
        "accept",
        "const unsigned* s, const unsigned* d, const void* w, void* res, unsigned vocab, unsigned groups, unsigned tg",
        "s, d, w, res, vocab, groups, tg",
    },
    .{ "group_sum", "const float* lanes, float* out", "lanes, out" },
    .{
        "top_keys",
        "const uint16_t* l, unsigned vocab, float inv_t, unsigned want, unsigned* out",
        "l, vocab, inv_t, want, out",
    },
    .{
        "cut",
        "const uint16_t* l, unsigned vocab, float inv_t, float m, float lo, float top_p, unsigned top_k, unsigned* out",
        "l, vocab, inv_t, m, lo, top_p, top_k, out",
    },
};

/// Per variant: the three kernels at a launch shape, and probes of the helpers the sampler is built from.
const runners =
    \\struct Run {
    \\  static void penalties(uint16_t* l, const void* e, uint vocab, uint count, uint grid) {
    \\    const uint2 dims{vocab, count};
    \\    for (uint i = 0; i < grid; ++i)
    \\      q4_coupled_apply_penalties(reinterpret_cast<bfloat*>(l), static_cast<const Q4CoupledPenalty*>(e), dims, i);
    \\  }
    \\  static void sample(const uint16_t* l, const void* rows, uint* out, uint vocab, uint groups, uint tg) {
    \\    const bfloat* L = reinterpret_cast<const bfloat*>(l);
    \\    const Q4CoupledRow* R = static_cast<const Q4CoupledRow*>(rows);
    \\    for (uint g = 0; g < groups; ++g)
    \\      run_group(tg, [&](uint t, uint lane, uint sg) {
    \\        q4_coupled_sample_rows(L, R, out, vocab, sg, lane, t, g);
    \\      });
    \\  }
    \\  static void accept(const uint* s, const uint* d, const void* w, void* res, uint vocab, uint groups, uint tg) {
    \\    const Q4CoupledWindow* W = static_cast<const Q4CoupledWindow*>(w);
    \\    for (uint g = 0; g < groups; ++g)
    \\      for (uint t = 0; t < tg; ++t)
    \\        q4_coupled_accept_windows(s, d, W, static_cast<Q4CoupledResult*>(res), vocab, t % 32u, g);
    \\  }
    \\  static Q4Shared shared() {
    \\    return {tg_array<float>(Q4_NSG), tg_array<uint>(Q4_NSG), tg_array<uint>(Q4_NSG), tg_array<atomic_uint>(256),
    \\            tg_array<uint>(4), tg_array<uint>(Q4_C), tg_array<uint>(Q4_C), tg_array<atomic_uint>(2)};
    \\  }
    \\  static void group_sum(const float* lanes, float* out) {
    \\    run_group(Q4_TG, [&](uint t, uint lane, uint sg) {
    \\      const Q4Shared s = shared();
    \\      const Q4RowView r = {nullptr, 0, 0, 1.0f, t, lane, sg};
    \\      out[t] = q4_group_sum(lanes[t], r, s);
    \\    });
    \\  }
    \\  static void top_keys(const uint16_t* l, uint vocab, float inv_t, uint want, uint* out) {
    \\    run_group(Q4_TG, [&](uint t, uint lane, uint sg) {
    \\      const Q4Shared s = shared();
    \\      const Q4RowView r = {reinterpret_cast<const bfloat*>(l), 0, vocab, inv_t, t, lane, sg};
    \\      const Q4Top k = q4_top_keys(r, want, s);
    \\      if (t == 0u) { out[0] = k.key; out[1] = k.above; out[2] = k.need; out[3] = k.idcut; }
    \\    });
    \\  }
    \\  static void cut(const uint16_t* l, uint vocab, float inv_t, float m, float lo, float top_p, uint top_k,
    \\                  uint* out) {
    \\    run_group(Q4_TG, [&](uint t, uint lane, uint sg) {
    \\      const Q4Shared s = shared();
    \\      const Q4RowView r = {reinterpret_cast<const bfloat*>(l), 0, vocab, inv_t, t, lane, sg};
    \\      Q4Mark top = Q4_END;
    \\      if (top_k != 0u && top_k < vocab) {
    \\        const Q4Top k = q4_top_keys(r, top_k, s);
    \\        top = Q4Mark{k.key, k.idcut};
    \\      }
    \\      const Q4Mark c = q4_nucleus(r, m, lo, top_p, top_k, top, s);
    \\      if (t == 0u) { out[0] = top.key; out[1] = top.id; out[2] = c.key; out[3] = c.id; }
    \\    });
    \\  }
    \\};
    \\
;
