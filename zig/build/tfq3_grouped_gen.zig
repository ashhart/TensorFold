//! Emit the TFQ3 grouped MoE and fused SwiGLU CUDA host-contract translation unit with planted faults.
const std = @import("std");
const faults = @import("faults");

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3) {
        std.debug.print("usage: tfq3-grouped-gen OUT SRC...\n", .{});
        return 2;
    }
    var sources = try a.alloc([]const u8, args.len - 2);
    for (args[2..], 0..) |path, i| {
        sources[i] = try std.Io.Dir.cwd().readFileAlloc(init.io, path, a, .limited(4 << 20));
    }
    const text = try generate(a, sources);
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[1], .data = text });
    return 0;
}

/// The kernels' text without includes, and without the extern "C" entry points the host runners replace.
fn body(a: std.mem.Allocator, sources: []const []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (sources) |src| {
        const end = std.mem.indexOf(u8, src, "extern \"C\" {") orelse src.len;
        var lines = std.mem.splitScalar(u8, src[0..end], '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "#include") or std.mem.startsWith(u8, line, "#pragma once")) continue;
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }
    return out.toOwnedSlice(a);
}

/// `text` with one planted fault applied, refusing a fault whose site no longer occurs as written.
fn plant(a: std.mem.Allocator, text: []const u8, f: faults.Fault) ![]const u8 {
    var from: usize = 0;
    if (f.within.len > 0) {
        if (std.mem.count(u8, text, f.within) != 1) return error.PlantedFaultSiteChanged;
        from = std.mem.indexOf(u8, text, f.within).?;
    } else if (std.mem.count(u8, text, f.find) != 1) return error.PlantedFaultSiteChanged;
    const at = from + (std.mem.indexOf(u8, text[from..], f.find) orelse return error.PlantedFaultSiteChanged);
    return std.mem.concat(a, u8, &.{ text[0..at], f.put, text[at + f.find.len ..] });
}

fn generate(a: std.mem.Allocator, sources: []const []const u8) ![]const u8 {
    const shipped = try body(a, sources);
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "#include \"tfq3_grouped_host_support.h\"\n");
    for (0..faults.variants) |v| {
        const text = if (v == 0) shipped else try plant(a, shipped, faults.list[v - 1]);
        try out.print(a, "namespace v{d} {{\n{s}\n{s}}}\n", .{ v, text, runner });
    }
    try out.appendSlice(a, "extern \"C\" void tf_tq3h_math(float (*e)(float)) { tq3h::math_exp = e; }\n");
    try out.appendSlice(a, "extern \"C\" float tf_tq3h_glu(int shared, float g, float u, float lim, unsigned mode) {\n" ++
        "  return shared ? v0::tfq3_glu(g, u, lim, mode) : v0::tfq3_opt_glu(g, u, lim, mode);\n}\n");
    try out.appendSlice(a, "extern \"C\" int tf_tq3h_run(int variant, int kernel, unsigned bits, const uint64_t* a, " ++
        "unsigned gx, unsigned gy, unsigned threads) {\n  switch (variant) {\n");
    for (0..faults.variants) |v| try out.print(
        a,
        "    case {d}: return v{d}::run(kernel, bits, a, gx, gy, threads);\n",
        .{ v, v },
    );
    try out.appendSlice(a, "    default: return -1;\n  }\n}\n");
    return out.toOwnedSlice(a);
}

/// Per variant: one recorded launch of the gate+up (0), down (1) or fused dense SwiGLU (2) kernel at `bits`.
const runner =
    \\template <class T> T* P(const uint64_t* a, int i) { return reinterpret_cast<T*>(uintptr_t(a[i])); }
    \\inline uint32_t U(const uint64_t* a, int i) { return uint32_t(a[i]); }
    \\inline float F(const uint64_t* a, int i) { return tq3h::bits_as<float>(uint32_t(a[i])); }
    \\template <uint32_t B> void launch(int kernel, const uint64_t* a, uint32_t gx, uint32_t gy, uint32_t threads) {
    \\  const auto* T = P<const Tfq3Tables>(a, 3);
    \\  const auto* M = P<const Tfq3ExpertMeta>(a, 2);
    \\  const auto* items = P<const int32_t>(a, 5);
    \\  const auto* counts = P<const int32_t>(a, 6);
    \\  const auto* members = P<const int32_t>(a, 7);
    \\  if (kernel == 0) {
    \\    tq3h::run_grid(gx, gy, threads, [&] {
    \\      tfq3_moe_grouped_gateup_impl<B>(P<const uint32_t>(a, 0), P<const __half>(a, 1), M, T, P<const __half>(a, 4),
    \\                                      items, counts, members, P<__half>(a, 8), U(a, 9), U(a, 10), U(a, 11),
    \\                                      U(a, 12), F(a, 13), U(a, 14));
    \\    });
    \\  } else if (kernel == 1) {
    \\    tq3h::run_grid(gx, gy, threads, [&] {
    \\      tfq3_moe_grouped_down_impl<B>(P<const uint32_t>(a, 0), P<const __half>(a, 1), M, T, P<const __half>(a, 4),
    \\                                    items, counts, members, P<const float>(a, 8), P<void>(a, 9), U(a, 10),
    \\                                    U(a, 11), U(a, 12), U(a, 13), U(a, 14), U(a, 15));
    \\    });
    \\  } else {
    \\    tq3h::run_grid(gx, gy, threads, [&] {
    \\      tfq3_wmma_prefill64_swiglu_impl<B>(P<const uint32_t>(a, 0), P<const __half>(a, 1), P<const uint32_t>(a, 2),
    \\                                         P<const __half>(a, 3), P<const Tfq3Tables>(a, 4),
    \\                                         P<const __half>(a, 5), P<void>(a, 6), U(a, 7), U(a, 8), U(a, 9),
    \\                                         U(a, 10), U(a, 11), U(a, 12), U(a, 13), F(a, 14), U(a, 15), U(a, 16));
    \\    });
    \\  }
    \\}
    \\int run(int kernel, unsigned bits, const uint64_t* a, unsigned gx, unsigned gy, unsigned threads) {
    \\  if (kernel < 0 || kernel > 2) return -1;
    \\  switch (bits) {
    \\    case 3: launch<3>(kernel, a, gx, gy, threads); return 0;
    \\    case 4: launch<4>(kernel, a, gx, gy, threads); return 0;
    \\    case 5: launch<5>(kernel, a, gx, gy, threads); return 0;
    \\    default: return -1;
    \\  }
    \\}
    \\
;
