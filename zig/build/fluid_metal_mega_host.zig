//! test-fluid-metal-mega-host: the megakernel's shader text on 32 host lanes, and its pipeline bank, no GPU.
const std = @import("std");
const faults = @import("../kernels/metal/fluid_mega/faults.zig");
const translate = @import("qwen4_coupled_metal_host.zig").translate;
const source = @embedFile("../kernels/metal/fluid_mega/mega.metal");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/fluid_mega/host_test.zig"),
        .target = b.graph.host,
        .optimize = mode,
        .link_libc = true,
    });
    const text = generate(b.allocator) catch |e| std.debug.panic("megakernel host translation: {t}", .{e});
    const flags: []const []const u8 = &.{
        "-std=c++20",
        "-O1",
        "-fno-exceptions",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
    };
    root.addIncludePath(b.path("zig/kernels/metal/fluid_mega"));
    root.addCSourceFile(.{ .file = b.addWriteFiles().add("fluid_mega_host.cpp", text), .flags = flags });
    const about = "Metal megakernel: each variant's bytes against the unfused graph, planted faults and the bank";
    const step = b.step("test-fluid-metal-mega-host", about);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    step.dependOn(&bank(b, mode).step);
    test_step.dependOn(step);
}

/// The bank over the real Metal runtime, as an object never linked or run: its calls type-check on any host.
fn bank(b: *std.Build, mode: std.builtin.OptimizeMode) *std.Build.Step.Compile {
    const metal = b.createModule(.{
        .root_source_file = b.path("zig/src/metal/metal.zig"),
        .target = b.graph.host,
        .optimize = mode,
        .link_libc = true,
    });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/fluid_mega/compile.zig"),
        .target = b.graph.host,
        .optimize = mode,
        .link_libc = true,
        .imports = &.{.{ .name = "metal", .module = metal }},
    });
    return b.addObject(.{ .name = "fluid-mega-bank", .root_module = root });
}

/// A C++ namespace for the shader as written and one for each planted fault, behind the test's C entries.
fn generate(a: std.mem.Allocator) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "#include \"host_lanes.h\"\nnamespace fm_host {\n");
    for (0..faults.versions) |version| {
        var metal: []const u8 = source;
        if (version > 0) {
            const fault = faults.list[version - 1];
            if (std.mem.count(u8, metal, fault.find) != 1) return error.PlantedFaultSiteChanged;
            metal = try std.mem.replaceOwned(u8, a, metal, fault.find, fault.put);
        }
        const body = try translate(a, try variables(a, metal));
        try out.print(a, "namespace v{d} {{\n{s}{s}}}\n", .{ version, body, runners });
    }
    try out.appendSlice(a, "constexpr void (*runs[])(const uint*, const Slot*, uint, uint) = {");
    for (0..faults.versions) |version| try out.print(a, "v{d}::run, ", .{version});
    try out.appendSlice(a, "};\nconstexpr uint (*glus[])(uint, uint) = {");
    for (0..faults.versions) |version| try out.print(a, "v{d}::glu, ", .{version});
    try out.appendSlice(a, "};\n" ++ entries ++ "}  // namespace fm_host\n");
    return out.toOwnedSlice(a);
}

/// The shader with its function constants as variables, so one compile runs every variant.
fn variables(a: std.mem.Allocator, metal: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var set: std.ArrayList(u8) = .empty;
    var bound: std.ArrayList(u8) = .empty;
    var buffers: usize = 0;
    var lines = std.mem.splitScalar(u8, metal, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "constant ")) {
            const kind, const rest = try cut(line["constant ".len..], " ");
            if (cut(rest, " [[function_constant(")) |found| {
                const name, const index = found;
                try out.print(a, "static {s} {s};\n", .{ kind, name });
                try set.print(a, "  {s} = c[{s}];\n", .{ name, (try cut(index, ")]];"))[0] });
            } else |_| {
                // a derived constant reads the variables anew each time it is used
                const name, const value = try cut(rest, " = ");
                const live = "const struct {{ operator {s}() const {{ return {s}; }} }} {s}{{}};\n";
                try out.print(a, live, .{ kind, (try cut(value, ";"))[0], name });
            }
            continue;
        }
        if (cut(line, "[[buffer(")) |found| {
            const index, const gate = try cut(found[1], ")");
            // the runner passes buffers by position
            if (try std.fmt.parseInt(usize, index, 10) != buffers) return error.BufferOrder;
            buffers += 1;
            const name = if (cut(gate, "function_constant(")) |g| (try cut(g[1], ")"))[0] else |_| "true";
            try bound.print(a, " | uint({s}) << {s}", .{ name, index });
        } else |_| {}
        try out.print(a, "{s}\n", .{line});
    }
    try out.print(a, "static void set(const uint* c) {{\n{s}}}\n", .{set.items});
    try out.print(a, "static uint bound() {{ return 0u{s}; }}\n", .{bound.items});
    return out.toOwnedSlice(a);
}

/// The text before and after the first `mark`.
fn cut(text: []const u8, mark: []const u8) error{ShaderText}!struct { []const u8, []const u8 } {
    const at = std.mem.indexOf(u8, text, mark) orelse return error.ShaderText;
    return .{ text[0..at], text[at + mark.len ..] };
}

const runners =
    \\static void run(const uint* constants, const Slot* b, uint columns, uint tiles) {
    \\  set(constants);
    \\  const FmArgs* args = b[2];
    \\  for (uint y = 0; y < tiles; ++y)
    \\    for (uint x = 0; x < columns; ++x)
    \\      run_group([&](uint lane) {
    \\        tf_fluid_mega(b[0], b[1], *args, b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
    \\                      b[13], uint2{x, y}, lane);
    \\      });
    \\}
    \\static uint glu(uint gate_sum, uint up_sum) {
    \\  return as_type<uint>(fm_swiglu(as_type<float>(gate_sum), as_type<float>(up_sum))) >> 16;
    \\}
    \\
;

const entries =
    \\extern "C" int tf_fluid_mega_run(uint version, const uint* constants, const Slot* b, uint columns,
    \\                                 uint tiles) {
    \\  if (version >= sizeof(runs) / sizeof(runs[0])) return -1;
    \\  runs[version](constants, b, columns, tiles);
    \\  return 0;
    \\}
    \\extern "C" uint tf_fluid_mega_swiglu(uint version, uint gate_sum, uint up_sum) {
    \\  return version < sizeof(glus) / sizeof(glus[0]) ? glus[version](gate_sum, up_sum) : ~0u;
    \\}
    \\extern "C" uint tf_fluid_mega_silu(uint gate) {
    \\  return as_type<uint>(v0::fm_round(v0::fm_silu(as_type<float>(gate << 16)))) >> 16;
    \\}
    \\extern "C" uint tf_fluid_mega_round(uint sum) {
    \\  return as_type<uint>(v0::fm_round(as_type<float>(sum))) >> 16;
    \\}
    \\extern "C" uint tf_fluid_mega_bound(const uint* constants) {
    \\  v0::set(constants);
    \\  return v0::bound();
    \\}
    \\
;
