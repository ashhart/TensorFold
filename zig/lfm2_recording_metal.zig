//! A recording loader has no device constructor, compiler, buffers, queue or dispatch implementation.
const std = @import("std");
const real = @import("real_metal");
pub const CompileOptions = struct {
    math_mode: real.types.MathMode = .safe,
    math_functions: real.types.MathFunctions = .fast,
    language: usize = real.types.languageVersion(4, 0),
    pub fn mlx() CompileOptions {
        if (@import("builtin").target.os.tag != .macos) return .{};
        const options = real.CompileOptions.mlx();
        return .{ .math_mode = options.math_mode, .math_functions = options.math_functions, .language = options.language };
    }
    pub fn mlxPrecise() CompileOptions {
        var options = CompileOptions.mlx();
        options.math_functions = .precise;
        return options;
    }
};
pub fn mlx() CompileOptions {
    return CompileOptions.mlx();
}
pub const Buffer = real.Buffer;
pub const ComputeEncoder = real.ComputeEncoder;
pub const Queue = real.Queue;
pub const Size = real.Size;
pub const Device = struct {
    units: bool,
    gen: u32,
    pub fn tensorUnits(d: Device) bool {
        return d.units;
    }
    pub fn generation(d: Device) u32 {
        return d.gen;
    }
    pub fn name(_: Device) [*:0]const u8 {
        return ""; // no chip the cutover table lists: its generation's cutover
    }
};
pub const objc = struct {
    pub const Pool = struct {
        pub fn push() Pool {
            return .{};
        }
        pub fn pop(_: Pool) void {}
    };
};
pub const Seen = struct { text: []const u8, options: CompileOptions };
pub const Library = struct {
    pub var allocator: std.mem.Allocator = undefined;
    pub var seen: [3]Seen = undefined;
    pub var count: usize = 0;
    pub fn fromSource(_: Device, text: []const u8, options: CompileOptions) !Library {
        if (std.mem.indexOf(u8, text, "lfm2_embed_b4") != null) {
            if (count == seen.len) return error.UnexpectedLfm2Library;
            seen[count] = .{ .text = try allocator.dupe(u8, text), .options = options };
            count += 1;
        }
        return .{};
    }
    pub fn deinit(_: Library) void {}
};
pub const Pipeline = struct {
    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
        return .{};
    }
    pub fn fromSource(device: Device, source: []const u8, options: CompileOptions, name: []const u8) !Pipeline {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        return Pipeline.init(device, lib, name, false);
    }
    pub fn loadAll(device: Device, lib: Library, names: anytype, out: []Pipeline, verbose: bool) !void {
        for (names, 0..) |name, i| out[i] = try Pipeline.init(device, lib, name, verbose);
    }
    pub fn fromSourceAll(device: Device, source: []const u8, options: CompileOptions, names: anytype, out: []Pipeline) !void {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        try loadAll(device, lib, names, out, false);
    }
    pub fn deinitAll(pipes: []const Pipeline) void {
        for (pipes) |pipe| pipe.deinit();
    }
    pub fn deinit(_: Pipeline) void {}
};
