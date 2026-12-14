//! Recording driver checks the actual NAX loader's source, language, symbols and refusal cleanup.
const std = @import("std");
const loader = @import("metal_tfq6_pipelines.zig");
const t = std.testing;
const M = struct {
    var tensor = true;
    var language: usize = 400;
    var compile_fail = false;
    var fail_at: ?usize = null;
    var bad_limit = false;
    var calls: usize = 0;
    var live: usize = 0;
    var libraries: usize = 0;
    pub const types = struct {
        pub fn languageVersion(major: usize, minor: usize) usize {
            return major * 100 + minor;
        }
    };
    pub const Device = struct {
        pub fn tensorUnits(_: Device) bool {
            return tensor;
        }
    };
    pub const CompileOptions = struct {
        language: usize,
        pub fn mlx() CompileOptions {
            return .{ .language = M.language };
        }
    };
    pub const Library = struct {
        pub fn fromSourceNoLog(_: Device, source: []const u8, options: CompileOptions) !Library {
            try t.expectEqualStrings(@import("metal_tfq6_sources.zig").source, source);
            try t.expect(options.language >= 400);
            if (compile_fail) return error.Compile;
            libraries += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {
            libraries -= 1;
        }
    };
    pub const Pipeline = struct {
        index: usize,
        pub fn initOptional(_: Device, _: Library, name: []const u8, indirect: bool) !Pipeline {
            try t.expect(!indirect);
            const i = calls;
            calls += 1;
            const expected = [_][]const u8{ "tfq6_moe_bucket_tokens", "q4_tfq6_shared_tiles", "tfq6_moe_gu_swiglu_batched_a8", "tfq6_moe_down_batched_a8_bf16" };
            try t.expectEqualStrings(expected[i], name);
            if (fail_at == i) return error.Pipeline;
            live += 1;
            return .{ .index = i };
        }
        pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
            return error.UnexpectedFallback;
        }
        pub fn maxThreads(p: Pipeline) usize {
            return if (bad_limit) 1 else if (p.index == 1) 64 else 256;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn deinit(_: Pipeline) void {
            live -= 1;
        }
    };
};

test "Qwen4 M5 loader: real source and four production symbols, no fallback and failure cleanup" {
    var pipes: [4]M.Pipeline = undefined;
    M.tensor = false;
    try t.expect(!loader.nax(M, .{}, &pipes));
    M.tensor = true;
    M.language = 301;
    try t.expect(!loader.nax(M, .{}, &pipes));
    M.language = 400;
    try t.expectEqual(@as(usize, 0), M.calls);
    M.compile_fail = true;
    try t.expect(!loader.nax(M, .{}, &pipes));
    M.compile_fail = false;
    for (0..4) |i| {
        M.calls = 0;
        M.fail_at = i;
        try t.expect(!loader.nax(M, .{}, &pipes));
        try t.expectEqual(@as(usize, 0), M.live);
        try t.expectEqual(@as(usize, 0), M.libraries);
    }
    M.fail_at = null;
    M.calls = 0;
    M.bad_limit = true;
    try t.expect(!loader.nax(M, .{}, &pipes));
    try t.expectEqual(@as(usize, 0), M.live);
    M.bad_limit = false;
    M.calls = 0;
    try t.expect(loader.nax(M, .{}, &pipes));
    try t.expectEqual(@as(usize, 4), M.calls);
    for (pipes) |p| p.deinit();
    try t.expectEqual(@as(usize, 0), M.live);
    try t.expectEqual(@as(usize, 0), M.libraries);
}
