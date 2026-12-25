//! Passive adapter for optional Qwen27 Metal bridge; delegates to `tf_myelin_qwen27` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const mtl = @import("metal");
const Host = @import("qwen27_served.zig").Host;
const Allocator = std.mem.Allocator;

pub const Config = if (myelin_opts.enabled) @import("tf_myelin_qwen27").Config else struct {
    on: bool = false,
    cache_dir: ?[]const u8 = null,
    no_cache: bool = false,
    model_dir: []const u8 = "",
};

pub const Bridge = if (myelin_opts.enabled)
    @import("tf_myelin_qwen27").BridgeFor(Host)
else
    struct {
        pub fn attach(_: Allocator, _: std.Io, _: *Host, _: Config) !*@This() {
            return error.MyelinNotCompiled;
        }
        pub fn deinit(_: *@This(), _: ?mtl.ResidencySet.Follow) void {}
    };
