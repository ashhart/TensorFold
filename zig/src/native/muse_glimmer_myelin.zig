//! Passive adapter for an optional Muse Glimmer Metal bridge; delegates to `tf_myelin_muse_glimmer` when compiled.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const Allocator = std.mem.Allocator;

/// A `-Dmyelin=true` build whose tf-myelin package ships `src/native/muse_glimmer_myelin.zig`.
pub const compiled = myelin_opts.enabled and myelin_opts.has_muse_glimmer;

const Pkg = if (compiled) @import("tf_myelin_muse_glimmer") else struct {};

pub const Config = if (compiled) Pkg.Config else struct {
    on: bool = false,
    cache_dir: ?[]const u8 = null,
    no_cache: bool = false,
    model_dir: []const u8 = "",
};

pub const not_compiled = "Muse Glimmer 1.5: --myelin needs the optional tf-myelin extension (rebuild with -Dmyelin=true)";
pub const no_bridge = "Muse Glimmer 1.5: --myelin needs a tf-myelin package with the Muse Glimmer bridge; serve without --myelin";

/// Why `--myelin` cannot attach to this family in this build, checked before any file or device is opened.
pub fn refusal(o: anytype) ?[]const u8 {
    if (!o.myelin) return null;
    if (comptime !myelin_opts.enabled) return not_compiled;
    if (comptime !myelin_opts.has_muse_glimmer) return no_bridge;
    return null;
}

/// The bridge's settings from the serve options: `--myelin`, its cache directory, and the checkpoint directory.
pub fn config(o: anytype) Config {
    return .{ .on = o.myelin, .cache_dir = o.myelin_cache_dir, .no_cache = o.myelin_no_cache, .model_dir = o.dir };
}

/// `attach` installs the LaneHost hook (status, tuning and the idle step) and `deinit` removes it again.
pub fn BridgeFor(comptime Host: type) type {
    if (compiled) return Pkg.BridgeFor(Host);
    return struct {
        pub fn attach(_: Allocator, _: std.Io, _: *Host, _: Config) !*@This() {
            return error.MyelinNotCompiled;
        }
        pub fn deinit(_: *@This()) void {}
    };
}
