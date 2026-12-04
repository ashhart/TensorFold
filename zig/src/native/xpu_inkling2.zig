//! The Inkling 2 Mini entry of the Intel GPU lane host: opens the engine when the build has it, else refuses by name.
const std = @import("std");
const api = @import("engine_api");
const inkling2 = @import("inkling2_xpu");
const Allocator = std.mem.Allocator;

pub const model_type = inkling2.model_type;

/// A build without the kernels (no ocloc): `refuse` is the whole open, and the lane host allows that with this flag.
pub const refuse_only = !live;

const live = @import("xpu_engine_options").inkling2;

/// Whether the row reads pictures (--vision): when the engine is built.
pub const pictures = live;

/// The open with its own backend (the lane host calls it with the window it settled).
pub fn openOwn(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, window: i64, problem: *[]const u8) !?api.Opened {
    return if (live) @import("xpu_inkling2_host.zig").open(a, gpa, io, o, window, problem) else unreachable;
}

/// What the Intel GPU engine does not serve, by flag: the first named one, before the checkpoint is read.
pub fn flagRefusal(o: api.Open) ?[]const u8 {
    const name = inkling2.model_type;
    if (o.cfg_enabled or o.cfg_batched) return name ++ ": classifier-free guidance is unsupported; images need --vision and audio is unsupported";
    if (o.loops != null) return name ++ ": the model has exactly three core passes; --loops cannot override them";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return name ++ ": external draft controls are unsupported";
    if (o.precision != null) return name ++ ": the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision";
    if (o.speed_up != null) return name ++ ": this engine serves one card; --speed-up is unsupported";
    if (o.learn != null or o.learn_conversations) return name ++ ": learned disk states are not implemented; serve without --learn and --learn-conversations";
    if (o.kv8) return name ++ ": --kv-cache fp8 is not supported on the Intel GPU; the attention caches are bf16";
    if (o.prompt_int8) return name ++ ": --prompt-precision int8 is not supported on the Intel GPU";
    if (o.tp > 1) return name ++ ": tensor parallelism is not supported on the Intel GPU";
    if (o.drafter != null) return name ++ ": the DSpark drafter is not on the Intel GPU yet; serve without --drafter";
    return null;
}

/// The config.json's refusal when the engine is built: null for a looped Mini.
fn configOnly(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    const path = std.fs.path.join(a, &.{ o.dir, "config.json" }) catch return inkling2.unavailable;
    const json = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch
        return std.fmt.allocPrint(a, "{s}: cannot read {s}", .{ model_type, path }) catch inkling2.unavailable;
    return inkling2.configRefusal(a, json) catch inkling2.unavailable;
}

/// The refusal from config.json; never null, so an allocation failure still stops the open before the driver.
pub fn refuse(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    if (flagRefusal(o)) |why| return why;
    if (live) return configOnly(a, io, o);
    const path = std.fs.path.join(a, &.{ o.dir, "config.json" }) catch return inkling2.unavailable;
    const json = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch
        return std.fmt.allocPrint(a, "{s}: cannot read {s}", .{ model_type, path }) catch inkling2.unavailable;
    return inkling2.refusal(a, json) catch inkling2.unavailable;
}
