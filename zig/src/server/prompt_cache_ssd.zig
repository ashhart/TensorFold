//! NVMe SSD prefix-cache spill tier CLI flags and environment resolution (--prompt-cache-ssd-dir / --prompt-cache-ssd-gib).
//! Maps directly onto TensorFold's block-deduplicated rows spill store (.spill = .evicted) with atomic rename,
//! Wyhash payload/meta checksums, model+NVFP4 policy fingerprinting, and bounded LRU disk cap.
const std = @import("std");
const sys = @import("sys");
const cli = @import("cli.zig");
const Allocator = std.mem.Allocator;

pub const dir_env = "TF_PROMPT_CACHE_SSD_DIR";
pub const gib_env = "TF_PROMPT_CACHE_SSD_GIB";
/// Default disk budget (GiB) when --prompt-cache-ssd-dir / TF_PROMPT_CACHE_SSD_DIR is set without an explicit GiB cap.
pub const default_gib: f64 = 16.0;

pub const Resolved = struct {
    dir: ?[]const u8 = null,
    gib: ?f64 = null,

    pub fn active(r: Resolved) bool {
        return (r.gib orelse 0) > 0;
    }
};

/// Parse --prompt-cache-ssd-dir and --prompt-cache-ssd-gib; false for any other flag.
pub fn flag(a: Allocator, out: *cli.Args, name: []const u8, v: []const u8, u: *cli.Usage) error{ Usage, OutOfMemory }!bool {
    if (std.mem.eql(u8, name, "--prompt-cache-ssd-dir")) {
        if (v.len == 0) return cli.fail(u, a, "argument --prompt-cache-ssd-dir: directory must not be empty", .{});
        out.prompt_cache_ssd_dir = v;
        return true;
    }
    if (std.mem.eql(u8, name, "--prompt-cache-ssd-gib")) {
        out.prompt_cache_ssd_gib = try cli.gib(u, a, name, v);
        return true;
    }
    return false;
}

fn envNonEmpty(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (s.len > 0) s else null;
}

fn parseEnvGib(name: [*:0]const u8) ?f64 {
    const s = envNonEmpty(name) orelse return null;
    const g = @import("fields.zig").pyFloat(s) orelse return null;
    if (!std.math.isFinite(g) or g < 0 or g >= 1 << 34) return null;
    return g;
}

/// Effective SSD prefix-cache spill config combining CLI flags, --spill-gib, and TF_PROMPT_CACHE_SSD_* env overrides.
/// Never reads environment variables under --confidential.
pub fn resolve(args: cli.Args) Resolved {
    const env_dir = if (args.confidential) null else envNonEmpty(dir_env);
    const env_gib = if (args.confidential) null else parseEnvGib(gib_env);
    const dir = args.prompt_cache_ssd_dir orelse env_dir;
    const ssd_gib_raw = args.prompt_cache_ssd_gib orelse env_gib;
    const ssd_gib: ?f64 = if (ssd_gib_raw) |g| g else if (dir != null) default_gib else null;
    const spill_gib = args.spill_gib;
    const eff_gib: ?f64 = blk: {
        const a_on = (ssd_gib orelse 0) > 0;
        const b_on = (spill_gib orelse 0) > 0;
        if (a_on and b_on) break :blk @min(ssd_gib.?, spill_gib.?);
        if (a_on) break :blk ssd_gib;
        if (b_on) break :blk spill_gib;
        break :blk null;
    };
    return .{ .dir = if ((eff_gib orelse 0) > 0) dir else null, .gib = eff_gib };
}

pub fn active(args: cli.Args) bool {
    return resolve(args).active();
}

test {
    _ = @import("prompt_cache_ssd_test.zig");
}
