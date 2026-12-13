//! Serve's recipe step and `tune --run`'s identity: this machine's fingerprint, then a sealed recipe or the defaults.
const std = @import("std");
const sys = @import("sys");
const core = @import("core");
const machine = @import("device/machine.zig");
const read = @import("device/read.zig");
const loader = core.tune_loader;
const registry = core.tune_registry;
const fingerprint = core.tune_fingerprint;
const Allocator = std.mem.Allocator;

/// What serve knows before its engine loads.
pub const Serving = struct {
    model_dir: []const u8,
    model_type: []const u8,
    /// Serve's backend name ("cuda", "mlx", "rocm"...); any other backend has no recipes.
    backend: []const u8,
    /// The ordinal the engine opens, as `ordinal` resolves it.
    device_index: u32 = 0,
    /// The binary's release version.
    version: []const u8,
    /// The driver's GPU list in its ordinal order (CUDA builds); null where the build cannot ask.
    driver_gpus: ?*const fn (Allocator) ?[]const machine.Gpu = null,
};

/// The ordinal the engine opens: --device, else TF_CUDA_DEVICE on CUDA, else 0; a malformed value is refused.
pub fn ordinal(backend: []const u8, flag: ?u32, env: *const std.process.Environ.Map) !u32 {
    if (registry.Backend.parse(backend) != .cuda) return flag orelse 0;
    return sys.environment.device(flag, env.get("TF_CUDA_DEVICE"));
}

/// What the GPU driver says, injectable so a host without one can be tested.
pub const Driver = struct {
    /// Its GPUs by ordinal, after its own visibility and ordering settings; null when it was not or could not be asked.
    gpus: ?[]const machine.Gpu = null,
    /// Its version ("580.65.06", "macos-27.2.1"); null when unreadable, which leaves the process unidentified.
    version: ?[]const u8 = null,
};

pub const Live = struct { fp: fingerprint.Fingerprint, target: registry.Target };
const Model = fingerprint.ModelIdentity;

/// TF_TUNE_RECIPE_DIR, else ~/.cache/tensorfold/recipes under HOME (USERPROFILE on Windows); null with neither.
pub fn recipeDir(a: Allocator, env: *const std.process.Environ.Map) !?[]const u8 {
    if (try sys.environment.path("TF_TUNE_RECIPE_DIR", env.get("TF_TUNE_RECIPE_DIR"))) |p| return try a.dupe(u8, p);
    const home = env.get("HOME") orelse env.get("USERPROFILE") orelse return null;
    if (home.len == 0) return null;
    return try std.fs.path.join(a, &.{ home, ".cache", "tensorfold", "recipes" });
}

/// TF_TUNE_RECIPE=0 or --no-recipe; a malformed value was already refused at startup by name.
pub fn optedOut(no_recipe: bool, env: *const std.process.Environ.Map) !bool {
    return no_recipe or !(try sys.environment.value(bool, "TF_TUNE_RECIPE", env.get("TF_TUNE_RECIPE"), true));
}

fn vendorOf(b: registry.Backend) machine.Vendor {
    return switch (b) {
        .cuda => .nvidia,
        .hip => .amd,
        .metal => .apple,
    };
}

/// The GPU the engine opens: CUDA's driver list at the ordinal (visibility and order applied), else a lone vendor GPU.
pub fn selectGpu(m: machine.Machine, b: registry.Backend, index: u32, d: Driver) ?machine.Gpu {
    if (b == .cuda) {
        const listed = d.gpus orelse return null;
        if (index >= listed.len or listed[index].vendor != .nvidia) return null;
        return listed[index];
    }
    if (index != 0) return null;
    var only: ?machine.Gpu = null;
    for (m.gpus) |g| if (g.vendor == vendorOf(b)) {
        if (only != null) return null;
        only = g;
    };
    return only;
}

/// "sm_120", "gfx942" or "apple_m4_max"; `fingerprint.validate` refuses the unknown form.
pub fn archOf(a: Allocator, m: machine.Machine, g: machine.Gpu) ![]const u8 {
    return switch (g.vendor) {
        .nvidia => if (g.sm != 0) std.fmt.allocPrint(a, "sm_{d}", .{g.sm}) else a.dupe(u8, "sm_unknown"),
        .amd => if (g.gfx.len != 0) a.dupe(u8, g.gfx) else a.dupe(u8, "gfx_unknown"),
        .apple => if (machine.appleChip(m.cpu)) |c| std.fmt.allocPrint(a, "apple_m{d}_{s}", .{ c.generation, @tagName(c.tier) }) else a.dupe(u8, "apple_unknown"),
        else => a.dupe(u8, "unknown"),
    };
}

/// The GPU's memory, or the system's for unified memory (Apple, GB10).
pub fn memoryOf(m: machine.Machine, g: machine.Gpu) u64 {
    return if (g.unified or g.memory == 0) m.ram else g.memory;
}

/// The kernel module's version on Linux, the OS version on a Mac (Metal ships with it); null when unreadable.
pub fn driverOf(a: Allocator, io: std.Io, m: machine.Machine, vendor: machine.Vendor) !?[]const u8 {
    if (vendor == .apple) {
        if (m.os_version.len == 0) return null;
        return try std.fmt.allocPrint(a, "macos-{s}", .{m.os_version});
    }
    const file = switch (vendor) {
        .nvidia => "/sys/module/nvidia/version",
        .amd => "/sys/module/amdgpu/version",
        else => return null,
    };
    if (m.os != .linux) return null;
    const text = std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(256)) catch return null;
    defer a.free(text);
    const v = std.mem.trim(u8, text, " \t\r\n");
    for (v) |ch| if (ch < 0x20 or ch > 0x7e) return null;
    return if (v.len == 0) null else try a.dupe(u8, v);
}

/// This machine's driver facts for `b`: CUDA's GPU list when the build can ask for it, and the driver version.
pub fn driverFacts(a: Allocator, io: std.Io, m: machine.Machine, b: registry.Backend, s: Serving) !Driver {
    return .{
        .gpus = if (b == .cuda) if (s.driver_gpus) |list| list(a) else null else null,
        .version = try driverOf(a, io, m, vendorOf(b)),
    };
}

/// This process's fingerprint; null when the backend has no recipes, the engine's GPU or the driver is not known.
pub fn fromMachine(a: Allocator, m: machine.Machine, s: Serving, d: Driver, engine: []const u8, model: Model) !?Live {
    const backend = registry.Backend.parse(s.backend) orelse return null;
    const g = selectGpu(m, backend, s.device_index, d) orelse return null;
    const fp: fingerprint.Fingerprint = .{
        .backend = backend.label(),
        .device = g.name,
        .arch = try archOf(a, m, g),
        .memory_tier_gib = fingerprint.memoryTier(memoryOf(m, g)),
        .driver = d.version orelse return null,
        .engine = engine,
        .model_type = s.model_type,
        .model_format = model.format,
        .model_id = try a.dupe(u8, &model.id),
    };
    fingerprint.validate(fp) catch return null;
    return .{ .fp = fp, .target = .{ .backend = backend, .sm = if (g.vendor == .nvidia) g.sm else 0, .model_type = s.model_type } };
}

/// The release version and the running binary's SHA-256: any rebuild is another engine.
pub fn engineOf(a: Allocator, io: std.Io, version: []const u8) ![]const u8 {
    const digest = try sys.file_identity.running(a, io);
    return std.fmt.allocPrint(a, "{s}+{s}", .{ version, &std.fmt.bytesToHex(digest, .lower) });
}

/// This process as the scan and its driver see it (`a` an arena); the GPU is settled before any weight is hashed.
pub fn live(a: Allocator, io: std.Io, s: Serving) ?Live {
    const m = read.quick(a, io) catch return null;
    const backend = registry.Backend.parse(s.backend) orelse return null;
    const d = driverFacts(a, io, m, backend, s) catch return null;
    if (selectGpu(m, backend, s.device_index, d) == null or d.version == null) return null;
    const engine = engineOf(a, io, s.version) catch return null;
    const model = fingerprint.modelIdentity(a, io, s.model_dir) catch return null;
    return fromMachine(a, m, s, d, engine, model) catch null;
}

/// Whether `dir` holds any recipe file: without one, serve never scans, hashes or reads anything more.
pub fn anyRecipe(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |e| if (e.kind == .file and std.mem.endsWith(u8, e.name, ".json")) return true;
    return false;
}

/// The process environment as serve started with it: an explicit setting is kept (overwrite 0), a failed one withdrawn.
const Process = struct {
    fn get(ctx: *anyopaque, name: [:0]const u8) ?[]const u8 {
        const started: *const std.process.Environ.Map = @ptrCast(@alignCast(ctx));
        return started.get(name);
    }
    fn set(_: *anyopaque, name: [:0]const u8, value: [:0]const u8) bool {
        return sys.env.setenv(name, value, 0) == 0;
    }
    fn unset(_: *anyopaque, name: [:0]const u8) void {
        _ = sys.env.unsetenv(name);
    }
};

/// Serve's step before the engine loads; `a` an arena. The defaults stay unless a matching sealed recipe verifies.
pub fn apply(a: Allocator, io: std.Io, env: *const std.process.Environ.Map, no_recipe: bool, s: Serving) !loader.Report {
    if (try optedOut(no_recipe, env)) return .{ .kind = .off };
    const dir = try recipeDir(a, env) orelse return .{ .kind = .unidentified };
    if (!anyRecipe(io, dir)) return .{ .kind = .none };
    const here = live(a, io, s) orelse return .{ .kind = .unidentified };
    const setter: loader.Setter = .{ .ctx = @constCast(env), .getFn = Process.get, .setFn = Process.set, .unsetFn = Process.unset };
    return loader.run(a, io, .{ .dir = dir, .live = here.fp, .target = here.target }, setter);
}

/// The line serve logs: a recipe applied or refused; nothing when there was none or it was turned off.
pub fn line(a: Allocator, r: loader.Report) !?[]const u8 {
    return switch (r.kind) {
        .applied, .rejected => try loader.describe(a, r),
        .off, .none, .unidentified => null,
    };
}

test {
    _ = @import("tune_startup_test.zig");
}
