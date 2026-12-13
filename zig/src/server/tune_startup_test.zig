//! Host tests for serve's recipe step: the live fingerprint, the folder, the opt-outs and the silent default.
const std = @import("std");
const core = @import("core");
const startup = @import("tune_startup.zig");
const machine = @import("device/machine.zig");
const loader = core.tune_loader;
const fingerprint = core.tune_fingerprint;

const a = std.testing.allocator;
const io = std.testing.io;
const gib: u64 = 1 << 30;

const rig: machine.Machine = .{ .os = .linux, .arch = "x86_64", .ram = 128 * gib, .gpus = &.{
    .{ .vendor = .nvidia, .name = "NVIDIA GeForce RTX 5090", .memory = 32 * gib, .sm = 120 },
    .{ .vendor = .amd, .name = "AMD Instinct MI300X", .memory = 192 * gib, .gfx = "gfx942" },
    .{ .vendor = .nvidia, .name = "NVIDIA GeForce RTX 4090", .memory = 24 * gib, .sm = 89 },
} };
const mac: machine.Machine = .{ .os = .macos, .os_version = "27.2.1", .arch = "aarch64", .cpu = "Apple M3 Ultra", .ram = 256 * gib, .gpus = &.{
    .{ .vendor = .apple, .name = "Apple M3 Ultra", .unified = true },
} };
const model: fingerprint.ModelIdentity = .{ .format = "modelopt", .id = @splat('a') };

fn serving(backend: []const u8, index: u32) startup.Serving {
    return .{ .model_dir = "/models/q", .model_type = "qwen3_5", .backend = backend, .device_index = index, .version = "1.4.0" };
}

fn listedGpu(name: []const u8, memory_gib: u64, sm: u32) machine.Gpu {
    return .{ .vendor = .nvidia, .name = name, .memory = memory_gib * gib, .sm = sm, .source = .driver };
}
const r5090 = listedGpu("NVIDIA GeForce RTX 5090", 32, 120);
const r4090 = listedGpu("NVIDIA GeForce RTX 4090", 24, 89);
/// The driver lists in its own order (CUDA's fastest first here), not the PCI order the scan reads.
const fastest_first: startup.Driver = .{ .gpus = &.{ r5090, r4090 }, .version = "580.95.05" };
const swapped: startup.Driver = .{ .gpus = &.{ r4090, r5090 }, .version = "580.95.05" };
/// CUDA_VISIBLE_DEVICES=2 as the driver applies it: one GPU, ordinal 0.
const only_second: startup.Driver = .{ .gpus = &.{r4090}, .version = "580.95.05" };
const os_driver: startup.Driver = .{ .version = "6.12.3" };

test "tune startup: the fingerprint names the driver's GPU at the ordinal, its arch, memory and the checkpoint" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const first = (try startup.fromMachine(aa, rig, serving("cuda", 0), fastest_first, "1.4.0+ab", model)).?;
    try std.testing.expectEqualStrings("NVIDIA GeForce RTX 5090", first.fp.device);
    try std.testing.expectEqualStrings("sm_120", first.fp.arch);
    try std.testing.expectEqual(@as(u32, 32), first.fp.memory_tier_gib);
    try std.testing.expectEqualStrings("cuda", first.fp.backend);
    try std.testing.expectEqualStrings("580.95.05", first.fp.driver);
    try std.testing.expectEqual(@as(u32, 120), first.target.sm);
    try std.testing.expectEqualStrings("modelopt", first.fp.model_format);
    const second = (try startup.fromMachine(aa, rig, serving("cuda", 1), fastest_first, "1.4.0+ab", model)).?;
    try std.testing.expectEqualStrings("sm_89", second.fp.arch);
    try std.testing.expectEqual(@as(u32, 16), second.fp.memory_tier_gib);
    try std.testing.expect(fingerprint.mismatch(first.fp, second.fp).? == .device);
    const hip = (try startup.fromMachine(aa, rig, serving("rocm", 0), os_driver, "1.4.0+ab", model)).?;
    try std.testing.expectEqualStrings("gfx942", hip.fp.arch);
    try std.testing.expectEqual(@as(u32, 0), hip.target.sm);
    const mac_driver: startup.Driver = .{ .version = "macos-27.2.1" };
    const metal = (try startup.fromMachine(aa, mac, serving("mlx", 0), mac_driver, "1.4.0+ab", model)).?;
    try std.testing.expectEqualStrings("apple_m3_ultra", metal.fp.arch);
    try std.testing.expectEqualStrings("macos-27.2.1", metal.fp.driver);
    try std.testing.expectEqual(@as(u32, 256), metal.fp.memory_tier_gib);
    // no such GPU, or a backend recipes do not cover: nothing is fingerprinted
    try std.testing.expect(try startup.fromMachine(aa, rig, serving("cuda", 2), fastest_first, "e", model) == null);
    try std.testing.expect(try startup.fromMachine(aa, mac, serving("cuda", 0), os_driver, "e", model) == null);
    try std.testing.expect(try startup.fromMachine(aa, rig, serving("vulkan", 0), fastest_first, "e", model) == null);
}

test "tune startup: CUDA's ordinal follows the driver's order and visibility, never the scan's order" {
    // the scan lists the 5090 first; with the driver's order swapped, ordinal 0 is the 4090
    try std.testing.expectEqualStrings(r4090.name, startup.selectGpu(rig, .cuda, 0, swapped).?.name);
    try std.testing.expectEqualStrings(r5090.name, startup.selectGpu(rig, .cuda, 1, swapped).?.name);
    // with one visible GPU, ordinal 0 is that GPU and ordinal 1 is none
    try std.testing.expectEqualStrings(r4090.name, startup.selectGpu(rig, .cuda, 0, only_second).?.name);
    try std.testing.expect(startup.selectGpu(rig, .cuda, 1, only_second) == null);
    // no driver list: the scan's order is not the engine's, so no GPU is named
    try std.testing.expect(startup.selectGpu(rig, .cuda, 0, os_driver) == null);
    const amd_listed: startup.Driver = .{ .gpus = &.{rig.gpus[1]}, .version = "1" };
    try std.testing.expect(startup.selectGpu(rig, .cuda, 0, amd_listed) == null);
}

test "tune startup: Metal and HIP name a GPU only when one of their vendor is listed, at ordinal 0" {
    try std.testing.expectEqualStrings("AMD Instinct MI300X", startup.selectGpu(rig, .hip, 0, .{}).?.name);
    try std.testing.expect(startup.selectGpu(rig, .hip, 1, .{}) == null);
    const two_amd: machine.Machine = .{ .os = .linux, .arch = "x86_64", .gpus = &.{
        .{ .vendor = .amd, .name = "AMD Instinct MI300X", .gfx = "gfx942" },
        .{ .vendor = .amd, .name = "AMD Radeon PRO W7900", .gfx = "gfx1100" },
    } };
    try std.testing.expect(startup.selectGpu(two_amd, .hip, 0, .{}) == null);
    try std.testing.expectEqualStrings("Apple M3 Ultra", startup.selectGpu(mac, .metal, 0, .{}).?.name);
    try std.testing.expect(startup.selectGpu(mac, .metal, 1, .{}) == null);
}

test "tune startup: an unreadable driver version fingerprints nothing, and never as unknown" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const no_version: startup.Driver = .{ .gpus = fastest_first.gpus };
    try std.testing.expect(try startup.fromMachine(aa, rig, serving("cuda", 0), no_version, "e", model) == null);
    try std.testing.expect(try startup.fromMachine(aa, rig, serving("rocm", 0), .{}, "e", model) == null);
    const bare_mac: machine.Machine = .{ .os = .macos, .arch = "aarch64", .cpu = "Apple M3 Ultra", .gpus = mac.gpus };
    try std.testing.expect(try startup.driverOf(aa, io, bare_mac, .apple) == null);
    try std.testing.expectEqualStrings("macos-27.2.1", (try startup.driverOf(aa, io, mac, .apple)).?);
    const windows: machine.Machine = .{ .os = .windows, .arch = "x86_64", .gpus = rig.gpus };
    try std.testing.expect(try startup.driverOf(aa, io, windows, .nvidia) == null);
    const bare: machine.Gpu = .{ .vendor = .nvidia, .name = "NVIDIA X" };
    const no_sm: machine.Machine = .{ .os = .linux, .arch = "x86_64", .gpus = &.{bare} };
    const unknown_arch: startup.Driver = .{ .gpus = no_sm.gpus, .version = "580.95.05" };
    try std.testing.expect(try startup.fromMachine(aa, no_sm, serving("cuda", 0), unknown_arch, "e", model) == null);
}

fn listed(_: std.mem.Allocator) ?[]const machine.Gpu {
    return swapped.gpus;
}

test "tune startup: the ordinal is --device, else TF_CUDA_DEVICE on CUDA, where alone the driver's list is asked" {
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try std.testing.expectEqual(@as(u32, 0), try startup.ordinal("cuda", null, &env));
    try env.put("TF_CUDA_DEVICE", "1");
    try std.testing.expectEqual(@as(u32, 1), try startup.ordinal("cuda", null, &env));
    try std.testing.expectEqual(@as(u32, 3), try startup.ordinal("cuda", 3, &env));
    try std.testing.expectEqual(@as(u32, 0), try startup.ordinal("mlx", null, &env));
    try env.put("TF_CUDA_DEVICE", "one");
    try std.testing.expectError(error.InvalidEnvironment, startup.ordinal("cuda", null, &env));
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var s = serving("cuda", 1);
    s.driver_gpus = listed;
    const cuda = try startup.driverFacts(arena.allocator(), io, rig, .cuda, s);
    try std.testing.expectEqualStrings(r5090.name, startup.selectGpu(rig, .cuda, 1, cuda).?.name);
    const metal = try startup.driverFacts(arena.allocator(), io, mac, .metal, s);
    try std.testing.expect(metal.gpus == null);
    try std.testing.expectEqualStrings("macos-27.2.1", metal.version.?);
}

test "tune startup: the recipe folder is TF_TUNE_RECIPE_DIR, else ~/.cache/tensorfold/recipes, else none" {
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try std.testing.expect(try startup.recipeDir(a, &env) == null);
    try env.put("HOME", "/tmp/tf-home");
    const home = (try startup.recipeDir(a, &env)).?;
    defer a.free(home);
    const expect = try std.fs.path.join(a, &.{ "/tmp/tf-home", ".cache", "tensorfold", "recipes" });
    defer a.free(expect);
    try std.testing.expectEqualStrings(expect, home);
    try env.put("TF_TUNE_RECIPE_DIR", "/srv/recipes");
    const named = (try startup.recipeDir(a, &env)).?;
    defer a.free(named);
    try std.testing.expectEqualStrings("/srv/recipes", named);
    try env.put("TF_TUNE_RECIPE_DIR", "bad\npath");
    try std.testing.expectError(error.InvalidEnvironment, startup.recipeDir(a, &env));
}

test "tune startup: --no-recipe and TF_TUNE_RECIPE=0 turn the step off; serve stays silent without a recipe" {
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try std.testing.expect(!try startup.optedOut(false, &env));
    try std.testing.expect(try startup.optedOut(true, &env));
    try env.put("TF_TUNE_RECIPE", "0");
    try std.testing.expect(try startup.optedOut(false, &env));
    try env.put("TF_TUNE_RECIPE", "1");
    try std.testing.expect(!try startup.optedOut(false, &env));
    try env.put("TF_TUNE_RECIPE", "yes");
    try std.testing.expectError(error.InvalidEnvironment, startup.optedOut(false, &env));
    _ = env.orderedRemove("TF_TUNE_RECIPE");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try env.put("TF_TUNE_RECIPE_DIR", dir);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    // an empty folder: no scan, no hash, no read, nothing logged
    try std.testing.expect(!startup.anyRecipe(io, dir));
    const empty = try startup.apply(arena.allocator(), io, &env, false, serving("cuda", 0));
    try std.testing.expectEqual(loader.Kind.none, empty.kind);
    try std.testing.expect(try startup.line(a, empty) == null);
    const off = try startup.apply(arena.allocator(), io, &env, true, serving("cuda", 0));
    try std.testing.expectEqual(loader.Kind.off, off.kind);
    try std.testing.expect(try startup.line(a, off) == null);
    // a recipe file on a backend recipes do not cover: nothing is identified or applied
    try tmp.dir.writeFile(io, .{ .sub_path = "x.json", .data = "{}" });
    try std.testing.expect(startup.anyRecipe(io, dir));
    const vulkan = try startup.apply(arena.allocator(), io, &env, false, serving("vulkan", 0));
    try std.testing.expectEqual(loader.Kind.unidentified, vulkan.kind);
    try std.testing.expect(try startup.line(a, vulkan) == null);
}

test "tune startup: an applied or refused recipe is one log line" {
    const applied: loader.Report = .{ .kind = .applied, .path = null, .applied = 2, .gain_pct = 7.25, .prompts = 8 };
    const text = (try startup.line(a, applied)).?;
    defer a.free(text);
    try std.testing.expect(std.mem.startsWith(u8, text, "recipe: applied 2 exact setting(s)"));
    const refused: loader.Report = .{ .kind = .rejected, .path = null, .why = "Tampered" };
    const why = (try startup.line(a, refused)).?;
    defer a.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "Tampered") != null and std.mem.indexOf(u8, why, "serving defaults") != null);
}
