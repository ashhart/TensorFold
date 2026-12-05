//! A family's multi-rank witness binding without a GPU: gathered ranks, its path, and a loaded drafter excluded.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const witness = @import("cuda_witness.zig");
const t = std.testing;

const Driver = struct {
    fn name(out: [*]u8, _: c_int, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        @memcpy(out[0..5], "fake\x00");
        return 0;
    }
    fn attribute(out: *c_int, which: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = switch (which) {
            .compute_capability_major => 9,
            .multiprocessor_count => 132,
            else => 0,
        };
        return 0;
    }
    fn version(out: *c_int) callconv(.c) cuda.abi.Result {
        out.* = 13000;
        return 0;
    }
    fn context(driver: *cuda.Driver) cuda.Context {
        driver.api.cuDeviceGetName = name;
        driver.api.cuDeviceGetAttribute = attribute;
        driver.api.cuDriverGetVersion = version;
        return .{ .d = driver, .device = 0, .handle = null };
    }
};

/// A family's witness hooks over a loaded geometry that is on its path or not.
const Family = struct {
    pub fn uniformBits(_: std.mem.Allocator, _: []const u8) ?u32 {
        return 4;
    }
    pub fn pathOf(c: Config, _: ?u32, world: usize, drafting: bool) ?[]const u8 {
        return if (c.on_path and world == 2 and !drafting) "fake/cuda/tp2/exl3-4bpw/text" else null;
    }
    pub fn facts(_: [32]u8, world: usize, bits: u32) [2]u64 {
        return .{ world, bits };
    }
    pub fn fourBitExperts(layers: []const u32) bool {
        for (layers) |bits| if (bits != 4) return false;
        return true;
    }
};
const Config = struct { on_path: bool = true, exl3: bool = true, run: u32 = 1, layers: u32 = 1 };
const Weights = struct { layers: []const u32 = &.{ 4, 4 } }; // each layer's loaded expert width
const Engine = struct { c: Config = .{}, w: Weights = .{}, mtp: bool = false, drafter: ?*u8 = null };
const Ranks = struct { peers: [32]u8, world: usize };
const Loaded = struct { witness_ranks: ?Ranks, target: *Engine };

/// A witness over a one-shard checkpoint in `tmp`, stamped as the host opens it before the load.
fn open(tmp: *t.TmpDir, a: std.mem.Allocator) !*witness.Witness {
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var bytes: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memset(bytes[8 + header.len ..], 0x11);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
    return witness.open(t.allocator, t.io, try tmp.dir.realPathFileAlloc(t.io, ".", a), null);
}

fn bindWith(e: *Engine, ranks: ?Ranks) !struct { bound: bool, facts: api.execution_witness.Facts, path: ?[]const u8 } {
    const level = t.log_level;
    t.log_level = .err; // the off-path and excluded loads warn, as a server's log would show them
    defer t.log_level = level;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const w = try open(&tmp, arena.allocator());
    defer w.close();
    var driver: cuda.Driver = undefined;
    const gpu = Driver.context(&driver);
    const bound = witness.bindRanks(Family, w, Loaded{ .witness_ranks = ranks, .target = e }, &gpu, .{ 8192, 1, 1 });
    if (bound) w.source().start(); // a drafting engine's witness never hashes; any other begins here
    if (bound) w.wait();
    return .{ .bound = bound, .facts = w.source().facts(), .path = w.path };
}

const same_host: Ranks = .{ .peers = @splat(3), .world = 2 };

test "execution witness: ranks on one host and the family's path bind, and the hash reads every byte" {
    var e: Engine = .{};
    const r = try bindWith(&e, same_host);
    try t.expect(r.bound);
    try t.expectEqualStrings("fake/cuda/tp2/exl3-4bpw/text", r.path.?);
    try t.expect(r.facts == .known);
}

test "execution witness: an engine that loaded its MTP head or a drafter reads feature_excluded and never hashes" {
    var e: Engine = .{ .mtp = true };
    const mtp = try bindWith(&e, same_host);
    try t.expect(mtp.bound);
    try t.expectEqual(api.execution_witness.Reason.feature_excluded, mtp.facts.unknown);
    var byte: u8 = 0;
    e = .{ .drafter = &byte };
    const drafter = try bindWith(&e, same_host);
    try t.expectEqual(api.execution_witness.Reason.feature_excluded, drafter.facts.unknown);
}

test "execution witness: ranks on other hosts or folders, or a load off the family's path, give no witness" {
    var e: Engine = .{};
    try t.expect(!(try bindWith(&e, null)).bound);
    e.c.on_path = false;
    try t.expect(!(try bindWith(&e, same_host)).bound);
    e = .{ .mtp = true, .c = .{ .on_path = false } }; // off the path entirely: unsupported, not excluded
    try t.expect(!(try bindWith(&e, same_host)).bound);
    var other = same_host;
    other.world = 4;
    e = .{};
    try t.expect(!(try bindWith(&e, other)).bound);
    e = .{ .w = .{ .layers = &.{ 4, 3 } } }; // config.json says 4 bits; one loaded layer's experts are 3
    try t.expect(!(try bindWith(&e, same_host)).bound);
}
