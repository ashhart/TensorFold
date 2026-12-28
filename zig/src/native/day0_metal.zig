//! Passive adapter for optional Day-0 Metal backend; delegates to `tf_myelin_day0_metal` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

const Impl = if (myelin_opts.enabled) @import("tf_myelin_day0_metal").Impl(struct {
    pub const noBackendMessage = @import("no_backend.zig").message;
    pub const cache_fit = @import("cache_fit.zig");
    pub const Resident = @import("resident.zig").Resident;
}) else struct {};

pub fn openOrDay0(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8, existing: ?api.Opened) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.openOrDay0(a, gpa, io, o, problem, existing);
    return existing;
}

/// The refusal `--myelin-day0` gets from a build without the optional extension.
pub const not_compiled = "optional extension is not compiled in this build (rebuild with -Dmyelin=true)";

pub fn tryOpenExplicit(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.tryOpenExplicit(a, gpa, io, o, problem);
    problem.* = not_compiled;
    return null;
}

pub fn tryOpen(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.tryOpen(a, gpa, io, o, problem);
    _ = .{ a, gpa, io, o, problem };
    return null;
}

const OpenFn = *const fn (Allocator, Allocator, std.Io, api.Open, *[]const u8) anyerror!?api.Opened;

/// For `native/metal.zig`'s test: unclaimed models stay refused without `--myelin-day0`; flag gates hold with it.
pub fn checkOptInAndGates(open_fn: OpenFn, prompt_int8_refusal: []const u8) !void {
    if (comptime myelin_opts.enabled and @hasDecl(Impl, "checkOptInAndGates")) return Impl.checkOptInAndGates(open_fn, prompt_int8_refusal);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const dir = "missing-day0-dir";
    var why: []const u8 = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = dir, .model_type = "unseen_arch_v1" }, &why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "unseen_arch_v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "Myelin Day-0:") == null);
    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = dir, .model_type = "llama", .myelin_day0 = true, .prompt_int8 = true }, &why)) == null);
    try std.testing.expectEqualStrings(prompt_int8_refusal, why);
    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = dir, .model_type = "llama", .myelin_day0 = true, .slide = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "--slide:");
    if (comptime myelin_opts.enabled) return;
    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = dir, .model_type = "llama", .myelin_day0 = true }, &why)) == null);
    try std.testing.expectEqualStrings(not_compiled, why);
}
