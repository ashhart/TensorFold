//! NemoChonk (Mistral 5 Nano) offered to the native HIP lane host: EXL3 3.12 bpw, one GPU, one lane, no drafts.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const api = @import("engine_api");
const serve = @import("hip_serve");
const engine = @import("engine.zig");
const backend_ = @import("backend.zig");

pub const model_type = "nemochonk";
pub const formats: []const []const u8 = &.{"exl3"};
pub const default_context: i64 = 131072;
pub const prefill_step: u32 = 0;
pub const policy_line = "EXL3 trellis products; experts over VRAM and mapped host memory; fp8 KV; one lane; no drafts";

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1) return "NemoChonk serves one HIP GPU; use --tp 1";
    if (o.mtp_drafts) |n| if (n != 0) return "--mtp-drafts: the NemoChonk HIP engine has no MTP head yet";
    return null;
}

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    streams: usize,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    startup: []const u8,
    offer: serve.Offer,
};

const Owner = struct {
    e: *engine.Engine,
    back: *backend_.Backend,
    startup: []const u8,

    fn close(ptr: *anyopaque) void {
        const o: *Owner = @ptrCast(@alignCast(ptr));
        const a = o.e.gpa;
        o.back.deinit();
        o.e.deinit();
        a.free(o.startup);
        a.destroy(o);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    const e = engine.Engine.load(gpa, io, dir, dev.index, .{ .window = o.window }) catch |err|
        return refuse(a, problem, "NemoChonk HIP load refused: {s}", .{@errorName(err)});
    errdefer e.deinit();
    const back = try backend_.Backend.init(e);
    errdefer back.deinit();
    const own = try gpa.create(Owner);
    errdefer gpa.destroy(own);
    var free: usize = 0;
    var total: usize = 0;
    // the free VRAM figure is only for the log line
    const known = e.r.api.hipMemGetInfo(&free, &total) == 0;
    const gib: f64 = 1 << 30;
    const line = "NemoChonk EXL3: 1 lane, context {d}, {d} of {d} experts a layer in VRAM, the rest in host memory";
    const startup = if (known)
        try std.fmt.allocPrint(gpa, line ++ "; {d:.2} GiB VRAM free", .{ o.window, e.resident, e.c.experts, @as(f64, @floatFromInt(free)) / gib })
    else
        try std.fmt.allocPrint(gpa, line, .{ o.window, e.resident, e.c.experts });
    own.* = .{ .e = e, .back = back, .startup = startup };
    return .{
        .backend = back.backend(),
        .facts = .{ .exact_width = 1, .drafts = 0, .mtp = false, .copy_drafts = false, .streams_exact = true },
        .rows = 2,
        .streams = 1,
        .ctx = own,
        .deinit = Owner.close,
        .startup = startup,
        .offer = .{ .window = o.window, .on_thread = .{ .ctx = e, .run = bind }, .policy = policy_line },
    };
}

fn bind(ptr: *anyopaque) anyerror!void {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    try e.ctx.makeCurrent();
}

pub fn follow(a: std.mem.Allocator, _: std.mem.Allocator, _: std.Io, _: hip.Device, _: []const u8, _: anytype, problem: *[]const u8) !void {
    return refuse(a, problem, "NemoChonk serves one HIP GPU", .{});
}

fn refuse(a: std.mem.Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}
