//! Native, single-rank Nano text generation. The integrated MTP layer is not an external drafter.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const api = @import("engine_api");
const eng = @import("engine.zig");
const c = @import("config.zig");
const Hip = @import("lanes.zig").Hip;
const A = std.mem.Allocator;

pub const model_type = "mistral_large5";
pub const also_model_types: []const []const u8 = &.{"nemochonk"};
pub const formats: []const []const u8 = &.{"mxfp4"};
pub const default_context: i64 = 32768;
pub const prefill_step: u32 = 0;
pub const mtp_max_drafts = @import("mtp.zig").max_depth;
pub const tp_refusal = "--tp: NemoChonk on HIP requires one gfx1151 device and rank 0";
pub const slide_refusal = "--slide: NemoChonk on HIP has no Sliding Weights learner";
pub const confidence_refusal = "--mtp-confidence: the integrated NemoChonk HIP head uses its own proposal policy";
const arch_refusal = "NemoChonk HIP kernels require a gfx1151 build and a matching gfx1151 device";
const depth_refusal = "--mtp-drafts: choose 0 for target-only decoding or 1 to 3 for the integrated NemoChonk head";
const cache_refusal = "--prompt-cache-gib must be a finite, nonnegative number of GiB";
const vision_refusal = "--vision: NemoChonk on HIP serves text only";
const drafter_refusal = "--drafter: NemoChonk uses its integrated head, not an external draft model";

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return tp_refusal;
    if (o.vision != null) return vision_refusal;
    if (o.drafter != null) return drafter_refusal;
    if (o.mtp_drafts) |n| if (n > mtp_max_drafts) return depth_refusal;
    if (o.mtp_confidence != null) return confidence_refusal;
    if (o.slide) return slide_refusal;
    if (o.precision != null or o.prompt_int8) return "NemoChonk HIP uses the checkpoint's MXFP4 experts and BF16 projections";
    if (o.kv8) return "NemoChonk on HIP keeps the MQA cache in BF16";
    if (o.moe_top_k != null) return "NemoChonk on HIP routes exactly 10 of 512 experts";
    if (o.ssd_experts_gib != null) return "--ssd-experts-gib: NemoChonk on HIP stages every routed weight on the device";
    if (o.lanes_fixed and (o.lanes == 0 or o.lanes > c.max_streams)) return "NemoChonk on HIP needs 1 to 8 lanes";
    _ = eng.cacheAsked(o.prompt_cache_gib, 1) catch return cache_refusal;
    return null;
}

fn unsupported(dev: hip.Device, o: serve.Options, arch: []const u8) ?[]const u8 {
    if (o.world != 1 or o.rank != 0 or dev.group != null) return tp_refusal;
    if (dev.index < 0 or dev.caps.generation != .rdna3_5 or !std.mem.eql(u8, arch, "gfx1151")) return arch_refusal;
    if (dev.policy.mtp.drafts > mtp_max_drafts) return depth_refusal;
    if (o.vision != null) return vision_refusal;
    if (o.drafter != null) return drafter_refusal;
    if (o.fsr_trace != null) return "--fsr-route-trace is unavailable on NemoChonk HIP";
    if (dev.policy.kv != .device or dev.policy.kv_pages == .on) return "NemoChonk HIP requires linear device KV storage";
    if (dev.policy.graphs == .on) return "NemoChonk HIP does not capture execution graphs";
    if (o.window == 0 or o.window > c.max_context) return "NemoChonk HIP supports a window from 1 through 1048576 tokens";
    if (o.streams == 0 or (o.fixed and o.streams > c.max_streams)) return "NemoChonk on HIP needs 1 to 8 lanes";
    _ = eng.cacheAsked(o.cache_gib, dev.policy.slots) catch return cache_refusal;
    return null;
}

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer,
};

const Owned = struct {
    h: *Hip,
    startup: []const u8,

    fn release(ptr: *anyopaque) void {
        const owner: *Owned = @ptrCast(@alignCast(ptr));
        const e = owner.h.e;
        const a = e.gpa;
        owner.h.deinit();
        e.deinit();
        a.free(owner.startup);
        a.destroy(owner);
    }
};

fn refuse(problem: *[]const u8, why: []const u8) error{Refused} {
    problem.* = why;
    return error.Refused;
}

pub fn open(a: A, gpa: A, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    if (unsupported(dev, o, hip.kernels.arch)) |why| return refuse(problem, why);
    const e = eng.Engine.init(gpa, io, dev, dir, o) catch |err| switch (err) {
        error.UnsupportedArchitecture => return refuse(problem, arch_refusal),
        error.InsufficientUma => return refuse(problem, "NemoChonk does not fit the free UMA budget. Reduce context, lanes or prompt cache size."),
        else => return refuse(problem, try std.fmt.allocPrint(a, "NemoChonk HIP could not open {s}: {s}", .{ dir, @errorName(err) })),
    };
    errdefer e.deinit();
    const h = try Hip.init(e);
    errdefer h.deinit();
    const owner = try gpa.create(Owned);
    errdefer gpa.destroy(owner);
    const startup = try std.fmt.allocPrint(gpa, "NemoChonk Nano MXFP4/BF16 on HIP gfx1151 device {d}; {d} lanes at {d} tokens; " ++
        "prompt chunks of {d}; target and cache working set {d:.2} GiB; prompt cache {d:.2} GiB; MTP depth {d}", .{
        dev.index,                                          h.slots.len, e.context(), e.chunk, @as(f64, @floatFromInt(e.serving_bytes)) / (1 << 30),
        @as(f64, @floatFromInt(e.cache_bytes)) / (1 << 30), e.depth,
    });
    owner.* = .{ .h = h, .startup = startup };
    return .{
        .backend = h.backend(),
        .facts = h.facts(),
        .rows = e.rows(),
        .ctx = owner,
        .deinit = Owned.release,
        .streams = h.slots.len,
        .startup = startup,
        .offer = h.offer(),
    };
}

pub fn follow(_: A, _: A, _: std.Io, _: hip.Device, _: []const u8, _: serve.Options, problem: *[]const u8) !void {
    return refuse(problem, tp_refusal);
}

test "NemoChonk flags and architecture fail before module, checkpoint or device access" {
    const t = std.testing;
    var request: api.Open = .{ .dir = "missing", .model_type = model_type, .mtp_drafts = 0 };
    try t.expect(refusal(request) == null);
    request.mtp_drafts = 3;
    try t.expect(refusal(request) == null);
    request.mtp_confidence = 0.3;
    try t.expectEqualStrings(confidence_refusal, refusal(request).?);
    request.mtp_confidence = null;
    request.mtp_drafts = 4;
    try t.expectEqualStrings(depth_refusal, refusal(request).?);
    request.tp = 2;
    try t.expectEqualStrings(tp_refusal, refusal(request).?);
    const o: serve.Options = .{ .window = 8192, .streams = 2 };
    var dev: hip.Device = .{ .index = 2, .caps = hip.Caps.of("gfx1151").?, .policy = .{} };
    try t.expect(unsupported(dev, o, "gfx1151") == null);
    try t.expectEqualStrings(arch_refusal, unsupported(dev, o, "gfx942").?);
    dev.caps = hip.Caps.of("gfx1100").?;
    var problem: []const u8 = "";
    try t.expectError(error.Refused, open(t.allocator, t.allocator, t.io, dev, "missing", o, &problem));
    try t.expectEqualStrings(arch_refusal, problem);
    try t.expectError(error.Refused, follow(t.allocator, t.allocator, t.io, dev, "missing", o, &problem));
    try t.expectEqualStrings(tp_refusal, problem);
}
