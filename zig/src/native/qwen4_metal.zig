//! Dense Qwen4 owns one Metal queue and retained compute/blit session for the shared native lane host.
const std = @import("std");
const M = @import("metal");
const Api = @import("engine_api");
const L = @import("tensorfold").lanes;
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
fn applyInt8(a: std.mem.Allocator, g: anytype, flags: F.metal_gpu_fast.Int8Flags) void {
    if (flags.any()) g.enableInt8Prefill(a, flags.hc, flags.hc_cache, flags.dense, flags.moe);
}
const P = struct {
    const Self = @This();
    pub const Engine = F.engine.Engine(G);
    pub const Drawer = F.metal_draw.Drawer(M, L, B);
    pub const Vision = if (@hasDecl(@import("tensorfold"), "qwen_vl_tower")) @import("qwen4_vision.zig").Vision else void;
    pub const DraftKernels = F.metal_dflash2_kernels.Kernels(M, @import("tensorfold").draft_ops, @import("tensorfold").bf16_topk_gpu);
    pub fn draftKernelBytes() usize {
        return F.metal_dflash2_kernels.device_bytes;
    }
    pub fn draftExtraBytes(p: *const Self, vocab: usize, hidden: usize) usize {
        if (!p.storage.metal4_kernels) return 0;
        const v32 = std.math.cast(u32, vocab) orelse return F.metal_dflash2_nax.headBudgetBytes(vocab, hidden, p.storage.device.tensorUnits());
        const pruned = F.dflash2_ops.prunedPlanFromEnv(v32) catch null;
        if (pruned != null) return 0;
        return F.metal_dflash2_nax.headBudgetBytes(vocab, hidden, p.storage.device.tensorUnits());
    }
    pub fn draftKernels(p: *Self, a: std.mem.Allocator) !*DraftKernels {
        return DraftKernels.load(a, &p.storage);
    }
    a: std.mem.Allocator,
    commands: M.CommandSession,
    clef_decisions: bool,
    storage: B,
    pub fn open(a: std.mem.Allocator, _: std.Io, o: Api.Open) !*Self {
        if (o.device != null and o.device.? != 0) return error.Qwen4Device;
        const p = try a.create(Self);
        errdefer a.destroy(p);
        p.a = a;
        p.clef_decisions = false;
        const device = try M.Device.init();
        errdefer device.deinit();
        const want_m4 = try @import("sys").environment.read(bool, "TF_METAL4", device.tensorUnits());
        const queue = if (want_m4) blk: {
            if (device.queue4()) |q| {
                std.log.info("qwen4 metal: Metal 4 command queue", .{});
                break :blk q;
            } else |_| {}
            break :blk try device.queue();
        } else try device.queue();
        p.commands = M.CommandSession.init(a, queue);
        p.storage = .{ .device = device, .queue = queue, .commands = &p.commands };
        return p;
    }
    /// TFQ-expert packs start at the CUDA window without --context; the trained window costs a 26 GB stream state.
    pub fn defaultContext(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const F.Config) usize {
        if (c.experts > 0 and G.usesTfp6(a, io, dir)) return F.serve_context.tfp6_cuda_default;
        return c.context;
    }
    const Clef = @import("clef_metal.zig").Decision(Engine, L);
    pub const decisionBytes = Clef.admission;
    pub fn attachDecision(p: *Self, a: std.mem.Allocator, io: std.Io, o: Api.Open, e: *Engine, adapter: anytype, uses_tfp6: bool) !void {
        try Clef.attach(a, io, o.dir, e, adapter, uses_tfp6, o.vision != null);
        p.clef_decisions = true;
    }

    pub fn room(p: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
        // Stay within the GPU recommendation, with the same fixed driver/staging reserve as other native engines.
        const ceiling = p.storage.device.maxWorkingSet();
        return F.metal_plan.room(ceiling, p.storage.device.allocated(), @import("sys").memory_policy.margin);
    }
    pub const fitHint = F.metal_plan.fitHint;
    pub fn physical(p: *Self) ?F.mapped_admission.Physical {
        return .{ .ram = M.ResidencySet.totalRam() orelse return null, .allocated = p.storage.device.allocated(), .margin = @import("sys").memory_policy.margin };
    }
    const Loader = struct {
        pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
            const env = @import("sys").environment;
            try refuseQ8Backbone(env);
            const int8 = try F.metal_gpu_fast.readInt8Flags(env);
            var g = try G.load(a, b, c, problem, .hf);
            if (profileEvery()) |every| g.profile = .{ .every = every };
            g.ple_readahead = pleReadahead();
            applyInt8(a, &g, int8);
            const proj = try env.read(?u32, "TF_QWEN4_METAL_PROJECTION", null);
            g.projection_body = @import("tensorfold").weight_only_wide.resolveBody(proj, std.mem.span(b.device.name()));
            return g;
        }
    };
    pub fn loader(_: *Self) Loader {
        return .{};
    }
    pub fn drawer(p: *Self, a: std.mem.Allocator, vocab: usize, rows: usize, streams: usize) !Drawer {
        var d = try Drawer.load(a, &p.storage, vocab, rows, streams);
        errdefer d.deinitDrained();
        if (try @import("sys").environment.read(bool, F.metal_coupled_verify.switch_name, false)) {
            try d.enableCoupledVerify();
        }
        return d;
    }
    pub fn visionBytes(_: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, slots: usize, vo: Api.VisionOpen, prob: *F.Problem) !u64 {
        return Vision.planBytes(a, io, dir, hidden, slots, vo, prob);
    }
    pub fn openVision(p: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, slots: usize, vo: Api.VisionOpen, prob: *F.Problem) !*Vision {
        return Vision.open(a, io, p.storage.device, p.storage.queue, dir, hidden, slots, vo, prob, p.clef_decisions);
    }
    pub fn healthy(_: *const Self) bool {
        return true;
    }
    pub fn isMetal4(p: *const Self) bool {
        return p.storage.metal4_kernels;
    }
    pub fn hasTensorUnits(p: *const Self) bool {
        return p.storage.device.tensorUnits();
    }
    pub fn close(p: *Self) !void {
        try p.commands.deinit();
        p.storage.deinit();
        p.storage.queue.deinit();
        p.storage.device.deinit();
        const a = p.a;
        a.destroy(p);
    }
};
pub const Native = F.native_host.Host(P, Api, L);
/// Returns true when `dir` is a Qwen4 MoE (`qwen4_moe`/`qwen4_moe_text`) checkpoint in BF16, EXL3, or UTQ format.
pub fn ownsQwen4Moe(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(bytes);
    var p: F.Problem = .{};
    var c = F.config.parse(a, bytes, &p) catch return false;
    defer c.deinit();
    return c.experts > 0 and (c.quant.mode == .bf16 or c.quant.mode == .exl3 or c.quant.mode == .utq);
}
/// TF_PLE_READAHEAD: 0 keeps PLE rows' pages unadvised; the startup check refuses any text but 0 or 1.
fn pleReadahead() bool {
    return @import("sys").environment.read(bool, "TF_PLE_READAHEAD", true) catch true;
}
/// TF_QWEN4_PROFILE's decode tokens between log reports, or null (off); the Metal startup check refuses bad text.
fn profileEvery() ?u64 {
    return F.profile.every(@import("sys").environment.read(u64, "TF_QWEN4_PROFILE", 0) catch return null);
}
pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: Api.Open, problem: *[]const u8) !?Api.Opened {
    if (try F.ssd_sparse_state.liveRefusalProcess(a)) |why| {
        problem.* = why;
        return null;
    }
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (F.native_host.refusalFor(o, .metal)) |why| {
        problem.* = why;
        return null;
    }
    var p: F.Problem = .{};
    return Native.open(gpa, io, o, &p) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Qwen4 Metal refused {s}: {s}{s}", .{ if (p.name().len > 0) p.name() else "native load", @errorName(err), p.fit_hint[0..p.fit_hint_len] });
        return null;
    };
}

test "slide admission: qwen4_metal refuses before checkpoint or device access" {
    try @import("slide_open_test.zig").check(open, "Macs", &.{ "qwen4", "qwen4_text" });
}

test "Qwen4 DFlash2 Metal startup declares the kernel hook and keeps mutually exclusive draft options" {
    try std.testing.expect(@hasDecl(P, "DraftKernels"));
    try std.testing.expect(@hasDecl(P, "draftKernels"));
    try std.testing.expect(F.native_host.refusal(Api.Open{ .model_type = "qwen4", .dir = "synthetic", .drafter = "synthetic-draft" }) == null);
    try std.testing.expect(std.mem.indexOf(u8, F.native_host.refusal(Api.Open{ .model_type = "qwen4", .dir = "synthetic", .drafter = "synthetic-draft", .mtp_drafts = 1 }).?, "--drafter and --mtp-drafts") != null);
}

test "Qwen4 Metal vision startup declares Vision hooks and admits --vision on Metal only" {
    try std.testing.expect(@hasDecl(P, "Vision"));
    try std.testing.expect(@hasDecl(P, "visionBytes"));
    try std.testing.expect(@hasDecl(P, "openVision"));
    const with_vis: Api.Open = .{ .model_type = "qwen4_moe", .dir = "synthetic", .vision = .{ .image_tokens = 1024, .max_images = 4 } };
    try std.testing.expect(F.native_host.refusalFor(with_vis, .metal) == null);
    try std.testing.expect(F.native_host.refusalFor(with_vis, .cuda) != null);
}

test "Qwen4 Metal INT8 prefill startup: env switches default off and wire enableInt8Prefill with metal4_kernels off" {
    const env = @import("sys").environment;
    const default_storage: B = .{ .device = undefined, .queue = undefined };
    try std.testing.expect(!default_storage.metal4_kernels);
    const Env = struct {
        hc: ?[]const u8 = null,
        hc_cache: ?[]const u8 = null,
        dense: ?[]const u8 = null,
        moe: ?[]const u8 = null,
        pub fn read(s: @This(), comptime T: type, name: [:0]const u8, default: T) env.Error!T {
            const raw = if (std.mem.eql(u8, name, "TF_QWEN4_HC_INT8")) s.hc else if (std.mem.eql(u8, name, "TF_QWEN4_HC_CACHE")) s.hc_cache else if (std.mem.eql(u8, name, "TF_QWEN4_INT8_DENSE")) s.dense else if (std.mem.eql(u8, name, "TF_QWEN4_INT8_MOE")) s.moe else null;
            return env.value(T, name, raw, default);
        }
    };
    const Spy = struct {
        calls: usize = 0,
        hc: bool = false,
        hc_cache: bool = false,
        dense: bool = false,
        moe: bool = false,
        pub fn enableInt8Prefill(s: *@This(), _: std.mem.Allocator, hc: bool, hc_cache: bool, dense: bool, moe: bool) void {
            s.calls += 1;
            s.hc = hc;
            s.hc_cache = hc_cache;
            s.dense = dense;
            s.moe = moe;
        }
    };
    var spy: Spy = .{};
    const off = try F.metal_gpu_fast.readInt8Flags(Env{});
    try std.testing.expect(!off.any() and off.hc_cache);
    applyInt8(std.testing.allocator, &spy, off);
    try std.testing.expectEqual(@as(usize, 0), spy.calls);
    const on = try F.metal_gpu_fast.readInt8Flags(Env{ .hc = "1", .hc_cache = "0", .dense = "1", .moe = "1" });
    applyInt8(std.testing.allocator, &spy, on);
    try std.testing.expectEqual(@as(usize, 1), spy.calls);
    try std.testing.expect(spy.hc and !spy.hc_cache and spy.dense and spy.moe);
    try std.testing.expectError(error.InvalidEnvironment, F.metal_gpu_fast.readInt8Flags(Env{ .hc = "2" }));
    try std.testing.expectError(error.InvalidEnvironment, F.metal_gpu_fast.readInt8Flags(Env{ .dense = "" }));
}

fn refuseQ8Backbone(env: anytype) !void {
    if (try env.read(bool, "TF_QWEN4_Q8_BACKBONE", false)) return error.InvalidEnvironment;
}

test "Qwen4 Metal Q8 backbone startup refuses TF_QWEN4_Q8_BACKBONE=1 fail-closed" {
    const env = @import("sys").environment;
    const Env = struct {
        raw: ?[]const u8 = null,
        pub fn read(s: @This(), comptime T: type, name: [:0]const u8, default: T) env.Error!T {
            return env.value(T, name, s.raw, default);
        }
    };
    try refuseQ8Backbone(Env{});
    try refuseQ8Backbone(Env{ .raw = "0" });
    try std.testing.expectError(error.InvalidEnvironment, refuseQ8Backbone(Env{ .raw = "1" }));
    try std.testing.expectError(error.InvalidEnvironment, refuseQ8Backbone(Env{ .raw = "2" }));
}
