//! The engines this binary opens for a checkpoint: the backend module built in (Metal, or none for the tests).
const std = @import("std");
const api = @import("engine_api");
const native = @import("native_engines");
const cli = @import("cli.zig");
const build_identity = @import("identity.zig");
const Allocator = std.mem.Allocator;
const device = @import("device/support.zig");
const Gpu = @import("device/machine.zig").Gpu;

pub const Opened = api.Opened;

/// Refuse malformed settings before resolving checkpoints and again before an idle reload.
pub fn environment(a: Allocator, args: cli.Args) !?[]const u8 {
    const settings = @import("sys").environment;
    var flags: settings.Flags = .{ .slide = args.slide, .device = args.device, .segments = args.segments, .hooks = @import("build_options").slide_test_hooks, .parallel_named = args.parallel_named, .model_switch = args.switching() };
    for (native.backends) |backend| {
        if (std.mem.eql(u8, backend, "cuda")) flags.cuda = true;
        if (std.mem.eql(u8, backend, "hip")) flags.hip = true;
        if (std.mem.eql(u8, backend, "metal")) flags.metal = true;
        if (std.mem.eql(u8, backend, "xpu")) flags.xpu = true;
        if (std.mem.eql(u8, backend, "cpu")) flags.cpu = true;
    }
    if (try @import("sys").verify_sink.startup(a, settings.Process{}, flags)) |why| return why;
    const at: @import("sys").metal_idle_hold.Boundary = if (flags.metal) .metal_serving else .non_metal;
    return @import("sys").metal_idle_hold.refusal(settings.rawText("TF_METAL_IDLE_RESIDENCY_HOLD"), at);
}

/// The serve flags past the common ones the backend lists (tensor parallelism, MTP, kept entries, policy).
pub const serves: []const []const u8 = if (@hasDecl(native, "serves")) native.serves else &.{};

/// Whether the Metal wrapper compiles in Metal 4 for this server's engines.
pub const metal4: bool = @hasDecl(native, "metal4") and native.metal4;

/// The backend's std options when it has any (HIP: no alternate signal stack for RCCL's threads); else the defaults.
pub const std_options: std.Options = @import("std_options.zig").of(native);

/// What ``capabilities --json`` reports: this release, the chip here, and what the built-in backend serves.
pub fn capabilities(a: Allocator) cli.Engines {
    var caps = cli.Engines{ .version = @import("build_options").version, .chip = if (native.families.len > 0) native.chip(a) else null, .backends = native.backends, .families = native.families };
    if (@hasDecl(native, "kernelSupport")) {
        const support = native.kernelSupport(a);
        caps.kernels = support.kernels;
        caps.kernel_sms = support.sms;
    }
    return caps;
}

/// ``capabilities --json``'s NVML P2P summary when the backend has one (CUDA, two or more GPUs); else null.
pub fn p2p(a: Allocator) ?[]const u8 {
    return if (@hasDecl(native, "p2p")) native.p2p(a) else null;
}

/// What the open /health names: this release, the built-in backend and the GPU a serve with ``args`` opens.
pub fn identity(a: Allocator, args: cli.Args) build_identity.Identity {
    return build_identity.of(native, a, @import("build_options").version, args.device);
}

/// The backend's non-loading admission plan for a checkpoint; null: this backend has no planner (#4816).
pub const plan: ?*const fn (a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = if (@hasDecl(native, "plan")) native.plan else null;
/// The backend's process-owned ledger, per domain; null: this backend keeps none (#4816).
pub const owned: ?*const fn () api.Owned = if (@hasDecl(native, "owned")) native.owned else null;

/// Whether this binary serves `model_type`: a model switch's pre-flight family limit (#4816).
pub fn servesFamily(model_type: []const u8) bool {
    for (native.families) |f| if (std.mem.eql(u8, f.model_type, model_type)) return true;
    return false;
}

/// --encrypt-link is refused by a backend that does not seal its ranks' traffic: it would send it in cleartext.
pub fn linkRefusal(args: cli.Args) ?[]const u8 {
    const seals = @hasDecl(native, "encrypts_link");
    return if (args.encrypt_link and !seals) "--encrypt-link: this engine does not seal its ranks' traffic (DeepSeek-V4.1 on CUDA does)" else null;
}

/// The engine for the checkpoint in ``dir``, or null with ``problem`` set.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli.Args, problem: *[]const u8) !?Opened {
    if (linkRefusal(args)) |why| {
        problem.* = why;
        return null;
    }
    if (try environment(a, args)) |why| {
        problem.* = why;
        return null;
    }
    if (args.idle_unload > 0) {
        const world = @import("sys").environment.rawText("TF_GLM_WORLD");
        if (@import("idle_unload_policy.zig").refusal(native.backends, model_type, args.idle_unload, world, args.tp)) |why| {
            problem.* = why;
            return null;
        }
    }
    if ((args.record != null or args.record_lens != null) and !@hasDecl(native, "records")) {
        problem.* = "--record writes rows from the CUDA engine only so far: serve without --record";
        return null;
    }
    const opened = (try native.open(a, gpa, io, try released(a, io, dir, model_type, args), problem)) orelse return null;
    errdefer opened.close(opened.ctx);
    if (args.stall_ns > 0) {
        const configure = opened.engine.vtable.configure_stall orelse {
            problem.* = "--stall-seconds is not supported by this engine";
            opened.close(opened.ctx);
            return null;
        };
        try configure(opened.engine.ctx, .{ .timeout_ns = args.stall_ns, .exit = args.stall_exit, .family = model_type });
    }
    const serve_autotune_env = try @import("sys").environment.read(bool, "TF_SERVE_AUTOTUNE", false);
    const effective_autotune: api.AutoServeMode = if (args.auto_serve_tuner != .off)
        args.auto_serve_tuner
    else if (serve_autotune_env)
        .canary
    else
        .off;
    if (effective_autotune != .off) {
        const configure = opened.engine.vtable.configure_auto_serve orelse {
            problem.* = "--auto-serve-tuner / TF_SERVE_AUTOTUNE is not supported by this engine";
            opened.close(opened.ctx);
            return null;
        };
        try configure(opened.engine.ctx, effective_autotune);
    }
    return opened;
}

/// A tensor-parallel rank above 0 runs rank 0's steps until it stops; false with ``problem`` set when it cannot.
pub fn follow(a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli.Args, problem: *[]const u8) !bool {
    if (linkRefusal(args)) |why| {
        problem.* = why;
        return false;
    }
    if (try environment(a, args)) |why| {
        problem.* = why;
        return false;
    }
    if (!@hasDecl(native, "follow")) {
        problem.* = "this build has no tensor-parallel ranks";
        return false;
    }
    return native.follow(a, gpa, io, try released(a, io, dir, model_type, args), problem);
}

/// The engine's request with this build's release, by which a CUDA family's rank aliases retire.
pub fn released(a: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli.Args) !api.Open {
    var o = try cli.request(a, dir, model_type, args);
    o.release = @import("build_options").version;
    // #3619: sessions spill to SSD by default where the family keeps an exact image; named flags keep their refusals.
    if (comptime @hasDecl(native, "registry") and @hasDecl(native, "refusals")) {
        const env = @import("sys").environment;
        if (!args.confidential and !spill.requested(args.learn, args.learn_conversations, args.spill_gib) and (o.prompt_cache_gib orelse 1) > 0 and
            env.rawText("TF_KV_SHARE") == null and env.rawText("TF_GLM_REQUEST_STARTS") == null)
        {
            const special = if (comptime @hasDecl(native, "isSpecial")) native.isSpecial(a, io, o) else false;
            if (!special) {
                switch (spill.shape(native.refusals, native.registry, o)) {
                    .none => {},
                    .conversations, .spilled => |s| if (api.prompt_cache.rows.spillRoot(a) catch null) |root|
                        if (spill.take(&o, root, s, spill.volume.of(root))) |line| std.log.warn("{s}", .{line}),
                }
            }
        }
    }
    return o;
}

const spill = @import("spill_default.zig");

/// `tensorfold device`'s side of the join: what `capabilities --json` lists, without its chip probe or a driver.
pub fn offer(a: Allocator) !device.Offer {
    const families = try a.alloc(device.Family, native.families.len);
    for (families, native.families) |*f, n| f.* = .{ .model_type = n.model_type, .formats = n.formats };
    return .{
        .version = @import("build_options").version,
        .backends = native.backends,
        .families = families,
        .kernel_sms = if (@hasDecl(native, "kernel_sms")) native.kernel_sms else null,
        .cuda_reserve = if (@hasDecl(native, "budget")) cudaReserve else null,
        .metal_share = if (@hasDecl(native, "load_share_percent")) native.load_share_percent else 70,
        .margin = @import("sys").memory_policy.margin,
    };
}

fn cudaReserve(total: u64, unified: bool) u64 {
    return native.budget.reserveBytes(null, total, unified) catch 0;
}

/// The GPUs the built-in backend's driver lists (CUDA's, by ordinal); null in a build with no such query.
pub const driverGpus: ?*const fn (Allocator) ?[]const Gpu = if (@hasDecl(native, "listGpus")) listGpus else null;

fn listGpus(a: Allocator) ?[]const Gpu {
    const listed = native.listGpus(a) orelse return null;
    const out = a.alloc(Gpu, listed.len) catch return null;
    for (out, listed) |*g, l| g.* = .{ .vendor = .nvidia, .name = l.name, .sm = l.sm, .memory = if (l.integrated) 0 else l.memory, .unified = l.integrated, .source = .driver };
    return out;
}

test "engines: --encrypt-link is refused by a backend that does not seal its ranks' traffic" {
    try std.testing.expectEqual(@as(?[]const u8, null), linkRefusal(.{}));
    if (!@hasDecl(native, "encrypts_link")) try std.testing.expect(linkRefusal(.{ .encrypt_link = true }) != null);
}
