//! Text generation interface used by the standalone vulkan_tf executable.
const std = @import("std");
const vk = @import("vulkan");
const native = @import("src/families/qwen4/vulkan_gpu.zig");
const Gpu = native.Gpu;
const cfg = @import("src/families/qwen4/config.zig");
const image = @import("qwen4_spirv");
const CacheMod = @import("qwen4_standalone_cache.zig");
const PrefixCache = CacheMod.Cache(Gpu.Engine);
const admission = @import("src/families/qwen4/native_admission.zig");
pub const Text = @import("vulkan_qwen4_text.zig").Text;

const images: native.Images = .{
    .dense = &image.dense,
    .hc = .init(.{ .sum = &image.hc_sum, .norm = &image.hc_norm, .mix = &image.hc_mix, .activation = &image.hc_activation, .writeback = &image.hc_writeback, .swiglu = &image.hc_swiglu }),
    .ple = .{ .gate = &image.ple_gate, .gate_shuffle = &image.ple_gate_shuffle, .conv = &image.ple_conv },
    .gdn = .{ .prepare = &image.gdn_prepare, .recurrence = &image.gdn_recurrence, .output = &image.gdn_output },
    .qsa = .init(.{ .prepare = &image.qsa_prepare, .pool = &image.qsa_pool, .score = &image.qsa_score, .select = &image.qsa_select, .parts = &image.qsa_parts, .merge = &image.qsa_merge }),
    .experts = .{
        .tfq6 = .{ .prepare_bf16 = &image.tfq6_prepare_bf16, .prepare_f32 = &image.tfq6_prepare_f32, .project_bf16 = &image.tfq6_project_bf16, .project_f32 = &image.tfq6_project_f32 },
        .route = &image.route,
        .mix = &image.mix,
        .act = &image.expert_act,
    },
    .nvfp4_experts = &image.nvfp4_experts,
    .greedy = .{ .finite_logits = &image.finite_logits, .argreduce_chunk = &image.argreduce_chunk, .argreduce_combine = &image.argreduce_combine },
};

pub const Problem = cfg.Problem;

fn hasModelOptNvfp4(obj: std.json.ObjectMap) bool {
    for ([_][]const u8{ "quantization_config", "quantization" }) |key| {
        const val = obj.get(key) orelse continue;
        if (val != .object) continue;
        const method = val.object.get("quant_method") orelse continue;
        if (method != .string or !std.mem.eql(u8, method.string, "modelopt")) continue;
        const algo = val.object.get("quant_algo") orelse continue;
        if (algo != .string) continue;
        if (std.mem.eql(u8, algo.string, "MIXED_PRECISION") or
            std.mem.eql(u8, algo.string, "NVFP4") or
            std.mem.eql(u8, algo.string, "W4A16_NVFP4")) return true;
    }
    return false;
}

/// Pure config matcher: admits Qwen4 MoE folders carrying either packed TFP6 shards or ModelOpt NVFP4 config.
pub fn matchesConfig(a: std.mem.Allocator, text: []const u8, has_tfp6: bool) bool {
    const document = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return false;
    defer document.deinit();
    if (document.value != .object) return false;
    const root = document.value.object;
    const model_type = root.get("model_type") orelse return false;
    if (model_type != .string) return false;
    if (!std.mem.eql(u8, model_type.string, "qwen4_moe") and !std.mem.eql(u8, model_type.string, "qwen4_moe_text")) return false;
    if (has_tfp6) return true;
    if (hasModelOptNvfp4(root)) return true;
    if (root.get("text_config")) |tc| if (tc == .object and hasModelOptNvfp4(tc.object)) return true;
    return false;
}

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const config = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(config);
    const text = std.Io.Dir.cwd().readFileAlloc(io, config, a, .limited(64 << 20)) catch return false;
    defer a.free(text);
    const has_tfp6 = blk: {
        const member = std.fs.path.join(a, &.{ dir, "moe_L00.tffp6" }) catch break :blk false;
        defer a.free(member);
        std.Io.Dir.cwd().access(io, member, .{}) catch break :blk false;
        break :blk true;
    };
    return matchesConfig(a, text, has_tfp6);
}

/// Refuses explicit `--expert-cache-bytes` on packed folders (and non-NVFP4 folders directly) before Vulkan opens.
pub fn checkCliExpertCache(a: std.mem.Allocator, io: std.Io, dir: []const u8, expert_cache_bytes: u64, p: *Problem) !void {
    if (expert_cache_bytes == 0) return;
    const has_pack = @import("src/families/qwen4/moe_quant.zig").hasPack(io, dir) or blk: {
        const tfp6 = std.fs.path.join(a, &.{ dir, "moe_L00.tffp6" }) catch break :blk false;
        defer a.free(tfp6);
        std.Io.Dir.cwd().access(io, tfp6, .{}) catch break :blk false;
        break :blk true;
    };
    if (has_pack) return p.reject("--expert-cache-bytes: this folder serves packed experts, which have no byte limit");
    const config = std.fs.path.join(a, &.{ dir, "config.json" }) catch return;
    defer a.free(config);
    const text = std.Io.Dir.cwd().readFileAlloc(io, config, a, .limited(64 << 20)) catch return;
    defer a.free(text);
    if (!matchesConfig(a, text, false))
        return p.reject("--expert-cache-bytes: this folder has no ModelOpt NVFP4 routed experts");
}

pub const Options = struct {
    context: usize,
    max_tokens: usize,
    device: ?u32,
    budget: ?u64,
    enable_prefix_cache: bool = true,
    /// Rows a prompt pass reads, 1 to 16: fewer need less state and scratch, more passes.
    window: usize = 8,
    /// Routed-expert pool limit in bytes (required for ModelOpt NVFP4 on Vulkan; 0 for packed TFP6).
    expert_cache_bytes: u64 = 0,

    pub fn check(o: Options, p: *Problem) !void {
        if (o.window == 0 or o.window > 16) return p.reject("--window");
    }

    pub fn engine(o: Options, budget: u64, p: *Problem) !admission.Options {
        try o.check(p);
        return .{
            .capacity = o.context,
            .window = @min(o.window, o.context),
            .budget = budget,
            .unmapped = @import("builtin").abi == .android,
            .expert_cache_bytes = o.expert_cache_bytes,
        };
    }
};

pub const Stats = struct {
    generated: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
};

/// A stable Vulkan and model owner. The HTTP listener serializes requests onto its one lane.
pub const Session = struct {
    a: std.mem.Allocator,
    io: std.Io,
    capacity: usize,
    runtime: vk.Runtime,
    device: vk.Device,
    commands: vk.Commands,
    staging: vk.Buffer,
    storage: Gpu.Storage,
    engine: *Gpu.Engine,
    prefix_cache: PrefixCache,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, opts: Options, p: *Problem) !*Session {
        try opts.check(p);
        if (opts.context == 0) return error.Qwen4VulkanPromptLength;
        const s = try a.create(Session);
        errdefer a.destroy(s);
        s.a = a;
        s.io = io;
        s.capacity = opts.context;
        s.runtime = try vk.Runtime.open();
        errdefer s.runtime.close();
        s.device = try vk.Device.open(&s.runtime, .{
            .index = opts.device,
            .features = .{ .storage16 = true, .int16 = true },
            .preferred = .{ .subgroup_size_control = true, .compute_full_subgroups = true },
        });
        errdefer s.device.close();
        var local: u64 = 0;
        for (s.device.memory.memoryHeaps[0..s.device.memory.memoryHeapCount]) |h| {
            if (h.flags & vk.c.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0) local = @max(local, h.size);
        }
        const staging_bytes: u64 = 64 << 20;
        const budget = @min(opts.budget orelse (local / 10 * 9), local) -| staging_bytes;
        s.commands = try vk.Commands.init(&s.device);
        errdefer s.commands.deinit();
        s.staging = try vk.Buffer.init(&s.device, .staging, staging_bytes);
        errdefer s.staging.deinit();
        s.storage = .{ .dev = &s.device, .commands = &s.commands, .staging = s.staging, .timeout_ns = 120 * std.time.ns_per_s };
        s.engine = try Gpu.Engine.open(a, io, dir, &s.storage, try opts.engine(budget, p), p, Gpu.Loader{ .images = images });
        const remaining = budget -| s.engine.plan.device;
        s.prefix_cache = PrefixCache.init(a, CacheMod.budgetFor(remaining, opts.enable_prefix_cache));
        return s;
    }

    pub fn close(s: *Session) void {
        s.prefix_cache.deinit();
        // Keep every GPU resource alive if draining fails. Timeout and unknown fence states terminate through orExit.
        s.engine.close() catch |err| {
            std.log.err("Vulkan Qwen4 close: {s}", .{@errorName(err)});
            return;
        };
        s.staging.deinit();
        s.commands.deinit();
        s.device.close();
        s.runtime.close();
        s.a.destroy(s);
    }

    pub fn name(s: *const Session) []const u8 {
        return std.mem.sliceTo(&s.device.properties.deviceName, 0);
    }

    pub fn integrated(s: *const Session) bool {
        return s.device.properties.deviceType == vk.c.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    }

    pub fn healthy(s: *const Session) bool {
        return s.engine.healthy();
    }

    pub fn expertPoolSlots(s: *const Session) usize {
        return if (s.engine.gpu.nvfp4_pool) |*pool| pool.plan.pool.slots else 0;
    }

    pub fn expertPoolLimitBytes(s: *const Session) u64 {
        return if (s.engine.gpu.nvfp4_pool) |*pool| pool.limit_bytes else 0;
    }

    fn elapsed(s: *Session, from: std.Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(from.durationTo(std.Io.Clock.awake.now(s.io)).toNanoseconds())) / 1e6;
    }

    /// `downstream.token` takes each pick; an optional `downstream.keepReading` is asked between prompt passes.
    pub fn generate(s: *Session, tokens: []const u32, max_tokens: usize, p: *Problem, downstream: anytype) !Stats {
        if (tokens.len == 0 or tokens.len >= s.capacity) return error.Qwen4VulkanPromptLength;
        if (max_tokens == 0) return .{};
        const engine = s.engine;
        const start = std.Io.Clock.awake.now(s.io);
        const slot = try engine.lease();
        defer engine.release(slot) catch engine.fail();
        const restored = try s.prefix_cache.restore(engine, slot, tokens);
        if (!try @import("qwen4_standalone_prompt.zig").read(engine, slot, tokens, restored.matched, p, downstream))
            return .{ .cached_tokens = @intCast(restored.matched), .prefill_ms = s.elapsed(start) };
        if (restored.matched < tokens.len) s.prefix_cache.save(engine, slot, true);
        var result: Stats = .{ .cached_tokens = @intCast(restored.matched), .prefill_ms = s.elapsed(start) };
        const decode = std.Io.Clock.awake.now(s.io);
        const limit = @min(max_tokens, s.capacity - tokens.len);
        for (0..limit) |i| {
            const id = try engine.gpu.selectLast(slot, engine.c.vocab);
            if (std.mem.indexOfScalar(u32, engine.c.eos[0..engine.c.eos_count], id) != null or !try downstream.token(id)) break;
            result.generated += 1;
            if (i + 1 == limit) break;
            try engine.forward(&.{.{ .state = &slot.state, .tokens = &.{id} }}, Gpu.Engine.NoDraw{}, p);
            try engine.keep(slot, 1);
        }
        if (result.generated > 0) s.prefix_cache.save(engine, slot, false);
        result.decode_ms = s.elapsed(decode);
        return result;
    }
};

pub fn generate(a: std.mem.Allocator, io: std.Io, dir: []const u8, tokens: []const u32, opts: Options, p: *Problem, downstream: anytype) !void {
    if (tokens.len == 0 or tokens.len >= opts.context or opts.max_tokens == 0) return error.Qwen4VulkanPromptLength;
    const s = try Session.open(a, io, dir, opts, p);
    defer s.close();
    _ = try s.generate(tokens, opts.max_tokens, p, downstream);
}

test "Vulkan NVFP4 pool standalone Options.engine forwards limit/window/unmapped and Session reports pool limit and slots" {
    const t = std.testing;
    var p: Problem = .{};

    // Options.engine forwards expert_cache_bytes verbatim, clamps window to context, and sets android unmapped.
    const opts_fixed: Options = .{
        .context = 1024,
        .max_tokens = 16,
        .device = null,
        .budget = null,
        .window = 4,
        .expert_cache_bytes = 113_246_208,
    };
    const adm_fixed = try opts_fixed.engine(10 * (1 << 30), &p);
    try t.expectEqual(@as(usize, 1024), adm_fixed.capacity);
    try t.expectEqual(@as(usize, 4), adm_fixed.window);
    try t.expectEqual(@as(u64, 10 * (1 << 30)), adm_fixed.budget);
    try t.expectEqual(@import("builtin").abi == .android, adm_fixed.unmapped);
    try t.expectEqual(@as(u64, 113_246_208), adm_fixed.expert_cache_bytes);

    const opts_clamp: Options = .{
        .context = 2,
        .max_tokens = 1,
        .device = null,
        .budget = null,
        .window = 8,
        .expert_cache_bytes = std.math.maxInt(u64),
    };
    const adm_clamp = try opts_clamp.engine(4 * (1 << 30), &p);
    try t.expectEqual(@as(usize, 2), adm_clamp.window);
    try t.expectEqual(std.math.maxInt(u64), adm_clamp.expert_cache_bytes);

    // Session.expertPoolSlots and Session.expertPoolLimitBytes report 0 when absent and exact pool values when present.
    var eng: Gpu.Engine = undefined;
    eng.gpu.nvfp4_pool = null;
    var s: Session = undefined;
    s.engine = &eng;
    try t.expectEqual(@as(usize, 0), s.expertPoolSlots());
    try t.expectEqual(@as(u64, 0), s.expertPoolLimitBytes());

    var pool_val: @import("src/families/qwen4/vulkan_nvfp4_pool.zig").Experts = undefined;
    pool_val.limit_bytes = 113_246_208;
    pool_val.plan.pool.slots = 64;
    eng.gpu.nvfp4_pool = pool_val;
    try t.expectEqual(@as(usize, 64), s.expertPoolSlots());
    try t.expectEqual(@as(u64, 113_246_208), s.expertPoolLimitBytes());

    eng.gpu.nvfp4_pool.?.limit_bytes = 1_206_779_904;
    eng.gpu.nvfp4_pool.?.plan.pool.slots = 682;
    try t.expectEqual(@as(usize, 682), s.expertPoolSlots());
    try t.expectEqual(@as(u64, 1_206_779_904), s.expertPoolLimitBytes());
}
