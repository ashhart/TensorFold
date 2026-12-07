//! The Metal engines: lane core (Nemotron, Qwen3.5-2B, LFM2-MoE, GLM, Qwen3.8-27B), Flash Next replay.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const nemotron = tf.nemotron;
const Allocator = std.mem.Allocator;
const qwen27 = @import("qwen27_served.zig");
const q27_eng = @import("qwen27_engine.zig");
const q27_witness = @import("qwen27_witness.zig");
const flashnext = @import("flashnext_host.zig");
const glm = @import("glm_host.zig");
const glm_dsa = @import("glm_dsa_host.zig");
const metal_slide = @import("metal_slide.zig");
const mem_ctrl = @import("memory_controller.zig");
const learners = metal_slide.Registry(.{nemotron});
const cache_fit = @import("cache_fit.zig");
const metal_admit = @import("metal_admit.zig");
const Resident = @import("resident.zig").Resident;
const prompt_pages = @import("cuda_prompt_pages.zig"); // the family-side store adapter, over the core pool as on CUDA
const fsr_options = @import("fsr_options.zig");
const linkProblem = @import("metal_link.zig").problem;
const metal_shared = @import("metal_shared.zig");
pub const chip = metal_shared.chip;
pub const deviceName = metal_shared.deviceName;
const prefillStep = metal_shared.prefillStep;
const modelContext = @import("cuda_window.zig").modelContext; // the window from config.json, as CUDA reads it
const gibBytes = metal_shared.gibBytes;
pub const backends: []const []const u8 = &.{"metal"};
pub const metal4 = true;
pub const planMetal = @import("metal_plan.zig").run;
pub const fit = @import("fit_metal.zig");
/// `tensorfold device`: the share of RAM the load limit grants (cache_fit's ceiling).
pub const load_share_percent: u64 = cache_fit.SHARE_PERCENT;
pub const serves: []const []const u8 = &.{ "--checkpoint-slots", "--spill-gib", "--mtp-drafts", "--mtp-confidence" };
const spill = @import("metal_spill.zig");
const metal_families = @import("metal_families.zig");
pub const families = metal_families.families;
/// The host's memory counts: `cache_fit.hostMemory` from the process footprint (no configured load limit).
fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    return cache_fit.hostMemory(0, reset_peak);
}
/// One loaded model behind the lane host: everything the engine thread reads lives here.
const Host = struct {
    gpa: Allocator,
    m: *nemotron.Model,
    metal: *nemotron.backend.Metal,
    warm: mtl.keepalive.Target = undefined, // the residency set's queue, for the lane host's idle ticker
    resident: ?Resident = null, // the weights, kept wired between requests by the ticker
    cfg: lanes.Config,
    clock: nemotron.timing.RoundClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states (engine thread only); null: a zero budget
    learned: ?api.prompt_imprint.Imprint = null, // --learn: shared states on disk, read back by later servers
    prompts: ?*prompt_pages.Adapter = null, // TF_KV_SHARE: prompts kept as the pool's pages (no `cache` then)
    round: nemotron.gpu_round.Options = .{ .depth = 8 }, // a lone greedy stream's GPU-side rounds, as the CLI runs them
    slide: ?metal_slide.Registration = null, // Sliding Weights' learner, with --slide
    folded_mem: ?*mem_ctrl.Holder = null, // Folded Memory Weights v3 controller
    /// A lone greedy stream's rounds on the GPU until it finishes, or a hand-over to the lane core (true).
    fn lone(ctx: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) anyerror!bool {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const r = try nemotron.gpu_round.run(h.gpa, h.metal, s, h.round, .{ .ctx = hooks.ctx, .committed = hooks.committed, .yield = hooks.yield });
        return r.paused;
    }
    fn halt(ctx: *anyopaque, reason: []const u8) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.halt(reason);
    }
    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.folded_mem) |fm| fm.deinit();
        if (h.slide) |s| s.deinit(h.gpa);
        const rows = if (h.cache) |*store| store.disk else null;
        if (h.cache) |*store| store.deinit();
        if (rows) |r| r.deinit(); // after the store: its entries leave the write queue as they go
        if (h.learned) |*m| m.deinit();
        if (h.prompts) |x| x.close(); // the store's pages back before the pool goes
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        nemotron.residency.drop(h);
        h.metal.deinit();
        h.m.deinit();
        h.gpa.destroy(h);
    }
};
fn earlyHcCascadeRefusal(o: api.Open) ?[]const u8 {
    if (std.mem.eql(u8, o.model_type, "fish_omni") or std.mem.eql(u8, o.model_type, "zonos3") or
        std.mem.eql(u8, o.model_type, "kimi_k3") or std.mem.eql(u8, o.model_type, "kimi_k31") or
        std.mem.eql(u8, o.model_type, "mistral_large5") or std.mem.eql(u8, o.model_type, "nemochonk"))
        return o.hcCascadeRefusal();
    return null;
}
/// The engine for `o.dir`, or null with `problem` set when no Metal engine reads the checkpoint.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const report = @import("sys").optional_libraries.atBoundary();
    defer report.deinit();
    if (fsr_options.refuse(o, problem)) return null;
    if (o.remote_prefill.on() and !std.mem.eql(u8, o.model_type, "qwen3_5")) {
        problem.* = "--prefill-from serves Qwen3.8-27B only (#1594 step 2b): serve this model without it";
        return null;
    }
    switch (tf.pipeline_registry.detect(a, io, o.dir)) {
        .none => {},
        .known => |p| {
            if (tf.pipeline_registry.isMossImage(p)) return @import("moss_image_host_metal.zig").open(a, gpa, io, o, problem);
            problem.* = tf.pipeline_registry.notServed(a, p) catch "a registered Diffusers pipeline is not served by this build";
            return null;
        },
        .unknown => |name| {
            problem.* = tf.pipeline_registry.unknownClass(a, name) catch "model_index.json names an unregistered pipeline";
            return null;
        },
        .broken => |why| {
            problem.* = why;
            return null;
        },
    }
    if (o.prompt_int8 or (o.rope_yarn != null and !q27_eng.isSenseNova(o.model_type))) {
        problem.* = if (o.prompt_int8) prompt_int8_refusal else "--rope-yarn: the Metal engine has no YaRN rope; serve without --rope-yarn";
        return null;
    }
    if (earlyHcCascadeRefusal(o)) |why| {
        problem.* = why;
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "fish_omni")) return @import("drama_open.zig").openMetal(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "zonos3")) return @import("zonos_open.zig").openMetal(a, gpa, io, o, problem);
    if (o.cfg_enabled or o.cfg_batched) {
        problem.* = "--cfg-* guidance requires a Drama 3 speech model";
        return null;
    }
    if (@import("save_admission.zig").refused(io, o.dir, problem)) return null;
    if (tf.glm_dsa.config.unsupportedCheckpoint(io, o.model_type, o.dir)) |why| {
        problem.* = why;
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "kimi_k3") or std.mem.eql(u8, o.model_type, "kimi_k31"))
        return @import("kimi_metal.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "mistral_large5") or std.mem.eql(u8, o.model_type, "nemochonk"))
        return @import("nemochonk_metal.zig").open(a, gpa, io, o, problem);
    const qwen4 = @import("qwen4").family;
    if (std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text") or
        std.mem.eql(u8, o.model_type, "qwen4_moe") or std.mem.eql(u8, o.model_type, "qwen4_moe_text") or
        qwen4.exl3_checkpoint.matches(gpa, io, o.dir, o.model_type) or
        qwen4.metal_tfq6.matches(gpa, io, o.dir, o.model_type) or qwen4.moe_quant.matches(gpa, io, o.dir, o.model_type) or qwen4.exlr8_release.matches(io, o.dir, o.model_type) or
        (std.mem.eql(u8, o.model_type, "qwen4_exp") and @import("qwen4_metal.zig").ownsQwen4Moe(a, io, o.dir)))
        return @import("qwen4_metal.zig").open(a, gpa, io, o, problem);
    if (o.hcCascadeRefusal()) |why| {
        problem.* = why;
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "qwen3")) return @import("qwen3_metal.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "mistral_contrastive")) return @import("mistral_contrastive_metal.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "hy_v4_flash")) return @import("hy4_metal.zig").open(a, gpa, io, o, problem);
    const dense = q27_eng.isSenseNova(o.model_type) or q27_eng.ownsQwen27(a, io, o.model_type, o.dir);
    if (try refusal(a, o, dense)) |why| {
        problem.* = why;
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "lfm3") or std.mem.eql(u8, o.model_type, "lfm3_vl")) return @import("lfm3.zig").open(a, gpa, io, o, problem);
    if (dense) return openQwen27(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "qwen4_exp")) return openFlashNext(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "glm5_next")) return openGlm(a, gpa, io, o, problem);
    if (metal_families.isGemma4(o.model_type)) return @import("gemma4.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "unlimited-ocr")) return @import("uocr.zig").open(a, gpa, io, o, problem);
    if (o.vision != null and !metal_families.supportsVision(o.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "--vision: the native engine reads images for GLM-5.3-Flash, Qwen3.8-27B, Qwen3.8 Flash Next, Gemma 4, Step-5, MiniMax-M3.1-Flash, Inkling 2 Mini and Unlimited-OCR-2 only, not {s} checkpoints", .{o.model_type});
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "glm_moe_dsa")) return openGlmDsa(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "qwen3_5")) return @import("qwen35.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "step5_vl")) return @import("step5.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "spark2_5")) return @import("spark25.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "inkling2_loop") or std.mem.eql(u8, o.model_type, "inkling2_loop_text")) return @import("tensorfold").inkling2_native.open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "inkling2")) return @import("tensorfold").inkling2_small_native.open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "minimax_m3_vl")) return @import("minimax_m3.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "llama") or std.mem.eql(u8, o.model_type, "mistral") or std.mem.eql(u8, o.model_type, "qwen2") or
        std.mem.eql(u8, o.model_type, "nanbeige")) return @import("llama.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "flint")) return @import("flint.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "ricursive")) return @import("ricursive.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "dory")) return @import("dory_metal.zig").open(a, gpa, io, o, problem);
    if (std.mem.eql(u8, o.model_type, "lfm2_moe")) return @import("lfm2_moe.zig").open(a, gpa, io, o, problem);
    if (!std.mem.eql(u8, o.model_type, "nemotron_h") and !std.mem.eql(u8, o.model_type, "nemotron_h_puzzle")) {
        if (o.myelin_day0) return @import("day0_metal.zig").tryOpen(a, gpa, io, o, problem);
        problem.* = try @import("no_backend.zig").message(a, o.model_type);
        return null;
    }
    if (o.slide and mem_ctrl.useLegacyPocket()) if (try metal_slide.refusal(nemotron, a, io, o)) |why| {
        problem.* = why;
        return null;
    };
    if (nemotron.kv_pages.on() and try tf.kv_prompts.sharing() > 0) if (tf.kv_prompts.learnRefusal(o.learn != null, o.learn_conversations)) |why| {
        problem.* = why;
        return null;
    };
    const native = modelContext(a, io, o.dir);
    const window: i64 = o.context orelse native;
    if (window < 0 or (native > 0 and window > native)) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ window, native });
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const m = nemotron.Model.load(gpa, io, o.dir, o.drafts) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    errdefer m.deinit();
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.m = m;
    h.resident = null;
    const step = prefillStep(h.m.device);
    const positions = nemotron.backend.limits.positions(@intCast(@max(window, 0)));
    const mamba = nemotron.state.Pool;
    const per_stream = nemotron.state.Cache.bytes(m.config, positions, o.drafts and m.weights.mtp != null);
    const left = metal_admit.room(m.device) -| mamba.bytes(m.config, 3, 2); // the pool's spare slots and two replay ids
    const on = nemotron.kv_pages.on(); // TF_NEMOTRON_METAL_KV_PAGES: the page plan sets the streams, else whole caches
    const paged_layout = if (on) nemotron.state.pagedLayout(m.config, o.drafts and m.weights.mtp != null) else null;
    const unit = if (paged_layout) |l| l.fixed_bytes + l.pages(positions) * l.pageBytes() else per_stream + mamba.bytes(m.config, 2, 1);
    const scratch_fixed: u64 = if (step > nemotron.backend.fused_rows) @as(u64, step) << 18 else 0;
    const stream_left = cache_fit.automaticStreamRoom(left, unit, scratch_fixed, o);
    const paged = if (paged_layout) |l| try metal_admit.pages(a, "TF_NEMOTRON_METAL_KV_PAGES", l, m.device, o, positions, stream_left, problem) else null;
    const served = (if (on) if (paged) |p| @min(p.lanes, o.lanes) else null else try metal_admit.streams(a, "nemotron", unit, stream_left, o, positions, problem)) orelse {
        m.deinit();
        gpa.destroy(h);
        return null;
    };
    h.metal = try nemotron.backend.Metal.init(gpa, h.m, .{
        .capacity = positions,
        .chunk = step,
        .drafts = o.drafts,
        .streams = @max(served, 2),
        .batch_rows = @min(128, @max(64, 4 * served)), // four rows a lane, so 32 and 64 sessions keep their drafts
    });
    errdefer h.metal.deinit();
    h.metal.usage_enabled = api.pocket_usage.backendEnabled(o.slide, o.slide_forget, mem_ctrl.useLegacyPocket());
    if (paged) |p| try nemotron.kv_pages.attach(h.metal, p.layout, p.pages, positions, served);
    nemotron.slide.loadLiving(gpa, io, h.metal) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native engine cannot read the saved lessons in {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    if (h.metal.head != null) try nemotron.timing.measure(h.metal, io);
    const rows: u32 = if (h.metal.head != null) nemotron.backend.max_window else 1;
    h.cfg = try lanes.Config.init(gpa, h.metal.facts(), rows, rows - 1);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .b = h.metal, .wall = .{ .io = io } };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = served, .context_window = @intCast(@max(window, 0)), .reported_context_window = if (window > 0) null else nemotron.backend.limits.reported(0, positions), .prefill_step = step, .decode_share = o.decode_share, .structures = true });
    h.host.memory = .{ .ctx = h, .read = readMemory };
    h.round = .{ .depth = 8 };
    h.cache = null;
    var why: []const u8 = "";
    const later = @as(u64, served) * if (paged) |p| p.layout.fixed_bytes else per_stream; // paged: the pages are taken
    const plan = cache_fit.budgetBeside(o.prompt_cache_gib, o.prompt_cache_over_cap, h.m.device.maxWorkingSet() -| h.m.device.allocated() -| (8 << 30), later, a, &why, "") catch |e| {
        if (e == error.CacheOverCap) problem.* = why;
        return e;
    };
    h.host.info_.prompt_cache_plan = plan;
    const share = paged != null and try tf.kv_prompts.sharing() > 0; // TF_KV_SHARE: prompts kept as pool pages
    h.prompts = null;
    if (share and plan.budget_bytes > 0) {
        h.prompts = try prompt_pages.Adapter.openOnGrid(nemotron.snapshot.Shared, gpa, h.metal, @intCast(paged.?.layout.page_tokens), @intCast(h.metal.o.chunk));
        h.host.disk.shared = &h.prompts.?.store; // flushes, imprint asks and moved weights reach its states
        h.host.info_.prompt_cache = true;
    } else if (plan.budget_bytes > 0) {
        const S = nemotron.snapshot.Cached;
        const L = nemotron.learned_prompts;
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = S.snapBytes, .save = S.snapSave, .restore = S.snapRestore, .drop = S.snapDrop, .write = L.snapWrite, .read = L.snapRead, .forget = L.snapForget, .forget_checked = api.prompt_cache.singleForgetChecked, .reclaim = api.prompt_cache.singleReclaim, .rows = &@import("nemotron_disk.zig").image } }, .{ .lookahead = 1, .planned = true }, plan.budget_bytes);
        if (o.confidential_keep_seconds > 0) h.cache.?.confide(); // also wipes any removal record
        h.metal.wipe_kept = o.confidential_keep_seconds > 0;
        h.host.info_.confidential_keep = true;
        h.host.cache = &h.cache.?; // the lane host's store: a Sliding Weights step that moves weights clears it
        h.host.info_.prompt_cache = true;
    }
    @import("planned_warm.zig").enable(&h.host);
    errdefer if (h.cache) |*store| store.deinit();
    errdefer if (h.prompts) |x| x.close();
    h.learned = null;
    if (o.learn) |root| {
        const id = @import("metal_identity.zig").learned(a, io, o.dir, h.metal) catch |e| {
            if (e == error.PromptTooLong) problem.* = "--learn keys its states with a 4,143-token prompt at startup: serve with --context 4096 or more, or without --learn";
            return e;
        };
        if (o.learn_conversations) {
            if (h.cache) |*store| {
                const r = try api.prompt_cache.rows.attach(gpa, store, .{ .root = root, .identity = id.id, .cap = gibBytes(o.learn_gib), .floor = gibBytes(o.learn_min_free_gib), .daily = gibBytes(o.learn_daily_gib), .max_age_s = o.learn_max_age_s, .reclaim_others = o.learn_reclaim_others, .lookahead = store.rules.lookahead, .planned = store.rules.planned, .spill = o.spill, .slots = spill.slots(o) });
                r.prefill_rate = id.rate;
            }
        } else {
            h.learned = try api.prompt_imprint.Imprint.openReclaiming(h.metal.gpa, root, id.id, gibBytes(o.learn_gib), o.learn_reclaim_others);
            std.log.info("nemotron: learned prompt states in {s} ({d} known, {d} of {d} MiB)", .{ h.learned.?.dir, h.learned.?.metas.items.len, h.learned.?.total() >> 20, gibBytes(o.learn_gib) >> 20 });
            h.learned.?.admission.floor = gibBytes(o.learn_min_free_gib);
            if (h.cache) |*store| store.imprint = &h.learned.?;
        }
    }
    errdefer if (h.learned) |*im| im.deinit();
    errdefer if (h.cache) |*store| if (store.disk) |r| r.deinit();
    if (h.metal.head != null and nemotron.decode_attention.gpuRoundEnabled(h.m.device.generation()))
        h.host.lone = .{ .ctx = h, .run = Host.lone };
    try nemotron.residency.hold(h, io);
    errdefer nemotron.residency.drop(h);
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    h.slide = null;
    h.folded_mem = null;
    if (o.slide and mem_ctrl.useLegacyPocket()) {
        const s = try metal_slide.init(nemotron, gpa, io, h.metal, o.dir);
        h.slide = s;
        h.host.info_.pocket_usage = api.pocket_usage.enabled(o.slide, o.slide_forget) and s.pocket_usage;
        h.metal.usage_enabled = h.host.info_.pocket_usage;
        h.host.learner = s.hook;
        h.host.info_.slide_conversations = s.conversations;
    } else if (o.slide) { // a saved bank alone never attaches it: --slide asks for learning
        const adapter = try nemotron.memory_adapter.Adapter.init(gpa, h.metal);
        errdefer adapter.deinit(gpa);
        const holder = try mem_ctrl.Holder.init(gpa, io, o.dir, adapter.backend(), adapter, nemotron.memory_adapter.Adapter.deinitOpaque);
        h.folded_mem = holder;
        h.host.folded_memory = holder.controller();
        h.host.info_.folded_memory = true;
    }
    errdefer if (h.folded_mem) |fm| fm.deinit();
    errdefer if (h.slide) |s| s.deinit(gpa);
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}
pub const prompt_int8_refusal = "--prompt-precision int8 is the CUDA Qwen3.5 engine's; the Metal engines prompt in bf16: serve without it";
/// Flash Next's replay engine copies on the GPU from its own history: it reads no Recall record yet.
const recall_refusal = "--recall drafts from a record in the lane engine's rounds; " ++
    "Flash Next's replay engine copies from its own history on the GPU and reads no record yet: " ++
    "serve it without --recall, --recall-dir, --recall-gib or --recall-read-only";
/// Refused before any weights load: absent family learners and unsupported disk-state options.
fn refusal(a: Allocator, o: api.Open, dense: bool) !?[]const u8 {
    const t = o.model_type;
    if (o.variant != null and !metal_families.supportsVariant(t, dense)) return "--variant selects an EXLR8 manifest; this family has no native variant selector";
    const loop_sn = q27_eng.isSenseNova(t);
    if (o.kv8) return "--kv-cache fp8 keeps fp8 caches on CUDA; the Metal engines keep bf16: serve without it";
    if (o.prompt_int8) return prompt_int8_refusal;
    if (o.loops != null and !std.mem.eql(u8, t, "dory") and !std.mem.eql(u8, t, "inkling2_loop")) return "--loops: Metal supports --loops for Qwen4 Loop4-HC checkpoints only; serve without it";
    if (o.hcCascadeRefusal()) |why| return why;
    const supports_v3 = !mem_ctrl.useLegacyPocket() and metal_families.supportsV3Slide(t);
    if (!learners.supports(t) and !supports_v3) if (try o.slideRefusal(a, "Macs")) |why| return why;
    if (@import("qwen27_mtp.zig").refusal(o.mtp_drafts, o.mtp_confidence, o.drafter != null, metal_families.supportsQwenMtp(t, dense))) |why| return why;
    if (o.drafter != null and !metal_families.supportsDrafter(t, dense)) return "--drafter is supported for Qwen3.8-27B-class checkpoints (qwen3_5 with its own output head), Qwen3.5-MoE (qwen3_5_moe), GLM-5.3-Flash (glm5_next), Gemma 4 dense, Flint (DFlash2 on M5), Inkling 2 (DSpark), Llama (a smaller Llama on the same tokenizer) and Ripple (its DFlash2 drafter)";
    if (o.speed_up != null and !(dense and std.mem.eql(u8, t, "qwen3_5"))) if (metal_families.oneMacName(t, dense)) |name| return try std.fmt.allocPrint(a, "--speed-up joins two Macs for Flash Next, GLM-5.3-Flash and GLM-5.3 only: serve {s} without it", .{name});
    if (o.recall and metal_families.refusesRecall(t)) return recall_refusal;
    if (spill.refusal(o)) |why| return why;
    if (@import("qwen27_remote.zig").refusal(o.remote_prefill, dense and std.mem.eql(u8, t, "qwen3_5"), o.drafts and o.drafter != null)) |why| return why;
    if (o.learn == null) return null;
    // the 27B and SenseNova-Loop write conversation states
    if (o.learn_conversations and (metal_families.isGemma4(t) or loop_sn or (std.mem.eql(u8, t, "qwen3_5") and dense))) return null;
    const name = metal_families.learnRefusalName(t, dense) orelse return null;
    if (o.learn_conversations) return try std.fmt.allocPrint(a, "{s} keeps conversation states on disk for Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash: serve {s} without it", .{ spill.flag(o), name });
    const or_talks: []const u8 = if (loop_sn) " (keeps conversation states on disk with --learn-conversations)" else if (dense and std.mem.eql(u8, t, "qwen3_5")) " (Qwen3.8-27B keeps conversation states on disk with --learn-conversations)" else "";
    return try std.fmt.allocPrint(a, "--learn learns prompt prefixes for Nemotron, Flash Next and GLM-5.3-Flash only{s}: serve {s} without --learn, --learn-dir or --learn-gib", .{ or_talks, name });
}
const metal_qwen27 = @import("metal_qwen27.zig");
pub const Qwen27Budget = metal_qwen27.Qwen27Budget;
pub const qwen27_margin = metal_qwen27.qwen27_margin;
pub const qwen27Budget = metal_qwen27.qwen27Budget;

/// Qwen3.8-27B, Qwen3.5-MoE and SenseNova-Loop-9B on the lane host.
fn openQwen27(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const sn = q27_eng.isSenseNova(o.model_type);
    const context = try q27_eng.laneContext(a, io, sn, o.dir, o.rope_yarn, o.context, problem) orelse return null;
    if (o.drafts and o.drafter != null and o.drafter_bits != 0 and o.drafter_bits != 4) {
        problem.* = "--drafter-bits takes 0 (bf16) or 4";
        return null;
    }
    var why: []const u8 = "";
    const drafter = if (o.drafts) o.drafter else null;
    const learn = spill.qwen27(o, drafter);
    const witness = try q27_witness.begin(gpa, io, o); // before the load: stamps, and the libraries it builds
    defer q27_witness.release(witness);
    const h = qwen27.open(gpa, io, o.dir, .{ .context = @intCast(context), .streams = o.lanes, .streams_fixed = o.lanes_fixed, .drafts = if (sn) o.drafts else true, .drafter = drafter, .drafter_name = o.drafter_name, .drafter_bits = o.drafter_bits, .mtp_drafts = if (o.drafts) o.mtp_drafts else null, .mtp_confidence = o.mtp_confidence, .cache_gib = o.prompt_cache_gib, .cache_over_cap = o.prompt_cache_over_cap, .pair = o.speed_up, .decode_share = o.decode_share, .glp = o.glp, .learn = learn, .vision = o.vision, .rope_yarn = if (sn) o.rope_yarn else null, .exlr8_variant = o.variant, .slide = o.slide, .myelin = .{ .on = o.myelin, .cache_dir = o.myelin_cache_dir, .no_cache = o.myelin_no_cache, .model_dir = o.dir }, .remote = o.remote_prefill }, a, &why) catch |err| {
        problem.* = if (why.len > 0) why else try std.fmt.allocPrint(a, "the native {s} engine cannot load {s} ({s})", .{ if (sn) "SenseNova" else "Qwen (27B class)", o.dir, @errorName(err) });
        return null;
    };
    return q27_witness.serve(gpa, h, qwen27.close, witness) catch |err| {
        qwen27.close(h);
        return err;
    };
}

/// Flash Next uses the dump named by TF_FLASHNEXT_DUMP, or the checked-in kernels when that variable is unset.
pub fn openFlashNext(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (fsr_options.refuse(o, problem)) return null;
    const dump: ?[]const u8 = if (platform.c.getenv("TF_FLASHNEXT_DUMP")) |d| std.mem.span(d) else null;
    const admitted = tf.flashnext_engine.checkAdmitted(a, io, o.dir) catch |err| {
        problem.* = tf.flashnext_engine.quantizationProblem(err) orelse try std.fmt.allocPrint(a, "the native Flash Next engine cannot admit {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    const paired = o.speed_up != null or std.c.getenv("TF_FLASHNEXT_TP") != null;
    if (tf.flashnext_engine.openRefusal(admitted, paired, o.learn != null or o.learn_conversations, o.mtp_drafts, o.mtp_confidence)) |text| {
        problem.* = text;
        return null;
    }
    const s = admitted.shape;
    const fz = tf.flashnext_replay;
    const margin: i64 = tf.flashnext_engine.MARGIN;
    const window: i64 = o.context orelse @intCast(s.defaultCapacity());
    const max_window: i64 = @intCast(s.trained * s.yarn_factor);
    if (window < 0 or window > max_window) {
        problem.* = if (s.allowsYarn())
            try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window and its YaRN x{d} reach ({d})", .{ window, s.trained, s.yarn_factor, max_window })
        else
            try std.fmt.allocPrint(a, "--context {d} exceeds {s}'s {d}-token window", .{ window, s.name, s.trained });
        return null;
    }
    const choice = fsr_options.apply(o, try fz.window_config.planForShape(s, window, margin, paired));
    if (choice.refusal) |text| {
        problem.* = text;
        return null;
    }
    const cap: i64 = @intCast(choice.settings.capacity);
    const learn = spill.flashnext(o);
    const writes_behind = spill.writesBehind(o);
    if (tf.flashnext_batch_meta.refusal(o.lanes_fixed, o.lanes, paired, writes_behind)) |text| {
        problem.* = text;
        return null;
    }
    if (tf.flashnext_batch_meta.shared(o.lanes_fixed, o.lanes, paired, writes_behind)) {
        var why: []const u8 = "";
        const shared: ?api.Opened = shared: {
            const opened = @import("flashnext_batch_host.zig").openConfigured(gpa, io, o.dir, dump, if (window > 0) @min(window, cap - margin) else cap - margin, if (o.lanes_fixed) o.lanes else tf.flashnext_replay.MAXR, o.lanes_fixed, o.prompt_cache_gib, o.prompt_cache_over_cap, o.decode_share, o.vision, learn, a, &why, choice.settings) catch |err| {
                problem.* = tf.flashnext_engine.quantizationProblem(err) orelse if (err == error.CacheOverCap or why.len > 0) why else if (err == error.BadLoadLimit) "FLASHNEXT_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 70% of RAM" else if (err == error.OverMemoryLimit) "the native Flash Next batching engine cannot open (OverMemoryLimit): the sessions and the given prompt cache do not fit under the load limit (70% of RAM, or FLASHNEXT_LOAD_LIMIT_GB) past the loaded model; fewer streams, a smaller --context or --prompt-cache-gib, or a higher FLASHNEXT_LOAD_LIMIT_GB" else try std.fmt.allocPrint(a, "the native Flash Next batching engine cannot open ({s})", .{@errorName(err)});
                return null;
            };
            break :shared opened;
        };
        if (shared) |opened| return opened;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var why: []const u8 = "";
    const h = flashnext.openConfigured(gpa, io, o.dir, dump, window, o.speed_up, o.prompt_cache_gib, o.prompt_cache_over_cap, learn, o.vision, a, &why, choice.settings) catch |e| {
        problem.* = tf.flashnext_engine.quantizationProblem(e) orelse if (e == error.CacheOverCap or e == error.LearnOnPair or why.len > 0) why else if (linkProblem(e)) |link| try std.fmt.allocPrint(a, "the native Flash Next engine cannot load {s}: {s}", .{ o.dir, link }) else try std.fmt.allocPrint(a, "the native Flash Next engine cannot load {s} with {s} ({s})", .{ o.dir, dump orelse "(none: the checked-in kernels)", @errorName(e) });
        return null;
    };
    return .{ .engine = h.engine(), .close = flashnext.close, .ctx = h };
}
test {
    _ = .{ @import("kimi_metal.zig"), @import("nemochonk_metal.zig"), @import("lfm3.zig"), metal_slide, @import("metal_slide_test.zig"), @import("draft_sources_metal_test.zig") };
    _ = flashnext;
    _ = glm;
    _ = glm_dsa;
    _ = qwen27;
    _ = @import("cache_fit.zig");
    _ = metal_admit;
    _ = @import("resident.zig");
    _ = @import("metal_identity.zig");
    _ = @import("qwen27_landing.zig");
    _ = spill;
    _ = @import("metal_link.zig");
    _ = metal_shared;
    _ = @import("uocr.zig");
    _ = @import("dory_metal.zig");
    _ = @import("metal_test.zig");
    _ = metal_families;
}

/// GLM-5.3-Flash's caches hold this many tokens unless --context asks otherwise (its window is 1,048,576).
const glm_window: i64 = 131072;
fn openGlm(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const native = modelContext(a, io, o.dir);
    const window: i64 = o.context orelse @min(glm_window, if (native > 0) native else glm_window);
    if (window <= 0 or (native > 0 and window > native)) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ window, native });
        return null;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    if (o.vision != null and o.speed_up != null) {
        problem.* = try std.fmt.allocPrint(a, "--vision is served on one Mac; the --speed-up pair reads text only", .{});
        return null;
    }
    const drafter = if (o.drafts) o.drafter else null;
    if (drafter != null) if (tf.glm.metal_dflash_load.refusal(.{ .speed_up = o.speed_up != null, .drafter_bits = o.drafter_bits })) |why| {
        problem.* = why;
        return null;
    };
    const learn = spill.glm(o);
    const h = glm.open(gpa, io, o.dir, @intCast(window), o.speed_up, o.lanes, o.lanes_fixed, o.prompt_cache_gib, o.decode_share, learn, o.vision, drafter, o.drafter_name orelse drafter, o.drafter_bits) catch |e| {
        if (e == error.BadResidency) problem.* = mtl.residency_policy.invalid_flag else if (e == error.BadResidencyRequest) problem.* = mtl.residency_policy.invalid_request_only else if (e == error.LearnConversationsOnPair) problem.* = "--learn-conversations keeps states on one Mac only: serve GLM-5.3-Flash without --speed-up, or without the flag" else if (e == error.BadLoadLimit) problem.* = "GLM_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 70% of RAM" else problem.* = if (linkProblem(e)) |link| try std.fmt.allocPrint(a, "the native GLM-5.3-Flash engine cannot load {s}: {s}", .{ o.dir, link }) else try std.fmt.allocPrint(a, "the native GLM-5.3-Flash engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    return .{ .engine = h.engine(), .close = glm.close, .ctx = h };
}
/// GLM-5.3 (EXLR8) serves on one Mac that fits it, or splits over the pair --speed-up names (rank 0 serves).
fn openGlmDsa(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const window: i64 = o.context orelse 16384;
    if (window <= 0 or window > 262144) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside 1 to 262,144 tokens for GLM-5.3 (EXLR8)", .{window});
        return null;
    }
    var ram: u64 = 0;
    var len: usize = 8;
    if (platform.sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) return error.NoRamSize;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const limit = if (o.speed_up) |_| ram / 100 * 66 else blk: {
        const text: ?[]const u8 = if (platform.c.getenv("GLM_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
        const l = tf.glm.load_plan.limitFor(ram, ram, text) catch {
            problem.* = "GLM_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0, or unset it for 70% of RAM";
            return null;
        };
        if (l.bytes > l.default) std.log.warn("glm_dsa: GLM_LOAD_LIMIT_GB lets this Mac load {d:.1} GB, past the default {d:.1} GB (70% of RAM): a load that wires most of the RAM can stall macOS until its watchdog restarts the Mac, so run nothing else large beside it", .{ @as(f64, @floatFromInt(l.bytes)) / 1e9, @as(f64, @floatFromInt(l.default)) / 1e9 });
        break :blk l.bytes;
    };
    const h = glm_dsa.open(gpa, io, o.dir, @intCast(window), o.speed_up, @max(1, @min(o.lanes, 16)), limit, o.prompt_cache_gib, o.decode_share) catch |e| {
        problem.* = if (linkProblem(e)) |link| try std.fmt.allocPrint(a, "the native GLM-5.3 (EXLR8) engine cannot load {s}: {s}", .{ o.dir, link }) else try std.fmt.allocPrint(a, "the native GLM-5.3 (EXLR8) engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    return .{ .engine = h.engine(), .close = glm_dsa.close, .ctx = h };
}
test "--learn is refused for the 27B, the 2B and GLM-5.3 (EXLR8), and not for the families that keep prompt states on disk" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const learn: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .learn = "/x" };
    const flags = " without --learn, --learn-dir or --learn-gib";
    try std.testing.expectStringEndsWith((try refusal(a, learn, true)) orelse "", ": serve Qwen3.8-27B" ++ flags);
    var talks = learn;
    talks.learn_conversations = true;
    try std.testing.expect((try refusal(a, talks, true)) == null); // the 27B keeps conversation states on disk
    try std.testing.expectStringEndsWith((try refusal(a, talks, false)) orelse "", ": serve Qwen3.5-2B without it");
    try std.testing.expectStringEndsWith((try refusal(a, learn, false)) orelse "", ": serve Qwen3.5-2B" ++ flags);
    try std.testing.expectStringEndsWith((try refusal(a, .{ .dir = "d", .model_type = "glm_moe_dsa", .learn = "/x" }, false)) orelse "", ": serve GLM-5.3 (EXLR8)" ++ flags);
    for ([_][]const u8{ "qwen3_5", "glm_moe_dsa" }) |t| try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .learn_gib = 8, .learn_min_free_gib = 2 }, true)) == null);
    for ([_][]const u8{ "nemotron_h", "qwen4_exp", "glm5_next" }) |t| try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .learn = "/x" }, false)) == null);
}
test "--spill-gib with --checkpoint-slots opens the four families with a disk store, and the others refuse it by name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const spilled: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .learn = "/s", .learn_conversations = true, .spill = .evicted, .keep = 2 };
    try std.testing.expect((try refusal(a, spilled, true)) == null);
    for ([_][]const u8{ "nemotron_h", "qwen4_exp", "glm5_next" }) |t| try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .learn = "/s", .learn_conversations = true, .spill = .evicted, .keep = 2 }, false)) == null);
    try std.testing.expectEqualStrings("--spill-gib keeps conversation states on disk for Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash: serve Qwen3.5-2B without it", (try refusal(a, spilled, false)).?);
    try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = "glm5_next", .keep = 2 }, false)) orelse "", "--checkpoint-slots");
}

test "--speed-up is refused by Nemotron, Bolt, the 27B and the 2B before any load, and not by the two-Mac families" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const two: api.Open = .{ .dir = "d", .model_type = "qwen3_5", .speed_up = "pair.json" };
    const tail = " only: serve {s} without it";
    try std.testing.expect((try refusal(a, two, true)) == null); // the 27B pairs: the pair seam is its two-Mac transport
    try std.testing.expectStringEndsWith((try refusal(a, two, false)) orelse "", try std.fmt.allocPrint(a, tail, .{"Qwen3.5-2B"}));
    try std.testing.expectStringEndsWith((try refusal(a, .{ .dir = "d", .model_type = "nemotron_h", .speed_up = "pair.json" }, false)) orelse "", try std.fmt.allocPrint(a, tail, .{"Nemotron"}));
    try std.testing.expectStringEndsWith((try refusal(a, .{ .dir = "d", .model_type = "nemotron_h_puzzle", .speed_up = "pair.json" }, false)) orelse "", try std.fmt.allocPrint(a, tail, .{"Nemotron 3.5 Bolt"}));
    try std.testing.expectStringEndsWith((try refusal(a, .{ .dir = "d", .model_type = "qwen3_5_moe", .speed_up = "pair.json" }, true)) orelse "", try std.fmt.allocPrint(a, tail, .{"Qwen3.5-MoE"}));
    try std.testing.expectEqualStrings("--learn learns prompt prefixes for Nemotron, Flash Next and GLM-5.3-Flash only: serve Qwen3.5-MoE without --learn, --learn-dir or --learn-gib", (try refusal(a, .{ .dir = "d", .model_type = "qwen3_5_moe", .learn = "/x" }, true)) orelse "");
    for ([_][]const u8{ "qwen4_exp", "glm5_next", "glm_moe_dsa" }) |t| try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .speed_up = "pair.json" }, false)) == null);
}

test "--mtp-drafts is taken by the 27B and the 35B-A3B and refused by the other families" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "qwen3_5", "qwen3_5_moe" }) |t| try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .mtp_drafts = 3 }, true)) == null);
    try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = "nemotron_h", .mtp_drafts = 3 }, false)).?, "--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's");
}

test "--recall is refused by Flash Next before any load, and not by the lane engine's families" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const flash_next: api.Open = .{ .dir = "d", .model_type = "qwen4_exp", .recall = true };
    try std.testing.expectEqualStrings(recall_refusal, (try refusal(a, flash_next, false)).?);
    for ([_][]const u8{ "nemotron_h", "qwen3_5", "glm5_next", "glm_moe_dsa" }) |t| {
        try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .recall = true }, true)) == null);
    }
}

test "--slide is accepted by Nemotron and Qwen3.5/Qwen3.8 and refused by unsupported families" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "nemotron_h", "qwen3_5", "qwen3_5_moe" }) |t| {
        try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .slide = true }, true)) == null);
    }
    for ([_][]const u8{ "glm_moe_dsa", "qwen4_exp", "glm5_next" }) |t| {
        const why = (try refusal(a, .{ .dir = "d", .model_type = t, .slide = true }, true)) orelse return error.TestExpectedRefusal;
        try std.testing.expectEqualStrings(try std.fmt.allocPrint(a, "--slide: {s} checkpoints do not learn on Macs yet", .{t}), why);
    }
}

test "qwen27 rope policy: --rope-yarn and resolved ceiling refusals" {
    try @import("slide_open_test.zig").qwen27RopeChecks(open);
}

test "--loops is refused by non-Qwen4 Metal families before any load" {
    try @import("loops_open_test.zig").check(refusal, open);
}

test "--hc-cascade and --hc-cascade-mode are refused by non-Qwen4 Metal families before any load" {
    try @import("loops_open_test.zig").checkHcCascade(refusal, open);
}

test "HC-Cascade Metal refusal: early and post-qwen4 families" {
    try @import("loops_open_test.zig").checkHcCascadeRefusals(earlyHcCascadeRefusal, refusal);
}
