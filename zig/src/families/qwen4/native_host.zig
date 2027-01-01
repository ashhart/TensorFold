//! Both device factories serve one native forward owner through the existing lane host and prompt-cache store.
const std = @import("std");
const cuda_prefill = @import("cuda_prefill.zig");
const cfg = @import("config.zig");
pub const formats: []const []const u8 = &.{ "exlr8", "bf16", "mlx-q4g32", "mlx-q4g64", "mlx-q4g128", "mlx-q8g32", "mlx-q8g64", "mlx-q8g128", "modelopt-fp8", "modelopt-nvfp4", "fp8-block128" };
pub fn refusal(o: anytype) ?[]const u8 {
    return refusalFor(o, .cuda);
}
pub fn refusalFor(o: anytype, backend: @import("native_admission.zig").Backend) ?[]const u8 {
    // two or four CUDA ranks split one Clef-2 decision record between them (open refuses any other checkpoint)
    if (backend == .cuda and (o.tp == 2 or o.tp == 4)) {
        if (o.rank >= o.tp) return "Qwen4: --rank must be below --tp";
    } else if (o.tp != 1 or o.rank != 0) return "Qwen4: --tp and --rank need the single-device path (1 and 0), or --tp 2 or 4 for Clef-2 decisions on CUDA";
    if (o.vision != null and backend != .metal) return "Qwen4: --vision needs a published dense image schema";
    if (o.kv8) return "Qwen4: --kv-cache fp8 is unsupported; the exact cache stores bf16";
    if (o.prompt_int8) return "Qwen4: --prompt-precision int8 is unsupported; activations stay bf16";
    if (o.precision) |p| if (p != .full) return "Qwen4: --precision checkpoint is unsupported; use full for bf16 activations";
    if (o.drafts and o.drafter != null and o.mtp_drafts != null) return "Qwen4: --drafter and --mtp-drafts each choose the drafter; give one";
    if (o.mtp_confidence != null) return "Qwen4: --mtp-confidence is unsupported; the MTP head drafts at a fixed depth";
    if (o.mtp_drafts) |n| if (n > 15) return "Qwen4: --mtp-drafts must be 0 (off) through 15";
    if (o.slide) return "Qwen4: --slide is unsupported";
    if (o.learn != null or o.learn_conversations) return "Qwen4: --learn and --learn-conversations are unsupported";
    if (o.recall or o.record != null) return "Qwen4: --recall and --record are unsupported";
    if (o.speed_up != null or o.policy.len != 0) return "Qwen4: --speed-up and --policy are unsupported";
    if (o.segments) |n| if (n != 1) return "Qwen4: --segments must be 1; shared windows already pack independent streams";
    if (o.keep) |n| if (n < 0) return "Qwen4: --checkpoint-slots must be nonnegative";
    if (o.lanes == 0 or o.lanes > 128) return "Qwen4: --parallel must be 1 through 128";
    if (o.loops) |n| if (n < 1 or n > 4) return "Qwen4: --loops must be 1 through 4";
    if (@hasField(@TypeOf(o), "hc_cascade")) {
        const active = @import("hc_cascade_config.zig").isActiveOverride(o.hc_cascade);
        const mode_set = @hasField(@TypeOf(o), "hc_cascade_phase_gated") and o.hc_cascade_phase_gated != null;
        if ((active or mode_set) and backend != .metal) return "Qwen4: --hc-cascade and --hc-cascade-mode require the Metal backend";
        if ((active or mode_set) and (o.loops orelse 1) > 1) return "Qwen4: --hc-cascade cannot be combined with --loops > 1";
    }
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g >= 0x1p34) return "Qwen4: --prompt-cache-gib must be a finite nonnegative budget";
    return null;
}
/// The MTP head's draft cap per round when --mtp-drafts is not given.
pub const default_mtp_depth: u32 = 4;
/// Returns whether target facts bind measured shared-round costs.
pub fn hasSharedPrices(target: anytype) bool {
    return target.shared_costs.len > 0 or (!target.window_costs_lone and target.window_costs.len > 0);
}
/// Unpriced host-sync MTP stays in lone rounds even when --mtp-drafts sets an explicit depth.
pub fn mtpLoneOnly(mtp_drafts: ?u32, kind: @import("native_admission.zig").Backend) bool {
    _ = mtp_drafts;
    _ = kind;
    return true;
}
/// Keeps unpriced host-sync MTP in lone rounds so --mtp-drafts never forces shared_heads = true.
pub fn configureMtp(drafter: anytype, target: anytype, mtp_drafts: ?u32, kind: @import("native_admission.zig").Backend) void {
    _ = kind;
    drafter.lone_only = mtp_drafts == null or !hasSharedPrices(target);
}

pub fn configureDflash(drafter: anytype, target: anytype, shared_two: bool) void {
    const priced = hasSharedPrices(target);
    drafter.lone_only = !shared_two and !priced;
    drafter.pair_block = if (shared_two) @import("dflash2_drafter.zig").pair_rows else 0;
}

pub fn Host(comptime P: type, comptime Api: type, comptime L: type) type {
    const E = P.Engine;
    const D = P.Drawer;
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    const Prefix = @import("prefix_store.zig").Prefix(E);
    const Mtp = @import("mtp_drafter.zig").Drafter(E, A, L);
    const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
    // DFlash2 drafts where the platform has its draft kernels; elsewhere --drafter stays refused at startup
    const has_draft = @hasDecl(P, "DraftKernels");
    const ds = @import("dspark16.zig");
    const has_ds = @hasDecl(P, "DSpark") and P.DSpark.enabled;
    const DS = if (has_ds) ds.Serve(P.DSpark, E, A, L) else void;
    const Dflash = if (has_draft) @import("dflash2_serve.zig").Serve(P, E, A, L) else void;
    const has_vision = @hasDecl(P, "Vision") and P.Vision != void;
    const Vis = if (has_vision) P.Vision else void;
    return struct {
        const Self = @This();
        const Admit = @import("native_host_admission.zig").Callbacks(Self, Api, Prefix);
        a: std.mem.Allocator,
        p: ?*P = null,
        e: ?*E = null,
        d: D = undefined,
        adapter: A = undefined,
        hooks: Hooks = undefined,
        store: Api.prompt_cache.Store = undefined,
        config: L.Config = undefined,
        clock: L.backend.WallClock = undefined,
        core: L.Engine = undefined,
        host: Api.LaneHost = undefined,
        mtp: ?*Mtp = null,
        io: std.Io = undefined,
        bound: ?@import("dflash2.zig").Bound = null,
        dspark: if (has_ds) ?*DS else void = if (has_ds) null else {},
        dflash: if (has_draft) ?*Dflash else void = if (has_draft) null else {},
        vis: if (has_vision) ?*Vis else void = if (has_vision) null else {},
        wrap: L.drafted.Drafted = undefined,
        wrap_ready: bool = false,
        drawer_ready: bool = false,
        adapter_ready: bool = false,
        store_ready: bool = false,
        config_ready: bool = false,
        core_ready: bool = false,
        host_ready: bool = false,
        started: bool = false,
        next: ?*Self = null,
        prefix_radix_metadata_bytes: u64 = 0,
        prefix_snapshot_pages: u64 = 0,
        prefix_observer_invocations: std.atomic.Value(u64) = .init(0),
        prefix_observer_cpu_ns: std.atomic.Value(u64) = .init(0),
        prefix_observer_cpu_supported: bool = false,
        var retained: ?*Self = null;
        var mutex: std.atomic.Mutex = .unlocked;
        fn lock() void {
            while (!mutex.tryLock()) std.Thread.yield() catch {};
        }
        fn retain(h: *Self) void {
            lock();
            defer mutex.unlock();
            h.next = retained;
            retained = h;
        }
        /// A failed completion keeps the entire parent chain, and blocks a new load until recovery proves it idle.
        pub fn recover() bool {
            lock();
            defer mutex.unlock();
            var at = retained;
            retained = null;
            while (at) |h| {
                at = h.next;
                h.next = null;
                h.finish() catch {
                    h.next = retained;
                    retained = h;
                };
            }
            return retained == null;
        }
        pub fn open(a: std.mem.Allocator, io: std.Io, o: Api.Open, p: *cfg.Problem) !Api.Opened {
            const env = @import("sys").environment;
            const active = o.drafts and o.drafter != null;
            const shared_two = active and try env.read(bool, "TF_QWEN4_DFLASH_SHARED_2", false);
            const raw = if (E.Gpu.kind == .cuda and active) env.rawText("TF_QWEN4_DFLASH_PRICES_MS") else null;
            return openWithDflash(a, io, o, p, shared_two, raw);
        }

        pub fn openWithDflash(a: std.mem.Allocator, io: std.Io, o: Api.Open, p: *cfg.Problem, shared_two: bool, raw: ?[]const u8) !Api.Opened {
            const Prices = @import("dflash2_prices.zig").Prices(L);
            const prices = if (raw) |input|
                try Prices.init(input, @import("native_admission.zig").serving_window, shared_two, p)
            else
                null;
            if (@import("ssd_sparse_state.zig").liveRefusalStatic()) |why| return p.reject(why);
            if (!recover()) return error.Qwen4RetainedOwner;
            const h = try a.create(Self);
            const cpu_resolution = std.Io.Clock.cpu_thread.resolution(io) catch null;
            h.* = .{
                .a = a,
                .io = io,
                .prefix_observer_cpu_supported = if (cpu_resolution) |r| r.nanoseconds > 0 else false,
            };
            errdefer h.finish() catch {
                retain(h);
            };
            const path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
            defer a.free(path);
            const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
            defer a.free(text);
            var c = try cfg.parse(a, text, p);
            defer c.deinit();
            if (c.quant.mode != .utq and @import("utq_serve.zig").hasManifest(a, io, o.dir)) return p.reject("UTQ requires quant_method=utq");
            if (c.quant.mode == .utq) {
                if (o.vision != null or (o.drafts and o.drafter != null)) return p.reject("UTQ text does not support vision or external drafters");
                if (o.mtp_drafts != null and o.mtp_drafts.? > 0) return p.reject("UTQ MTP execution is unsupported");
                if (o.loops != null or o.hc_cascade != null) return p.reject("UTQ does not admit extra adapters");
            }
            const default_context = if (@hasDecl(P, "defaultContext") and o.context == null)
                P.defaultContext(a, io, o.dir, &c)
            else
                c.context;
            const cap = try @import("serve_context.zig").choose(o.context, c.context, default_context, p);
            const mode: @import("input_embedding.zig").Residency = if (o.embedding_residency) |v| std.meta.stringToEnum(@import("input_embedding.zig").Residency, @tagName(v)).? else .auto;
            if (mode != .auto and E.Gpu.kind != .cuda) return p.reject("--embedding-residency: explicit Qwen4 placement requires CUDA");
            _ = try @import("native_admission.zig").check(&c, E.Gpu.kind, p);
            const cuda_window = if (E.Gpu.kind == .cuda and try cuda_prefill.requested(p)) blk: {
                try cuda_prefill.check(&c, p);
                break :blk cuda_prefill.window;
            } else @as(usize, 0);
            const uses_tfp6 = if (@hasDecl(E.Gpu, "usesTfp6")) c.experts > 0 and E.Gpu.usesTfp6(a, io, o.dir) else false;
            const tfp6_rows: usize = if ((comptime E.Gpu.kind == .metal) and uses_tfp6) try @import("tfp6_prefill_rows.zig").read() else 0;
            // --no-drafts never drafts, so it never reads --drafter's files (missing or not, they refuse nothing)
            var ds_dir: ?[]const u8 = null;
            if (o.drafts) if (o.drafter) |dir| {
                if (try ds.matches(a, io, dir)) {
                    if (!has_ds) return p.reject("Qwen4: DSpark-16 requires a CUDA build with -Ddspark16-src");
                    if (!ds.compatible(c)) return p.reject("Qwen4: DSpark-16 requires the 35B-A3B target");
                    try P.DSpark.verify(io, dir);
                    ds_dir = dir;
                } else {
                    // Reader layout the engine uses: packed TFQ shared experts where supported.
                    h.bound = try @import("dflash2.zig").startup(a, io, o.dir, dir, &c, if (uses_tfp6) .tfp6 else .safetensors, .{
                        .runs = has_draft,
                        .priced = prices != null,
                    }, p);
                    if (h.bound) |*b| {
                        const plan = @import("dflash2_ops.zig").prunedPlanFromEnv(b.graph.config.vocab) catch return p.reject("TF_QWEN4_DFLASH_VOCAB");
                        if (plan != null and !b.head_bf16) return p.reject("TF_QWEN4_DFLASH_VOCAB requires a dense BF16 target lm_head");
                    }
                }
            } else if (c.quant.mode != .utq and c.experts > 0 and c.mtp_layers > 0 and (o.mtp_drafts orelse default_mtp_depth) > 0) {
                try @import("mtp_config.zig").check(&c, p);
            };
            h.p = try P.open(a, io, o);
            const platform = h.p.?;
            if (comptime E.Gpu.kind == .metal) {
                const has_m4 = (if (@hasDecl(P, "isMetal4")) platform.isMetal4() else false) or (if (@hasDecl(P, "hasTensorUnits")) platform.hasTensorUnits() else false);
                try @import("native_admission.zig").checkMetal4Exl3(&c, has_m4, p);
            }
            const decision_bytes = if (@hasDecl(P, "decisionBytes")) try P.decisionBytes(a, io, o, cap, uses_tfp6) else 0;
            if (o.tp > 1 and (decision_bytes == 0 or uses_tfp6 or !@hasDecl(P, "followDecisions"))) return p.reject("Qwen4: --tp 2|4 splits Clef-2 decisions with BF16 experts only");
            const room = (try platform.room(a, io)) -| decision_bytes;
            var cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * 0x1p30) else @min(@as(u64, 8) << 30, room / 10);
            const page_raw = if (comptime E.Gpu.kind == .cuda and @hasDecl(P, "pagedKvRaw")) platform.pagedKvRaw() else null;
            const page_tokens = try @import("kv_pages.zig").parse(page_raw, &c, p);
            const paged = page_tokens != 0;
            if (paged and decision_bytes > 0) return p.reject("TF_QWEN4_KV_PAGES cannot be combined with decision readouts");
            if (paged and try @import("sys").environment.read(bool, "TF_QWEN4_AGG_PREFILL", false)) return p.reject("TF_QWEN4_KV_PAGES cannot be combined with TF_QWEN4_AGG_PREFILL");
            if (paged and o.drafts) return p.reject("TF_QWEN4_KV_PAGES currently requires drafts off; MTP and drafter page admission remain outside this slice");
            if (@import("native_host_admission.zig").pagedPrefixRefusal(paged, cache, o.confidential_keep_seconds)) |reason| return p.reject(reason);
            if (cache > room) {
                if (@hasDecl(P, "fitHint")) P.fitHint(a, io, o, &c, room, p);
                return error.Qwen4PathDoesNotFit;
            }
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
            const mapped: ?@import("mapped_admission.zig").Request = if (@hasDecl(P, "physical"))
                if (platform.physical()) |physical| .{
                    .physical = physical,
                    .room = room,
                    .cache = cache,
                    .parallel_fixed = o.lanes_fixed,
                    .context_fixed = o.context != null,
                    .cache_fixed = o.prompt_cache_gib != null,
                } else null
            else
                null;
            var streams: usize = o.lanes;
            while (streams > 0) : (streams -= 1) {
                const rows = @min(@as(usize, 128), streams * 16);
                const vis_bytes: u64 = if (comptime has_vision and @hasDecl(P, "visionBytes"))
                    if (o.vision) |vo| try platform.visionBytes(a, io, o.dir, c.hidden, streams, vo, p) else 0
                else
                    0;
                const ds_bytes = if (has_ds and ds_dir != null) DS.reserve(streams, E.ringRows(@import("native_admission.zig").serving_window, 0)) else 0;
                const base_draw = ds_bytes + try D.bytes(c.vocab, rows, streams) + vis_bytes;
                const cache_hold = if (paged) 0 else cache;
                if (base_draw + drafterBytes(h, streams, o.drafts, @min(cap, cuda_window)) > room - cache_hold) {
                    if (o.lanes_fixed) {
                        if (@hasDecl(P, "fitHint")) P.fitHint(a, io, o, &c, room, p);
                        return error.Qwen4PathDoesNotFit;
                    }
                    continue;
                }
                const pinned: u64 = if (mode == .host) if (@hasDecl(P, "pinnedRoom")) platform.pinnedRoom(a, io) catch return p.reject("--embedding-residency host: available host memory cannot be measured") else 0 else 0;
                const shared_pool = if (mode == .host) if (@hasDecl(P, "sharedPool")) try platform.sharedPool() else false else false;
                const is_metal4 = if (@hasDecl(P, "isMetal4")) platform.isMetal4() else false;
                // Clef requires one complete recurrence tile even when a wider prefill would fit.
                const decision_window = if (@hasDecl(E.Gpu, "decision_window")) E.Gpu.decision_window else 0;
                const tile: usize = if (decision_bytes != 0) decision_window else 0;
                const wide_prefill = tile != 0 or ((comptime E.Gpu.kind == .metal) and c.experts > 0 and (c.quant.mode == .utq or (is_metal4 and (c.quant.mode == .exl3 or (uses_tfp6 and tfp6_rows == 0)))));
                const cuda_wide = (comptime E.Gpu.kind == .cuda) and @import("prompt_rows.zig").cudaWidePrefill(c.experts, c.quant.mode, uses_tfp6);
                const metal_pw = [_]usize{ 8192, 4096, 2048, 1024, 512, 256, tile };
                const cap_floor: usize = if (cap > 262144) 2 else 0;
                const room_floor: usize = if (room >= @as(u64, 64) << 30) 0 else if (room >= @as(u64, 32) << 30) 1 else if (room >= @as(u64, 16) << 30) 2 else 6;
                const pw_memory: usize = if (tile != 0) metal_pw.len - 1 else @max(cap_floor, room_floor);
                const pw_start = if (wide_prefill) @max(pw_memory, try @import("prefill_invariant.zig").windowStart(a, io, &metal_pw)) else pw_memory;
                const wide_slice: ?[]const usize = if (wide_prefill) metal_pw[pw_start..] else if (cuda_window > 0) &.{cuda_window} else if (cuda_wide) (if (c.quant.mode == .utq) &@import("prompt_rows.zig").utq_cuda_wide_windows else &@import("prompt_rows.zig").cuda_wide_windows) else null;
                // Without Metal 4's kernels only TF_QWEN4_WIDE_PROMPT widens a TFP6 prompt pass.
                const wide_prompt = (comptime E.Gpu.kind == .metal) and uses_tfp6 and try @import("native_admission.zig").widePrompt();
                const prefill_candidates = @import("tfp6_prefill_rows.zig").candidates(wide_slice, if (is_metal4) tfp6_rows else if (wide_prompt) 128 else 0);
                var opened = false;
                for (prefill_candidates) |pw| {
                    const draw = base_draw + drafterBytes(h, streams, o.drafts, @min(pw, cap));
                    if (draw > room - cache_hold) continue;
                    const options: @import("native_admission.zig").Options = .{
                        .capacity = cap,
                        .window = @import("native_admission.zig").serving_window,
                        .prefill_window = pw,
                        .decision_only = decision_bytes > 0 and E.Gpu.kind == .cuda and !uses_tfp6,
                        .streams = streams,
                        .budget = room - cache_hold - draw,
                        .config_digest = digest,
                        .embedding_residency = mode,
                        .pinned_budget = pinned,
                        .shared_pool = shared_pool,
                        .loops = o.loops,
                        .hc_cascade = if (@hasField(Api.Open, "hc_cascade")) o.hc_cascade else null,
                        .hc_cascade_phase_gated = if (@hasField(Api.Open, "hc_cascade_phase_gated")) o.hc_cascade_phase_gated else null,
                        .variant = if (@hasField(Api.Open, "variant")) o.variant else null,
                        .mapped = mapped,
                        .page_tokens = page_tokens,
                        .prefix_cache_bytes = if (paged) cache else 0,
                        .prefix_snaps = if (paged) (if (o.keep) |n| @intCast(n) else null) else null,
                        .prefix_cache_auto = paged and o.prompt_cache_gib == null,
                    };
                    h.e = E.open(a, io, o.dir, &platform.storage, options, p, platform.loader()) catch |err| {
                        if (err == error.Qwen4PathDoesNotFit) continue;
                        return err;
                    };
                    opened = true;
                    break;
                }
                if (opened) break;
                if (@hasDecl(P, "fitHint")) if (o.lanes_fixed or streams == 1) P.fitHint(a, io, o, &c, room, p);
                if (o.lanes_fixed) return error.Qwen4PathDoesNotFit;
            }
            const e = h.e orelse return error.Qwen4PathDoesNotFit;
            if (@hasDecl(P, "pinnedRoom")) _ = try @import("cuda_ple_populate.zig").afterOpen(a, io, platform, e, p);
            if (e.mapped_selection) |selection| cache = selection.cache;
            const cache_budget = if (e.plan.paged)
                @as(u64, @intCast(e.plan.prefix_pages)) * @as(u64, @intCast(e.plan.page_bytes))
            else
                cache;
            const prompt_cache = cache_budget > 0 and (!e.plan.paged or (e.plan.prefix_pages > 0 and e.plan.prefix_snaps > 0));
            h.d = try platform.drawer(a, e.c.vocab, try @import("native_admission.zig").verifyRows(e.o), e.o.streams);
            h.drawer_ready = true;
            if (comptime @hasDecl(D, "attachFastArgmax") and @hasField(@TypeOf(e.gpu), "hc_opt")) {
                h.d.attachFastArgmax(e.gpu.hc_opt.argmax_part, e.gpu.hc_opt.argmax_final);
            }
            h.adapter = try A.init(a, e, &h.d);
            h.hooks = .{ .adapter = &h.adapter };
            h.adapter_ready = true;
            if (@hasDecl(P, "attachDecision")) {
                if (decision_bytes > 0) try platform.attachDecision(a, io, o, e, &h.adapter, uses_tfp6);
            }
            const decisions = if (h.adapter.joint) |j| j.info else null;
            var vision_offer: ?Api.Vision = null;
            if (o.vision) |vo| {
                if (comptime !has_vision) return p.reject("Qwen4: --vision requires the Metal backend");
                h.vis = try platform.openVision(a, io, o.dir, e.c.hidden, e.o.streams, vo, p);
                h.adapter.vision = h.vis.?.hook();
                vision_offer = h.vis.?.offer();
            }
            h.store = Api.prompt_cache.Store.init(a, h.hooks.snapshots(), .{ .lookahead = 0, .chunk = 16, .warm = .on }, if (e.plan.paged) 0 else cache);
            h.store_ready = true;
            if (!e.plan.paged) {
                if (o.keep) |n| h.store.most = @intCast(n);
            }
            var facts = h.adapter.facts();
            facts.copy_drafts = o.drafts;
            var backend = h.adapter.backend();
            if (has_ds) if (ds_dir) |dir| {
                if (DS.reserve(e.o.streams, e.featureRows()) > (try platform.room(a, io)) -| cache) return error.Qwen4PathDoesNotFit;
                h.dspark = try DS.init(a, e, &h.adapter, dir);
                h.wrap = try L.drafted.Drafted.init(a, backend, h.dspark.?.drafter());
                h.wrap_ready = true;
                facts = h.wrap.facts(facts);
                backend = h.wrap.backend();
            };
            // Lone prices must never qualify shared heads.
            if (has_draft and o.drafts) if (h.bound) |*b| {
                h.dflash = try Dflash.open(a, platform, e, &h.adapter, &b.graph, b.config.block - 1, 2);
                configureDflash(&h.dflash.?.drafter, facts, shared_two);
                if (comptime @hasField(D, "coupled_verify")) h.dflash.?.drafter.coupled_verify = h.d.coupled_verify;
                if (prices) |*table| table.install(&facts, &h.dflash.?.drafter);
                h.wrap = try L.drafted.Drafted.init(a, backend, h.dflash.?.drafter.drafter());
                h.wrap_ready = true;
                facts = h.wrap.facts(facts);
                if (shared_two) {
                    facts.pair_drafts = @import("dflash2_drafter.zig").pair_rows - 1;
                }
                if (comptime E.Gpu.kind == .metal) {
                    if (e.c.experts > 0) facts.shared_drafts = @min(facts.drafts, 2);
                }
                backend = h.wrap.backend();
            };
            // A pack's own MTP head drafts by default; without one (or refused by name) copied drafts remain.
            if (!h.wrap_ready and o.drafts and c.mtp_layers > 0 and (o.mtp_drafts orelse default_mtp_depth) > 0) mtp: {
                var why: cfg.Problem = .{};
                const room_now = platform.room(a, io) catch 0;
                // the default reads the prompt in long head passes; an explicit depth keeps a pass a prompt step
                const absorb_rows: usize = if (o.mtp_drafts == null) Mtp.prompt_rows else e.o.window;
                const ring = if (cuda_window == 0) 0 else blk: {
                    const width = @max(e.o.window, @min(e.o.capacity, cuda_window));
                    const rows = E.ringRows(width, @min(absorb_rows, e.o.capacity));
                    break :blk try std.math.mul(usize, e.o.streams * rows, e.c.wide() * 2);
                };
                h.mtp = Mtp.load(a, e, &h.adapter, o.mtp_drafts orelse default_mtp_depth, absorb_rows, room_now -| cache -| ring, &why) catch |err| {
                    std.log.warn("Qwen4: MTP drafting is off ({s}); copied drafts remain", .{if (why.name().len > 0) why.name() else @errorName(err)});
                    break :mtp;
                };
                configureMtp(h.mtp.?, facts, o.mtp_drafts, E.Gpu.kind);
                h.wrap = try L.drafted.Drafted.init(a, backend, h.mtp.?.drafter());
                // ringRows retains a prefill window plus any rows already pending in the head.
                if (E.Gpu.kind == .cuda and h.mtp.?.fp8 != null)
                    h.wrap.defer_prompt_rows = @import("native_admission.zig").prefillWindow(e.o);
                h.wrap_ready = true;
                facts = h.wrap.facts(facts);
                backend = h.wrap.backend();
            }
            h.config = try L.Config.init(a, facts, @intCast(e.o.window), @intCast(e.o.window - 1));
            h.config_ready = true;
            h.clock = .{ .io = io };
            h.core = L.Engine.init(a, &h.config, backend, h.clock.clock());
            h.core_ready = true;
            var state = e.slots[0].state;
            state.pos = 1;
            const draft_sources: Api.DraftSources = if (has_ds and h.dspark != null)
                .{ .drafter = .{ .kind = "DSpark-16", .name = o.drafter_name orelse o.drafter.? } }
            else if (has_draft and h.dflash != null) .{ .drafter = .{ .kind = "DFlash2", .name = o.drafter_name orelse o.drafter.? } } else .{};
            const prefill_step: u32 = @intCast(@import("prompt_rows.zig").rows(e));
            const minimum_cache_state = if (e.plan.paged) blk: {
                const snapshot_pages = try std.math.divCeil(u64, e.plan.prefix_snapshot_bytes, @intCast(e.plan.page_bytes));
                const checkpoint_pages = try std.math.add(u64, snapshot_pages, 1);
                break :blk try std.math.mul(u64, checkpoint_pages, @intCast(e.plan.page_bytes));
            } else try A.Snap.charge(&state);
            h.host = Api.LaneHost.init(a, io, &h.core, .{
                .name = "qwen4",
                .readouts = decisions,
                .text_generation = decisions == null,
                .lanes = @intCast(e.o.streams),
                .context_window = @intCast(e.o.capacity),
                .context_fitted = e.o.capacity != cap,
                .structures = true,
                .penalties = @hasDecl(D, "penalize"),
                .prefill_step = prefill_step,
                .vision = vision_offer,
                .prompt_cache = prompt_cache,
                .cache_salt = prompt_cache and e.plan.paged,
                .warm_turns = prompt_cache,
                .plain_only = !o.drafts,
                .draft_sources = draft_sources,
                .prompt_cache_capacity = if (prompt_cache) .{ .budget_bytes = cache_budget, .minimum_state_bytes = minimum_cache_state } else null,
                .decode_gap_ms = o.decode_gap_ms,
                .stream_capacity = capacityOf(&c, e),
                .admit = if (e.pages != null) .{
                    .ctx = h,
                    .fits = Admit.requestFitsLegacy,
                    .need = Admit.requestNeedLegacy,
                    .refuse = Admit.requestRefuseLegacy,
                    .request_fits = Admit.requestFits,
                    .request_need = Admit.requestNeed,
                    .request_refuse = Admit.requestRefuse,
                    .resolve_prefix = Admit.resolvePrefixPolicy,
                } else null,
                .policy = policyOf(&c, e),
            });
            h.host_ready = true;
            h.host.health = .{ .ctx = h, .read = healthy };
            h.host.explain = .{ .ctx = h, .text = explain };
            h.host.cache = if (prompt_cache and !e.plan.paged) &h.store else null;
            h.host.keep_reply = prompt_cache and !e.plan.paged;
            try @import("native_host_paged.zig").attach(h, e, Api, E, prompt_cache, reclaimIdle);
            try h.host.start();
            h.started = true;
            if (e.mapped_selection) |selection| if (selection.reduced or selection.reserve_unmet) {
                var line: [512]u8 = undefined;
                const message = try selection.describe(&line);
                if (selection.reserve_unmet) std.log.warn("{s}", .{message}) else std.log.info("{s}", .{message});
            };
            return .{ .engine = h.host.engine(), .ctx = h, .close = close, .halt = halt, .follow = if (o.rank > 0) follow else null };
        }
        /// The ranks past 0 of `--tp 2|4` serve no requests: they run rank 0's decision records until rank 0 stops.
        fn follow(p: *anyopaque) anyerror!void {
            const h: *Self = @ptrCast(@alignCast(p));
            if (comptime !@hasDecl(P, "followDecisions")) return error.Clef2NotSplit;
            const j = h.adapter.joint orelse return error.Clef2NotSplit;
            return P.followDecisions(j.ptr);
        }
        fn reclaimIdle(ctx: *anyopaque, slots: bool) !void {
            const h: *Self = @ptrCast(@alignCast(ctx));
            try h.e.?.reclaimIdle(slots);
        }
        /// Streams the opened budget would hold at 4K, 16K and 32K of context each: a startup estimate.
        fn capacityOf(c: *const cfg.Config, e: anytype) Api.stream_capacity.Estimate {
            const sc = Api.stream_capacity;
            const admission = @import("native_admission.zig");
            var costs: [sc.contexts.len]u64 = undefined;
            for (&costs, sc.contexts) |*b, ctx| b.* = admission.streamBytes(c, e.o.window, ctx) catch 0;
            return sc.estimate(admission.streamRoom(e.plan, e.o), costs, admission.max_streams);
        }
        fn policyOf(c: *const cfg.Config, e: anytype) []const u8 {
            if (e.reader.checkpoint.fitq != null) return "Qwen4 FITQ 1.0 projections and routed experts with A8 activations";
            if (c.quant.mode == .utq) return "Qwen4 MoE, UTQ projections and experts with BF16 activations and NF4 PLE";
            if (c.quant.mode == .exl3) return "Qwen4 MoE, EXL3 projections and experts with disk-mapped n-gram rows";
            if (e.reader.stats.shared_expert == .tfp6) return "Qwen4 MoE, TFP6 routed and shared experts with checkpoint-flagged A8";
            if (comptime @hasField(E, "expert_identity")) if (e.expert_identity != null) return "Qwen4 MoE, EXLR8 routed units with bf16 activations";
            if (comptime @hasField(@TypeOf(e.reader.stats), "routed")) switch (e.reader.stats.routed) {
                .nvfp4 => return "Qwen4 MoE, ModelOpt NVFP4 routed experts with bf16 activations",
                .fp8_block128 => return "Qwen4 MoE, Block-FP8 routed experts with bf16 activations",
                .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert => return "Qwen4 MoE, BF16 routed experts with bf16 activations",
                .none => {},
            };
            return if (c.experts > 0) "Qwen4 MoE, TFQ5 routed weights with bf16 activations" else "Qwen4 dense, stored weights with bf16 activations";
        }
        fn drafterBytes(h: *Self, streams: usize, drafts: bool, prefill_window: usize) usize {
            if (!has_draft or !drafts) return 0;
            const b = if (h.bound) |*b| b else return 0;
            const extra = if (@hasDecl(P, "draftExtraBytes")) h.p.?.draftExtraBytes(b.graph.config.vocab, b.graph.config.hidden) else 0;
            return Dflash.deviceBytesForHead(&b.graph, streams, prefill_window, b.head_bf16) + extra;
        }
        fn healthy(p: *anyopaque) bool {
            const h: *Self = @ptrCast(@alignCast(p));
            return h.e.?.healthy() and h.p.?.healthy();
        }
        fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return switch (err) {
                error.Qwen4Context => "the prompt and reply exceed --context",
                error.Qwen4TextOnly => "Qwen4 serves text only",
                error.Qwen4LogprobsUnsupported => "Qwen4 logprobs are not available",
                error.Qwen4EngineFailed => "Qwen4 stopped after a device failure; restart the engine",
                else => null,
            };
        }
        fn halt(p: *anyopaque, why: []const u8) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.host.halt(why);
        }
        fn close(p: *anyopaque) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.finish() catch {
                retain(h);
            };
        }
        fn finish(h: *Self) !void {
            if (h.host_ready) {
                if (h.started) {
                    h.host.stop();
                    h.started = false;
                }
                // `start` may fail after the pool was attached; always detach the pool before its owner dies.
                h.host.uncountPool();
            }
            if (h.p) |p| {
                if (comptime @hasDecl(@TypeOf(p.storage), "drainForTeardown"))
                    try p.storage.drainForTeardown()
                else
                    try p.storage.drain();
            }
            if (h.core_ready) {
                h.core.deinit();
                h.core_ready = false;
            }
            if (h.config_ready) {
                h.config.deinit(h.a);
                h.config_ready = false;
            }
            if (h.wrap_ready) {
                h.wrap.deinit();
                h.wrap_ready = false;
            }
            if (h.store_ready) {
                h.store.deinit();
                h.store_ready = false;
            }
            if (h.p) |p| try p.storage.drain();
            if (h.mtp) |m| {
                m.deinitDrained();
                h.mtp = null;
            }
            if (has_ds) if (h.dspark) |d| {
                d.deinitDrained();
                h.dspark = null;
            };
            if (has_draft) if (h.dflash) |d| {
                d.deinit();
                h.dflash = null;
            };
            if (h.bound) |*b| {
                b.deinit(h.io);
                h.bound = null;
            }
            if (comptime has_vision) if (h.vis) |v| {
                v.deinitDrained();
                h.vis = null;
            };
            if (h.adapter_ready) {
                h.hooks.reclaimDrained();
                @import("native_host_paged.zig").detach(h);
                h.adapter.deinitDrained();
                h.adapter_ready = false;
            }
            if (h.drawer_ready) {
                h.d.deinitDrained();
                h.drawer_ready = false;
            }
            if (h.e) |e| {
                if (e.pages) |pages| pages.pool.notify = null;
                try e.close();
                h.e = null;
            }
            if (h.p) |p| {
                try p.close();
                h.p = null;
            }
            const a = h.a;
            a.destroy(h);
        }
    };
}
