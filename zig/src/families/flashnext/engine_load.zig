//! Flash Next engine loading and resource construction.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const fz = @import("replay.zig");
const config = @import("config.zig");
const segments = @import("../../core/segments.zig");
const index_format = @import("../../core/checkpoint_index.zig");
const tp_settings = @import("../../core/tp_settings.zig");
const pack_io = @import("pack_io.zig");
const pack = @import("pack.zig");
const pack_cache = @import("pack_cache.zig");
const load_admission = @import("load_admission.zig");
const tfq3 = @import("tfq3.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const WIDE = fz.WIDE;
const LAYERS = fz.LAYERS;
const VOCAB = fz.VOCAB;
const PLE_TAIL = fz.PLE_TAIL;
const GROUPS = fz.GROUPS;
const MAXR = fz.MAXR;
const Buf = fz.Buf;
const Run = fz.Run;
const Model = fz.Model;
const Layer = fz.Layer;
const Prompt = fz.Prompt;
const GSelect = fz.GSelect;
const Select = fz.Select;
const hcOf = fz.hcOf;
const laneOf = fz.laneOf;
const i32Buf = fz.i32Buf;
const f32Buf = fz.f32Buf;
const jsonInt = fz.jsonInt;
const expert_projs = [_][]const u8{ "switch_mlp.gate_proj", "switch_mlp.up_proj", "shared_expert.gate_proj", "shared_expert.up_proj", "switch_mlp.down_proj", "shared_expert.down_proj" };
const PAIR_MIN = @import("engine.zig").PAIR_MIN;
const Engine = @import("engine.zig").Engine;
const load = Engine.load;
const rounds = Engine.rounds;
const deinit = Engine.deinit;

pub fn loadWith(gpa: Allocator, io: std.Io, model_dir: []const u8, dump_dir: ?[]const u8, speed_up: ?[]const u8) !*Engine {
    return loadConfigured(gpa, io, model_dir, dump_dir, speed_up, .{});
}

fn refuseTfq3SsdExperts(io: Io, model_dir: []const u8, ssd_experts: ?u64) !void {
    if (ssd_experts != null and (try tfq3.files.scan(io, model_dir, tfq3.files.max_layers)).any) {
        std.log.err("flash next: --ssd-experts is not supported with TFQ3 (.tffpw) routed-expert sidecars; use --ple-on-ssd to reduce RAM", .{});
        return error.Tfq3SsdExpertsUnsupported;
    }
}

pub fn loadConfigured(gpa: Allocator, io: std.Io, model_dir: []const u8, dump_dir: ?[]const u8, speed_up: ?[]const u8, window: fz.WindowSettings) !*Engine {
    try @import("env_validate.zig").startup();
    try @import("mtp_weights.zig").refuse("Metal", try @import("mtp_weights.zig").format());
    const admitted = try load_admission.checkAdmitted(gpa, io, model_dir);
    try load_admission.checkFsr(admitted, window);
    const paired = speed_up != null or platform.c.getenv("TF_FLASHNEXT_TP") != null;
    try fz.window_config.validateForShape(admitted.shape, window, paired);
    try refuseTfq3SsdExperts(io, model_dir, window.ssd_experts);
    var selected = window;
    try @import("readout_fused.zig").refuse("Metal", @import("readout_fused.zig").requested());
    try @import("fused_split.zig").refuse("Metal", try @import("fused_split.zig").on());
    const memory = @import("flashnext_memory");
    const weights = try memory.weightBytes(@import("core").checkpoint_host, gpa, io, model_dir);
    var inventory = try memory.weights_plan.read(@import("core").checkpoint_host.Checkpoint, @import("core").quant.mlx, gpa, io, model_dir);
    const source_inventory = inventory;
    var placement = try @import("fsr_layout.zig").ofForShape(admitted.shape, admitted.has_mtp, inventory, selected);
    inventory.raw = placement.raw;
    inventory.paged = @import("horizon.zig").savedBytes(admitted.shape, selected.capacity, selected.physical());
    const home = if (platform.c.getenv("HOME")) |v| std.mem.span(v) else "";
    const route = try @import("pack_route.zig").planFor(gpa, io, model_dir, dump_dir, home, admitted.has_mtp);
    defer route.deinit(gpa);
    var requested = try std.math.add(u64, try std.math.add(u64, selected.startup_extra, placement.extra), if (paired) fz.Tp2.startupBytes() else 0);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    errdefer device.deinit();
    const existing = device.allocated();
    var base_extra = try std.math.add(u64, requested, existing);
    var plain = try memory.budgetLiveForShape(admitted.shape, admitted.has_mtp, weights, selected.capacity, inventory, base_extra, existing, selected.sibling(paired));
    const ram = mtl.ResidencySet.totalRam();
    const limit_text: ?[]const u8 = if (platform.c.getenv("FLASHNEXT_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    const cache = @import("rotary_cache.zig");
    var pool_fitted = false;
    const limit = try memory.ceiling(ram, device.maxWorkingSet(), limit_text);
    if (plain.forPhase(route.needs_build) > limit and selected.ssd_experts != null and !paired) {
        const fitted = try @import("fsr_layout.zig").fitForShape(admitted.shape, admitted.has_mtp, source_inventory, selected, .{ .limit = limit, .existing = existing, .extra = selected.startup_extra, .needs_build = route.needs_build, .paired = paired, .rotary_growth = if (device.tensorUnits()) cache.growth else 0 });
        if (fitted.ssd_experts != selected.ssd_experts) {
            std.log.info("flash next: requested SSD expert maximum {d} bytes exceeds the load ceiling; using {d} bytes", .{ selected.ssd_experts.?, fitted.ssd_experts.? });
            selected = fitted;
            pool_fitted = true;
            placement = try @import("fsr_layout.zig").ofForShape(admitted.shape, admitted.has_mtp, source_inventory, selected);
            inventory.raw = placement.raw;
            requested = try std.math.add(u64, try std.math.add(u64, selected.startup_extra, placement.extra), if (paired) fz.Tp2.startupBytes() else 0);
            base_extra = try std.math.add(u64, requested, existing);
            plain = try memory.budgetLiveForShape(admitted.shape, admitted.has_mtp, weights, selected.capacity, inventory, base_extra, existing, selected.sibling(paired));
        }
    }
    const rotary_enabled = cache.fits(device.tensorUnits(), plain.steady, limit) and plain.forPhase(route.needs_build) <= limit;
    if (pool_fitted and device.tensorUnits() and !rotary_enabled) std.log.warn("flash next: minimum SSD pool leaves no rotary-cache room; learned states use the scalar rotary identity", .{});
    const extra = try std.math.add(u64, base_extra, if (rotary_enabled) cache.growth else 0);
    const startup = try memory.budgetLiveForShape(admitted.shape, admitted.has_mtp, weights, selected.capacity, inventory, extra, existing, selected.sibling(paired));
    const load_limit = memory.admitBudget(limit, startup, route.needs_build) catch |err| {
        if (err == error.FlashNextMemoryShortfall) {
            const need = startup.forPhase(route.needs_build);
            const gib: f64 = 1 << 30;
            std.log.err("flash next: startup plans {d:.2} GiB ({s} phase) for raw/packed and vision weights, applicable phase scratch, applicable prompt planes/selectors, KV/state, existing device allocations and requested sessions/cache and a {d} GiB runtime reserve; the RAM/GPU-bounded load ceiling {d:.2} GiB is short by {d:.2} GiB (GPU working set {d:.2} GiB); FLASHNEXT_LOAD_LIMIT_GB may raise the 70% policy within those bounds; {s}", .{ @as(f64, @floatFromInt(need)) / gib, if (route.needs_build and startup.building > startup.steady) @as([]const u8, "pack construction") else "load/warm-up", memory.margin >> 30, @as(f64, @floatFromInt(limit)) / gib, @as(f64, @floatFromInt(need - limit)) / gib, @as(f64, @floatFromInt(device.maxWorkingSet())) / gib, memory.options });
        }
        return err;
    };
    if (placement.pool) |p| std.log.info("flash next FSR plan: {d} expert slots, {d} stored bytes/slot, {d} pool bytes, {d} metadata bytes, {d} unused tail bytes; steady {d} bytes, ceiling {d}; uncached pread", .{ p.slots, p.stride, p.slabs, p.metadata + placement.extra, p.unused, startup.steady, load_limit });
    if (selected.ple_on_ssd) std.log.info("flash next FSR plan: PLE rows on SSD, bounded staging charge {d} bytes; uncached pread", .{placement.ple.?});
    // Pack construction has no engine buffers or numerical pipelines live beside its host work.
    const built_dir = if (route.needs_build) try pack_cache.ensure(gpa, io, model_dir, route.root.?, route.identity, PackBuilder{ .has_mtp = admitted.has_mtp }) else null;
    defer if (built_dir) |dir| gpa.free(dir);
    const pack_dir = route.dir orelse built_dir.?;
    const e = try gpa.create(Engine); // undefined memory: the literal below applies every declared default
    errdefer gpa.destroy(e);
    e.* = .{ .gpa = undefined, .arena_state = undefined, .r = undefined, .m = undefined, .pr = undefined, .pr2 = undefined, .g_cs = undefined, .g_so = undefined, .o_cs = undefined, .o_so = undefined, .cins = undefined, .ring = undefined, .hist = undefined, .wids = undefined, .draw_at = undefined, .rows_w = undefined, .mdims_w = undefined, .host = undefined, .gpu_slots = undefined, .tsel = undefined, .msel = undefined, .ssd_depth = .{} };
    e.gpa = gpa;
    e.copy = true;
    e.copy_min = 3;
    e.copy_long = 6;
    e.segments = selected.staggered();
    e.mark_taps = true;
    e.pair_min = tp_settings.pairMin(if (platform.c.getenv("FZ_PAIR_MIN")) |v| std.mem.span(v) else null, PAIR_MIN); // rank 1 takes rank 0's
    e.call_log = platform.c.getenv("FZ_CALL_LOG") != null;
    e.passed = null;
    e.snap_pool = .{ .load_limit = load_limit };
    e.handoff_ns = 0;
    e.peer_drops = .empty;
    e.peer_kept = .empty;
    e.peer_budget = 0;
    e.peer_held = 0;
    e.identity_hash = 0;
    e.tree = null;
    e.gate = null;
    e.arena_state = std.heap.ArenaAllocator.init(gpa);
    errdefer e.arena_state.deinit();
    const arena = e.arena_state.allocator();

    const r = try arena.create(Run);
    r.* = .{ .arena = arena, .device = device, .queue = try device.queue(), .window = selected, .load_limit = load_limit, .rotary_enabled = rotary_enabled, .shape = admitted.shape, .has_mtp = admitted.has_mtp };
    return @import("load_prefix.zig").build(*Engine, r, Construction{
        .e = e,
        .io = io,
        .model_dir = model_dir,
        .dump_dir = dump_dir,
        .speed_up = speed_up,
        .identity = route.identity,
        .pack_dir = pack_dir,
    }, finishLoad);
}

const Construction = struct { e: *Engine, io: Io, model_dir: []const u8, dump_dir: ?[]const u8, speed_up: ?[]const u8, identity: []const u8, pack_dir: []const u8 };

fn finishLoad(context: Construction, r: *Run) !*Engine {
    const e = context.e;
    const arena = r.arena;
    const device = r.device;
    const io = context.io;
    const model_dir = context.model_dir;
    const dump_dir = context.dump_dir;
    const speed_up = context.speed_up;
    const identity = context.identity;
    const pack_dir = context.pack_dir;
    r.fused_xsum = true;
    r.serial = true;
    r.xnew = true;
    r.dense = true;
    r.hc_up = true;
    r.event = try r.ownResource(try device.event());
    if (dump_dir) |d| try r.compile(d) else try r.compileChecked();
    r.sel = try Select.init(r, MAXR);
    if (r.tp == null and !std.mem.eql(u8, std.mem.span(platform.c.getenv("FZ_ATTN2") orelse @as([*:0]const u8, "on")), "off")) { // two heads a threadgroup, checked
        r.attn2 = try @import("attn2.zig").init(r, "q4_attn_parts#[24, 256]");
        if (r.has_mtp) r.attn2_mtp = try @import("attn2.zig").init(r, "mtp:q4_attn_parts#[24, 256]");
    }
    r.lane_new = platform.c.getenv("FZ_LANE") != null; // core lane and fz_gdn on the target (the recorded bits)
    if (platform.c.getenv("FZ_GDN")) |v| {
        r.gdn_pipe = try fz.gdn_step.compile(r, false);
        if (v[0] == '2') r.gdn_kept = try fz.gdn_step.compile(r, true); // GPU-side rounds keep one state a layer
    }
    if (r.tp == null and try platform.environment.read(bool, "TF_FLASHNEXT_BATCH_GDN_WIDE", false)) {
        r.batch_gdn_wide = r.gdn_pipe orelse try fz.gdn_step.compile(r, false);
    }
    const index_file = try r.mapFile(try std.fmt.allocPrintSentinel(arena, "{s}/model.safetensors.index.json", .{model_dir}, 0));

    if (index_file.size > index_format.max_bytes) return error.BadIndex;
    const index = try std.json.parseFromSliceLeaky(std.json.Value, arena, index_file.bytes[0..index_file.size], .{ .allocate = .alloc_always });
    var files: std.StringHashMapUnmanaged(void) = .empty;
    var wit = (try index_format.weightMap(index)).iterator();
    while (wit.next()) |kv| try files.put(arena, kv.value_ptr.string, {});
    var fit = files.keyIterator();
    while (fit.next()) |name| try r.indexFile(try std.fmt.allocPrintSentinel(arena, "{s}/{s}", .{ model_dir, name.* }, 0));
    e.identity_hash = std.hash.Wyhash.hash(0x6964, identity);
    e.supplied_pack = if (dump_dir) |d| try arena.dupe(u8, d) else null; // the cold disk tier's advice names it
    const pack_path = try std.fmt.allocPrintSentinel(arena, "{s}/pack.safetensors", .{pack_dir}, 0);
    {
        const pack_file = try mtl.MappedFile.open(pack_path);
        errdefer pack_file.deinit();
        try pack_io.checkSourceMapped(arena, io, pack_file.bytes[0..pack_file.size], identity, pack_path, model_dir);
        pack_file.deinit();
    }
    try r.indexFile(pack_path);
    // the reference values: the dump's ref.json, or derived from the checkpoint's config (config.pleRef)
    var ple_values: config.PleRef = undefined;
    var attention_scale: f64 = undefined;
    var cfg = try config.Config.read(arena, io, model_dir); // read once: the reference values and the widths
    const index_mod = @import("index.zig");
    const weight_map = index.object.get("weight_map").?.object;
    r.text_root = try index_mod.textRoot(weight_map);
    r.ngram = index_mod.ngramSpelling(weight_map);
    r.ngram_layout = try index_mod.ngramLayout(weight_map, &cfg);
    const ngram_count = try index_mod.ngramTableCount(&cfg, r.ngram_layout);
    if (r.window.paged()) |h| r.horizon = try @import("horizon.zig").Home.open(e.gpa, io, h.dir);
    if (r.window.ssd_experts != null or r.window.ple_on_ssd or r.window.fsr_trace != null or r.horizon != null) {
        var widths = try @import("widths.zig").Widths.init(arena, &cfg);
        defer widths.deinit();
        const direct = try @import("engine_widths.zig").readFor(&cfg, &widths, r.text_root, r.ngram, ngram_count, null, false, r.has_mtp);
        r.fsr = try @import("fsr_runtime.zig").Runtime.init(r, io, index_mod.mtpRoot(weight_map), direct.ple, e.identity_hash);
    }
    if (dump_dir) |d| {
        const ref_file = try r.mapFile(try std.fmt.allocPrintSentinel(arena, "{s}/ref.json", .{d}, 0));

        const ref = try std.json.parseFromSliceLeaky(std.json.Value, arena, ref_file.bytes[0..ref_file.size], .{});
        const ple_ref = ref.object.get("ple").?.object;
        ple_values = .{
            .eos = jsonInt(ple_ref.get("eos").?),
            .multipliers = .{
                jsonInt(ple_ref.get("multipliers").?.array.items[0]),
                jsonInt(ple_ref.get("multipliers").?.array.items[1]),
                jsonInt(ple_ref.get("multipliers").?.array.items[2]),
            },
            .sizes = undefined,
            .offsets = undefined,
        };
        for (0..16) |k| {
            ple_values.sizes[k] = jsonInt(ple_ref.get("sizes").?.array.items[k]);
            ple_values.offsets[k] = jsonInt(ple_ref.get("offsets").?.array.items[k]);
        }
        attention_scale = ref.object.get("attention_scale").?.float;
    } else {
        ple_values = try config.pleRef(&cfg);
        attention_scale = 1.0 / std.math.sqrt(@as(f64, @floatFromInt(cfg.head_dim)));
    }
    const s = r.shape;
    const d = s.hidden;
    const wide = s.wide();
    const vocab = s.vocab;
    const m = try arena.create(Model);
    m.* = .{ .r = r, .cap = r.window.physical(), .has_mtp = r.has_mtp, .layers = undefined, .mix = undefined, .head = undefined, .embed = undefined, .ple = undefined, .t = undefined };
    r.sb_index = try platform.environment.read(bool, "TF_FLASHNEXT_SCALE_INDEX", true) and r.fsr == null;
    // a stray pw_v3_tables.bin beside a checkpoint with no TFQ3 shards is neither mapped nor read
    r.tfq3_tables = if (tfq3.files.hasRecords(io, model_dir, s.layers)) try tfq3.loadV3Tables(arena, device, &r.held, &r.tfq3_maps, &r.loaded, model_dir) else null;
    var any_tfq3 = false;
    for (0..s.layers) |i| {
        const linear = s.isLinearLayer(i);
        var L: Layer = .{ .ahc = try hcOf(r, "L{d}.ahc", .{i}), .mhc = try hcOf(r, "L{d}.mhc", .{i}), .linear = linear, .proj = undefined, .out = undefined, .router = try r.loadf("L{d}.moe.router", .{i}), .ex = undefined };
        if (linear) {
            L.proj = try laneOf(r, "L{d}.gdn.in", .{i});
            L.out = try laneOf(r, "L{d}.gdn.out", .{i});
            L.conv = try r.loadf("L{d}.gdn.conv", .{i});
            L.alog = try r.loadf("L{d}.gdn.alog", .{i});
            L.dt = try r.loadf("L{d}.gdn.dt", .{i});
            L.norm = try r.loadf("L{d}.gdn.norm", .{i}); // its state views (L.cs, L.so) come from rounds()
        } else {
            L.proj = try laneOf(r, "L{d}.att.proj", .{i});
            L.out = try laneOf(r, "L{d}.att.o", .{i});
            L.qn = try r.loadf("L{d}.att.qn", .{i});
            L.kn = try r.loadf("L{d}.att.kn", .{i});
            L.iqn = try r.loadf("L{d}.att.iqn", .{i});
            L.keys = .{ .b = try r.buffer(s.kv_heads * r.window.physical() * s.head_dim * 2) };
            L.vals = .{ .b = try r.buffer(s.kv_heads * r.window.physical() * s.head_dim * 2) };
            L.raw = .{ .b = try r.buffer(r.window.capacity * s.index_kv_heads * s.index_dim * 2) };
            L.pool = try r.loadf("L{d}.att.pool", .{i});
            L.pooled = .{ .b = try r.buffer(r.window.capacity / 4 * s.index_kv_heads * s.index_dim * 2) };
        }
        if (tfq3.files.hasLayer(io, model_dir, i)) {
            L.tfq3 = try tfq3.loadLayer(arena, device, &r.held, &r.tfq3_maps, &r.loaded, model_dir, i, r.tfq3_tables);
            any_tfq3 = true;
        }
        for (expert_projs, 0..) |proj, j| {
            const is_routed = j == 0 or j == 1 or j == 4;
            for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |suffix, k| {
                L.ex[j * 3 + k] = if (L.tfq3 != null and is_routed)
                    .{ .b = .{ .id = undefined } }
                else if (try @import("fsr_storage.zig").expert(r, j, k)) |buffer|
                    buffer
                else
                    try r.loadf("{s}model.layers.{d}.mlp.{s}.{s}", .{ r.text_root, i, proj, suffix });
            }
        }
        if (r.xpack and L.tfq3 == null) try r.repack(&L.ex);
        m.layers[i] = L;
    }
    m.mix = try hcOf(r, "mix", .{});
    m.head = try laneOf(r, "head", .{});
    m.embed = .{ try r.loadf("{s}model.embed_tokens.weight", .{r.text_root}), try r.loadf("{s}model.embed_tokens.scales", .{r.text_root}), try r.loadf("{s}model.embed_tokens.biases", .{r.text_root}) };
    m.ple = .{
        .kv = try laneOf(r, "ple.kv", .{}),
        .ks = try r.load("ple.ks"),
        .qs = try r.load("ple.qs"),
        .cs = try r.load("ple.cs"),
        .conv = try r.load("ple.conv"),
        .starts = try r.load("ple.starts"),
        .tables = undefined,
        .cin = .{ .b = try r.buffer((PLE_TAIL + MAXR) * wide * 2) },
        .hist = undefined,
        .eos = ple_values.eos,
        .mult = undefined,
        .sizes = undefined,
        .offsets = undefined,
    };
    for (0..3) |k| m.ple.mult[k] = ple_values.multipliers[k];
    for (0..16) |k| {
        m.ple.sizes[k] = ple_values.sizes[k];
        m.ple.offsets[k] = ple_values.offsets[k];
    }
    const per_group = (ngram_count + GROUPS - 1) / GROUPS;
    for (0..GROUPS) |g| {
        if (r.fsr != null and r.fsr.?.ple != null) {
            for (0..3) |k| m.ple.tables[3 * g + k] = r.fsr.?.ple.?.buffers[k];
        } else {
            const first = g * per_group;
            if (first >= ngram_count) return error.InvalidFlashNgram;
            const count = @min(per_group, ngram_count - first);
            m.ple.tables[3 * g + 0] = try r.group(first, count, "weight");
            m.ple.tables[3 * g + 1] = try r.group(first, count, "scales");
            m.ple.tables[3 * g + 2] = try r.group(first, count, "biases");
        }
    }
    m.ple.scale = try fz.ple_scale.of(r, weight_map);
    const B = struct {
        fn of(rr: *Run, n: usize) !Buf {
            return .{ .b = try rr.buffer(n) };
        }
    };
    m.t = .{
        .h = .{ try B.of(r, MAXR * wide * 2), try B.of(r, MAXR * wide * 2) },
        .ssp = try B.of(r, MAXR * s.sspTiles() * s.hc_count * 4),
        .part = try B.of(r, (wide / 1024) * MAXR * s.hcDownWidth() * 4),
        .mixed = try B.of(r, MAXR * d * 2),
        .inj_a = try B.of(r, MAXR * s.hc_count * 2),
        .inj_m = try B.of(r, MAXR * s.hc_count * 2),
        .xs = try B.of(r, 192 * 16 * 4),
        .p = try B.of(r, MAXR * @max(s.gdnProjWidth(), s.attnProjWidth()) * 2),
        .gout = try B.of(r, MAXR * s.valueWidth() * 2),
        .branch = try B.of(r, MAXR * d * 2),
        .lg = try B.of(r, MAXR * s.routerRows() * 4),
        .act = try B.of(r, MAXR * s.expertSlots() * s.expert_width * 2),
        .pick = try B.of(r, MAXR * s.topk * 4),
        .wts = try B.of(r, MAXR * s.topk * 4),
        .ydown = try B.of(r, MAXR * s.expertSlots() * d * 2),
        .q = try B.of(r, MAXR * s.heads * s.head_dim * 2),
        .kout = try B.of(r, MAXR * s.kv_heads * s.head_dim * 2),
        .iq = try B.of(r, MAXR * s.index_heads * s.index_dim * 2),
        .po = try B.of(r, MAXR * s.heads * 16 * s.head_dim * 4),
        .pm = try B.of(r, MAXR * s.heads * 16 * 2 * 4),
        .aout = try B.of(r, MAXR * s.attnWidth() * 2),
        .emb = try B.of(r, MAXR * d * 2),
        .kvp = try B.of(r, MAXR * s.pleKvpWidth() * 2),
        .gated = try B.of(r, MAXR * wide * 2),
        .hout = try B.of(r, MAXR * wide * 2),
        .logits = try B.of(r, MAXR * vocab * 2),
        .picks = try B.of(r, MAXR * 4),
        .rows = try i32Buf(r, &.{1}),
        .mdims = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
        .eps = try r.load("eps"),
        .ids8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .pos8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .nk8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .zero8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .ids81 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .scale = try f32Buf(r, @floatCast(attention_scale)),
        .log2base = try fz.ropeBuf(r, 23.253496170043945, r.window.factor),
        .ple_ids = try i32Buf(r, &(@as([16 * MAXR]i32, @splat(0)))),
        .ple_meta = try B.of(r, 39 * 8),
        .kvmeta = try i32Buf(r, &.{ 0, @intCast(m.cap), 1 }),
        .vocab = try i32Buf(r, &.{@intCast(vocab)}),
    };
    if (m.has_mtp) {
        const ids_all = try fz.draftCount((try r.entry("mtp.draft_ids")).len);
        const keep = if (platform.c.getenv("FZ_DRAFT_N")) |v| try std.fmt.parseInt(usize, std.mem.span(v), 10) else ids_all; // dev
        const ids_n = @max(64, @min(ids_all, keep) / 64 * 64); // FZ_DRAFT_N: the head scores the first ids only
        const ids = try r.load("mtp.draft_ids");
        const mtp_root = @import("index.zig").mtpRoot(index.object.get("weight_map").?.object);
        var mtp_tfq3: ?tfq3.Layer = null;
        if (tfq3.files.hasMtp(io, model_dir)) {
            mtp_tfq3 = try tfq3.loadMtp(arena, device, &r.held, &r.tfq3_maps, &r.loaded, model_dir, r.tfq3_tables);
            any_tfq3 = true;
        }
        var ex: [18]Buf = undefined;
        for (expert_projs, 0..) |proj, j| {
            const is_routed = j == 0 or j == 1 or j == 4;
            for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |suffix, k| {
                ex[j * 3 + k] = if (mtp_tfq3 != null and is_routed)
                    .{ .b = .{ .id = undefined } }
                else if (try @import("fsr_storage.zig").expert(r, j, k)) |buffer|
                    buffer
                else
                    try r.loadf("{s}.layers.0.mlp.{s}.{s}", .{ mtp_root, proj, suffix });
            }
        }
        if (r.xpack and mtp_tfq3 == null) try r.repack(&ex);
        m.mtp = .{
            .ahc = try hcOf(r, "mtp.ahc", .{}),
            .mhc = try hcOf(r, "mtp.mhc", .{}),
            .mix = try hcOf(r, "mtp.mix", .{}),
            .proj = try laneOf(r, "mtp.att.proj", .{}),
            .out = try laneOf(r, "mtp.att.o", .{}),
            .fce = try laneOf(r, "mtp.fce", .{}),
            .fch = try laneOf(r, "mtp.fch", .{}),
            .draft = try laneOf(r, "mtp.draft", .{}),
            .qn = try r.load("mtp.att.qn"),
            .kn = try r.load("mtp.att.kn"),
            .iqn = try r.load("mtp.att.iqn"),
            .enorm = try r.load("mtp.enorm.scale"),
            .hnorm = try r.load("mtp.hnorm.scale"),
            .router = try r.load("mtp.moe.router"),
            .ids = ids,
            .ids_n = ids_n,
            .ex = ex,
            .tfq3 = mtp_tfq3,
            .keys = .{ .b = try r.buffer(s.kv_heads * r.window.capacity * s.head_dim * 2) },
            .vals = .{ .b = try r.buffer(s.kv_heads * r.window.capacity * s.head_dim * 2) },
            .raw = .{ .b = try r.buffer(r.window.capacity * s.index_kv_heads * s.index_dim * 2) },
            .pool = try r.load("mtp.att.pool"),
            .pooled = .{ .b = try r.buffer(r.window.capacity / 4 * s.index_kv_heads * s.index_dim * 2) },
            .h = .{ try B.of(r, MAXR * wide * 2), try B.of(r, MAXR * wide * 2) },
            .emb = try B.of(r, MAXR * d * 2),
            .en = try B.of(r, MAXR * d * 2),
            .e = try B.of(r, MAXR * d * 2),
            .hn = try B.of(r, MAXR * wide * 2),
            .hs = try B.of(r, MAXR * wide * 2),
            .logits = try B.of(r, ids_n * 2),
            .pick = try B.of(r, 16),
            .md1 = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
            .n_ids = undefined,
            .slots = undefined,
        };
        for (&m.mtp.slots) |*sl| sl.* = .{
            .rows = try i32Buf(r, &.{1}),
            .md = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
            .md4 = try i32Buf(r, &.{ 4, 16, 0, 0, 0, 0, 0, 0 }),
            .ids8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
            .pos8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
            .nk8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
            .kvmeta = try i32Buf(r, &.{ 0, @intCast(r.window.capacity), 1 }),
            .n_add = try i32Buf(r, &.{0}),
        };
        m.mtp.n_ids = try i32Buf(r, &.{@intCast(m.mtp.ids_n)});
    } else {
        m.mtp = undefined;
        m.mtp.ids_n = 0;
        m.mtp.xw = null;
        m.mtp.tfq3 = null;
        m.mtp.pos = 0;
        m.mtp.drafted = 0;
        m.mtp.pooled_n = 0;
        m.mtp.gsel = null;
    }
    try r.shapes.put(arena, "Kc_shape", (try i32Buf(r, &.{ 1, @intCast(s.kv_heads), @intCast(m.cap), @intCast(s.head_dim) })).b);
    try r.shapes.put(arena, "IDS_shape", (try i32Buf(r, &.{ MAXR, 1 })).b);

    e.r = r;
    e.m = m;
    if (any_tfq3) {
        const tp = try arena.create(tfq3.Pipes);
        tp.* = try tfq3.Pipes.init(arena, device, &r.held);
        r.tfq3 = tp;
    }
    if (r.sb_index) { // before the prompt kernels compile: they read the routed experts through the index too
        var widths = try @import("widths.zig").Widths.init(arena, &cfg);
        defer widths.deinit();
        var tfq3_l: [LAYERS]bool = @splat(false);
        for (m.activeLayers(), 0..) |*L, i| tfq3_l[i] = L.tfq3 != null;
        const ws = try @import("engine_widths.zig").readFor(&cfg, &widths, r.text_root, r.ngram, ngram_count, tfq3_l[0..s.layers], m.has_mtp and m.mtp.tfq3 != null, m.has_mtp);
        var sets: [LAYERS + 1]@import("scale_index.zig").Set = undefined;
        for (m.activeLayers(), 0..) |*L, i| sets[i] = .{ .ex = &L.ex, .xw = ws.layers[i], .tfq3 = L.tfq3 != null };
        var n_sets = s.layers;
        if (m.has_mtp) {
            sets[n_sets] = .{ .ex = &m.mtp.ex, .xw = ws.mtp, .tfq3 = m.mtp.tfq3 != null };
            n_sets += 1;
        }
        try @import("scale_index.zig").build(r, sets[0..n_sets]);
    }
    e.pr = try arena.create(Prompt);
    e.pr.* = try Prompt.init(r, pack_dir, r.xnew_header);
    const uniform = try @import("engine_widths.zig").apply(arena, &cfg, index.object.get("weight_map").?.object, e.pr, m);
    // The shared expert's Neural Engine share: opt-in columns, no repacked weights, no tensor-parallel pair.
    const ane_policy = @import("ane_policy.zig");
    const ane_columns = try ane_policy.columns((platform.environment.Process{}).get("TF_ANE_COLUMNS"), r.shape.shared_width);
    // The pair opens below: admission reads the requested peer, since r.tp is still null here.
    const tp_path: ?[]const u8 = speed_up orelse if (platform.c.getenv("TF_FLASHNEXT_TP")) |p| std.mem.span(p) else null;
    if (ane_policy.shouldLoad(ane_columns, r.xpack, tp_path != null, mtl.ane.available())) {
        m.ane = blk: {
            const share = @import("ane_share.zig").init(arena, device, r.queue, m, ane_columns) catch |err| {
                std.log.warn("flashnext: the Neural Engine's shared-expert share did not load ({s}); prompts run on the GPU alone", .{@errorName(err)});
                break :blk null;
            };
            e.pr.enableAne() catch |err| {
                share.deinit();
                std.log.warn("flashnext: the Neural Engine's shared-expert merge kernels did not compile ({s}); prompts run on the GPU alone", .{@errorName(err)});
                break :blk null;
            };
            break :blk share;
        };
    }
    errdefer if (m.ane) |sh| sh.deinit(); // the engine owns the share only once construction returns
    const ane_loaded: u32 = if (m.ane) |sh| sh.columns else 0;
    std.log.info("flashnext: Neural Engine shared-expert share requested_columns={d} loaded_columns={d} loaded={any} exact_output_qualified={any}", .{ ane_columns, ane_loaded, m.ane != null, ane_policy.exact_output_qualified });
    const ew = m.embed_w orelse [2]usize{ 6, 32 }; // the embedding's bits and group: its kernel reads row id of each
    for ([_][]const u8{ "weight", "scales", "biases" }, [_]usize{ d * ew[0] / 8, d / ew[1] * 2, d / ew[1] * 2 }) |part, row| {
        const name = try index_mod.embedName(arena, r.text_root, part); // the shape's rows, under the load's own names
        if ((try r.entry(name)).len < VOCAB * row) return error.InvalidAffineShape; // fewer than VOCAB rows
    }
    e.pr2 = e.pr;
    if (r.window.sibling(tp_path != null)) {
        e.pr2 = try arena.create(Prompt);
        e.pr2.* = try e.pr.sibling();
    }
    try e.rounds();
    e.tsel = try GSelect.init(r, 0);
    if (m.has_mtp) e.msel = try GSelect.init(r, 0);
    // speed-up mode: TP=2 with the peer the settings name (tp.zig); both ranks then run the same replies in...
    if (tp_path != null and !uniform) return error.SpeedUpNeeds6Bit32; // TP splits the 6/32 kernels only
    if (tp_path) |path| {
        if (r.fsr != null and try platform.environment.read(bool, "TF_TP_HOST_SYNC", false)) return error.TpSyncFsrUnsupported;
        r.tp = try fz.Tp2.init(arena, io, r.device, path);
    }
    if (r.tp) |t| try r.held.appendSlice(arena, &.{ t.wbuf, t.one, t.pick_tmp }); // every pair round uses them
    if (r.tp == null) try fz.rows_load.attach(
        e.pr,
        m,
        @import("index.zig").mtpRoot(index.object.get("weight_map").?.object),
    );
    // windows from this many rows run their experts grouped by expert (gx.zig): the row kernels' bits, 4/32 only
    const grouped_rows = try platform.environment.read(usize, "TF_FLASHNEXT_GROUPED_ROWS", 5);
    var grouped = false;
    for (m.activeLayers()) |*L| grouped = grouped or (L.tfq3 == null and L.xw != null and @import("gx.zig").applies(L.xw.?));
    if (grouped and grouped_rows != 0 and r.tp == null and r.fsr == null and !r.device.tensorUnits()) {
        const gateup_mb2 = try platform.environment.read(bool, "TF_FN_GX_GATEUP_MB2", false);
        r.gx = try @import("gx.zig").init(r, grouped_rows, gateup_mb2);
        std.log.info("flash next: grouped experts from {d} rows{s}", .{ r.gx.?.min_rows, if (gateup_mb2) ", gate/up MB=2" else "" });
    }
    r.gx_shared = try @import("gx_shared.zig").on("metal", r.device.generation());
    if (r.sb_index) std.log.info("flash next: {d} expert tensors' scales and biases indexed, at most {d} pairs each", .{ r.sbix.count(), r.sb_pairs });
    if (platform.c.getenv("FZ_SKIP")) |v| r.skip = try std.fmt.parseInt(u32, std.mem.span(v), 10); // dev: knock-outs by Run.class bit
    // GPU-gated lanes at this probability product: 0.4 without tensor units (FZ_GATE=tau sets it, FZ_GATE=off none)
    const gate_tau: ?[]const u8 = if (platform.c.getenv("FZ_GATE")) |v| std.mem.span(v) else if (!r.device.tensorUnits()) "0.4" else null;
    if (r.tp == null and m.has_mtp) if (gate_tau) |v| if (!std.mem.eql(u8, v, "off")) {
        const tau = try std.fmt.parseFloat(f32, v);
        const width = if (platform.c.getenv("FZ_GATE_ROWS")) |w| try std.fmt.parseInt(usize, std.mem.span(w), 10) else @import("gate.zig").WMAX; // dev
        e.gate = try @import("gate.zig").init(r, tau, m.mtp.ids_n, width);
        std.log.info("flash next: gated lanes, up to {d} rows while the drafts' probability stays >= {d}", .{ width, tau });
    };
    // dev: a,b (the branch from FZ_FEED) or a,k,sib (head siblings)
    if (r.tp == null and m.has_mtp) if (platform.c.getenv("FZ_TREE")) |v| {
        var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
        const a = try std.fmt.parseInt(usize, it.next() orelse "0", 10);
        const b = try std.fmt.parseInt(usize, it.next() orelse "0", 10);
        const sib: usize = if (it.next()) |w| (if (std.mem.eql(u8, w, "sib")) b else return error.TreeShape) else 0;
        const feed: ?[]const u8 = if (platform.c.getenv("FZ_FEED")) |f| blk: {
            const file = try r.mapFile(std.mem.span(f));
            break :blk file.bytes[0..file.size];
        } else null;
        e.tree = try @import("tree.zig").init(r, a, if (sib > 0) a * sib else b, feed, sib);
        if (sib > 0) std.log.info("flash next: tree rounds, a head chain of {d} and {d} head siblings a depth", .{ a, sib }) else std.log.info("flash next: tree rounds, a head chain of {d} and a branch of {d}", .{ a, b });
    };
    if (r.fsr) |fsr| {
        @import("checkpoint_cache.zig").finish(r.files.items, fsr.source.files);
    } else @import("checkpoint_cache.zig").finish(r.files.items, &.{});
    return e;
}

pub const PackBuilder = struct {
    has_mtp: bool = true,
    pub fn build(_: PackBuilder, gpa: Allocator, io: Io, model_dir: []const u8, out_dir: []const u8, vocab_path: []const u8) !void {
        _ = try pack.build(gpa, io, model_dir, out_dir, vocab_path);
    }
};
