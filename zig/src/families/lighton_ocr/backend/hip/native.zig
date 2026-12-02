//! LightOnOCR-3-1B native HIP admission, lossless weight preparation, shared lane adapter and owned prompt cache.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const lanes = @import("lanes");
const api = @import("engine_api");
const serve = @import("hip_serve");
const cfg = @import("../../config.zig");
const image = @import("../../image.zig");
const weights = @import("../../weights.zig");
const text = @import("text.zig");
const tower = @import("tower.zig");
const vision = @import("vision.zig");
const backend = @import("backend.zig");
const snapshot = @import("snapshot.zig");
const embedding = @import("embedding.zig");
const Allocator = std.mem.Allocator;

pub const model_type = "mistral3";
pub const also_model_types: []const []const u8 = &.{"lighton_ocr"};
pub const formats: []const []const u8 = &.{"bf16"};
pub const default_context: i64 = 8192;
/// The 1B template has no thinking switch and its replies carry no reasoning block: all text is answer content.
pub const reasoning = false;
pub const prefill_step: u32 = backend.prompt_rows;
pub const slide_refusal = "--slide: LightOnOCR does not learn on HIP";
pub const confidence_refusal = "--mtp-confidence: LightOnOCR has no MTP head; it verifies copies from the shared lane core";
pub const supports_embedding_residency = true;
pub const Vision = backend.Vision;
pub const Options = serve.Options;

/// One rank only: refused before a group forms (hip_families.refused).
pub fn refusal(o: api.Open) ?[]const u8 {
    return if (o.tp != 1) "LightOnOCR on HIP currently needs --tp 1" else null;
}

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    /// Its image tower under --vision and its prompt cache when the budget and the slots allow one.
    offer: serve.Offer,

    /// Development tools capture this exact native loader and graph, without a second weight or runtime path.
    pub fn capture(l: *const Loaded) !Capture {
        const own: *Owned = @ptrCast(@alignCast(l.ctx));
        return .{ .tower = if (own.tower) |*v| v else return error.VisionDisabled, .text = &own.text, .s = own.s, .c = own.layout.c, .r = &own.r };
    }
};

pub const Capture = struct { tower: *tower.Tower, text: *text.Text, s: hip.Stream, c: cfg.Config, r: *const hip.Runtime };

const Owned = struct {
    gpa: Allocator,
    r: hip.Runtime,
    ctx: hip.Context,
    s: hip.Stream,
    shared: hip.Launcher,
    layout: weights.Layout,
    device_weights: hip.DeviceBuffer,
    host_embedding: ?hip.HostBuffer = null,
    text: text.Text,
    tower: ?tower.Tower = null,
    vision: ?Vision = null,
    lanes: backend.Hip,
    cache: ?*api.prompt_cache.Store = null,
    startup: []u8,
};

pub const Plan = embedding.Plan;

/// The measured pool and full proposed allocation, retained even when admission refuses before allocation.
const Admission = struct {
    device: c_int,
    pool: hip.admission.Pool,
    held: u64,
    room: usize,
    plan: Plan,
    device_plan: ?Plan = null,
    host_admission: ?embedding.HostAdmission = null,
    host_failure: ?[]const u8 = null,
    mapped_embedding: usize = 0,
    window: usize,
    streams: usize,
    fixed: bool,

    pub fn format(d: Admission, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("HIP device {d} admission: free={d} total={d} reserve={d} limit={?d} held={d} room={d} bytes; " ++
            "weights={d} scratch={d} per_stream={d} minimum={d} requested={d} bytes; " ++
            "mapped_embedding={d} bytes; ", .{
            d.device,            d.pool.free,        d.pool.total,        d.pool.reserve,                               d.pool.limit,                                                  d.held,             d.room,
            d.plan.weight_bytes, d.plan.fixed_bytes, d.plan.stream_bytes, d.plan.total(1) catch std.math.maxInt(usize), d.plan.total(@max(d.streams, 1)) catch std.math.maxInt(usize), d.mapped_embedding,
        });
        if (d.device_plan) |plan| try w.print("device_resident_minimum={d} bytes; ", .{plan.total(1) catch std.math.maxInt(usize)});
        if (d.host_failure) |failure| try w.print("host_candidate_failure={s}; ", .{failure});
        if (d.host_admission) |host| {
            if (host.host_info_available) {
                try w.print("host_available={d} bytes host_pinned_held={d} bytes host_reserve={d} bytes host_additional_room={d} bytes host_required_peak={d} bytes host_allowed={}; ", .{
                    host.host_available, host.held_pages, host.host_reserve, host.additional_room, host.required_peak, host.allowed,
                });
            } else {
                try w.print("host_available=unknown host_pinned_held={d} bytes host_reserve=unknown host_additional_room=unknown host_required_peak={d} bytes host_allowed={}; ", .{
                    host.held_pages, host.required_peak, host.allowed,
                });
            }
        } else try w.writeAll("host_admission=not-calculated; ");
        try w.print("window={d} physical={d} streams={d} fixed={} unified={}", .{ d.window, d.plan.capacity, d.streams, d.fixed, d.pool.unified });
    }
};

fn refuse(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

/// The host supplies its common HIP options; an image offer is present only when --vision was requested.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    if (dev.caps.act != .bf16) return refuse(a, problem, "LightOnOCR keeps BF16 activations and needs a HIP GPU with native BF16 support", .{});
    var admission: ?Admission = null;
    return load(gpa, io, dev, dir, o, &admission) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (admission) |d| return refuse(a, problem, "cannot load native HIP LightOnOCR ({s}): {s}; {f}", .{
            @errorName(err), explain(err), d,
        });
        return refuse(a, problem, "cannot load native HIP LightOnOCR ({s}): {s}", .{ @errorName(err), explain(err) });
    };
}

fn load(gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: anytype, admission: *?Admission) !Loaded {
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.cache = null;
    own.tower = null;
    own.vision = null;
    own.host_embedding = null;
    const c = try cfg.Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    own.layout = try weights.Layout.init(gpa, &ck, c);
    errdefer own.layout.deinit();
    const limits: ?vision.Limits = if (@hasField(@TypeOf(o), "vision")) if (o.vision) |v| .{ .image_tokens = @intCast(@min(v.image_tokens, o.window)), .max_images = v.max_images, .image_share = v.image_share } else null else null;
    if (limits != null) try image.readProcessor(gpa, io, dir, c);
    const plan = try embedding.Plan.init(c, own.layout.bytes, o.window, limits);
    const cache_budget = try cacheBytes(o.cache_gib, dev.policy.slots);
    own.r = try hip.Runtime.open();
    errdefer own.r.close();
    own.ctx = try hip.Context.init(&own.r, dev.index);
    errdefer own.ctx.deinit();
    errdefer if (own.host_embedding) |*host| host.freeOrExit();
    _ = try hip.Device.kernelCaps(&own.r, dev.index);
    const pool = try hip.admission.budget(gpa, io, own.ctx);
    const held = hip.usage(false).device;
    const room: usize = @intCast(pool.room(held));
    const integrated = (own.ctx.attribute(.integrated) catch 1) != 0;
    const supports_host_embedding = !integrated and !pool.unified;
    const pinned_context = .{ .device = dev.index, .pool = pool, .held = held, .room = room };
    const residency = o.embedding_residency;
    var placement = try embedding.choose(plan, room, o.streams, o.fixed, residency, supports_host_embedding);
    placement.fit(room, o.streams, o.fixed) catch |err| {
        if (placement.host) placement.host_failure = @errorName(err);
        admission.* = makeAdmission(pinned_context, placement, o);
        return err;
    };
    if (placement.host) {
        const held_host = hip.usage(false).host;
        const memory = hip.admission.hostAdmissionInfo(gpa, io);
        const host_plan: embedding.HostPlan = .{
            .embedding = placement.mapped_embedding,
            .upload_staging = 4 << 20,
            .serving_metadata = text.hostBytes(),
            .sampling = try serve.draw.Drawer.hostBytes(backend.round_rows, @intCast(c.vocab)),
            .prompt_cache = cache_budget,
        };
        const host = embedding.admitHost(memory, held_host, host_plan);
        placement.host_admission = host;
        if (!host.allowed) {
            placement.host_failure = "pinned-host estimate";
            admission.* = makeAdmission(pinned_context, placement, o);
            if (residency != .auto) {
                return error.HostEmbeddingPinnedMemoryLimit;
            }
            return error.AutoResidencyUnavailable;
        }
    }
    if (placement.host) {
        if (hip.HostBuffer.allocMapped(&own.r, placement.mapped_embedding)) |host| {
            own.host_embedding = host;
            if (host.device()) |address| {
                placement.mapped_address = address;
                const embedding_entry = try own.layout.compactEmbedding();
                try widenEmbedding(host, embedding_entry);
            } else |err| {
                placement.host_failure = @errorName(err);
                if (residency != .auto) {
                    admission.* = makeAdmission(pinned_context, placement, o);
                    return error.HostEmbeddingMappingFailed;
                }
                if (own.host_embedding) |*mapped| mapped.freeOrExit();
                own.host_embedding = null;
                admission.* = makeAdmission(pinned_context, placement, o);
                return error.AutoResidencyUnavailable;
            }
        } else |err| {
            placement.host_failure = @errorName(err);
            if (residency != .auto) {
                admission.* = makeAdmission(pinned_context, placement, o);
                return error.HostEmbeddingMappingFailed;
            }
            admission.* = makeAdmission(pinned_context, placement, o);
            return error.AutoResidencyUnavailable;
        }
    }
    admission.* = makeAdmission(pinned_context, placement, o);
    std.debug.print("[tensorfold] {f}\n", .{admission.*.?});
    own.s = try hip.Stream.init(&own.r);
    errdefer own.s.deinit();
    own.shared = try hip.Launcher.load(&own.r, dev.policy.choices(), hip.kernels.images);
    errdefer own.shared.unload();
    own.device_weights = try hip.DeviceBuffer.alloc(&own.r, placement.plan.weight_bytes);
    errdefer own.device_weights.free();
    try uploadWeights(&own.r, own.s, own.device_weights, own.layout.entries.items);
    own.layout.entries.deinit(gpa);
    own.layout.entries = .empty;
    const embedding_address = placement.mapped_address orelse try weightAddress(own.device_weights.base(), own.layout.embedding);
    own.text = try text.Text.init(gpa, &own.r, own.s, &own.layout, own.device_weights.base(), embedding_address, placement.plan.capacity, placement.streams, &own.shared);
    errdefer own.text.deinit();
    if (limits) |v| {
        own.tower = try tower.Tower.init(gpa, &own.r, own.s, &own.layout, own.device_weights.base(), &own.shared);
        own.vision = .{ .io = io, .c = c, .limits = v, .tower = &own.tower.? };
    }
    errdefer if (own.tower) |*v| v.deinit();
    own.lanes = try backend.Hip.init(gpa, &own.ctx, &own.text, &own.shared, if (own.vision) |*v| v else null, o.window);
    errdefer own.lanes.deinit();
    if (cache_budget > 0) {
        const cache = try gpa.create(api.prompt_cache.Store);
        cache.* = api.prompt_cache.Store.init(gpa, own.lanes.snapshots(), .{ .lookahead = 0, .min_prompt = 0, .chunk = backend.prompt_rows }, cache_budget);
        cache.most = dev.policy.slots;
        own.cache = cache;
    }
    errdefer if (own.cache) |cache| {
        cache.deinit();
        gpa.destroy(cache);
    };
    own.startup = try std.fmt.allocPrint(gpa, "HIP {s} device {d}: LightOnOCR BF16 rows, lossless FP32 weights {d:.2} GiB, embedding={s}, mapped host={d:.2} GiB; {d} streams at {d} tokens, {d:.2} GiB each; images {s}; host prompt cache {d:.2} GiB", .{ hip.kernels.arch, dev.index, gib(placement.plan.weight_bytes), if (own.host_embedding != null) "mapped" else "device", gib(placement.mapped_embedding), placement.streams, o.window, gib(placement.plan.stream_bytes), if (limits != null) "on" else "off", gib(cache_budget) });
    return .{ .backend = own.lanes.backend(), .facts = own.lanes.facts(), .rows = backend.max_window, .ctx = own, .deinit = release, .streams = placement.streams, .startup = own.startup, .offer = .{
        .vision = serve.vision.offer(if (own.vision) |*v| v else null),
        .cache = own.cache,
    } };
}

/// One bounded pinned stage widens every BF16 word losslessly; source mappings are released only after completion.
fn uploadWeights(r: *const hip.Runtime, s: hip.Stream, target: hip.DeviceBuffer, entries: []const weights.Entry) !void {
    var stage = try hip.HostBuffer.alloc(r, 4 << 20);
    defer stage.freeOrExit();
    errdefer snapshot.drain(s);
    for (entries) |entry| {
        const words = std.mem.bytesAsSlice(u16, entry.bytes);
        var from: usize = 0;
        while (from < words.len) {
            const count = @min(words.len - from, stage.bytes.len / 4);
            const out = stage.slice(u32)[0..count];
            for (out, words[from..][0..count]) |*dst, word| dst.* = @as(u32, word) << 16;
            const offset = try std.math.add(usize, try std.math.mul(usize, entry.offset, 2), from * 4);
            if (offset > target.len or count * 4 > target.len - offset) return error.UnexpectedTensor;
            try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(target.base() + offset), stage.bytes.ptr, count * 4, s.handle));
            try s.synchronize();
            from += count;
        }
    }
}

fn makeAdmission(base: anytype, placement: embedding.Placement, o: anytype) Admission {
    return .{
        .device = base.device,
        .pool = base.pool,
        .held = base.held,
        .room = base.room,
        .plan = placement.plan,
        .device_plan = if (placement.host) placement.device_plan else null,
        .host_admission = if (placement.host_admission.required_peak > 0) placement.host_admission else null,
        .host_failure = placement.host_failure,
        .mapped_embedding = placement.mapped_embedding,
        .window = o.window,
        .streams = if (placement.streams == 0) o.streams else placement.streams,
        .fixed = o.fixed,
    };
}

fn widenEmbedding(host: hip.HostBuffer, entry: weights.Entry) !void {
    if (entry.bytes.len % 2 != 0) return error.UnexpectedTensor;
    const words = std.mem.bytesAsSlice(u16, entry.bytes);
    if (host.bytes.len != try std.math.mul(usize, words.len, 4)) return error.UnexpectedTensor;
    const out = host.slice(u32);
    for (out, words) |*dst, word| dst.* = @as(u32, word) << 16;
}

fn weightAddress(base: u64, offset: u64) !u64 {
    return std.math.add(u64, base, try std.math.mul(u64, offset, 2));
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.ctx.makeCurrent() catch {
        std.log.err("cannot select the LightOnOCR HIP context before resource release", .{});
        std.c._exit(1);
    };
    snapshot.drain(own.s);
    if (own.cache) |cache| {
        cache.deinit();
        own.gpa.destroy(cache);
    }
    own.lanes.deinit();
    if (own.tower) |*v| v.deinit();
    own.text.deinit();
    if (own.host_embedding) |*host| host.freeOrExit();
    own.device_weights.free();
    own.layout.deinit();
    own.shared.unload();
    own.s.deinit();
    own.ctx.deinit();
    own.r.close();
    own.gpa.free(own.startup);
    own.gpa.destroy(own);
}

pub fn follow(a: Allocator, _: Allocator, _: std.Io, _: hip.Device, _: []const u8, _: anytype, problem: *[]const u8) !void {
    return refuse(a, problem, "LightOnOCR on HIP currently needs --tp 1", .{});
}

fn cacheBytes(requested: ?f64, slots: u32) !usize {
    const value = requested orelse 2.0;
    if (!std.math.isFinite(value) or value < 0 or value * (1 << 30) >= @as(f64, @floatFromInt(std.math.maxInt(usize))))
        return error.BadCacheBudget;
    if (slots == 0) return 0;
    return @intFromFloat(value * (1 << 30));
}

fn gib(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn explain(err: anyerror) []const u8 {
    return switch (err) {
        error.NoStreamFits => "the HIP memory budget cannot fit the model, scratch and one stream",
        error.ParallelPastMemory => "the requested parallel count exceeds the HIP memory budget",
        error.ParallelPastRows => "the requested parallel count exceeds the shared forward's row capacity",
        error.EmbeddingHostOffloadUnavailableOnUnifiedMemory => "mapped embedding offload is supported only on discrete HIP GPUs with separate device memory",
        error.HostEmbeddingPinnedMemoryLimit => "the mapped embedding phase peak exceeds available host memory after the shared reserve",
        error.HostEmbeddingMappingFailed => "this HIP runtime could not create or map pinned host memory for the embedding",
        error.AutoResidencyUnavailable => "automatic host placement was unavailable and the device-resident plan cannot admit the requested stream count",
        error.BadEmbeddingSize => "the checkpoint embedding size does not fit the host-offload plan",
        error.PastContext => "the requested context exceeds this checkpoint's window",
        error.BadImageLimits => "image limits must fit the context and allow at least one image and token",
        error.UnsupportedLightOnConfig, error.UnsupportedLightOnGeometry => "this Mistral3 checkpoint is not the implemented LightOnOCR graph",
        error.BadLightOnProcessor, error.UnsupportedLightOnProcessor => "the image processor does not match the implemented checkpoint processor",
        else => "check the checkpoint, embedded HIP kernels, runtime and requested memory limits",
    };
}

test "LightOnOCR HIP stream admission never silently lowers a fixed parallel count" {
    const plan: Plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 100 };
    try std.testing.expectEqual(@as(usize, 2), try plan.fit(200, 8, false));
    try std.testing.expectEqual(@as(usize, 200), try plan.total(2));
    try std.testing.expectError(error.ParallelPastMemory, plan.fit(200, 8, true));
    try std.testing.expectError(error.NoStreamFits, plan.fit(159, 1, false));
    try std.testing.expectError(error.ParallelPastRows, plan.fit(10000, backend.round_rows + 1, true));
}

test "LightOnOCR HIP cache limits reject nonfinite sizes" {
    try std.testing.expectEqual(@as(usize, 0), try cacheBytes(0, 8));
    try std.testing.expectEqual(@as(usize, 0), try cacheBytes(2, 0));
    try std.testing.expectError(error.BadCacheBudget, cacheBytes(std.math.nan(f64), 8));
    try std.testing.expectError(error.BadCacheBudget, cacheBytes(-1, 8));
}

test "LightOnOCR HIP memory plan includes widened weights and physical verify slack" {
    const c = try cfg.Config.parse(std.testing.allocator, cfg.sample);
    const plan = try Plan.init(c, 2011295744, 8192, .{ .image_tokens = 4096, .max_images = 4 });
    try std.testing.expectEqual(@as(usize, 4022591488), plan.weight_bytes);
    try std.testing.expectEqual(@as(usize, 8208), plan.capacity);
    try std.testing.expectEqual(@as(usize, 28 * 2 * 8208 * 1024 * 2 + 151936 * 2 + 4096 * 1024 * 2), plan.stream_bytes);
    const room = try plan.total(4);
    try std.testing.expectEqual(@as(usize, 4), try plan.fit(room, 8, false));
    try std.testing.expectEqual(@as(usize, 3), try plan.fit(room - 1, 8, false));
    try std.testing.expectError(error.ParallelPastMemory, plan.fit(room - 1, 4, true));
    try std.testing.expectError(error.PastContext, Plan.init(c, 2011295744, 16385, null));
}

test "LightOnOCR HIP admission explains measured pool and complete requested allocation" {
    const d: Admission = .{
        .device = 0,
        .pool = .{ .free = 180, .total = 1000, .reserve = 20, .limit = 150, .unified = false },
        .held = 10,
        .room = 140,
        .plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 116 },
        .window = 100,
        .streams = 2,
        .fixed = true,
    };
    const message = try std.fmt.allocPrint(std.testing.allocator, "{f}", .{d});
    defer std.testing.allocator.free(message);
    try std.testing.expectEqualStrings("HIP device 0 admission: free=180 total=1000 reserve=20 limit=150 held=10 " ++
        "room=140 bytes; weights=100 scratch=20 per_stream=40 minimum=160 requested=200 bytes; mapped_embedding=0 bytes; host_admission=not-calculated; " ++
        "window=100 physical=116 streams=2 fixed=true unified=false", message);
    try std.testing.expectError(error.NoStreamFits, d.plan.fit(d.room, d.streams, d.fixed));
}

test "LightOnOCR HIP host admission diagnostics name the distinct memory quantities" {
    const d: Admission = .{
        .device = 0,
        .pool = .{ .free = 180, .total = 1000, .reserve = 20, .limit = 150, .unified = false },
        .held = 10,
        .room = 140,
        .plan = .{ .weight_bytes = 100, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 116 },
        .device_plan = .{ .weight_bytes = 200, .fixed_bytes = 20, .stream_bytes = 40, .capacity = 116 },
        .host_admission = .{
            .host_info_available = true,
            .host_available = 8 << 30,
            .host_reserve = 1 << 30,
            .held_pages = 7 << 30,
            .additional_room = 7 << 30,
            .required_peak = 8 << 30,
            .allowed = false,
        },
        .host_failure = "pinned-host estimate",
        .mapped_embedding = 593 << 20,
        .window = 100,
        .streams = 1,
        .fixed = false,
    };
    const message = try std.fmt.allocPrint(std.testing.allocator, "{f}", .{d});
    defer std.testing.allocator.free(message);
    try std.testing.expect(std.mem.indexOf(u8, message, "mapped_embedding=621805568 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "device_resident_minimum=260 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_candidate_failure=pinned-host estimate") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_available=8589934592 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_pinned_held=7516192768 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_reserve=1073741824 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_additional_room=7516192768 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_required_peak=8589934592 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "host_allowed=false") != null);
    try std.testing.expectError(error.NoStreamFits, d.device_plan.?.fit(d.room, 1, false));
    try std.testing.expectEqualStrings(
        "automatic host placement was unavailable and the device-resident plan cannot admit the requested stream count",
        explain(error.AutoResidencyUnavailable),
    );

    var unknown = d;
    unknown.host_admission = embedding.admitHost(null, 7 << 30, .{ .embedding = 593 << 20, .upload_staging = 4 << 20, .serving_metadata = 0, .sampling = 0, .prompt_cache = 0 });
    const unknown_message = try std.fmt.allocPrint(std.testing.allocator, "{f}", .{unknown});
    defer std.testing.allocator.free(unknown_message);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_available=unknown") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_pinned_held=7516192768 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_reserve=unknown") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_additional_room=unknown") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_required_peak=625999872 bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown_message, "host_allowed=false") != null);
}

test "LightOnOCR HIP receipt server plan fits an idle 30 GiB card" {
    const c = try cfg.Config.parse(std.testing.allocator, cfg.sample);
    const plan = try Plan.init(c, 2011295744, 4096, .{ .image_tokens = 4096, .max_images = 4 });
    try std.testing.expect(try plan.total(2) < 6 << 30);
    try std.testing.expectEqual(@as(usize, 2), try plan.fit(29 << 30, 2, true));
}

test "LightOnOCR HIP native graph entry compiles without opening a device" {
    const O = Options;
    const Entry = struct {
        fn run(a: Allocator, gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: O, problem: *[]const u8) anyerror!Loaded {
            return open(a, gpa, io, dev, dir, o, problem);
        }
    };
    const entry: *const fn (Allocator, Allocator, std.Io, hip.Device, []const u8, O, *[]const u8) anyerror!Loaded = Entry.run;
    std.mem.doNotOptimizeAway(entry);
}
