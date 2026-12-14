//! Strict unified-memory startup admission: the exact peak of weights, KV pools, vision, expert scratch and headroom.
const std = @import("std");

/// The ledger's components, in the order admission adds them up.
pub const Component = enum { weights, kv_pool, vision_staging, expert_workspace, headroom };

/// A vision tower and the shared image plan of a request: f32 pixels in, bf16 features at the language model's width.
pub const Vision = struct {
    /// The resident tower: its weights and the scratch it reuses for one bounded image.
    encoder: u64,
    patch: u32,
    temporal: u32,
    merge: u32 = 2,
    /// The language model's width: one bf16 feature row for each merged image token.
    out_hidden: u32,
    /// Feature rows every stream sets aside at bind, image or not (0: a request's plan holds its images' rows).
    stream_rows: u32 = 0,
};

/// Routed and shared expert scratch per forward token, in FP32: gate and up outputs, the down output, router state.
pub const Experts = struct {
    routed: u32,
    active: u32,
    /// The model's width: the router's input and the shared experts' input and output.
    hidden: u32,
    /// Routed experts' input and output width when they run in a latent (0: `hidden`).
    latent: u32 = 0,
    width: u32,
    shared: u32 = 0,
    shared_width: u32 = 0,
};

pub const Spec = struct {
    family: []const u8,
    weights: u64,
    load_staging: u64 = 0,
    /// The device bytes one stream of `context` tokens holds, as the family's engine allocates them; null on overflow.
    stream: *const fn (context: u32) ?u64,
    /// The longest context the family's engine serves.
    max_context: u32,
    /// A drafter's own bytes a stream (its caches and rows), from the engine; counted in `kv_pool`.
    draft: u64 = 0,
    vision: ?Vision = null,
    experts: ?Experts = null,
};

pub const Request = struct {
    streams: u32,
    context: u32,
    batch: u32,
    /// Images one request's plan holds at once, each `image_side` pixels square.
    images: u32 = 0,
    image_side: u32 = 0,
};

pub const Device = struct {
    total: u64,
    headroom: u64,

    /// A unified-memory device keeping one sixteenth of its memory for the OS, driver and display.
    pub fn unified(total: u64) Device {
        return .{ .total = total, .headroom = total / 16 };
    }
};

/// GB10: 128 GiB shared by CPU and GPU.
pub const gb10 = Device.unified(128 << 30);

pub const Geometry = error{
    ZeroWeights,
    ZeroStreams,
    ZeroContext,
    ZeroBatch,
    ContextPastFamily,
    EmptyStream,
    ZeroVisionGeometry,
    ImagesWithoutVision,
    ImageNotPatchAligned,
    ZeroExpertGeometry,
    ActivePastRouted,
    SharedWithoutWidth,
    HeadroomPastTotal,
};

/// Every component's bytes; `startup` is weights + load staging + headroom, `peak` the larger of startup and runtime.
pub const Ledger = struct {
    weights: u64 = 0,
    load_staging: u64 = 0,
    kv_pool: u64 = 0,
    vision_staging: u64 = 0,
    expert_workspace: u64 = 0,
    headroom: u64 = 0,
    startup: u64 = 0,
    runtime: u64 = 0,
    peak: u64 = 0,

    pub fn get(l: Ledger, c: Component) u64 {
        return switch (c) {
            inline else => |tag| @field(l, @tagName(tag)),
        };
    }
};

pub const Cause = enum { exceeds, overflow };

/// The component that refused: its addition took the total past `limit`, or its own byte count overflowed 64 bits.
pub const Refusal = struct {
    family: []const u8,
    component: Component,
    cause: Cause,
    need: u64,
    limit: u64,
    ledger: Ledger,

    pub fn describe(r: Refusal, a: std.mem.Allocator) ![]const u8 {
        const l = r.ledger;
        if (r.cause == .overflow)
            return std.fmt.allocPrint(a, "unified memory admission refused {s}: {s} byte count overflows 64 bits", .{ r.family, @tagName(r.component) });
        return std.fmt.allocPrint(a, "unified memory admission refused {s} at {s}: weights {d} (+{d} load staging at startup) + kv_pool {d} + vision_staging {d} + expert_workspace {d} + headroom {d}: {d} bytes > {d} ({d} over)", .{
            r.family, @tagName(r.component), l.weights, l.load_staging, l.kv_pool, l.vision_staging, l.expert_workspace, l.headroom, r.need, r.limit, r.need - r.limit,
        });
    }
};

pub const Verdict = union(enum) { admitted: Ledger, refused: Refusal };

/// The product of `values`; null when it overflows 64 bits.
pub fn product(values: []const u64) ?u64 {
    var out: u64 = 1;
    for (values) |v| out = std.math.mul(u64, out, v) catch return null;
    return out;
}

fn add(values: []const u64) ?u64 {
    var out: u64 = 0;
    for (values) |v| out = std.math.add(u64, out, v) catch return null;
    return out;
}

/// Refuses malformed geometry by name before any byte is counted.
pub fn check(spec: Spec, req: Request, dev: Device) Geometry!void {
    if (spec.weights == 0) return error.ZeroWeights;
    if (req.streams == 0) return error.ZeroStreams;
    if (req.context == 0) return error.ZeroContext;
    if (req.batch == 0) return error.ZeroBatch;
    if (req.context > spec.max_context) return error.ContextPastFamily;
    if (((spec.stream)(1) orelse 1) == 0) return error.EmptyStream;
    if (spec.vision) |v| {
        if (v.encoder == 0 or v.patch == 0 or v.temporal == 0 or v.merge == 0 or v.out_hidden == 0) return error.ZeroVisionGeometry;
        if (req.images != 0 and (req.image_side == 0 or req.image_side % (@as(u64, v.patch) * v.merge) != 0)) return error.ImageNotPatchAligned;
    } else if (req.images != 0) return error.ImagesWithoutVision;
    if (spec.experts) |e| {
        if (e.routed == 0 or e.active == 0 or e.hidden == 0 or e.width == 0) return error.ZeroExpertGeometry;
        if (e.active > e.routed) return error.ActivePastRouted;
        if (e.shared != 0 and e.shared_width == 0) return error.SharedWithoutWidth;
    }
    if (dev.total == 0 or dev.headroom >= dev.total) return error.HeadroomPastTotal;
}

/// A checked running byte count for a family's stream function: null once any product or sum overflows.
pub const Sum = struct {
    total: ?u64 = 0,

    /// Adds the product of `factors`.
    pub fn add(s: *Sum, factors: []const u64) void {
        const t = s.total orelse return;
        const p = product(factors) orelse {
            s.total = null;
            return;
        };
        s.total = std.math.add(u64, t, p) catch null;
    }
};

/// `v` rounded up to a whole multiple of `n`; null for `n` 0 or on overflow.
pub fn alignUp(v: u64, n: u64) ?u64 {
    return product(&.{ std.math.divCeil(u64, v, n) catch return null, n });
}

/// All streams' caches and drafters, each sized for the full context.
pub fn kvPool(spec: Spec, req: Request) ?u64 {
    const one = add(&.{ (spec.stream)(req.context) orelse return null, spec.draft }) orelse return null;
    return product(&.{ req.streams, one });
}

/// One image's f32 pixels (`temporal` frames of 3 channels) and its merged tokens' bf16 feature rows.
pub fn imageBytes(v: Vision, side: u32) ?u64 {
    const grid: u64 = side / v.patch;
    const tokens = product(&.{ grid / v.merge, grid / v.merge }) orelse return null;
    const pixels = product(&.{ v.temporal, side, side, 3, 4 }) orelse return null;
    return add(&.{ pixels, product(&.{ tokens, v.out_hidden, 2 }) orelse return null });
}

/// The tower, streams' set-aside rows; with images their bytes and the plan's i32 source and 3 rope rows a token.
pub fn visionStaging(vision: ?Vision, req: Request) ?u64 {
    const v = vision orelse return 0;
    const set_aside = product(&.{ req.streams, v.stream_rows, v.out_hidden, 2 }) orelse return null;
    const resident = add(&.{ v.encoder, set_aside }) orelse return null;
    if (req.images == 0) return resident;
    if (v.stream_rows != 0) {
        const pixels = product(&.{ req.images, v.temporal, req.image_side, req.image_side, 3, 4 }) orelse return null;
        return add(&.{ resident, pixels });
    }
    const images = product(&.{ req.images, imageBytes(v, req.image_side) orelse return null }) orelse return null;
    return add(&.{ resident, images, product(&.{ req.context, 4 * 4 }) orelse return null });
}

/// Per forward token: active experts' gate, up and down rows, shared experts' alike, router logits, ids and weights.
pub fn expertWorkspace(experts: ?Experts, req: Request) ?u64 {
    const e = experts orelse return 0;
    const io: u64 = if (e.latent == 0) e.hidden else e.latent;
    const routed = product(&.{ e.active, add(&.{ product(&.{ 2, e.width }) orelse return null, io }) orelse return null }) orelse return null;
    const shared = product(&.{ e.shared, add(&.{ product(&.{ 2, e.shared_width }) orelse return null, e.hidden }) orelse return null }) orelse return null;
    const floats = add(&.{ routed, shared, e.routed }) orelse return null;
    const token = add(&.{ product(&.{ floats, 4 }) orelse return null, product(&.{ e.active, 8 }) orelse return null }) orelse return null;
    return product(&.{ req.batch, token });
}

/// Admits `spec` serving `req` on `dev` when its peak fits, else names the component that refused; no work is done.
pub fn admit(spec: Spec, req: Request, dev: Device) Geometry!Verdict {
    try check(spec, req, dev);
    var l: Ledger = .{ .weights = spec.weights, .load_staging = spec.load_staging, .headroom = dev.headroom };
    const refuse = struct {
        fn at(s: Spec, d: Device, ledger: Ledger, c: Component, cause: Cause, need: u64) Verdict {
            return .{ .refused = .{ .family = s.family, .component = c, .cause = cause, .need = need, .limit = d.total, .ledger = ledger } };
        }
    }.at;
    l.kv_pool = kvPool(spec, req) orelse return refuse(spec, dev, l, .kv_pool, .overflow, std.math.maxInt(u64));
    l.vision_staging = visionStaging(spec.vision, req) orelse return refuse(spec, dev, l, .vision_staging, .overflow, std.math.maxInt(u64));
    l.expert_workspace = expertWorkspace(spec.experts, req) orelse return refuse(spec, dev, l, .expert_workspace, .overflow, std.math.maxInt(u64));
    var running: u64 = 0;
    for (std.enums.values(Component)) |c| {
        running = std.math.add(u64, running, l.get(c)) catch return refuse(spec, dev, l, c, .overflow, std.math.maxInt(u64));
        if (running > dev.total) return refuse(spec, dev, l, c, .exceeds, running);
    }
    l.runtime = running;
    l.startup = add(&.{ l.weights, l.load_staging, l.headroom }) orelse return refuse(spec, dev, l, .weights, .overflow, std.math.maxInt(u64));
    if (l.startup > dev.total) return refuse(spec, dev, l, .weights, .exceeds, l.startup);
    l.peak = @max(l.startup, l.runtime);
    return .{ .admitted = l };
}

test {
    _ = @import("gb10_admit_test.zig");
}
