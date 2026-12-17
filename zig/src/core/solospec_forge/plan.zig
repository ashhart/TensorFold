//! SoloSpec forge planner: exact LoRA sizes, a fail-closed training VRAM budget and a self-distillation schedule.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;

/// Domain and version of the canonical plan digest; bump it whenever the encoding in `planDigest` changes.
pub const plan_format = "tfq.solospec.plan.v1";

pub const min_rank: u16 = 8;
pub const max_rank: u16 = 128;
pub const min_draft_depth: u8 = 1;
pub const max_draft_depth: u8 = 16;

/// Adapter file layout: fixed header, one table entry per tensor, aligned payloads, SHA-256 trailer.
pub const artifact_magic = "TFQSOLO1";
pub const header_bytes: u64 = 128;
pub const tensor_entry_bytes: u64 = 48;
pub const payload_align: u64 = 256;
pub const trailer_bytes: u64 = Sha256.digest_length;

/// f32 master weight, f32 gradient and two f32 Adam moments per trainable parameter.
pub const optimizer_bytes_per_param: u64 = 16;
/// Teacher logits, student logits and the student logit gradient, all f32, for one logit chunk.
pub const logit_buffers: u64 = 3;

pub const Error = error{
    InvalidGeometry,
    UnboundTarget,
    RankOutOfRange,
    DraftDepthOutOfRange,
    NoTargetModules,
    InvalidDtype,
    InvalidOptions,
    Overflow,
    ArtifactTooLarge,
    VramShortfall,
    StepOutOfRange,
    PlanMismatch,
};

pub const Module = enum(u3) { q, k, v, o, gate, up, down };

/// Which projections get a LoRA pair (A: rank x in, B: out x rank) in every layer.
pub const ModuleMask = packed struct(u7) {
    q: bool = false,
    k: bool = false,
    v: bool = false,
    o: bool = false,
    gate: bool = false,
    up: bool = false,
    down: bool = false,

    pub const attention: ModuleMask = .{ .q = true, .k = true, .v = true, .o = true };
    pub const all: ModuleMask = @bitCast(@as(u7, 0x7f));

    pub fn has(self: ModuleMask, m: Module) bool {
        const bits: u7 = @bitCast(self);
        return bits & (@as(u7, 1) << @backingInt(m)) != 0;
    }

    pub fn count(self: ModuleMask) u32 {
        return @popCount(@as(u7, @bitCast(self)));
    }
};

/// Target model shape as the adapter sees it; `target_weight_bytes` is the frozen weights as resident on device.
pub const Geometry = struct {
    hidden_dim: u32,
    num_layers: u32,
    vocab_size: u32,
    q_dim: u32,
    kv_dim: u32,
    intermediate_dim: u32,
    target_weight_sha256: Digest,
    target_weight_bytes: u64,

    /// Input and output width of one projection.
    pub fn dims(g: Geometry, m: Module) [2]u64 {
        const h: u64 = g.hidden_dim;
        return switch (m) {
            .q => .{ h, g.q_dim },
            .k, .v => .{ h, g.kv_dim },
            .o => .{ g.q_dim, h },
            .gate, .up => .{ h, g.intermediate_dim },
            .down => .{ g.intermediate_dim, h },
        };
    }
};

pub const Request = struct {
    geometry: Geometry,
    adapter_rank: u16,
    target_modules: ModuleMask,
    draft_depth: u8,
    device_vram_bytes: u64,
    dtype_bytes: u8,
};

pub const Options = struct {
    seq_tokens: u32 = 2048,
    micro_batch: u32 = 1,
    logit_chunk_tokens: u32 = 256,
    train_tokens: u64 = 64 * 1024 * 1024,
    warmup_permille: u16 = 50,
    peak_lr_nano: u32 = 200_000,
    temperature_milli: u32 = 1000,
    reserve_bytes: u64 = 1 << 30,
    max_artifact_bytes: u64 = 512 << 20,
};

/// Peak device bytes while training, by part; `peak` is their checked sum.
pub const Budget = struct {
    frozen_weights: u64,
    adapter: u64,
    optimizer: u64,
    activations: u64,
    logits: u64,
    reserve: u64,
    peak: u64,
};

/// One deterministic distillation step: the target samples `seed`'s sequence, the adapter learns its logits.
pub const Step = struct {
    index: u64,
    seed: u64,
    depth: u8,
    lr_nano: u32,
    temperature_milli: u32,
};

pub const Plan = struct {
    request: Request,
    options: Options,
    params: u64,
    tensor_count: u64,
    artifact_bytes: u64,
    budget: Budget,
    tokens_per_step: u64,
    steps: u64,
    warmup_steps: u64,
    ramp_steps: u64,
    /// `planDigest` of every field above, fixed when `plan` builds it.
    digest: Digest,

    /// Step `i` of the schedule; depth ramps 1 -> draft_depth over the first half, lr warms up then decays to 10%.
    pub fn stepAt(p: *const Plan, i: u64) Error!Step {
        if (i >= p.steps) return error.StepOutOfRange;
        const d: u128 = p.request.draft_depth;
        const depth = @min(d, 1 + @as(u128, i) * (d - 1) / p.ramp_steps);
        const peak: u128 = p.options.peak_lr_nano;
        const lr: u128 = if (i < p.warmup_steps)
            peak * (i + 1) / p.warmup_steps
        else
            peak - peak * 9 * (i - p.warmup_steps) / (10 * @as(u128, p.steps - p.warmup_steps));
        return .{
            .index = i,
            .seed = stepSeed(p.digest, i),
            .depth = @intCast(depth),
            .lr_nano = @intCast(lr),
            .temperature_milli = p.options.temperature_milli,
        };
    }
};

/// Seed of step `i`: bound to the whole plan through its digest, never to wall time or an outside corpus.
pub fn stepSeed(plan_digest: Digest, i: u64) u64 {
    var h = Sha256.init(.{});
    h.update("tfq.solospec.distill.v2");
    h.update(&plan_digest);
    var tail: [8]u8 = undefined;
    std.mem.writeInt(u64, &tail, i, .little);
    h.update(&tail);
    const out = h.finalResult();
    return std.mem.readInt(u64, out[0..8], .little);
}

fn put(h: *Sha256, comptime T: type, v: T) void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    h.update(&b);
}

/// Canonical SHA-256 of a plan: `plan_format`, then every input and derived field as fixed-width little-endian.
pub fn planDigest(p: *const Plan) Digest {
    var h = Sha256.init(.{});
    h.update(plan_format);
    const g = p.request.geometry;
    h.update(&g.target_weight_sha256);
    put(&h, u64, g.target_weight_bytes);
    const dims = [_]u32{ g.hidden_dim, g.num_layers, g.vocab_size, g.q_dim, g.kv_dim, g.intermediate_dim };
    for (dims) |v| put(&h, u32, v);
    const r = p.request;
    put(&h, u16, r.adapter_rank);
    h.update(&.{ @as(u7, @bitCast(r.target_modules)), r.draft_depth, r.dtype_bytes });
    put(&h, u64, r.device_vram_bytes);
    const o = p.options;
    for ([_]u32{ o.seq_tokens, o.micro_batch, o.logit_chunk_tokens }) |v| put(&h, u32, v);
    put(&h, u64, o.train_tokens);
    put(&h, u16, o.warmup_permille);
    for ([_]u32{ o.peak_lr_nano, o.temperature_milli }) |v| put(&h, u32, v);
    put(&h, u64, o.reserve_bytes);
    put(&h, u64, o.max_artifact_bytes);
    const b = p.budget;
    const derived = [_]u64{
        p.params,          p.tensor_count, p.artifact_bytes, b.frozen_weights, b.adapter,
        b.optimizer,       b.activations,  b.logits,         b.reserve,        b.peak,
        p.tokens_per_step, p.steps,        p.warmup_steps,   p.ramp_steps,
    };
    for (derived) |v| put(&h, u64, v);
    return h.finalResult();
}

/// `PlanMismatch` unless a rebuild from the plan's own request and options gives back every field and the digest.
pub fn checkPlan(p: *const Plan) Error!void {
    const fresh = plan(p.request, p.options) catch return error.PlanMismatch;
    const now = planDigest(p);
    if (!std.mem.eql(u8, &fresh.digest, &p.digest) or !std.mem.eql(u8, &now, &p.digest))
        return error.PlanMismatch;
}

fn mul(a: u64, b: u64) Error!u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

fn add(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn alignUp(x: u64, a: u64) Error!u64 {
    return mul((try add(x, a - 1)) / a, a);
}

pub fn validate(req: Request, opts: Options) Error!void {
    const g = req.geometry;
    if (g.hidden_dim == 0 or g.num_layers == 0 or g.vocab_size == 0 or g.q_dim == 0 or g.kv_dim == 0 or
        g.intermediate_dim == 0 or g.target_weight_bytes == 0) return error.InvalidGeometry;
    if (std.mem.allEqual(u8, &g.target_weight_sha256, 0)) return error.UnboundTarget;
    if (req.adapter_rank < min_rank or req.adapter_rank > max_rank) return error.RankOutOfRange;
    if (req.draft_depth < min_draft_depth or req.draft_depth > max_draft_depth) return error.DraftDepthOutOfRange;
    if (req.target_modules.count() == 0) return error.NoTargetModules;
    if (req.dtype_bytes != 1 and req.dtype_bytes != 2 and req.dtype_bytes != 4) return error.InvalidDtype;
    if (opts.seq_tokens == 0 or opts.micro_batch == 0 or opts.logit_chunk_tokens == 0 or opts.train_tokens == 0 or
        opts.warmup_permille > 1000 or opts.peak_lr_nano == 0 or opts.max_artifact_bytes == 0)
        return error.InvalidOptions;
}

/// Trainable LoRA parameters: layers x sum over modules of rank x (in + out).
pub fn paramCount(req: Request) Error!u64 {
    const rank: u64 = req.adapter_rank;
    var per_layer: u64 = 0;
    for (std.enums.values(Module)) |m| {
        if (!req.target_modules.has(m)) continue;
        const d = req.geometry.dims(m);
        per_layer = try add(per_layer, try mul(rank, try add(d[0], d[1])));
    }
    return mul(per_layer, req.geometry.num_layers);
}

/// Exact adapter file size for the layout above (dtype_bytes per weight).
pub fn artifactBytes(req: Request) Error!u64 {
    const g = req.geometry;
    const rank: u64 = req.adapter_rank;
    const tensors = try mul(@as(u64, 2) * req.target_modules.count(), g.num_layers);
    var at = try alignUp(try add(header_bytes, try mul(tensors, tensor_entry_bytes)), payload_align);
    var layer_payload: u64 = 0;
    for (std.enums.values(Module)) |m| {
        if (!req.target_modules.has(m)) continue;
        const d = g.dims(m);
        const a = try alignUp(try mul(try mul(rank, d[0]), req.dtype_bytes), payload_align);
        const b = try alignUp(try mul(try mul(rank, d[1]), req.dtype_bytes), payload_align);
        layer_payload = try add(layer_payload, try add(a, b));
    }
    at = try add(at, try mul(layer_payload, g.num_layers));
    return add(at, trailer_bytes);
}

/// Training peak with layer-boundary recompute and fused attention: no score matrix is ever stored.
pub fn budget(req: Request, opts: Options) Error!Budget {
    try validate(req, opts);
    const g = req.geometry;
    const params = try paramCount(req);
    const dtype: u64 = req.dtype_bytes;
    const unrolled = try mul(try mul(opts.seq_tokens, opts.micro_batch), req.draft_depth);
    var live: u64 = try add(try add(g.hidden_dim, g.q_dim), try mul(2, g.kv_dim));
    live = try add(live, try mul(2, g.intermediate_dim));
    for (std.enums.values(Module)) |m| {
        if (req.target_modules.has(m)) live = try add(live, try add(g.dims(m)[0], req.adapter_rank));
    }
    const checkpoints = try mul(try mul(unrolled, g.num_layers), g.hidden_dim);
    const activations = try mul(try add(checkpoints, try mul(unrolled, live)), dtype);
    var b: Budget = .{
        .frozen_weights = g.target_weight_bytes,
        .adapter = try mul(params, dtype),
        .optimizer = try mul(params, optimizer_bytes_per_param),
        .activations = activations,
        .logits = try mul(try mul(logit_buffers * 4, opts.logit_chunk_tokens), g.vocab_size),
        .reserve = opts.reserve_bytes,
        .peak = 0,
    };
    var peak = try add(b.frozen_weights, b.adapter);
    peak = try add(peak, b.optimizer);
    peak = try add(peak, b.activations);
    peak = try add(peak, b.logits);
    b.peak = try add(peak, b.reserve);
    return b;
}

/// The whole plan, or the first refusal: bad input, u64 overflow, oversized artifact or VRAM shortfall.
pub fn plan(req: Request, opts: Options) Error!Plan {
    const b = try budget(req, opts);
    const artifact = try artifactBytes(req);
    if (artifact > opts.max_artifact_bytes) return error.ArtifactTooLarge;
    if (b.peak > req.device_vram_bytes) return error.VramShortfall;
    const tokens_per_step = try mul(opts.seq_tokens, opts.micro_batch);
    const steps = std.math.divCeil(u64, opts.train_tokens, tokens_per_step) catch unreachable;
    const warmup: u64 = @intCast(@max(1, @as(u128, steps) * opts.warmup_permille / 1000));
    var p: Plan = .{
        .request = req,
        .options = opts,
        .params = try paramCount(req),
        .tensor_count = try mul(@as(u64, 2) * req.target_modules.count(), req.geometry.num_layers),
        .artifact_bytes = artifact,
        .budget = b,
        .tokens_per_step = tokens_per_step,
        .steps = steps,
        .warmup_steps = @min(warmup, steps),
        .ramp_steps = @max(1, steps / 2),
        .digest = undefined,
    };
    p.digest = planDigest(&p);
    return p;
}

/// Steps `first .. first + n` as an owned slice; `error.StepOutOfRange` past the end, nothing leaked on failure.
pub fn scheduleAlloc(
    gpa: std.mem.Allocator,
    p: *const Plan,
    first: u64,
    n: usize,
) (Error || error{OutOfMemory})![]Step {
    const out = try gpa.alloc(Step, n);
    errdefer gpa.free(out);
    for (out, 0..) |*s, k| s.* = try p.stepAt(try add(first, k));
    return out;
}
