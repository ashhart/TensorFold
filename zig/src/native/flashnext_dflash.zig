//! Bind the Flash Next Metal target's loaded weights to the shared DFlash2 runtime.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const api = @import("engine_api");
const q = tf.qwen27;
const rt = q.dflash.runtime_model;
const fx = tf.flashnext_engine;
const replay = tf.flashnext_replay;
const bridge = replay.external_draft;

pub const Options = struct { path: []const u8, name: []const u8, bits: u8 };
// BF16 drafter, a borrowed or staged full target head, and the rolling context buffers.
pub const startup_bytes = 2 << 30;

pub fn refusal(o: api.Open, paired: bool, large_target: bool) ?[]const u8 {
    if (!large_target) return "Flash Next Metal --drafter requires the Qwen3.8 Flash Next checkpoint";
    if (paired or (o.lanes_fixed and o.lanes != 1)) return "Flash Next Metal DFlash2 requires a single Mac and --parallel 1";
    if (o.vision != null) return "Flash Next Metal DFlash2 accepts text checkpoints with vision disabled";
    if (o.learn != null or o.learn_conversations or (o.prompt_cache_gib orelse 0) != 0)
        return "Flash Next Metal DFlash2 requires --prompt-cache-gib 0 and does not restore kept prompt states";
    if (o.mtp_drafts != null or o.mtp_confidence != null) return "Flash Next Metal DFlash2 replaces MTP; omit MTP options";
    if (o.drafter_bits != 0 and o.drafter_bits != 4) return "Flash Next Metal DFlash2 supports BF16 or --drafter-bits 4";
    return null;
}

pub const Adapter = struct {
    a: std.mem.Allocator,
    model: *rt.Model,
    glue: q.glue_gpu.Kernels,
    kernels: q.quant_gpu.Kernels,
    dims: mtl.Buffer,
    stage: mtl.Buffer,
    pipe: mtl.Pipeline,
    name: []const u8,

    pub fn load(a: std.mem.Allocator, io: std.Io, e: *fx.Engine, o: Options) !*Adapter {
        const device = e.r.device;
        const shape = e.r.shape;
        const h = try replay.rows_load.rawHead(e.m);
        const width = e.m.embed_w orelse [2]usize{ 6, 32 };
        const n = shape.vocab;
        const k = shape.hidden;
        const d = try a.create(Adapter);
        errdefer a.destroy(d);
        d.* = .{ .a = a, .model = undefined, .glue = try q.glue_gpu.Kernels.init(device), .kernels = .{ .allocator = a, .device = device, .raw_tiles = false }, .dims = undefined, .stage = undefined, .pipe = undefined, .name = o.name };
        errdefer d.glue.deinit();
        errdefer d.kernels.deinit();
        d.dims = try device.buffer(4096, mtl.ResourceOptions.shared);
        errdefer d.dims.deinit();
        const target: q.dflash.runtime_backend.Target = .{
            .device = device,
            .queue = e.r.queue,
            .config = .{ .hidden = k, .vocab = n, .layers = shape.layers },
            .weights = .{
                .embed = .{
                    .weight = tensor(e.m.embed[0], .u32, n, k * width[0] / 32),
                    .scales = tensor(e.m.embed[1], .bf16, n, k / width[1]),
                    .biases = tensor(e.m.embed[2], .bf16, n, k / width[1]),
                    .bits = @intCast(width[0]),
                    .group = @intCast(width[1]),
                },
                .head = .{
                    .words = .{ .buffer = h.w.b, .offset = h.w.off },
                    .pairs = .{ .buffer = h.s.b, .offset = h.s.off },
                    .n = @intCast(h.n),
                    .k = @intCast(h.k),
                    .tile = 32,
                    .slices = 1,
                    .bits = h.bits,
                    .group = h.group,
                    .raw = .{ .w = h.w.b, .scales = h.s.b, .biases = h.b.b, .w_off = h.w.off, .s_off = h.s.off, .b_off = h.b.off, .n = h.n, .k = h.k, .bits = h.bits, .group = h.group },
                },
            },
            .kernels = &d.kernels,
            .glue = &d.glue,
            .dims = .{ .buffer = d.dims },
        };
        d.model = try rt.Model.loadBound(a, io, target, o.path, if (o.bits == 4) .prepared_q4_reference else .bf16_reference);
        errdefer d.model.deinit();
        const config = d.model.graph.config;
        const wanted = q.dflash.config.flashnextTaps(shape.layers) orelse return error.UnsupportedFlashNextDraftTaps;
        if (!std.mem.eql(u32, config.tapIds(), wanted) or config.block != 8) return error.UnsupportedFlashNextDraftTaps;
        try d.model.setTreeBlock(config.block);
        d.stage = try device.buffer(replay.MAXR * config.tapWidth() * 2, replay.opts);
        errdefer d.stage.deinit();
        d.pipe = try bridge.loadPipeline(device);
        std.log.info("flash next Metal: loaded DFlash2 (block {d}, taps {any}, weights {s})", .{ config.block, wanted, if (o.bits == 4) "Q4" else "BF16" });
        return d;
    }

    pub fn deinit(d: *Adapter) void {
        d.model.deinit();
        d.pipe.deinit();
        d.stage.deinit();
        d.dims.deinit();
        d.kernels.deinit();
        d.glue.deinit();
        d.a.destroy(d);
    }

    pub fn draft(d: *Adapter) bridge.Draft {
        return .{ .ctx = d, .depth = d.model.graph.config.block - 1, .begin = begin, .decode = decode, .propose = propose, .keep = keep };
    }

    fn from(ctx: *anyopaque) *Adapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn taps(d: *Adapter, buffer: mtl.Buffer, window: u32) bridge.Taps {
        const c = &d.model.graph.config;
        return .{ .pipe = d.pipe, .buffer = buffer, .layers = c.tapIds(), .hidden = c.hidden, .window = window };
    }

    fn begin(ctx: *anyopaque, rows: usize) !bridge.Taps {
        const d = from(ctx);
        const m = d.model;
        if (m.failed()) try m.recover() else try m.reset();
        var capture = d.taps(m.pending, m.graph.config.span());
        capture.first = rows -| (capture.window - 1);
        return capture;
    }

    fn decode(ctx: *anyopaque, rows: usize) bridge.Taps {
        const d = from(ctx);
        d.model.committed_end = rows;
        return d.taps(d.stage, replay.MAXR);
    }

    fn propose(ctx: *anyopaque, pending: u32, out: []u32) !void {
        const d = from(ctx);
        var tree = try d.model.proposeOptions(pending, rt.Model.selection(.{ .context = null, .pending = pending, .nodes = @intCast(out.len), .chain = true }));
        defer tree.deinit();
        if (tree.tokens.len != out.len) return error.ShortFlashNextDraft;
        @memcpy(out, tree.tokens);
    }

    fn keep(ctx: *anyopaque, rows: u32) !void {
        const d = from(ctx);
        try d.model.absorb(.{ .buf = d.stage }, rows);
    }
};

const Tensor = tf.checkpoint_metal.Tensor;
fn tensor(buf: replay.Buf, dtype: tf.checkpoint_metal.DType, rows: usize, cols: usize) Tensor {
    var shape: @FieldType(Tensor, "shape") = @splat(1);
    shape[0], shape[1] = .{ rows, cols };
    return .{ .buffer = buf.b, .offset = buf.off, .bytes = rows * cols * dtype.size(), .dtype = dtype, .rank = 2, .shape = shape };
}
