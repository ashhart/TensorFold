//! Semi-AR block proposals for the NVFP4 target. Only verified tap rows advance a stream's context.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const model = @import("model.zig");
const st = @import("state.zig");
const c = @import("../semiar_config.zig");
const batch = @import("semiar_batch.zig");
const buffers = @import("semiar_buffers.zig");
const encode = @import("semiar_encode.zig");
const ingest = @import("semiar_ingest.zig");
const kernels = @import("semiar_kernels.zig");
const policy = @import("semiar_policy.zig");

const round = @import("semiar_round.zig");
const snap = @import("semiar_snap.zig");
const storage = @import("semiar_storage.zig");
const Allocator = std.mem.Allocator;

pub const Options = struct {
    pub fn read() !Options {
        const env = @import("sys").environment;
        if (try env.read(bool, "TF_INK2_KV_SPLICE", false) or try env.read(bool, "TF_INK2_KV_SPLICE_ZERO", false))
            return error.SpliceUnsupportedDrafter;
        return .{};
    }
};

fn ref(t: model.Tensor) buffers.Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

/// The target owns the queue and embedding tables. The drafter lives until all its lanes have closed.
pub const Drafter = struct {
    gpa: Allocator,
    device: mtl.Device,
    loaded: buffers.Loaded,
    hot: ?buffers.HotHead,
    pipes: kernels.Pipelines,
    scratch: buffers.Scratch,
    ctx: encode.Context,
    calibration: policy.Calibration = .{},
    slots: []buffers.Lane = &.{},
    costs: [st.window_rows / c.block_size]lanes.hold_price.HoldCost = undefined,

    pub fn init(gpa: Allocator, io: std.Io, target: *const model.Model, target_dir: []const u8, dir: []const u8, opts: Options, streams: usize) !*Drafter {
        _ = opts;
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        _ = try @import("../drafter_metadata.zig").validateSemiARJson(gpa, io, &target.config, target_dir, dir, text, null);
        const cfg = try c.parse(gpa, text);
        var rules = policy.Policy.forConfig(cfg);
        rules.blocks = @min(rules.blocks, st.window_rows / c.block_size);
        const device = target.device;
        const ids = try @import("../semiar_vocab.zig").readBeside(gpa, io, dir, c.valid_vocab);
        defer if (ids) |v| gpa.free(v);
        var pipes = try kernels.Pipelines.load(device);
        errdefer pipes.deinit();
        const loaded = try buffers.loadBundle(gpa, io, device, target.queue, dir);
        errdefer loaded.buffer.deinit();
        const unembed = ref(target.weights.unembed.bf16);
        var hot = if (ids) |v| try buffers.gatherHead(device, target.queue, unembed, v) else null;
        errdefer if (hot) |*h| h.deinit();
        const head = if (hot) |h| h.head else @import("semiar_head.zig").Head.full();
        var scratch = try buffers.Scratch.init(device, batch.activeWidth(batch.max_streams, streams), head);
        errdefer scratch.deinit();
        const d = try gpa.create(Drafter);
        d.* = .{
            .gpa = gpa,
            .device = device,
            .loaded = loaded,
            .hot = hot,
            .pipes = pipes,
            .scratch = scratch,
            .ctx = .{
                .queue = target.queue,
                .embed = ref(target.weights.embed.bf16),
                .embed_norm = ref(target.weights.embed_norm),
                .embed_eps = @floatCast(target.config.text.eps),
                .unembed = unembed,
                .loaded = &d.loaded,
                .pipelines = &d.pipes,
                .policy = rules,
                .calibration = &d.calibration,
                .bypass_slot0 = cfg.bypass_slot0_selector,
            },
        };
        if (d.hot) |*h| d.ctx.hot = h;
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        for (d.slots) |*l| l.deinit();
        d.gpa.free(d.slots);
        d.scratch.deinit();
        if (d.hot) |*h| h.deinit();
        d.loaded.buffer.deinit();
        d.pipes.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        return d.loaded.bytes() + d.scratch.bytes() + if (d.hot) |h| h.bytes() else 0;
    }

    pub fn streamBytes(_: *const Drafter) usize {
        return storage.laneTotalBytes();
    }

    pub fn warm(d: *Drafter, streams: usize) !void {
        const slots = try d.gpa.alloc(buffers.Lane, streams);
        var ready: usize = 0;
        errdefer {
            for (slots[0..ready]) |*l| l.deinit();
            d.gpa.free(slots);
        }
        for (slots) |*l| {
            l.* = try buffers.Lane.init(d.device);
            ready += 1;
        }
        const s = &d.scratch;
        s.words(i32, .ids, 1)[0] = c.mask;
        const cb = d.ctx.queue.commandBuffer();
        const e = cb.compute(.serial);
        kernels.embed(mtl.ComputeEncoder, &d.pipes, e, 1, d.ctx.embed, d.ctx.embed_norm, s.ref(.ids), s.ref(.mask_emb), d.ctx.embed_eps);
        e.end();
        cb.commit();
        try buffers.checked(cb, "mask embedding");
        const probe = encode.Proposal{ .lane = &slots[0], .pending = 1, .depth = d.ctx.policy.depthCap() };
        for (0..2) |_| {
            var ms: f64 = 0;
            for (0..d.ctx.policy.blocks) |pass| {
                ms += try encode.runPass(&d.ctx, s, &.{probe}, @intCast(pass));
                d.costs[pass] = .{ .streams = 1, .depth = @intCast(policy.draftedRows(@intCast(pass))), .ms = ms };
            }
        }
        slots[0].reset();
        d.slots = slots;
        std.log.info("Inkling 2 Semi-AR: depth {d}, BF16 context, head {d} bf16", .{ probe.depth, d.ctx.headRows() });
    }

    fn find(d: *Drafter, stream: *Stream) ?*buffers.Lane {
        for (d.slots) |*l| if (l.owner == stream) return l;
        return null;
    }

    // A restore or an intermediate prefill mark can precede the wrapper's open.
    fn acquire(d: *Drafter, stream: *Stream) !*buffers.Lane {
        if (d.find(stream)) |l| return l;
        for (d.slots) |*l| if (l.owner == null) {
            l.owner = stream;
            l.preopened = true;
            l.reset();
            return l;
        };
        return error.SemiARStreamCapacity;
    }

    pub fn resetLane(d: *Drafter, stream: *Stream) void {
        if (d.find(stream)) |l| {
            if (l.preopened) l.owner = null else l.reset();
        }
    }

    pub fn releasePreopened(d: *Drafter, stream: *Stream) void {
        if (d.find(stream)) |l| {
            if (l.preopened) l.owner = null;
        }
    }

    pub fn saveSnap(d: *Drafter, stream: *Stream, at: u32, tap: st.Tap, gen: u64) !?snap.Snap {
        if (!stream.drafts or stream.max_new <= 1) return null;
        const l = try d.acquire(stream);
        if (at > l.end + 1) {
            const n = at - l.end;
            const buf = tap.buf orelse return error.SnapshotOutOfStep;
            const off = try st.featureOffset(tap, l.end, n, gen);
            if (n > (buf.length() -| off) / batch.tap_bytes) return error.SnapshotOutOfStep;
            try ingest.commit(&d.ctx, &d.scratch, l, .{ .buf = buf, .off = off }, n);
        }
        const tail = try snap.resolveTailTap(tap, at, l.end, gen);
        return try snap.Snap.save(d.device, d.ctx.queue, l, tail);
    }

    pub fn restoreSnap(d: *Drafter, stream: *Stream, saved: ?*const snap.Snap, at: usize) !void {
        if (!stream.drafts or stream.max_new <= 1) return;
        const image = saved orelse return error.SemiARSnapshotMissing;
        if (image.plan.frontier() != at) return error.SemiARSnapshotGeometry;
        const l = try d.acquire(stream);
        errdefer d.resetLane(stream);
        try snap.Snap.restore(&d.ctx, &d.scratch, l, image);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "Semi-AR", .ptr = d, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .tree = treeFn,
            .chances = chancesFn,
            .clear_proposals = clearFn,
            .release = releaseFn,
        } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &c.taps;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const depth = d.ctx.policy.depthCap();
        return .{
            .depth = depth,
            .step_ms = 0,
            .fixed_block = true,
            .plain_guard = false,
            .batched = d.slots.len > 1,
            .stream_bytes = d.streamBytes(),
            .chances = true,
            .slack = depth,
            .hold_costs = d.costs[0..d.ctx.policy.blocks],
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) !void {
        const l = try cast(ptr).acquire(stream);
        l.preopened = false;
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        if (cast(ptr).find(stream)) |l| l.owner = null;
    }

    fn clearFn(ptr: *anyopaque, stream: *Stream) void {
        if (cast(ptr).find(stream)) |l| l.discard();
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) !void {
        const d = cast(ptr);
        for (items) |item| {
            const l = d.find(item.stream) orelse return error.DraftStreamMissing;
            try ingest.absorb(&d.ctx, &d.scratch, l, item, &d.calibration);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) !void {
        const d = cast(ptr);
        var pending: [batch.max_streams]encode.Proposal = undefined;
        var n: usize = 0;
        const p = d.ctx.policy;
        const cap = if (p.max_streams > 0 and items.len > p.max_streams) p.crowdedDepth() else p.depthCap();
        for (items) |item| {
            const stream = item.stream;
            const l = d.find(stream) orelse return error.DraftStreamMissing;
            l.discard();
            if (stream.isCancelled() or item.depth == 0 or item.position == 0 or stream.isEos(item.pending)) continue;
            if (item.position - 1 != l.end) return error.DraftContextGap;
            const room = stream.draftRoom();
            if (room <= 0) continue;
            if (item.pending >= c.valid_vocab) return error.SemiARTokenOutOfRange;
            const depth: u32 = @intCast(@min(room, item.depth, if (cap == 0) p.depthCap() else cap));
            pending[n] = .{ .lane = l, .pending = item.pending, .depth = depth };
            if (item.sampling) |samp| if (samp.temperature > 0) {
                const key = lanes.gpu_rule.rule(samp);
                pending[n].key = .{ .seed = key.seed, .pos = @intCast(item.position), .inv_t = key.inv_t, .top_p = policy.proposal_top_p };
            };
            n += 1;
            if (n == pending.len) {
                try round.propose(&d.ctx, &d.scratch, pending[0..n]);
                n = 0;
            }
        }
        if (n != 0) try round.propose(&d.ctx, &d.scratch, pending[0..n]);
    }

    fn treeFn(ptr: *anyopaque, stream: *Stream, _: Allocator) !?lanes.stream.Held {
        const l = cast(ptr).find(stream) orelse return null;
        return .{ .count = l.held };
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) !void {
        for (streams, out) |stream, tokens| {
            const l = cast(ptr).find(stream) orelse return error.DraftStreamMissing;
            if (tokens.len > l.held) return error.DraftDepth;
            @memcpy(tokens, l.tokens[0..tokens.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) !bool {
        const l = cast(ptr).find(stream) orelse return false;
        if (out.len > l.held) return false;
        @memcpy(out, l.cal_reach[0..out.len]);
        return true;
    }
};
