//! A dense decoder behind lanes.Backend: a slot and pool pages a stream, a chunk a prompt step, one forward a round.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const pass = @import("pass.zig");
const mdl = @import("model.zig");
const kern = @import("kernels.zig");
const pages = @import("pages.zig");
const snapshot = @import("snapshot.zig");
const draws_ = @import("draws.zig");
const recipe = @import("recipe.zig");
const Held = @import("images.zig").Held;

const Draws = draws_.Draws;
const ring = draws_.ring;
const be = lanes.backend;
const Stream = lanes.Stream;

/// Prompt rows a step takes: the forward's chunk grid, from position 0.
pub const prompt_rows = mdl.prompt_rows;
/// Window rows a round takes over every stream.
pub const round_rows = mdl.round_rows;
/// The widest window a stream verifies: one-row steps and every wider window give a row the same bits.
pub const max_window = pages.window;

const Lane = struct {
    slot: usize,
    len: u64 = 0, // the cache length: positions [0, len) hold this stream's keys
    base: u64 = 0, // the cache length the last verify started from
    rows: std.ArrayList(u32) = .empty, // the last verify's row tokens
    last: u64, // the prompt's last row's bf16 logits [V] (the first draw reads them)
    rule: u64, // sample.cu's Rule, when the stream samples
    rule_val: cuda.sample.Rule = std.mem.zeroes(cuda.sample.Rule),
    sampled: bool = false,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    lease: kv.Lease = .{}, // the pages it holds and is promised
    held: Held = .{}, // its images' rows in the slot's feature buffer
    feat_buf: ?cuda.DeviceBuffer = null, // lazily allocated per-request image rows when Tower.lazy_features
    last_prompt_pos: ?u64 = null, // position of the last prompt row copied into tap_last[slot]
    tap_gen: u64 = 0, // verify generation matching x.tap_step_gen
    tap_row0: usize = 0, // starting row inside tap_step
    tap_rows: usize = 0, // rows written in tap_step
    tap_pos0: u64 = 0, // starting sequence position of those tap_step rows
};

pub fn Dense(comptime R: type) type {
    const Tower = recipe.towerOf(R);
    return struct {
        const D = @This();
        /// The recipe's opened tower (null: served without --vision); void for a text-only recipe.
        pub const Vision = if (Tower) |T| ?*T else void;
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        e: pass.Engine(R),
        m: *mdl.Model,
        lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
        free: []bool, // slot i is free
        draws: Draws,
        slot_bufs: []cuda.DeviceBuffer, // a slot's last-row logits, then its rule: two a slot
        pool: ?kv.Pool = null, // the pages every slot leases (attach)
        tower: Vision,
        feats: std.ArrayList(cuda.DeviceBuffer) = .empty, // slot i's image rows (with a tower): the first at init
        feat_bytes: usize, // one slot's: the request's image tokens at `hidden` bf16, 0 without a tower
        graphs: pass.GraphCache = .{}, // decode step CUDA graphs (TF_DENSE_DECODE_GRAPH)
        tap_layers: []u32 = &.{}, // target post-layer indices requested by an attached drafter
        tap_prompt: ?cuda.DeviceBuffer = null, // [prompt_rows, tap_layers.len, hidden] bf16
        tap_step: ?cuda.DeviceBuffer = null, // [round_rows, tap_layers.len, hidden] bf16
        tap_last: ?cuda.DeviceBuffer = null, // [round_rows, tap_layers.len, hidden] bf16 (per-slot last prompt row)
        tap_chunk_stream: ?*const Stream = null,
        tap_chunk_start: u64 = 0,
        tap_chunk_rows: usize = 0,
        tap_step_gen: u64 = 0,

        /// The device bytes `init` allocates: the draws and a round's slots' last rows and rules.
        pub fn openBytes(vocab: usize) usize {
            return Draws.openBytes() + round_rows * (vocab * 2 + @sizeOf(cuda.sample.Rule));
        }

        /// One slot's image rows: the tower's per-request image tokens at `hidden` bf16, 0 without a tower or when lazy.
        pub fn featureBytes(v: Vision, hidden: usize) usize {
            if (Tower) |T| {
                if (@hasDecl(T, "lazy_features") and T.lazy_features) return 0;
                const t = v orelse return 0;
                return @as(usize, t.limits.image_tokens) * hidden * 2;
            } else return 0;
        }

        pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *mdl.Model, k: *const kern.Kernels, own: *const R.Kernels, w: *const R.Weights, s: cuda.Stream, v: Vision) !D {
            const free = try gpa.alloc(bool, round_rows);
            errdefer gpa.free(free);
            @memset(free, true);
            var draws = try Draws.init(gpa, d, k, s, m.g.vocab);
            errdefer draws.deinit(gpa);
            const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * round_rows);
            errdefer gpa.free(bufs);
            var made: usize = 0;
            errdefer for (bufs[0..made]) |*b| b.free();
            for (bufs, 0..) |*b, i| {
                b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) m.g.vocab * 2 else @sizeOf(cuda.sample.Rule));
                made += 1;
            }
            var x: D = .{ .gpa = gpa, .d = d, .e = .{ .m = m, .k = k, .own = own, .w = w, .s = s }, .m = m, .free = free, .draws = draws, .slot_bufs = bufs, .tower = v, .feat_bytes = featureBytes(v, m.g.hidden) };
            errdefer x.feats.deinit(gpa);
            try x.addFeatures(1);
            return x;
        }

        /// `n` more slots' image rows (none without a tower); on failure the list is as it was.
        fn addFeatures(x: *D, n: usize) !void {
            if (x.feat_bytes == 0) return;
            const mark = x.feats.items.len;
            errdefer x.dropFeatures(mark);
            try x.feats.ensureUnusedCapacity(x.gpa, n);
            for (0..n) |_| x.feats.appendAssumeCapacity(try cuda.DeviceBuffer.alloc(x.d, x.feat_bytes));
        }

        fn dropFeatures(x: *D, left: usize) void {
            while (x.feats.items.len > left) {
                var b = x.feats.pop().?;
                b.free();
            }
        }

        pub fn deinit(x: *D) void {
            cuda.completion.drain(x.d, x.e.s, "the dense engine did not drain before its decode graphs and buffers were freed");
            x.graphs.clear();
            x.freeTaps();
            x.dropFeatures(0);
            x.feats.deinit(x.gpa);
            var it = x.lanes.valueIterator();
            while (it.next()) |l| {
                if (x.pool) |*p| p.finish(&l.lease);
                l.rows.deinit(x.gpa);
                l.held.deinit(x.gpa);
            }
            if (x.pool) |*p| p.deinit();
            x.lanes.deinit(x.gpa);
            for (x.slot_bufs) |*b| b.free();
            x.gpa.free(x.slot_bufs);
            x.gpa.free(x.free);
            x.draws.deinit(x.gpa);
        }

        /// The model's arena of `n` pages for `extra + 1` slots, the pool that leases them, the slots' image rows.
        pub fn attach(x: *D, extra: usize, n: usize) !void {
            if (x.pool != null) return error.BadAttach;
            x.graphs.clear();
            const mark = x.feats.items.len;
            try x.addFeatures(extra);
            errdefer x.dropFeatures(mark);
            try x.m.attach(x.e.s, extra, n);
            x.pool = try kv.Pool.init(x.gpa, n, x.m.pageBytes());
            if (@hasDecl(R, "keeps_copied_prefixes") and R.keeps_copied_prefixes) {
                snapshot.warmPool(x.m, x.e.s);
            }
        }

        /// The pool's free pages in a seeded random order, leased in that order (a check's hook).
        pub fn shufflePages(x: *D, seed: u64) void {
            var prng = std.Random.DefaultPrng.init(seed);
            if (x.pool) |*p| prng.random().shuffle(u32, p.free[0..p.nfree]);
        }

        fn freeTaps(x: *D) void {
            if (x.tap_prompt != null or x.tap_step != null or x.tap_last != null)
                cuda.completion.drain(x.d, x.e.s, "the dense engine's tap buffers did not drain before they were freed");
            if (x.tap_prompt) |*b| b.free();
            if (x.tap_step) |*b| b.free();
            if (x.tap_last) |*b| b.free();
            x.tap_prompt = null;
            x.tap_step = null;
            x.tap_last = null;
            if (x.tap_layers.len > 0) x.gpa.free(x.tap_layers);
            x.tap_layers = &.{};
            x.tap_chunk_stream = null;
            x.tap_chunk_rows = 0;
        }

        /// Prepare device tap buffers for `layers` (sorted post-layer indices); clears decode graphs so captures tap.
        pub fn setTaps(x: *D, layers: []const u32) !void {
            if (std.mem.eql(u32, x.tap_layers, layers) and (layers.len == 0 or x.tap_prompt != null)) return;
            for (layers) |ly| if (ly >= x.m.g.layers) return error.BadLayer;
            if (x.graphs.captures > 0) cuda.completion.drain(x.d, x.e.s, "the dense engine's decode graphs did not drain before they were cleared");
            x.graphs.clear();
            x.freeTaps();
            if (layers.len == 0) return;
            x.tap_layers = try x.gpa.dupe(u32, layers);
            errdefer {
                x.gpa.free(x.tap_layers);
                x.tap_layers = &.{};
            }
            const row_bytes = layers.len * x.m.g.hidden * 2;
            x.tap_prompt = try cuda.DeviceBuffer.alloc(x.d, prompt_rows * row_bytes);
            errdefer if (x.tap_prompt) |*b| {
                b.free();
                x.tap_prompt = null;
            };
            x.tap_step = try cuda.DeviceBuffer.alloc(x.d, round_rows * row_bytes);
            errdefer if (x.tap_step) |*b| {
                b.free();
                x.tap_step = null;
            };
            x.tap_last = try cuda.DeviceBuffer.alloc(x.d, round_rows * row_bytes);
        }

        fn tapRowBytes(x: *const D) usize {
            return x.tap_layers.len * x.m.g.hidden * 2;
        }

        /// A drafted stream's first token goes out before the drafter's first block (no drafter: nothing changes).
        pub fn backend(x: *D) be.Backend {
            return .{ .ptr = x, .vtable = &vtable, .first_before_draft = true };
        }

        const vtable: be.Backend.VTable = .{ .prefill = prefill, .prefill_step = prefillStep, .prefill_features = prefillFeatures, .cancel_prefill = cancelPrefill, .prepare_features = prepareFeatures, .features = featuresFn, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .reports_fill = true };

        /// The round loop's facts: no draft head; host copies in windows up to 16 rows, streams sharing a forward.
        pub fn facts(_: *const D) lanes.Model {
            return .{ .exact_width = max_window, .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = true, .batch_rows = round_rows, .max_streams = round_rows };
        }

        fn self(ptr: *anyopaque) *D {
            return @ptrCast(@alignCast(ptr));
        }

        pub fn runForward(x: *D, chains: []const pass.Chain, prompt: bool, head0: usize, heads: usize) !void {
            return x.forward(chains, prompt, head0, heads);
        }

        fn forward(x: *D, chains: []const pass.Chain, prompt: bool, head0: usize, heads: usize) !void {
            return x.forwardOpts(chains, prompt, head0, heads, true);
        }

        fn forwardOpts(x: *D, chains: []const pass.Chain, prompt: bool, head0: usize, heads: usize, capture_taps: bool) !void {
            var e = x.e;
            e.graphs = &x.graphs;
            if (capture_taps and x.tap_layers.len > 0) {
                e.feature_taps = .{ .layers = x.tap_layers, .buf = if (prompt) x.tap_prompt.?.ptr else x.tap_step.?.ptr };
            }
            try pass.forward(R, e, chains, prompt, head0, heads);
        }

        fn freeSlot(x: *const D) ?usize {
            return std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true);
        }

        /// Whether a request could start now: a free slot and its pages; one that never fits passes (refused later).
        pub fn admits(x: *const D, prompt: usize, max_new: usize) bool {
            if (prompt + max_new > x.m.context) return true;
            const p = x.pool orelse return false;
            return x.freeSlot() != null and p.fits(pages.pagesFor(prompt, max_new));
        }

        const Map = struct {
            x: *D,
            slot: usize,
            fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
                const m: *const Map = @ptrCast(@alignCast(ctx));
                try m.x.m.mapPages(m.x.e.s, m.slot, ids[from..], from);
            }
        };

        /// The lane's pages cover positions [0, end): pages taken from its promise as its context grows.
        fn reach(x: *D, l: *Lane, end: usize) !void {
            const p = if (x.pool) |*p| p else return error.NoPages;
            const n = pages.pagesOf(end);
            if (n <= l.lease.ids.items.len) return;
            var map: Map = .{ .x = x, .slot = l.slot };
            try p.cover(&l.lease, n, .{ .ctx = &map, .write = Map.write });
        }

        /// A free slot for the request, its pages promised now (taken as its rows need them).
        fn takeSlot(x: *D, lease: *kv.Lease, prompt: usize, max_new: usize) !usize {
            const p = if (x.pool) |*p| p else return error.NoPages;
            const slot = x.freeSlot() orelse return error.NoFreeSlot;
            try p.promise(lease, pages.pagesFor(prompt, max_new));
            return slot;
        }

        /// A prompt pass begins: a slot, its pages, the stream's rule and any saved prefix.
        fn opening(x: *D, s: *Stream) !*Lane {
            const p = s.prompt();
            if (p.len == 0) return error.EmptyPrompt;
            if (s.images.len > 0) try x.admitImages(s.images, p);
            if (p.len + @as(usize, s.max_new) > x.m.context) return error.PastContext;
            const got = try x.lanes.getOrPut(x.gpa, s);
            if (!got.found_existing) {
                var lease: kv.Lease = .{};
                const slot = x.takeSlot(&lease, p.len, s.max_new) catch |e| {
                    x.lanes.removeByPtr(got.key_ptr);
                    return e;
                };
                x.free[slot] = false;
                got.value_ptr.* = .{ .slot = slot, .last = x.slot_bufs[2 * slot].ptr, .rule = x.slot_bufs[2 * slot + 1].ptr, .lease = lease };
            }
            const l = got.value_ptr;
            errdefer x.dropLane(s);
            try x.reach(l, p.len);
            if (s.images.len > 0) try x.encodeImages(s, l);
            l.sampled = false;
            if (s.sampling) |sp| if (sp.temperature > 0) {
                const r = cuda.sample.Rule.from(lanes.gpu_rule.rule(sp));
                try mdl.put(x.d, x.e.s, l.rule, std.mem.asBytes(&r));
                l.rule_val = r;
                l.sampled = true;
            };
            s.cached = 0;
            l.fill = try x.resumeAt(s, l.slot, p.len);
            s.fill_at.store(@intCast(l.fill.?), .monotonic);
            return l;
        }

        fn resumeAt(x: *D, s: *Stream, slot: usize, prompt_len: usize) !usize {
            const raw = s.reuse.saved orelse return 0;
            if (@hasDecl(R, "keeps_copied_prefixes") and R.keeps_copied_prefixes) {
                const state: *const snapshot.Saved = @ptrCast(@alignCast(raw));
                if (state.at == s.reuse.at and state.at > 0 and state.at < prompt_len) {
                    try snapshot.restore(x.m, x.e.s, slot, state);
                    s.cached = state.at;
                    return state.at;
                }
            }
            s.reuse_failed = true;
            return 0;
        }

        pub const Snapshots = snapshot.Hooks(D);

        /// Images for a recipe with a tower served with --vision, their spans inside the prompt and the budget.
        fn admitImages(x: *const D, images: []const recipe.Image, p: []const u32) !void {
            if (Tower) |T| {
                const t = x.tower orelse return error.DenseServedWithoutVision;
                const vmark: ?u32 = if (@hasField(T, "video_ids")) (if (t.video_ids) |vi| vi[1] else null) else null;
                const budget: usize = @as(usize, t.limits.image_tokens) +
                    if (@hasField(T.Limits, "video_tokens")) @as(usize, t.limits.video_tokens) else 0;
                try Held.checkWithVideo(images, p, t.marks.image, vmark, budget);
            } else return error.DenseTextOnly;
        }

        /// The lane begins: its images through the tower in order, into its slot's feature rows.
        fn encodeImages(x: *D, s: *const Stream, l: *Lane) !void {
            if (Tower) |T| {
                l.held.deinit(x.gpa);
                if (l.feat_buf) |*fb| {
                    cuda.completion.drain(x.d, x.e.s, "the dense engine's lazy feature buffer did not drain");
                    fb.free();
                    l.feat_buf = null;
                }
                const base: u64 = if (@hasDecl(T, "lazy_features") and T.lazy_features) blk: {
                    var total_tokens: usize = 0;
                    for (s.images) |im| total_tokens += im.tokens;
                    const fb = try cuda.DeviceBuffer.alloc(x.d, @max(total_tokens * x.m.g.hidden * 2, 256));
                    l.feat_buf = fb;
                    break :blk fb.ptr;
                } else x.feats.items[l.slot].ptr;
                l.held = try Held.init(x.gpa, s.images, base, x.m.g.hidden);
                try l.held.encode(T, x.tower.?, x.e.s, s);
            } else return error.DenseTextOnly;
        }

        /// One chunk from `l.fill` to the next grid line or mark; true once the prompt's last row's logits are written.
        fn chunk(x: *D, s: *Stream, l: *Lane) !bool {
            const p = s.prompt();
            const at = l.fill.?;
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(at));
                return error.Cancelled;
            }
            var next_limit = p.len;
            for (s.reuse.marks) |mk| if (mk > at and mk < next_limit) {
                next_limit = mk;
            };
            var end = @min(next_limit, at + prompt_rows);
            const rem = next_limit - at;
            // Avoid tiny (<512-row) final tail chunks that stream full NVFP4 weights for poor amortization
            if (rem > prompt_rows and rem < prompt_rows + 512) {
                const bal = std.mem.alignForward(usize, (rem + 1) / 2, 128);
                if (bal < prompt_rows) end = at + bal;
            }
            const done = end == p.len;
            const need_taps = if (@hasDecl(R, "prompt_tap_reach")) (done or end > p.len -| (R.prompt_tap_reach + 1)) else true;
            try x.forwardOpts(&.{.{ .slot = l.slot, .p0 = at, .tokens = p[at..end], .images = l.held.intersect(at, end) }}, true, end - at - 1, @intFromBool(done), need_taps);
            if (x.tap_layers.len > 0 and need_taps) {
                x.tap_chunk_stream = s;
                x.tap_chunk_start = at;
                x.tap_chunk_rows = end - at;
                if (done) {
                    const rb = x.tapRowBytes();
                    try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(x.tap_last.?.ptr + l.slot * rb, x.tap_prompt.?.ptr + (end - at - 1) * rb, rb, x.e.s.handle), "cuMemcpyDtoDAsync");
                    l.last_prompt_pos = p.len - 1;
                }
            }
            if (done) try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.s.logits, x.m.g.vocab * 2, x.e.s.handle), "cuMemcpyDtoDAsync");
            if (done) if (l.feat_buf) |*fb| {
                try x.e.s.synchronize();
                fb.free();
                l.feat_buf = null;
                l.held.deinit(x.gpa);
            };
            s.fill_at.store(@intCast(end), .monotonic);
            l.fill = if (done) null else end;
            if (done) l.len = p.len;
            if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) hk.at(hk.ptr, s, @intCast(end));
            return done;
        }

        fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
            const x = self(ptr);
            const l = try x.opening(s);
            errdefer x.dropLane(s);
            while (!try x.chunk(s, l)) {}
        }

        fn prefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
            const x = self(ptr);
            if (!std.mem.eql(u32, x.tap_layers, taps) or x.tap_prompt == null) return error.FeatureTapUnavailable;
            const l = try x.opening(s);
            errdefer x.dropLane(s);
            while (true) {
                const start = l.fill.?;
                const done = try x.chunk(s, l);
                const rb: u32 = @intCast(x.tapRowBytes());
                try sink.take(sink.ptr, s, .{ .buffer = x.tap_prompt.?.ptr, .offset = 0, .rows = @intCast(x.tap_chunk_rows), .row_bytes = rb, .space = .device, .dtype = .bf16 }, start);
                if (done) break;
            }
        }

        fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
            try self(ptr).setTaps(taps);
        }

        fn featuresFn(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
            const x = self(ptr);
            if (count == 0 or !std.mem.eql(u32, x.tap_layers, taps)) return error.FeatureTapUnavailable;
            const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
            const rb: u32 = @intCast(x.tapRowBytes());
            if (count == 1 and l.last_prompt_pos != null and l.last_prompt_pos.? == start) {
                return .{ .buffer = x.tap_last.?.ptr, .offset = l.slot * rb, .rows = 1, .row_bytes = rb, .space = .device, .dtype = .bf16 };
            }
            if (x.tap_chunk_stream == s and start >= x.tap_chunk_start and start + count <= x.tap_chunk_start + x.tap_chunk_rows) {
                return .{ .buffer = x.tap_prompt.?.ptr, .offset = (start - x.tap_chunk_start) * rb, .rows = count, .row_bytes = rb, .space = .device, .dtype = .bf16 };
            }
            if (l.tap_gen != 0 and l.tap_gen == x.tap_step_gen and start >= l.tap_pos0 and start + count <= l.tap_pos0 + l.tap_rows) {
                return .{ .buffer = x.tap_step.?.ptr, .offset = (l.tap_row0 + (start - l.tap_pos0)) * rb, .rows = count, .row_bytes = rb, .space = .device, .dtype = .bf16 };
            }
            return error.FeatureTapUnavailable;
        }

        fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
            const x = self(ptr);
            const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
            const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
            errdefer x.dropLane(s);
            return x.chunk(s, l);
        }

        fn cancelPrefill(ptr: *anyopaque, s: *Stream) !void {
            const l = self(ptr).lanes.getPtr(s) orelse return;
            if (l.fill) |at| s.keepInterruptedPrefill(@intCast(at));
        }

        fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
            const x = self(ptr);
            const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
            if (position != l.len or l.fill != null) return error.PositionMismatch;
            const h = x.draws.handle();
            try x.draws.rows(l.sampled, l.rule, l.last, 0, 1, position, h.at, 0);
            return h.h;
        }

        fn value(x: *D, feed: be.Feed) !u32 {
            return switch (feed) {
                .value => |v| v,
                .handle => |h| x.draws.read(h),
            };
        }

        fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
            const x = self(ptr);
            const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
            const t = try x.value(feed);
            if (position != l.len + 1) return error.PositionMismatch;
            try x.reach(l, l.len + 1);
            try x.forward(&.{.{ .slot = l.slot, .p0 = l.len, .tokens = &.{t} }}, false, 0, 1);
            l.len += 1;
            const h = x.draws.handle();
            try x.draws.rows(l.sampled, l.rule, x.m.s.logits, 0, 1, position, h.at, 0);
            return h.h;
        }

        fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
            return self(ptr).draws.read(h);
        }

        fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
            const x = self(ptr);
            if (windows.len > round_rows) return error.RoundTooWide;
            const chains = try x.gpa.alloc(pass.Chain, windows.len);
            defer x.gpa.free(chains);
            var depth_buf: [round_rows]u32 = undefined;
            var anc_buf: [round_rows]u64 = undefined;
            var total: usize = 0;
            for (windows, chains) |w, *c| {
                if (w.held != 0) return error.NoHeldDrafts; // no draft head: every draft comes from the host
                if (w.masks.len != 0) return error.StructuresUnsupported;
                const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
                if (w.rows() > max_window) return error.WindowTooWide;
                l.base = l.len;
                l.rows.clearRetainingCapacity();
                try l.rows.append(x.gpa, w.pending);
                try l.rows.appendSlice(x.gpa, w.tokens);
                const n = l.rows.items.len;
                if (total + n > round_rows) return error.RoundTooWide;
                var tree_d: ?[]const u32 = null;
                var tree_a: ?[]const u64 = null;
                if (w.parents) |parents| {
                    if (!@hasDecl(R, "compactKv") or parents.len != n or parents[0] != -1) return error.ChainsOnly;
                    const ds = depth_buf[total..][0..n];
                    const am = anc_buf[total..][0..n];
                    ds[0] = 0;
                    am[0] = 1;
                    for (1..n) |r| {
                        const p = parents[r];
                        if (p < 0 or p >= @as(i32, @intCast(r))) return error.ChainsOnly;
                        const pu: usize = @intCast(p);
                        ds[r] = ds[pu] + 1;
                        am[r] = am[pu] | (@as(u64, 1) << @intCast(r));
                    }
                    for (w.positions, 0..) |pos, r| if (pos != l.base + ds[r] + 1) return error.PositionMismatch;
                    tree_d = ds;
                    tree_a = am;
                } else {
                    for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
                }
                try x.reach(l, l.base + n);
                c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items, .tree_depths = tree_d, .tree_anc = tree_a };
                total += n;
            }
            if (total > round_rows) return error.RoundTooWide;
            try x.forward(chains, false, 0, total);
            if (x.tap_layers.len > 0) x.tap_step_gen += 1;
            var at: usize = 0;
            for (windows) |w| {
                const l = x.lanes.getPtr(w.stream).?;
                const n = l.rows.items.len;
                if (x.tap_layers.len > 0) {
                    l.tap_gen = x.tap_step_gen;
                    l.tap_row0 = at;
                    l.tap_rows = n;
                    l.tap_pos0 = l.base;
                }
                @memset(x.draws.greedy[ring + at ..][0..n], !l.sampled);
                at += n;
            }
            var row_rules: [round_rows]cuda.sample.Rule = undefined;
            var row_metas: [round_rows]i32 = undefined;
            var all_sampled = total > 0;
            var any_sampled = false;
            at = 0;
            for (windows) |w| {
                const l = x.lanes.getPtr(w.stream).?;
                const n = l.rows.items.len;
                if (l.sampled) {
                    any_sampled = true;
                    for (0..n) |r| {
                        row_rules[at + r] = l.rule_val;
                        row_metas[at + r] = @intCast(w.positions[r] - 1);
                    }
                } else {
                    all_sampled = false;
                }
                at += n;
            }
            const fused_nf: ?u64 = if (all_sampled and @hasDecl(R, "headNonfinite")) R.headNonfinite(x.e) else null;
            if (total > 0 and fused_nf == null) try x.draws.pickRange(x.m.s.logits, 0, total, ring);
            if (any_sampled) {
                if (all_sampled) {
                    try x.draws.drawManyRows(row_rules[0..total], row_metas[0..total], x.m.s.logits, 0, total, ring);
                } else {
                    at = 0;
                    for (windows) |w| {
                        const l = x.lanes.getPtr(w.stream).?;
                        const n = l.rows.items.len;
                        if (l.sampled) {
                            try x.draws.drawManyRows(row_rules[at..][0..n], row_metas[at..][0..n], x.m.s.logits, at, n, ring + at);
                        }
                        at += n;
                    }
                }
            }
            var got: [round_rows]u32 = undefined;
            if (fused_nf) |nf_ptr| {
                try x.draws.tokensSampled(ring, got[0..total], nf_ptr);
            } else {
                try x.draws.tokens(ring, got[0..total]);
            }
            at = 0;
            for (windows, out) |w, o| {
                const l = x.lanes.getPtr(w.stream).?;
                const n = l.rows.items.len;
                @memcpy(o.sampled[0..n], got[at..][0..n]);
                @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
                l.len = l.base + n;
                at += n;
            }
        }

        fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            const x = self(ptr);
            for (windows, paths) |w, path| {
                const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
                if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
                var is_prefix = true;
                for (path, 0..) |r, j| {
                    if (r != j) is_prefix = false;
                    if (r >= l.rows.items.len or (j > 0 and r <= path[j - 1])) return error.ChainsOnly;
                }
                if (!is_prefix) {
                    if (path[0] != 0) return error.ChainsOnly;
                    if (@hasDecl(R, "compactKv")) {
                        try R.compactKv(x.e, l.slot, l.base, path);
                    } else return error.ChainsOnly;
                }
                l.len = l.base + path.len; // caches are positional: later rows overwrite what the rejected ones wrote
            }
        }

        /// No draft head: absorbing is a no-op, a request for drafts is refused by name (copies come from the host).
        fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
            for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
        }

        fn dropLane(x: *D, s: *const Stream) void {
            if (x.lanes.fetchRemove(s)) |entry| {
                var l = entry.value;
                // the tower's reads of the request's pixels and writes of the slot's rows end before either is reused
                if (l.held.spans.len > 0 or l.feat_buf != null) cuda.completion.drain(x.d, x.e.s, "the dense engine's image encode did not drain before its lane was dropped");
                if (l.feat_buf) |*fb| fb.free();
                l.held.deinit(x.gpa);
                if (x.pool) |*p| p.finish(&l.lease); // one CUDA stream: a later lease's writes queue behind these reads
                x.m.unmapPages(l.slot);
                x.free[l.slot] = true;
                l.rows.deinit(x.gpa);
                if (x.lanes.count() == 0) x.report();
            }
        }

        /// The idle server's line: nothing promised, every page free.
        fn report(x: *const D) void {
            if (@import("builtin").is_test) return;
            const p = x.pool orelse return;
            const c = p.census();
            const ok = p.idle() and c.free == c.total;
            std.log.info("kv pool idle{s}: promised {d}, free {d} == total {d}", .{ if (ok) "" else " (UNEVEN)", c.promised, c.free, c.total });
        }

        fn release(ptr: *anyopaque, s: *Stream) void {
            self(ptr).dropLane(s);
        }
    };
}
