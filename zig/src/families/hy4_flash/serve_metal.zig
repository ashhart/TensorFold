//! Hy4-flash behind the lane engine on Metal
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const target = @import("metal_model.zig");
const dfly = @import("metal_draft.zig");
const index = @import("metal_index.zig");
const engram = @import("engram.zig");
pub const serve_window = @import("serve_window.zig");
const rows_of = @import("serve_rows.zig");
const media = @import("serve_media.zig");
pub const vision = @import("metal_vision.zig");
pub const vision_config = @import("vision_config.zig");
pub const snapshot = @import("serve_snapshot.zig");
pub const snapshot_layout = @import("serve_snapshot_layout.zig");
pub const cache_slots = @import("cache_slots.zig");
pub const serve_draft = @import("serve_draft.zig");
const be = lanes.backend;

pub const key_width = 576; // BF16 words in a latent KV slot: 512 latent + 64 rope
pub const window: u32 = 512; // the sliding layers' keys
pub const prompt_rows = cache_slots.prompt_rows; // Metal.chunk at most
pub const max_window = cache_slots.max_window;
pub const draft_stride: u32 = 2560; // a draft row's keys at most: a recalled list (2,048) and its own rows

pub const Options = struct {
    capacity: u32, // slots a stream's caches hold (a multiple of 512)
    vision: ?vision_config.Limits = null, // null: text only
    drafts: bool = true, // false (--no-drafts): skip DFly2 weights, frame and scratch
};

pub const ReleaseHook = struct {
    ctx: *anyopaque,
    kept: *const fn (ctx: *anyopaque, s: *lanes.Stream, stands: u32) void,
};

/// One stream's caches.
pub const Cache = struct {
    kv: []mtl.Buffer,
    token_keys: []?mtl.Buffer,
    group_keys: []?mtl.Buffer,
    len: u32 = 0, // slots written and kept
    base: u32 = 0, // the position in the sliding layers' slot 0 (serve_window.zig)
    hist: std.ArrayList(u32) = .empty, // the token at each kept slot
    held: [max_window]u32 = @splat(0),
    nheld: u32 = 0,
    logits: []u16, // the last pass's last row
    anchor: u32 = 0, // the row of the last pass whose final hidden the drafter reads (with no kept rows given)
    pictures: ?media.Pictures = null,
    selected: bool = false, // the last pass's sparse layers attended recalled lists

    /// A slot's time, height and width: its own number until the first picture.
    pub fn position(self: *const Cache, slot: u32) [3]i32 {
        return if (self.pictures) |*p| p.placed.position(slot) else @splat(@intCast(slot));
    }

    pub fn deinit(self: *Cache, gpa: std.mem.Allocator) void {
        if (self.pictures) |*p| p.deinit(gpa);
        for (self.kv) |b| b.deinit();
        for (self.token_keys) |b| if (b) |x| x.deinit();
        for (self.group_keys) |b| if (b) |x| x.deinit();
        gpa.free(self.kv);
        gpa.free(self.token_keys);
        gpa.free(self.group_keys);
        gpa.free(self.logits);
        self.hist.deinit(gpa);
    }
};

pub const Metal = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    model: target.Model,
    vision: ?*vision.Vision = null,
    draft_state: ?serve_draft.State = null,
    frame: target.Frame,
    capacity: u32,
    /// Rows a prompt chunk takes: EXL3 experts decode once a chunk, so theirs is twice as long.
    chunk: u32,
    vocab: u32,
    pad: u32,
    mask_token: u32,
    sliding: []bool,
    lanes: []target.LayerCache,
    positions: mtl.Buffer,
    writes: mtl.Buffer,
    slide_writes: mtl.Buffer,
    slide_keys: mtl.Buffer,
    slide_counts: mtl.Buffer,
    sparse_keys: mtl.Buffer,
    sparse_counts: mtl.Buffer,
    slide_ranges: mtl.Buffer,
    sparse_ranges: mtl.Buffer,
    tiles: mtl.Buffer,
    scores: mtl.Buffer,
    ix_tokens: []?mtl.Buffer,
    ix_counts: []?mtl.Buffer,
    ahead: ?@import("lookup_rows.zig").Ahead = null,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *Cache) = .empty,
    kept: ?*Cache = null, // the last released stream's caches, for a prompt that shares their prefix
    costs: [max_window]lanes.allocate.Cost = undefined,
    draft_ms: f64 = 0,
    release_hook: ?ReleaseHook = null, // the conversation store gets the committed reply end before the live cache is parked
    releasing: ?struct { stream: *lanes.Stream, cache: *Cache } = null, // detached cache exposed only during release_hook
    /// The residency set's hook: caches made after the set is built join it.
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, options: Options) !*Metal {
        try cache_slots.check(options.capacity);
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        out.* = undefined;
        out.gpa = gpa;
        out.device = device;
        out.queue = queue;
        out.capacity = options.capacity;
        out.caches = .empty;
        out.kept = null;
        out.release_hook = null;
        out.releasing = null;
        out.draft_state = null;
        out.draft_ms = 0;
        out.follow = null;
        out.ahead = null;
        out.model = try target.Model.open(gpa, io, device, dir);
        errdefer out.model.deinit();
        out.vision = if (options.vision) |limits| try vision.Vision.open(gpa, io, device, dir, limits) else null;
        errdefer if (out.vision) |v| v.deinit();
        const t = out.model.host.config.value.text_config;
        out.vocab = t.vocab_size;
        out.pad = t.engram_pad_id;
        out.mask_token = out.model.host.config.value.dfly_mask_token_id;
        var opened_draft: ?dfly.Draft = if (options.drafts) try dfly.Draft.open(gpa, device, &out.model.host) else null;
        errdefer if (opened_draft) |*d| d.deinit();
        if (out.model.host.bits == 16) try out.model.releaseCheckpoint();
        if (opened_draft) |*d| if (d.drafts() >= max_window) return error.Hy4DraftTooWide;
        out.chunk = if (out.model.host.experts == .exl3 or out.model.host.experts == .fitq2) prompt_rows else prompt_rows / 2;
        out.frame = try target.Frame.init(gpa, device, &out.model, out.chunk, index.keys_a_row);
        errdefer out.frame.deinit();
        const layers = out.model.blocks.len;
        const opts = mtl.ResourceOptions.shared;
        const C = options.capacity;
        out.positions = try device.buffer(prompt_rows * 3 * 4, opts);
        errdefer out.positions.deinit();
        out.writes = try device.buffer(prompt_rows * 4, opts);
        errdefer out.writes.deinit();
        out.slide_writes = try device.buffer(prompt_rows * 4, opts);
        errdefer out.slide_writes.deinit();
        out.slide_keys = try device.buffer(prompt_rows * window * 4, opts);
        errdefer out.slide_keys.deinit();
        out.slide_counts = try device.buffer(prompt_rows * 4, opts);
        errdefer out.slide_counts.deinit();
        out.sparse_keys = try device.buffer(prompt_rows * index.keys_a_row * 4, opts);
        errdefer out.sparse_keys.deinit();
        out.sparse_counts = try device.buffer(prompt_rows * 4, opts);
        errdefer out.sparse_counts.deinit();
        out.slide_ranges = try device.buffer(prompt_rows * 8, opts);
        errdefer out.slide_ranges.deinit();
        out.sparse_ranges = try device.buffer(prompt_rows * 8, opts);
        errdefer out.sparse_ranges.deinit();
        out.tiles = try device.buffer(C / 32 * 4, opts);
        errdefer out.tiles.deinit();
        for (out.tiles.slice(u32, C / 32), 0..) |*x, i| x.* = @intCast(32 * i);
        out.scores = try device.buffer(index.Cache.scoreBytes(out.chunk, C), mtl.ResourceOptions.private);
        errdefer out.scores.deinit();
        out.sliding = try gpa.alloc(bool, layers);
        errdefer gpa.free(out.sliding);
        out.lanes = try gpa.alloc(target.LayerCache, layers);
        errdefer gpa.free(out.lanes);
        out.ix_tokens = try gpa.alloc(?mtl.Buffer, layers);
        errdefer gpa.free(out.ix_tokens);
        out.ix_counts = try gpa.alloc(?mtl.Buffer, layers);
        errdefer gpa.free(out.ix_counts);
        var made_ix: usize = 0;
        errdefer for (out.ix_tokens[0..made_ix], out.ix_counts[0..made_ix]) |tx, cx| {
            if (tx) |b| b.deinit();
            if (cx) |b| b.deinit();
        };
        for (0..layers) |l| {
            const slide = t.layer_types[l] == .sliding_attention;
            out.sliding[l] = slide;
            out.ix_tokens[l] = if (slide) null else try device.buffer(@as(usize, prompt_rows) * index.keys_a_row * 4, opts);
            errdefer if (out.ix_tokens[l]) |b| b.deinit();
            out.ix_counts[l] = if (slide) null else try device.buffer(prompt_rows * 4, opts);
            out.lanes[l] = .{
                .rows = .{
                    .positions = .{ .buffer = out.positions },
                    .write_slots = .{ .buffer = if (slide) out.slide_writes else out.writes },
                    .retained = .{ .buffer = if (slide) out.slide_keys else out.sparse_keys },
                    .counts = .{ .buffer = if (slide) out.slide_counts else out.sparse_counts },
                    .cache = .{ .buffer = out.positions }, // bound to a stream's caches before each pass
                    .capacity = if (slide) serve_window.capacity(C) else C,
                    .ranges = .{ .ranges = .{ .buffer = if (slide) out.slide_ranges else out.sparse_ranges }, .tiles = .{ .buffer = out.tiles } },
                },
                .key_stride = if (slide) window else index.keys_a_row,
            };
            made_ix += 1;
        }
        if (opened_draft) |draft| {
            out.draft_state = try serve_draft.State.finish(gpa, device, &out.model, draft, out.sliding, C, out.positions);
            opened_draft = null;
        }
        return out;
    }

    pub fn deinit(self: *Metal) void {
        var it = self.caches.valueIterator();
        while (it.next()) |c| {
            c.*.deinit(self.gpa);
            self.gpa.destroy(c.*);
        }
        self.caches.deinit(self.gpa);
        if (self.kept) |c| {
            c.deinit(self.gpa);
            self.gpa.destroy(c);
        }
        if (self.draft_state) |*ds| ds.deinit(self.gpa);
        for (self.ix_tokens) |b| if (b) |x| x.deinit();
        for (self.ix_counts) |b| if (b) |x| x.deinit();
        for ([_]mtl.Buffer{ self.positions, self.writes, self.slide_writes, self.slide_keys, self.slide_counts, self.sparse_keys, self.sparse_counts, self.slide_ranges, self.sparse_ranges, self.tiles, self.scores }) |b| b.deinit();
        self.gpa.free(self.ix_tokens);
        self.gpa.free(self.ix_counts);
        self.gpa.free(self.lanes);
        self.gpa.free(self.sliding);
        self.frame.deinit();
        if (self.vision) |v| v.deinit();
        self.model.deinit();
        self.queue.deinit();
        self.device.deinit();
        self.gpa.destroy(self);
    }

    /// Every Metal buffer the model, drafter, frames, pass state and kept caches hold, for one residency set.
    pub fn residentBuffers(self: *Metal, list: *std.ArrayList(mtl.Buffer)) !void {
        return @import("serve_resident.zig").buffers(self, list);
    }

    /// Bytes one stream's caches take at `capacity` slots.
    pub fn cacheBytes(self: *const Metal, capacity: u32) u64 {
        var sparse: u64 = 0;
        for (self.sliding) |s| sparse += @intFromBool(!s);
        return serve_window.slotsHeld(sparse, self.sliding.len, capacity) * key_width * 2 + sparse * (index.Cache.tokenBytes(serve_window.capacity(capacity)) + index.Cache.groupBytes(capacity));
    }

    pub fn newCache(self: *Metal) !*Cache {
        const c = try self.gpa.create(Cache);
        errdefer self.gpa.destroy(c);
        const layers = self.sliding.len;
        const opts = mtl.ResourceOptions.private;
        const kv = try self.gpa.alloc(mtl.Buffer, layers);
        errdefer self.gpa.free(kv);
        const tk = try self.gpa.alloc(?mtl.Buffer, layers);
        errdefer self.gpa.free(tk);
        const gk = try self.gpa.alloc(?mtl.Buffer, layers);
        errdefer self.gpa.free(gk);
        @memset(tk, null);
        @memset(gk, null);
        var made: usize = 0;
        errdefer for (kv[0..made], tk[0..made], gk[0..made]) |b, x, y| {
            b.deinit();
            if (x) |v| v.deinit();
            if (y) |v| v.deinit();
        };
        for (0..layers) |l| {
            kv[l] = try self.device.buffer(serve_window.bytes(self, l), opts);
            if (!self.sliding[l]) {
                tk[l] = try self.device.buffer(index.Cache.tokenBytes(serve_window.capacity(self.capacity)), opts);
                gk[l] = try self.device.buffer(index.Cache.groupBytes(self.capacity), opts);
            }
            made += 1;
        }
        c.* = .{ .kv = kv, .token_keys = tk, .group_keys = gk, .logits = try self.gpa.alloc(u16, self.vocab) };
        // touch every page now: a fresh buffer's first GPU writes otherwise cost seconds inside a request
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.queue.commandBuffer();
        const blit = cb.blit();
        for (kv, tk, gk) |k, t, x| {
            blit.fill(k, 0, k.length(), 0);
            for ([_]?mtl.Buffer{ t, x }) |o| if (o) |b| blit.fill(b, 0, b.length(), 0);
        }
        blit.end();
        cb.commit();
        cb.wait();
        if (self.follow) |f| for (0..layers) |l| {
            f.join(f.ctx, kv[l]);
            if (tk[l]) |b| f.join(f.ctx, b);
            if (gk[l]) |b| f.join(f.ctx, b);
        };
        return c;
    }

    /// Point the layers' caches at `c` for the next pass.
    pub fn bind(self: *Metal, c: *const Cache) void {
        for (self.lanes, 0..) |*lane, l| {
            lane.rows.cache = .{ .buffer = c.kv[l] };
            lane.index = if (self.sliding[l]) null else .{
                .token_keys = .{ .buffer = c.token_keys[l].? },
                .token_slots = .{ .buffer = self.slide_writes },
                .token_base = c.base,
                .token_capacity = serve_window.capacity(self.capacity),
                .group_keys = .{ .buffer = c.group_keys[l].? },
                .capacity = self.capacity,
                .scores = .{ .buffer = self.scores },
                .score_groups = self.capacity / 4,
                .tokens = .{ .buffer = self.ix_tokens[l].? },
                .counts = .{ .buffer = self.ix_counts[l].? },
            };
        }
        if (self.draft_state) |*ds| ds.bind(c);
    }

    /// One target pass over `tokens` at the cache's end: every row's logits when `all`, else the last row's.
    pub fn pass(self: *Metal, c: *Cache, tokens: []const u32, all: bool) !void {
        return self.passBefore(c, tokens, all, &.{});
    }

    /// `pass`, with the tokens the next one takes: their lookup rows are read while the GPU works.
    pub fn passBefore(self: *Metal, c: *Cache, tokens: []const u32, all: bool, next: []const u32) !void {
        const n: u32 = @intCast(tokens.len);
        if (n == 0 or n > self.chunk) return error.BadHy4Pass;
        const start = c.len;
        if (start + n > self.capacity) return error.Hy4ContextFull;
        try rows_of.stage(self, c, start, tokens);
        try serve_window.makeRoom(self, c, n);
        self.bind(c);
        try rows_of.layout(self, c, start, n);
        self.frame.last_logits = !all and n > 1;
        defer self.frame.last_logits = false;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        defer self.frame.embedded = false;
        if (c.pictures) |*p| if (p.placed.touches(start, n)) {
            const first = self.queue.commandBuffer();
            const embed = first.compute(.concurrent);
            try self.model.embedRows(embed, self.frame.ids, self.frame.streams[0], n * @import("ihc.zig").streams);
            embed.end();
            first.commit();
            first.wait();
            if (first.failure() != null) return error.Hy4GpuFailed;
            try media.splice(self, p, start, n);
            self.frame.embedded = true;
        };
        const cb = self.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        _ = self.model.encode(e, &self.frame, self.lanes) catch |err| {
            e.end();
            return err;
        };
        e.end();
        cb.commit();
        rows_of.prepare(self, c, start, tokens, next);
        cb.wait();
        if (cb.failure()) |why| {
            std.log.err("hy4: target pass failed: {s}", .{why});
            return error.Hy4GpuFailed;
        }
        c.len += n;
        try c.hist.appendSlice(self.gpa, tokens);
        c.anchor = n - 1;
        c.selected = self.frame.index.selects();
        const rows: usize = if (self.frame.last_logits) 1 else n;
        @memcpy(c.logits, self.frame.logits.buffer.slice(u16, rows * self.vocab)[(rows - 1) * self.vocab ..][0..self.vocab]);
    }

    fn logitsRow(self: *const Metal, r: usize) []const u16 {
        return self.frame.logits.buffer.slice(u16, (r + 1) * self.vocab)[r * self.vocab ..][0..self.vocab];
    }

    pub fn draftCount(self: *const Metal) u32 {
        return if (self.draft_state) |*ds| ds.drafts() else 0;
    }

    pub fn draftWidth(self: *const Metal) u32 {
        return if (self.draft_state) |*ds| ds.draft.width else 0;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        const drafted = self.draft_state != null;
        return .{
            .exact_width = if (drafted) max_window else 1,
            .mtp = drafted,
            .speculate = drafted,
            .speculate_early = false,
            .drafts = self.draftCount(),
            .window_costs = if (drafted) &self.costs else self.costs[0..1],
            .mtp_step_ms = if (drafted) self.draft_ms else 0,
            .max_streams = 1,
            .streams_exact = true,
        };
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn cacheOf(self: *Metal, s: *lanes.Stream) !*Cache {
        if (self.caches.get(s)) |c| return c;
        if (self.releasing) |r| if (r.stream == s) return r.cache;
        return error.UnknownHy4Stream;
    }

    /// A prompt chunk, the verify widths and a draft once, timing each width for the lane core's depth rule.
    pub fn warm(self: *Metal) !void {
        const c = try self.newCache();
        errdefer {
            c.deinit(self.gpa);
            self.gpa.destroy(c);
        }
        var ids: [prompt_rows]u32 = undefined;
        for (&ids, 0..) |*x, i| x.* = @intCast(1000 + i * 37 % 20000);
        ids[0] = 120000;
        try self.pass(c, ids[0..self.chunk], false);
        const widths: usize = if (self.draft_state != null) max_window else 1;
        for (1..widths + 1) |width| {
            var times: [3]f64 = undefined;
            for (&times) |*tm| {
                const t0 = mtl.clock.seconds();
                try self.pass(c, ids[0..width], true);
                tm.* = mtl.clock.seconds() - t0;
                c.len -= @intCast(width);
                c.hist.items.len -= width;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            self.costs[width - 1] = .{ .width = @intCast(width), .ms = 1000 * times[1] };
        }
        if (self.draft_state != null) {
            try self.runDraft(c, c.anchor, ids[1], 3); // the first draft compiles its pipelines
            const t0 = mtl.clock.seconds();
            try self.runDraft(c, c.anchor, ids[1], 3);
            self.draft_ms = 1000 * (mtl.clock.seconds() - t0) / 3;
        }
        // every page of the caches touched once, then kept for the first stream
        c.len = 0;
        c.hist.items.len = 0;
        c.nheld = 0;
        self.kept = c;
        if (self.draft_state != null) {
            std.log.info("hy4: window ms by width {d:.1} {d:.1} {d:.1} {d:.1} {d:.1} {d:.1}, draft {d:.2} ms a token", .{ self.costs[0].ms, self.costs[1].ms, self.costs[2].ms, self.costs[3].ms, self.costs[4].ms, self.costs[5].ms, self.draft_ms });
        } else {
            std.log.info("hy4: no-drafts window ms {d:.1}", .{self.costs[0].ms});
        }
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        return snapshot.prefill(cast(ptr), s);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        const c = try self.cacheOf(s);
        if (position != c.len) return error.InvalidHy4Position;
        return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const self = cast(ptr);
        const c = try self.cacheOf(s);
        if (position != c.len) return error.InvalidHy4Position;
        return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, mask);
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        const c = try self.cacheOf(s);
        if (position != c.len + 1) return error.InvalidHy4Position;
        const token: u32 = switch (f) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        c.nheld = 0;
        try self.pass(c, &.{token}, false);
        return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, &.{});
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        if (handle >= cast(ptr).vocab) return error.InvalidHy4Token;
        return @intCast(handle);
    }

    fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) !lanes.LogprobRow {
        const self = cast(ptr);
        const l = (try self.cacheOf(s)).logits;
        return row(l, @intCast(@import("greedy_key.zig").argmax(l)), s.logprobs orelse 0);
    }

    /// The window's pending token and drafts in one pass, every row drawn; `keep` rolls the rest back.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        const words = (self.vocab + 31) / 32;
        if (windows.len != out.len) return error.InvalidHy4Windows;
        for (windows, out) |w, o| {
            const rows = w.rows();
            if (rows > max_window or w.parents != null or o.sampled.len != rows or o.drafts.len != rows - 1) return error.UnsupportedHy4Window;
            const c = try self.cacheOf(w.stream);
            if (w.held > c.nheld) return error.Hy4DraftsNotHeld;
            for (w.positions, 0..) |p, r| if (p != c.len + r + 1) return error.InvalidHy4Position;
            var ids: [max_window]u32 = undefined;
            ids[0] = w.pending;
            @memcpy(ids[1..][0..w.held], c.held[0..w.held]);
            @memcpy(ids[1 + w.held ..][0..w.tokens.len], w.tokens);
            c.nheld = 0;
            try self.pass(c, ids[0..rows], true);
            @memcpy(o.drafts, ids[1..rows]);
            for (0..rows) |r| {
                const l = self.logitsRow(r);
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                o.sampled[r] = try lanes.sampling_row.draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
                if (o.rows.len == rows) o.rows[r] = row(l, o.sampled[r], w.stream.logprobs orelse 0);
            }
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        for (windows, paths) |w, path| {
            const c = try self.cacheOf(w.stream);
            for (path, 0..) |r, i| if (r != i) return error.UnsupportedHy4Tree;
            const rows: u32 = @intCast(w.rows());
            if (path.len == 0 or path.len > rows or rows > c.len) return error.UnsupportedHy4Window;
            c.len = c.len - rows + @as(u32, @intCast(path.len));
            c.hist.items.len = c.len;
            c.anchor = @intCast(path.len - 1);
        }
    }

    /// DFly2 from the anchor row's final hidden
    pub fn runDraft(self: *Metal, c: *Cache, anchor_row: u32, bonus: u32, depth: u32) !void {
        return @import("serve_draft.zig").run(self, c, anchor_row, bonus, depth);
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const self = cast(ptr);
        for (requests) |r| {
            const c = try self.cacheOf(r.stream);
            c.nheld = 0;
            var anchor_row = c.anchor;
            if (r.rows) |rows| {
                if (rows.len == 0) return error.UnsupportedHy4Window;
                for (rows, 0..) |x, i| if (x != i) return error.UnsupportedHy4Tree;
                anchor_row = rows[rows.len - 1];
            }
            const bonus: u32 = if (r.follow.len > 0) r.follow[r.follow.len - 1] else switch (r.first orelse return error.NoFirstToken) {
                .value => |v| v,
                .handle => |hd| @intCast(hd),
            };
            if (r.position != @as(u64, c.len) + 1) return error.InvalidHy4Position;
            try self.runDraft(c, anchor_row, bonus, r.depth);
        }
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const c = try cast(ptr).cacheOf(s);
        if (out.len > c.nheld) return error.Hy4DraftsNotHeld;
        @memcpy(out, c.held[0..out.len]);
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = cast(ptr);
        const cache = (self.caches.fetchRemove(s) orelse return).value;
        defer {
            if (self.kept) |k| {
                k.deinit(self.gpa);
                self.gpa.destroy(k);
            }
            cache.nheld = 0;
            self.kept = cache;
        }
        if (self.release_hook) |hook| {
            if (s.finished and s.reason != .cancelled and s.reason != .@"error") {
                self.releasing = .{ .stream = s, .cache = cache };
                defer self.releasing = null;
                hook.kept(hook.ctx, s, cache.len);
            }
        }
    }
};

const row = lanes.logprob.bf16Row;
