//! The Metal target graph. Lane-owned cache buffers and retained slots are supplied for each layer.
const std = @import("std");
const mtl = @import("metal");
const source = @import("kernel_sources");
const aff = @import("../../core/row_projection.zig");
const load = @import("loader.zig");
const weights = @import("model_weights.zig");
const dense = @import("metal_dense.zig");
const bf16 = @import("metal_bf16.zig");
const fitq2 = @import("metal_fitq2_experts.zig");
const routed = @import("metal_routed.zig");
const memory = @import("metal_engram.zig");
const engram = @import("engram.zig");
const ihc = @import("ihc.zig");
const index = @import("metal_index.zig");

pub const Ref = dense.Ref;

const Block = struct {
    attention: dense.Attention,
    feed: union(enum) { dense: dense.Feed, routed: routed.Layer },
    memory: ?memory.Layer,

    fn upload(a: std.mem.Allocator, device: mtl.Device, host: *load.Loaded, i: u32, use_tensors: bool, fitq2_store: ?*fitq2.Store) !Block {
        const config = host.config.value.text_config;
        var w = try weights.TargetLayer.read(a, host, i, .{ .rank = 0, .world = 1 }, 1);
        defer w.deinit(a);
        var attention = try dense.Attention.uploadForModel(a, device, &w, config, use_tensors);
        errdefer attention.deinit();
        var mem = if (w.memory) |*v| try memory.Layer.uploadForModel(a, device, v, config.hidden_size, config.engram_fp8_embedding, use_tensors) else null;
        errdefer if (mem) |*v| v.deinit();
        return .{
            .attention = attention,
            .feed = switch (w.feed) {
                .dense => .{ .dense = try dense.Feed.uploadForModel(a, device, &w, use_tensors) },
                .routed => .{ .routed = try routed.Layer.uploadForModel(a, device, &w, config, use_tensors, fitq2_store, i) },
            },
            .memory = mem,
        };
    }

    pub fn deinit(self: *Block) void {
        if (self.memory) |*v| v.deinit();
        switch (self.feed) {
            inline else => |*v| v.deinit(),
        }
        self.attention.deinit();
    }
};

const Head = struct {
    owned: dense.Buffers,
    embedding: union(enum) { affine: aff.Weights, bf16: bf16.EmbedTable },
    vocab: dense.Linear,
    norm: mtl.Buffer,
    merge: dense.Merge,
    lookup: ?mtl.Pipeline,

    fn upload(a: std.mem.Allocator, device: mtl.Device, w: weights.Head, tensors: bool) !Head {
        var b: dense.Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        var lookup: ?mtl.Pipeline = null;
        errdefer if (lookup) |p| p.deinit();
        const embedding: @FieldType(Head, "embedding") = switch (w.embedding) {
            .exl3 => return error.Hy4EmbeddingMustBeBf16,
            .bf16 => |t| .{ .bf16 = .{ .w = try b.upload(t.bytes), .vocab = @intCast(t.shape[0]), .hidden = @intCast(t.shape[1]) } },
            .affine => |m| blk: {
                const lib = try mtl.Library.fromSource(device, source.embed_norm, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const name: [:0]const u8 = switch (m.bits) {
                    4 => "tf_embed_b4_g64",
                    6 => "tf_embed_b6_g64",
                    8 => "tf_embed_b8_g64",
                    else => return error.BadHy4EmbedBits,
                };
                lookup = try mtl.Pipeline.init(device, lib, name, false);
                break :blk .{ .affine = try b.matrix(m) };
            },
        };
        var out: Head = .{
            .owned = undefined,
            .embedding = embedding,
            .vocab = try b.linear(w.lm_head, tensors),
            .norm = try b.upload(w.norm.bytes),
            .merge = try dense.Merge.upload(&b, w.merge),
            .lookup = lookup,
        };
        out.owned = b;
        return out;
    }

    pub fn deinit(self: *Head) void {
        if (self.lookup) |p| p.deinit();
        self.owned.clear();
    }

    fn embed(self: Head, ops: *const dense.Kernels, e: mtl.ComputeEncoder, ids: Ref, out: Ref, rows: u32) !void {
        switch (self.embedding) {
            .bf16 => |w| {
                const k = &(ops.bf16 orelse return error.Hy4Bf16KernelsMissing);
                try k.embed(e, w, .{ .buffer = ids.buffer, .offset = ids.offset }, .{ .buffer = out.buffer, .offset = out.offset }, rows);
            },
            .affine => |w| {
                e.setPipeline(self.lookup.?);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(w.w, w.w_off, 1);
                e.setBuffer(w.scales, w.s_off, 2);
                e.setBuffer(w.biases, w.b_off, 3);
                e.setValue(@as(i32, @intCast(w.k)), 4);
                e.setBuffer(out.buffer, out.offset, 5);
                const per: usize = switch (w.bits) {
                    4 => 2,
                    6 => 4,
                    else => 1,
                };
                e.dispatchThreads(mtl.Size.of(w.k / per, rows, 1), mtl.Size.of(128, 1, 1));
            },
        }
    }
};

const Upload = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    host: *load.Loaded,
    linears: bool,
    tensors: bool,
    fitq2_store: ?*fitq2.Store,

    pub fn uploadHead(self: Upload) !Head {
        return Head.upload(self.a, self.device, try weights.Head.read(self.host, 1), self.linears);
    }

    pub fn uploadBlock(self: Upload, i: u32) !Block {
        return Block.upload(self.a, self.device, self.host, i, self.tensors, self.fitq2_store);
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    host: load.Loaded,
    fitq2: ?*fitq2.Store = null,
    blocks: []Block,
    head: Head,
    common: dense.Kernels,
    routed: routed.Kernels,
    memory: memory.Kernels,
    /// The sparse layers' compressed indexer (used when a lane cache carries index state).
    index: index.Kernels,

    pub fn open(a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Model {
        var host = try load.Loaded.open(a, io, dir);
        errdefer host.close();
        const t = host.config.value.text_config;
        var common = try dense.Kernels.loadForModel(a, device, t, host.bits);
        errdefer common.deinit();
        if (host.exl3_dense) common.exl3 = try @import("metal_exl3_linears.zig").Kernels.load(device);
        if (host.experts == .exl3 or host.experts == .bf16 or host.experts == .fitq2) if (common.projections.nax) |*n| try n.loadLists(a, device);
        const fitq2_store: ?*fitq2.Store = if (host.experts == .fitq2) try fitq2.Store.open(a, io, dir) else null;
        errdefer if (fitq2_store) |s| s.deinit();
        var route = try routed.Kernels.loadForModel(a, device, t, host.bits, host.experts);
        errdefer route.deinit();
        var mem = try memory.Kernels.load(device);
        errdefer mem.deinit();
        var ix = try index.Kernels.load(a, device);
        errdefer ix.deinit();
        const upload = @import("metal_upload.zig");
        const keep = try upload.retained(a, &host.checkpoint, t.engram_layer_ids, try memory.placement() == .nvme, host.bits == 16);
        defer a.free(keep);
        var head: Head = undefined;
        const blocks = try a.alloc(Block, t.num_hidden_layers);
        errdefer a.free(blocks);
        try upload.run(&host.checkpoint, keep, Upload{
            .a = a,
            .device = device,
            .host = &host,
            .linears = common.linears != null,
            .tensors = common.tensors != null,
            .fitq2_store = fitq2_store,
        }, &head, blocks);
        return .{
            .allocator = a,
            .host = host,
            .fitq2 = fitq2_store,
            .blocks = blocks,
            .head = head,
            .common = common,
            .routed = route,
            .memory = mem,
            .index = ix,
        };
    }

    /// Release non-retained checkpoint pages (keeping mapped Engram dependencies), e.g. after draft upload.
    pub fn releaseCheckpoint(self: *Model) !void {
        const upload = @import("metal_upload.zig");
        const t = self.host.config.value.text_config;
        const keep = try upload.retained(self.allocator, &self.host.checkpoint, t.engram_layer_ids, try memory.placement() == .nvme, self.host.bits == 16);
        defer self.allocator.free(keep);
        self.host.checkpoint.releaseExcept(keep);
    }

    pub fn deinit(self: *Model) void {
        for (self.blocks) |*block| block.deinit();
        self.allocator.free(self.blocks);
        if (self.fitq2) |s| s.deinit();
        self.head.deinit();
        self.memory.deinit();
        self.index.deinit();
        self.routed.deinit();
        self.common.deinit();
        self.host.close();
        self.* = undefined;
    }

    pub fn encode(self: *Model, e: mtl.ComputeEncoder, frame: *Frame, cache: []const LayerCache) !Ref {
        if (frame.rows == 0 or cache.len != self.blocks.len) return error.BadHy4MetalFrame;
        var x = frame.streams[0];
        var y = frame.streams[1];
        if (!frame.embedded) {
            try self.embedRows(e, frame.ids, x, frame.rows * ihc.streams);
            e.barrier();
        }
        var mem_ix: usize = 0;
        // each sub-block's tail writes the next collapse's partials (an Engram layer between them recomputes them)
        var ready = false;
        var headed = false;
        for (self.blocks, cache, 0..) |*block, lane, bi| {
            if (block.memory) |*m| {
                try self.memory.forward(&self.common, e, m, &frame.memory[mem_ix], x, y, frame.rows);
                e.barrier();
                std.mem.swap(Ref, &x, &y);
                mem_ix += 1;
                ready = false;
                headed = false;
            }
            try frame.common.bind(frame.rows, block.attention.heads, lane.key_stride);
            const feed_merge = switch (block.feed) {
                .dense => |*w| w.merge,
                .routed => |*w| w.merge,
            };
            const feed_gain = switch (block.feed) {
                .dense => |*w| w.norm,
                .routed => |*w| w.input_norm,
            };
            // decode passes run each tail with the next collapse's head in one launch
            const fuse = dense.Kernels.fusedSeams(frame.rows);
            var rows = lane.rows;
            if (lane.index) |c| if (block.attention.index != null) {
                rows.index = .{ .kernels = &self.index, .scratch = &frame.index, .cache = c };
            };
            try self.common.attendSeam(e, &block.attention, &frame.common, rows, x, y, .{ .ready = ready, .headed = headed, .next = feed_merge, .next_gain = if (fuse) feed_gain else null });
            e.barrier();
            std.mem.swap(Ref, &x, &y);
            const next: ?dense.Merge = if (bi + 1 < self.blocks.len)
                (if (self.blocks[bi + 1].memory != null) null else self.blocks[bi + 1].attention.merge)
            else
                self.head.merge;
            const next_gain: ?mtl.Buffer = if (!fuse or next == null) null else if (bi + 1 < self.blocks.len) self.blocks[bi + 1].attention.norm else self.head.norm;
            switch (block.feed) {
                .dense => |*w| try self.common.feedSeam(e, w, &frame.common, x, y, .{ .ready = true, .headed = fuse, .next = next, .next_gain = next_gain }),
                .routed => |*w| try self.routed.forwardSeam(&self.common, e, w, &frame.common, &frame.routed, x, y, .{ .ready = true, .headed = fuse, .next = next, .next_gain = next_gain }),
            }
            e.barrier();
            std.mem.swap(Ref, &x, &y);
            ready = next != null;
            headed = next_gain != null;
        }
        _ = try self.common.collapseSeamFrom(e, x, self.head.merge, self.head.norm, &frame.common, .{ .ready = ready, .headed = headed });
        if (frame.last_logits) {
            // a prompt chunk needs only its last row's logits (the same bits: rows are independent)
            const h = self.host.config.value.text_config.hidden_size;
            const last: Ref = .{ .buffer = frame.common.normalized.buffer, .offset = frame.common.normalized.offset + @as(usize, frame.rows - 1) * h * 2 };
            try self.readout(e, last, frame.logits, 1);
        } else try self.readout(e, frame.common.normalized, frame.logits, frame.rows);
        return frame.logits;
    }

    pub fn embedRows(self: *const Model, e: mtl.ComputeEncoder, ids: Ref, out: Ref, rows: u32) !void {
        try self.head.embed(&self.common, e, ids, out, rows);
    }

    pub fn readout(self: *const Model, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: u32) !void {
        try self.common.linear(e, self.head.vocab, x, out, rows);
    }
};

/// A layer's cache rows for a pass; a sparse layer's `index` runs the compressed indexer (beyond the probe's 2,048).
pub const LayerCache = struct { rows: dense.CacheRows, key_stride: u32, index: ?index.Cache = null };

const most_lookups = 8;

/// One lookup layer's rows for a pass; the allocator is the C one, which any thread may use.
const Lookup = struct {
    scratch: *const memory.Scratch,
    layer: *const memory.Layer,
    windows: []const [engram.order]u32,
    media: []const u32,
    result: anyerror!void = {},

    fn run(self: *Lookup) void {
        self.result = self.scratch.stage(std.heap.c_allocator, self.layer, self.windows, self.media);
    }
};

pub const Frame = struct {
    own: dense.Buffers,
    capacity: u32,
    rows: u32 = 0,
    /// Read out only the last row's logits (a prompt chunk); they land in logits row 0.
    last_logits: bool = false,
    /// The first streams already hold this pass's rows (a chunk with pictures); encode starts at layer 0.
    embedded: bool = false,
    streams: [2]Ref,
    ids: Ref,
    logits: Ref,
    common: dense.Scratch,
    routed: routed.Scratch,
    memory: []memory.Scratch,
    /// The next pass's lookup rows, read while this one runs (stageAhead); takeAhead swaps the two.
    spare: []memory.Scratch,
    /// The indexer's rows; the caller stages their first position with `index.stage` before a pass with index caches.
    index: index.Scratch,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, model: *const Model, rows: u32, key_stride: u32) !Frame {
        const t = model.host.config.value.text_config;
        if (rows == 0 or rows > routed.prompt_rows) return error.BadHy4MetalFrame;
        var needed: usize = 0;
        var largest = &model.blocks[0].attention;
        for (model.blocks) |*b| {
            needed += @intFromBool(b.memory != null);
            if (b.attention.heads > largest.heads) largest = &b.attention;
        }
        if (needed > most_lookups) return error.TooManyHy4Lookups;
        // one allocation, the pass's half first
        const memories = try a.alloc(memory.Scratch, 2 * needed);
        errdefer a.free(memories);
        var made: usize = 0;
        errdefer for (memories[0..made]) |*m| m.deinit();
        for (memories) |*m| {
            m.* = try memory.Scratch.init(a, device, rows, t.hidden_size);
            made += 1;
        }
        const inner = @max(t.moe_intermediate_size * t.n_shared_experts, t.intermediate_size);
        const listed = if (model.common.projections.nax) |n| n.lists != null else false;
        var common = try dense.Scratch.initForModel(a, device, largest, inner, key_stride, rows, model.common.tensors != null, model.common.projections.nax != null, if (listed) 1 else rows);
        errdefer common.deinit();
        var route = try routed.Scratch.initForModel(a, device, t, rows, model.routed.path());
        errdefer route.deinit();
        var ix = try index.Scratch.init(a, device, rows);
        errdefer ix.deinit();
        var b: dense.Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        var out: Frame = .{
            .own = undefined,
            .capacity = rows,
            .streams = .{ try b.rows(rows, ihc.streams * t.hidden_size), try b.rows(rows, ihc.streams * t.hidden_size) },
            .ids = .{ .buffer = try b.alloc(@as(usize, rows) * ihc.streams * @sizeOf(u32)) },
            .logits = try b.rows(rows, t.vocab_size),
            .common = common,
            .routed = route,
            .memory = memories[0..needed],
            .spare = memories[needed..],
            .index = ix,
        };
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Frame) void {
        self.common.deinit();
        self.routed.deinit();
        self.index.deinit();
        for ([_][]memory.Scratch{ self.memory, self.spare }) |half| for (half) |*m| m.deinit();
        const both = if (@intFromPtr(self.memory.ptr) < @intFromPtr(self.spare.ptr)) self.memory.ptr else self.spare.ptr;
        self.own.a.free(both[0 .. self.memory.len + self.spare.len]);
        self.own.clear();
        self.* = undefined;
    }

    /// Call after this frame's previous command buffer completes. History windows are newest token first.
    pub fn stage(self: *Frame, model: *const Model, tokens: []const u32, windows: []const [engram.order]u32, media: []const u32) !void {
        for (tokens, windows) |token, w| if (w[0] != token) return error.BadHy4Token;
        try self.putIds(model, tokens);
        self.rows = 0;
        try self.lookup(self.memory, model, windows, media);
        self.rows = @intCast(tokens.len);
    }

    /// The next pass's lookup rows into the spare buffers; this pass may still be running.
    pub fn stageAhead(self: *Frame, model: *const Model, windows: []const [engram.order]u32, media: []const u32) !void {
        try self.lookup(self.spare, model, windows, media);
    }

    /// `stage` for the rows stageAhead read, after the previous pass completed.
    pub fn takeAhead(self: *Frame, model: *const Model, tokens: []const u32) !void {
        try self.putIds(model, tokens);
        std.mem.swap([]memory.Scratch, &self.memory, &self.spare);
    }

    fn putIds(self: *Frame, model: *const Model, tokens: []const u32) !void {
        self.rows = 0;
        if (tokens.len == 0 or tokens.len > self.capacity) return error.BadHy4MetalFrame;
        const vocab = model.host.config.value.text_config.vocab_size;
        const ids = self.ids.buffer.slice(u32, tokens.len * ihc.streams);
        for (tokens, 0..) |token, row| {
            if (token >= vocab) return error.BadHy4Token;
            @memset(ids[row * ihc.streams ..][0..ihc.streams], token);
        }
        self.rows = @intCast(tokens.len);
    }

    fn lookup(self: *const Frame, into: []memory.Scratch, model: *const Model, windows: []const [engram.order]u32, media: []const u32) !void {
        if (windows.len == 0 or windows.len > self.capacity or windows.len != media.len) return error.BadHy4MetalFrame;
        // each layer's table reads wait on the disk, so they wait together
        var jobs: [most_lookups]Lookup = undefined;
        var threads: [most_lookups]?std.Thread = @splat(null);
        var n: usize = 0;
        for (model.blocks) |*b| if (b.memory) |*m| {
            if (n == jobs.len) return error.BadHy4MetalFrame;
            jobs[n] = .{ .scratch = &into[n], .layer = m, .windows = windows, .media = media };
            n += 1;
        };
        for (jobs[0..n], threads[0..n], 0..) |*job, *thread, i| {
            if (i + 1 < n) thread.* = std.Thread.spawn(.{}, Lookup.run, .{job}) catch null;
            if (thread.* == null) job.run();
        }
        for (threads[0..n]) |thread| if (thread) |x| x.join();
        for (jobs[0..n]) |job| try job.result;
    }
};
