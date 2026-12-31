//! DFly2 and DFly2.1 drafts for a served Hy4-flash stream, from the anchor row's final hidden.
const std = @import("std");
const mtl = @import("metal");
const target = @import("metal_model.zig");
const dfly = @import("metal_draft.zig");
const index = @import("metal_index.zig");
const serve = @import("serve_metal.zig");
const Metal = serve.Metal;
const Cache = serve.Cache;
const prompt_rows = serve.prompt_rows;
const draft_stride = serve.draft_stride;

/// Drafter weights, frame and scratch buffers owned only when drafting is enabled.
pub const State = struct {
    draft: dfly.Draft,
    frame: dfly.Frame,
    ids: mtl.Buffer,
    tokens: mtl.Buffer,
    positions: mtl.Buffer,
    writes: mtl.Buffer,
    keys: []mtl.Buffer,
    counts: []mtl.Buffer,
    caches: []target.LayerCache,

    pub const Scratch = struct {
        ids: mtl.Buffer,
        tokens: mtl.Buffer,
        positions: mtl.Buffer,
        writes: mtl.Buffer,
        keys: []mtl.Buffer,
        counts: []mtl.Buffer,
        caches: []target.LayerCache,

        pub fn init(
            gpa: std.mem.Allocator,
            device: mtl.Device,
            width: u32,
            blocks: usize,
            capacity: u32,
            placeholder: mtl.Buffer,
        ) !Scratch {
            const opts = mtl.ResourceOptions.shared;
            const ids = try device.buffer(width * 4, opts);
            errdefer ids.deinit();
            const tokens = try device.buffer(16 * 4, opts);
            errdefer tokens.deinit();
            const positions = try device.buffer(width * 3 * 4, opts);
            errdefer positions.deinit();
            const writes = try device.buffer(width * 4, opts);
            errdefer writes.deinit();
            const keys = try gpa.alloc(mtl.Buffer, blocks);
            errdefer gpa.free(keys);
            const counts = try gpa.alloc(mtl.Buffer, blocks);
            errdefer gpa.free(counts);
            const caches = try gpa.alloc(target.LayerCache, blocks);
            errdefer gpa.free(caches);
            var made: usize = 0;
            errdefer for (keys[0..made], counts[0..made]) |kb, cb_| {
                kb.deinit();
                cb_.deinit();
            };
            for (keys, counts, caches) |*k, *c, *dc| {
                k.* = try device.buffer(@as(usize, width) * draft_stride * 4, opts);
                errdefer k.deinit();
                c.* = try device.buffer(width * 4, opts);
                dc.* = .{ .rows = .{
                    .positions = .{ .buffer = positions },
                    .write_slots = .{ .buffer = writes },
                    .retained = .{ .buffer = k.* },
                    .counts = .{ .buffer = c.* },
                    .cache = .{ .buffer = placeholder },
                    .capacity = capacity,
                }, .key_stride = draft_stride };
                made += 1;
            }
            return .{
                .ids = ids,
                .tokens = tokens,
                .positions = positions,
                .writes = writes,
                .keys = keys,
                .counts = counts,
                .caches = caches,
            };
        }

        pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
            for (self.keys) |b| b.deinit();
            for (self.counts) |b| b.deinit();
            for ([_]mtl.Buffer{ self.ids, self.tokens, self.positions, self.writes }) |b| b.deinit();
            gpa.free(self.keys);
            gpa.free(self.counts);
            gpa.free(self.caches);
        }
    };

    /// Build the frame and scratch around an already-opened DFly2 draft; takes ownership on success only.
    pub fn finish(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        model: *const target.Model,
        draft: dfly.Draft,
        sliding: []const bool,
        capacity: u32,
        placeholder: mtl.Buffer,
    ) !State {
        for (draft.blocks) |b| if (sliding[b.target_kv]) return error.Hy4DraftNeedsFullKeys;
        var frame = try dfly.Frame.init(gpa, device, model, &draft, 1, draft_stride);
        errdefer frame.deinit();
        var sc = try Scratch.init(gpa, device, draft.width, draft.blocks.len, capacity, placeholder);
        errdefer sc.deinit(gpa);
        return .{
            .draft = draft,
            .frame = frame,
            .ids = sc.ids,
            .tokens = sc.tokens,
            .positions = sc.positions,
            .writes = sc.writes,
            .keys = sc.keys,
            .counts = sc.counts,
            .caches = sc.caches,
        };
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        var sc: Scratch = .{
            .ids = self.ids,
            .tokens = self.tokens,
            .positions = self.positions,
            .writes = self.writes,
            .keys = self.keys,
            .counts = self.counts,
            .caches = self.caches,
        };
        sc.deinit(gpa);
        self.frame.deinit();
        self.draft.deinit();
    }

    pub fn bind(self: *State, c: *const Cache) void {
        for (self.caches, self.draft.blocks) |*dc, block| dc.rows.cache = .{ .buffer = c.kv[block.target_kv] };
    }

    pub fn drafts(self: *const State) u32 {
        return self.draft.drafts();
    }

    /// Host-test fixture stub with a valid non-null optional payload and configured draft width/first.
    pub fn stub(width: u32, first: u32) State {
        var s: State = undefined;
        s.draft.width = width;
        s.draft.first = first;
        return s;
    }
};

pub fn run(self: *Metal, c: *Cache, anchor_row: u32, bonus: u32, depth: u32) !void {
    c.nheld = 0;
    const ds = &(self.draft_state orelse return);
    const w = ds.draft.width;
    const count = @min(depth, ds.draft.drafts());
    if (count == 0) return;
    const p = c.len;
    if (p + w > self.capacity) return;
    self.bind(c);
    const ids = ds.ids.slice(u32, w);
    @memset(ids, self.mask_token);
    ids[0] = bonus;
    const pos3 = ds.positions.slice(i32, w * 3);
    const wr = ds.writes.slice(i32, w);
    for (0..w) |i| {
        const at = p + @as(u32, @intCast(i));
        pos3[i * 3 ..][0..3].* = c.position(at);
        wr[i] = @intCast(at);
    }
    // each block's keys: past 2,048 the anchor's recalled list in its target layer, then the draft's own rows
    for (ds.draft.blocks, ds.keys, ds.counts) |block, kb, cb_| {
        const keys = kb.slice(u32, @as(usize, w) * draft_stride);
        const counts = cb_.slice(u32, w);
        var base: []const i32 = &.{};
        if (c.selected) {
            const all = self.ix_tokens[block.target_index].?.slice(i32, @as(usize, prompt_rows) * index.keys_a_row);
            const n: usize = @intCast(self.ix_counts[block.target_index].?.slice(i32, prompt_rows)[anchor_row]);
            base = all[@as(usize, anchor_row) * index.keys_a_row ..][0..n];
        }
        for (0..w) |i| {
            const at = p + @as(u32, @intCast(i));
            const row_keys = keys[i * draft_stride ..][0..draft_stride];
            var k: usize = 0;
            if (c.selected) {
                for (base) |slot| if (slot >= 0 and @as(u32, @intCast(slot)) < p) {
                    row_keys[k] = @intCast(slot);
                    k += 1;
                };
                for (p..at + 1) |slot| {
                    row_keys[k] = @intCast(slot);
                    k += 1;
                }
            } else {
                for (0..at + 1) |slot| row_keys[slot] = @intCast(slot);
                k = at + 1;
            }
            counts[i] = @intCast(k);
        }
    }
    const h = ds.draft.hidden;
    const hidden = self.frame.common.normalized;
    const anchor: target.Ref = .{ .buffer = hidden.buffer, .offset = hidden.offset + @as(usize, anchor_row) * h * 2 };
    const pick = self.model.common.rows orelse return error.Hy4NeedsRowKernels;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = self.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    encode: {
        ds.draft.encode(&self.model, e, &ds.frame, .{ .buffer = ds.ids }, anchor, 1, ds.caches) catch |err| {
            e.end();
            return err;
        };
        e.barrier();
        for (0..count) |col| {
            const previous: target.Ref = if (col == 0) .{ .buffer = ds.ids } else .{ .buffer = ds.tokens, .offset = (col - 1) * 4 };
            const logits = ds.draft.next(&self.model, e, &ds.frame, previous, @intCast(col)) catch |err| {
                e.end();
                return err;
            };
            e.barrier();
            pick.pick(e, logits, .{ .buffer = ds.tokens }, @intCast(col), 1, self.vocab);
            e.barrier();
        }
        break :encode;
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("hy4: draft pass failed: {s}", .{why});
        return error.Hy4GpuFailed;
    }
    @memcpy(c.held[0..count], ds.tokens.slice(u32, count));
    c.nheld = count;
}
