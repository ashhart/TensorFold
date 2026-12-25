//! Exact Hy4 stream snapshots: owned KV/index prefixes, history, logits and DFly2 continuation metadata.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const lanes = @import("lanes");
const format = @import("serve_snapshot_layout.zig");
const index = @import("metal_index.zig");
const serve = @import("serve_metal.zig");
const media = @import("serve_media.zig");
const pictures = @import("vision_prompt.zig");
const slide_window = @import("serve_window.zig");

/// One immutable state. Its shared buffer owns every serialized byte; no live cache buffer is borrowed.
pub const State = struct {
    at: u32,
    buf: mtl.Buffer,
    bytes: usize,
    residency: ?mtl.ResidencySet.Follow = null,
};

pub fn spec(self: *const serve.Metal) format.Spec {
    var sparse: u32 = 0;
    for (self.sliding) |slide| sparse += @intFromBool(!slide);
    return .{
        .layers = @intCast(self.sliding.len),
        .sparse = sparse,
        .capacity = self.capacity,
        .vocab = self.vocab,
        .draft_width = self.draft.width,
        .drafts = self.draft.drafts(),
    };
}

pub fn bytes(self: *const serve.Metal, at: u32) u64 {
    return (format.layout(spec(self), at) catch return std.math.maxInt(u64)).image;
}

/// Allocate a whole owned image, including complete group-index rows only. A partial group is rebuilt from token keys.
pub fn blank(self: *serve.Metal, at: u32) !*State {
    const l = try format.layout(spec(self), at);
    const st = try self.gpa.create(State);
    errdefer self.gpa.destroy(st);
    st.* = .{
        .at = at,
        .buf = try self.device.buffer(l.image, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked),
        .bytes = l.image,
        .residency = self.follow,
    };
    errdefer st.buf.deinit();
    if (st.residency) |f| f.join(f.ctx, st.buf);
    @memset(st.buf.contents()[0..l.metadata], 0);
    return st;
}

pub fn drop(self: *serve.Metal, st: *State) void {
    if (st.residency) |f| f.leave(f.ctx, st.buf);
    st.buf.deinit();
    self.gpa.destroy(st);
}

fn metadata(self: *serve.Metal, c: *const serve.Cache, st: *State) !format.Layout {
    const l = try format.encodeHeader(st.buf.contents()[0..st.bytes], spec(self), st.at, c.anchor, c.selected, c.held, c.nheld);
    try format.putHistory(st.buf.contents()[0..st.bytes], l, c.hist.items, self.vocab);
    try format.putLogits(st.buf.contents()[0..st.bytes], l, c.hist.items.len, c.logits);
    return l;
}

/// Reset all live cache host fields so a fresh pass from row 0 starts cleanly (pass overwrites slots 0..n-1).
pub fn resetCache(c: *serve.Cache) void {
    c.len = 0;
    c.base = 0;
    c.hist.items.len = 0;
    c.anchor = 0;
    c.selected = false;
    c.nheld = 0;
    c.held = @splat(0);
    @memset(c.logits, 0);
}

/// Copy all used device rows between the live cache and the owned image in one waited blit.
fn copy(self: *serve.Metal, c: *serve.Cache, st: *State, into_state: bool) !void {
    const l = try format.layout(spec(self), st.at);
    if (st.bytes != l.image) return error.SnapshotSize;
    if (c.kv.len != self.sliding.len or c.token_keys.len != self.sliding.len or c.group_keys.len != self.sliding.len) return error.DiskLayout;
    for (self.sliding, c.token_keys, c.group_keys) |slide, token, group| {
        if (slide) {
            if (token != null or group != null) return error.DiskLayout;
        } else {
            if (token == null) return error.DiskLayout;
            if (l.group > 0 and group == null) return error.DiskLayout;
        }
    }
    const first = format.tailStart(st.at); // a sliding layer's rows from here; a restore puts them at slot 0
    if (into_state and first < c.base) return error.SnapshotOutOfStep;
    const live = if (into_state) @as(usize, first - c.base) * keyRow else 0;
    var off = l.metadata;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = self.queue.commandBuffer();
    const e = cb.blit();
    for (c.kv, c.token_keys, c.group_keys, self.sliding) |kv, token, group, slide| {
        const size = if (slide) l.tail else l.kv;
        if (into_state) e.copy(kv, if (slide) live else 0, st.buf, off, size) else e.copy(st.buf, off, kv, 0, size);
        off += size;
        if (token) |tokens| {
            if (into_state) e.copy(tokens, 0, st.buf, off, l.token) else e.copy(st.buf, off, tokens, 0, l.token);
            off += l.token;
            if (l.group > 0) if (group) |groups| {
                if (into_state) e.copy(groups, 0, st.buf, off, l.group) else e.copy(st.buf, off, groups, 0, l.group);
                off += l.group;
            };
        }
    }
    e.end();
    if (off != st.bytes) return error.SnapshotSize;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.SnapshotGpuFailure;
    if (!into_state) c.base = first;
}
pub fn decodeHeader(self: *const serve.Metal, st: *const State) !format.Header {
    return format.decodeHeader(st.buf.contents()[0..st.bytes], spec(self), st.at);
}

pub fn decodeHeaderBytes(self: *const serve.Metal, header_bytes: []const u8, st: *const State) !format.Header {
    return format.decodeHeaderBytes(header_bytes, st.bytes, spec(self), st.at);
}

/// Save exactly the committed prefix. KV beyond `at` and a rollback's partial group never enter the image.
pub fn save(self: *serve.Metal, c: *serve.Cache, at: u32) !*State {
    if (at == 0 or c.len != at or c.hist.items.len != at or c.anchor >= serve.prompt_rows or c.nheld > self.draft.drafts()) return error.SnapshotOutOfStep;
    const st = try blank(self, at);
    errdefer drop(self, st);
    _ = try metadata(self, c, st);
    try copy(self, c, st, true);
    return st;
}

/// Refuse foreign, truncated or mismatched layouts before any GPU copy, then restore host and device state.
pub fn restore(self: *serve.Metal, c: *serve.Cache, st: *State) !void {
    return restoreChecked(self, c, st, null);
}

pub fn restoreChecked(self: *serve.Metal, c: *serve.Cache, st: *State, expected: ?[]const u32) !void {
    const buf = st.buf.contents()[0..st.bytes];
    const h = try format.decodeHeader(buf, spec(self), st.at);
    if (st.bytes != h.image_bytes) return error.SnapshotSize;
    if (expected) |want| if (!try format.historyEquals(buf, st.at, want)) return error.KeptWordsDiffer;
    try c.hist.ensureTotalCapacity(self.gpa, st.at);
    errdefer resetCache(c);
    try copy(self, c, st, false);
    c.hist.items.len = st.at;
    try format.getHistory(buf, st.at, c.hist.items);
    try format.getLogits(buf, st.at, c.logits);
    c.len = st.at;
    c.anchor = h.anchor;
    c.selected = h.flags & 1 != 0;
    c.nheld = h.nheld;
    c.held = h.held;
}

pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
    const self: *serve.Metal = @ptrCast(@alignCast(ptr));
    return bytes(self, at);
}

pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const self: *serve.Metal = @ptrCast(@alignCast(ptr));
    const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    const c = try self.cacheOf(s);
    return @ptrCast(try save(self, c, at));
}

pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
    return error.BackendRestores; // prefill restores into the stream's own cache before its first chunk
}

pub fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
    const self: *serve.Metal = @ptrCast(@alignCast(ptr));
    drop(self, @ptrCast(@alignCast(saved)));
}

/// The store's whole-image size and offsets, in exactly copy's layer order.
pub fn appendParts(self: *const serve.Metal, at: u32, out: anytype, a: std.mem.Allocator) !void {
    const l = try format.layout(spec(self), at);
    try out.append(a, .{ .bytes = l.metadata });
    for (self.sliding) |slide| {
        // a sliding layer's rows start later as the state grows, so states never share them
        try out.append(a, if (slide) .{ .bytes = l.tail } else .{ .bytes = l.kv, .row = keyRow });
        if (!slide) {
            try out.append(a, .{ .bytes = l.token, .row = indexRow });
            try out.append(a, .{ .bytes = l.group, .row = indexRow, .per = 4 });
        }
    }
}

/// Prepare `c` for `ids`: restore `s.reuse.saved` (resetting on failure) or match `c`'s kept prefix.
pub fn prepareCache(self: *serve.Metal, s: *lanes.Stream, c: *serve.Cache, ids: []const u32) u32 {
    c.nheld = 0;
    c.held = @splat(0);
    if (s.reuse.saved) |saved| {
        const st: *State = @ptrCast(@alignCast(saved));
        resetCache(c); // never fall back to parked in-memory state when a store snapshot was requested
        var failed: ?anyerror = null;
        if (st.at >= ids.len) {
            failed = error.SnapshotOutOfStep; // a restored pass runs at least one row, rebuilding DFly2's scratch exactly
        } else {
            restoreChecked(self, c, st, ids[0..st.at]) catch |err| {
                failed = err;
            };
        }
        if (failed) |err| {
            s.reuse_failed = true;
            s.reuse_error = err;
            resetCache(c);
            return 0;
        }
        c.nheld = 0; // held drafts cannot cross the remaining prompt rows; the next draft pass rebuilds them
        c.held = @splat(0);
        return st.at;
    }
    // The established single in-memory keep: its longest exact prefix, leaving one prompt row to run.
    var same: usize = 0;
    const most = @min(c.hist.items.len, ids.len - 1, pictures.shared(if (c.pictures) |*p| &p.placed else null, s.images));
    while (same < most and c.hist.items[same] == ids[same]) same += 1;
    if (same < 64 or !slide_window.reaches(c, @intCast(same))) same = 0;
    if (same == 0) c.base = 0;
    c.len = @intCast(same);
    c.hist.items.len = same;
    return @intCast(same);
}

pub fn prefill(self: *serve.Metal, s: *lanes.Stream) !void {
    const ids = s.prompt();
    if (ids.len == 0 or self.caches.contains(s)) return error.InvalidHy4Prompt;
    if (ids.len + s.max_new + serve.max_window > self.capacity) return error.Hy4ContextFull;
    // Reuse the parked allocation, never its state beside a store restore whose ownership differs.
    var c: *serve.Cache = undefined;
    if (self.kept) |k| {
        c = k;
        self.kept = null;
    } else c = try self.newCache();
    errdefer {
        c.deinit(self.gpa);
        self.gpa.destroy(c);
    }
    const reused = prepareCache(self, s, c, ids);
    try self.caches.put(self.gpa, s, c);
    errdefer _ = self.caches.remove(s);
    s.cached = reused;
    try media.begin(self, c, s, reused);
    defer media.finish(self, c);
    var at: usize = reused;
    while (at < ids.len) {
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(at));
            return error.Cancelled;
        }
        const end = chunkEnd(self.chunk, ids.len, s.reuse.marks, at);
        try self.passBefore(c, ids[at..end], false, ids[end..chunkEnd(self.chunk, ids.len, s.reuse.marks, end)]);
        lanes.prefill_widths.completed(self.gpa, s, end - at);
        at = end;
        s.fill_at.store(@intCast(at), .monotonic);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(at)) != null) if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(at));
    }
}

/// Where the prompt chunk from `at` ends: a full chunk, the first mark inside it, or the prompt's end.
fn chunkEnd(chunk: u32, len: usize, marks: []const u32, at: usize) usize {
    var end = @min(len, at + chunk);
    for (marks) |mark| if (mark > at and mark < end) {
        end = mark;
    };
    return end;
}

const keyRow: u32 = serve.key_width * @sizeOf(u16);
const indexRow: u32 = index.width * @sizeOf(u16);

pub fn sourceHash() u64 {
    var h = std.hash.Wyhash.init(0x6879346b);
    inline for (comptime std.meta.declarations(@import("kernel_sources"))) |d| {
        const v = @field(@import("kernel_sources"), d);
        const T = @TypeOf(v);
        if (comptime T == type) continue;
        switch (@typeInfo(T)) {
            .pointer => |p| if (comptime p.child == u8 or (@typeInfo(p.child) == .array and @typeInfo(p.child).array.child == u8)) {
                h.update(d);
                h.update(v);
            },
            .array => |arr| if (comptime @typeInfo(arr.child) == .@"struct" and @hasField(arr.child, "text")) for (v) |f| {
                h.update(f.name);
                h.update(f.text);
            },
            else => {},
        }
    }
    return h.final();
}
