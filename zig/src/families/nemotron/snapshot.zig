//! Nemotron's prompt states for the prompt cache: Mamba conv and SSM states, the KV and head KV prefixes.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Metal = @import("backend.zig").Metal;
const kvp = @import("../../core/metal_kv_pages.zig");

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

/// One kept state: `at` prompt tokens of one stream, in one buffer the GPU copies on the engine's queue.
pub const Snap = struct { usage: ?@import("lanes").pocket_usage.Masks = null, at: u32, head: bool, buf: mtl.Buffer, bytes: usize, residency: ?mtl.ResidencySet.Follow = null, pages: bool = false };

fn convBytes(c: cfg.Config) usize {
    return (c.conv_kernel - 1) * c.convDim() * 2;
}

fn ssmBytes(c: cfg.Config) usize {
    return c.mamba_heads * c.mamba_head_dim * c.state * 4;
}

/// One head's key (or value) rows for `at` tokens.
fn rowBytes(c: cfg.Config, at: usize) usize {
    return at * c.head_dim * 2;
}

/// A state's buffer for the disk: the Mamba states whole, then a key and a value row a token, by head, for each cache.
pub fn diskShape(c: cfg.Config, head: bool) struct { mamba: usize, planes: usize, row: u32 } {
    return .{ .mamba = c.count(.mamba) * (convBytes(c) + ssmBytes(c)), .planes = (c.count(.attention) + @intFromBool(head)) * 2 * c.kv_heads, .row = @intCast(rowBytes(c, 1)) };
}

/// The bytes a state at `at` tokens takes (with the head's cache when `head`; `pages`: its rows stay in pool pages).
pub fn bytes(c: cfg.Config, at: usize, head: bool, pages: bool) usize {
    const kvs = c.count(.attention) + @intFromBool(head);
    return c.count(.mamba) * (convBytes(c) + ssmBytes(c)) + if (pages) 0 else kvs * 2 * c.kv_heads * rowBytes(c, at);
}

/// Copies between a stream's live rows (Mamba states in `slot`) and `snap`, a dispatch each (`into`: live to snap).
const Copies = struct {
    c: *st.Cache,
    slot: u32,
    snap: *const Snap,
    into: bool,

    fn part(self: @This(), b: *Metal, e: *fwd.Enc, off: *usize, live: mtl.Buffer, live_off: usize, n: usize) void {
        e.alongside(); // every part reads and writes its own rows
        e.pipe(b.m.kernels.get("tf_copy_u32"));
        if (self.into) {
            e.buf(live, live_off, 0);
            e.buf(self.snap.buf, off.*, 1);
        } else {
            e.buf(self.snap.buf, off.*, 0);
            e.buf(live, live_off, 1);
        }
        e.run(.{ n / 4, 1, 1 }, .{ 256, 1, 1 });
        off.* += n;
    }

    pub fn encode(self: @This(), b: *Metal, e: *fwd.Enc) !void {
        const c = b.m.config;
        var off: usize = 0;
        for (0..b.pool.layers) |m| {
            self.part(b, e, &off, b.pool.conv[m], self.slot * convBytes(c), convBytes(c));
            self.part(b, e, &off, b.pool.ssm[m], self.slot * ssmBytes(c), ssmBytes(c));
        }
        const n = rowBytes(c, self.snap.at);
        // TF_KV_SHARE: a paged state copies no attention rows, they stay in the shared pages
        const kvs = if (self.snap.pages) 0 else self.c.attentions + @intFromBool(self.c.mtp != null);
        for (0..kvs) |i| {
            const kv = if (i < self.c.attentions) self.c.kv[i] else self.c.mtp.?;
            if (!self.into) @import("kv_pages.zig").holds(kv, self.snap.at);
            if (kv.paged) |p| {
                // the same bytes as a contiguous cache's: a head's rows in order, a page's run of them a part
                for ([2]usize{ p.k_off, p.v_off }) |half| for (0..c.kv_heads) |h| {
                    var row: usize = 0;
                    while (row < self.snap.at) : (row += kvp.page_tokens) {
                        const rows = @min(kvp.page_tokens, self.snap.at - row);
                        const at = half + p.ids()[row / kvp.page_tokens] * p.pageBytes() + rowBytes(c, h * kvp.page_tokens);
                        self.part(b, e, &off, p.arena(), at, rowBytes(c, rows));
                    }
                };
                continue;
            }
            for ([2]mtl.Buffer{ kv.k, kv.v }) |live| for (0..c.kv_heads) |h| self.part(b, e, &off, live, rowBytes(c, h * kv.capacity), n);
        }
        if (off != self.snap.bytes) return error.SnapshotSize;
    }
};

/// The stream's state after `at` prompt tokens (its pass stands there) into a new buffer, copied on the queue.
pub fn save(b: *Metal, cache: *st.Cache, at: u32, pages: bool) !*Snap {
    const head = cache.mtp != null;
    if (at == 0 or cache.len != at or cache.replay != 0 or cache.pending != null or (head and cache.mtp_len != at)) return error.SnapshotOutOfStep;
    const n = bytes(b.m.config, at, head, pages);
    const snap = try b.gpa.create(Snap);
    errdefer b.gpa.destroy(snap);
    snap.* = .{ .usage = cache.usage, .at = at, .head = head, .buf = try b.m.device.buffer(n, opts), .bytes = n, .pages = pages };
    errdefer snap.buf.deinit();
    try b.submit(.prefill, b.next, Copies{ .c = cache, .slot = cache.slot, .snap = snap, .into = true });
    snap.residency = b.residency;
    if (snap.residency) |f| f.join(f.ctx, snap.buf);
    return snap;
}

/// A fresh stream's cache becomes `snap`'s, in a new state slot, copied on the queue before its first prompt chunk.
pub fn restore(b: *Metal, cache: *st.Cache, snap: *const Snap) !void {
    if (cache.len != 0 or snap.head != (cache.mtp != null)) return error.SnapshotLayout;
    if (snap.at + 1 > cache.kv[0].capacity) return error.ContextFull;
    if (!snap.pages) try @import("kv_pages.zig").grow(cache, snap.at); // shared: the pages are the adopted ones
    const slot = try b.pool.take();
    errdefer b.pool.give(slot);
    try b.submit(.prefill, b.next, Copies{ .c = cache, .slot = slot, .snap = snap, .into = false });
    cache.advance(&b.pool, snap.at, slot);
    if (b.usage_enabled) cache.usage = snap.usage orelse .{ .complete = false };
    if (cache.mtp != null) cache.mtp_len = snap.at;
}

/// A state's buffer goes once no command buffer in flight reads it (the queue holds unretained references).
pub fn drop(b: *Metal, snap: *Snap) void {
    b.drain() catch {};
    if (b.wipe_kept) @memset(snap.buf.slice(u8, snap.bytes), 0); // confidential keep: nothing left to read back
    if (snap.residency) |f| f.leave(f.ctx, snap.buf);
    snap.buf.deinit();
    b.gpa.destroy(snap);
}

/// The prompt cache's Snapshots functions over the Metal backend (`ptr`: the *Metal, `owner`: the stream).
pub const Cached = struct {
    pub fn metal(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const b = metal(ptr);
        return bytes(b.m.config, at, b.head != null, false);
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const b = metal(ptr);
        const c = try b.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        return @ptrCast(try save(b, c, at, false));
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        drop(metal(ptr), @ptrCast(@alignCast(saved)));
    }
};

/// TF_KV_SHARE: the prompt store's functions over the Metal backend; a state is its Mamba states, its rows the pages.
pub const Shared = struct {
    const metal = Cached.metal;
    pub const snap_lookahead: u32 = 1; // the head's row for a token waits for the next one

    pub fn share_pool(ptr: *anyopaque) ?*@import("../../core/kv_pool.zig").Pool {
        return if (metal(ptr).kv_pages) |p| &p.pool else null;
    }

    pub fn share_attach(ptr: *anyopaque, prompts: ?@import("../../core/kv_prompts.zig").Prompts) void {
        metal(ptr).prompts = prompts;
    }

    pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
        const b = metal(ptr);
        return bytes(b.m.config, at, b.head != null, true);
    }

    pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const b = metal(ptr);
        const c = try b.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        return @ptrCast(try save(b, c, at, true));
    }

    /// The store's resume: the stream's pass restores it once its lane holds the adopted pages.
    pub fn snap_restore(ptr: *anyopaque, _: ?*anyopaque, saved: *anyopaque) anyerror!void {
        metal(ptr).pending = @ptrCast(@alignCast(saved));
    }

    pub const snap_drop = Cached.snapDrop;
};

test "a state's bytes: fixed Mamba states, then a key and value row per KV head and attention layer a token" {
    var c: cfg.Config = undefined;
    c.conv_kernel = 4;
    c.mamba_heads = 64;
    c.mamba_head_dim = 64;
    c.groups = 8;
    c.state = 128;
    c.head_dim = 128;
    c.kv_heads = 2;
    c.layers = 3;
    c.kinds[0] = .mamba;
    c.kinds[1] = .moe;
    c.kinds[2] = .attention;
    const fixed = 3 * 6144 * 2 + 64 * 64 * 128 * 4;
    try std.testing.expectEqual(@as(usize, fixed), bytes(c, 0, true, false));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 2 * 128 * 2), bytes(c, 1, true, false) - bytes(c, 0, true, false));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 128 * 2), bytes(c, 1, false, false) - bytes(c, 0, false, false));
    try std.testing.expectEqual(@as(usize, fixed), bytes(c, 4096, true, true)); // TF_KV_SHARE: the rows stay in pages
}
