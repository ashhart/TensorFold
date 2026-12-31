//! An exact disk tier below the radix store: safe-boundary staging, file-only write-behind, checked read-ahead.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const radix = @import("prompt_radix.zig");
const chain = @import("rows_chain.zig");
const names_ = @import("prompt_page_names.zig");
const work = @import("page_disk_worker.zig");
const manifest = @import("page_disk_manifest.zig");
const hkv_tier = @import("hkv_radix_tier.zig");
const clock = @import("rows_io.zig");
const a = work.fs.a;
const Name = chain.Name;
pub const Codec = struct {
    ctx: *anyopaque,
    page_bytes: u64,
    read_page: *const fn (*anyopaque, u32, []u8) anyerror!void,
    write_page: *const fn (*anyopaque, u32, []const u8) anyerror!void,
    state_size: ?*const fn (*anyopaque, pc.Saved) anyerror!u64 = null,
    read_state: ?*const fn (*anyopaque, pc.Saved, u64, []u8) anyerror!void = null,
    state_blank: ?*const fn (*anyopaque, u32, u64) anyerror!pc.Saved = null,
    write_state: ?*const fn (*anyopaque, pc.Saved, u64, []const u8) anyerror!void = null,
    state_finish: ?*const fn (*anyopaque, pc.Saved) anyerror!void = null,

    /// Whether these calls cover what the store keeps: its states where it has any, and pages it can take in.
    pub fn serves(c: Codec, s: *const radix.Store) !void {
        if (s.legacy and (c.state_size == null or c.read_state == null or c.state_blank == null or c.write_state == null or c.state_finish == null)) return error.PageDiskStateCodec;
        if (c.page_bytes == 0 or s.tree.pages.vtable.hold == null) return error.PageDiskPageCodec;
    }
};
pub const Identity = names_.Identity;
pub const Counts = struct { restored: u64 = 0, no_page: u64 = 0, key_mismatch: u64 = 0, budget: u64 = 0, corrupt: u64 = 0, io: u64 = 0 };
const Pending = struct { node: *radix.Node, key: []u32, starts: []u32, q: radix.Query };
/// A cut the worker read, its files' sums already checked.
const Loaded = struct {
    at: u32,
    bundle: *const work.Bundle,

    pub fn state(l: Loaded) []const u8 {
        return l.bundle.state.bytes[0..l.bundle.state.len];
    }
    pub fn pages(l: Loaded) usize {
        return l.bundle.pages.len;
    }
    pub fn size(l: Loaded, i: usize) u64 {
        return l.bundle.pages[i].len;
    }
    pub fn page(l: Loaded, i: usize) ![]const u8 {
        return l.bundle.pages[i].bytes[0..l.bundle.pages[i].len];
    }
};
pub const Tier = struct {
    store: *radix.Store,
    codec: Codec,
    identity: Identity,
    worker: *work.Worker,
    hkv: ?*hkv_tier.Backend = null,
    pending: std.ArrayList(Pending) = .empty,
    pending_bytes: u64 = 0,
    counts: Counts = .{},
    /// A native adapter can hydrate before it enters a linked backend's prompt operation.
    external_restore: bool = false,
    wait_ns: i128 = 30 * std.time.ns_per_s,

    pub fn open(s: *radix.Store, root: []const u8, identity: Identity, codec: Codec, limits: work.fs.Limits) !*Tier {
        if (s.disk != null) return error.PageDiskAlreadyAttached;
        try codec.serves(s);
        const t = try s.tree.gpa.create(Tier);
        errdefer s.tree.gpa.destroy(t);
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update("page-tier-v1");
        sha.update(&identity.checkpoint);
        sha.update(&identity.profile);
        const id = sha.finalResult();
        const dir = try std.fmt.allocPrint(s.tree.gpa, "{s}/{s}", .{ root, std.fmt.bytesToHex(id[0..8].*, .lower) });
        defer s.tree.gpa.free(dir);
        t.* = .{ .store = s, .codec = codec, .identity = identity, .worker = try work.Worker.open(root, dir, limits, @intCast(s.rules.page), codec.page_bytes) };
        s.disk = t;
        return t;
    }
    /// Attach a HorizonKV content-addressed `.hkvnode` cold tier under `s` using the same `Codec`.
    pub fn openHorizonKv(s: *radix.Store, io: std.Io, root: []const u8, identity: Identity, codec: Codec, max_disk_bytes: u64) !*Tier {
        if (s.disk != null) return error.PageDiskAlreadyAttached;
        try codec.serves(s);
        const t = try s.tree.gpa.create(Tier);
        errdefer s.tree.gpa.destroy(t);
        const backend = try hkv_tier.Backend.open(s.tree.gpa, io, s, root, identity, codec.page_bytes, max_disk_bytes);
        t.* = .{ .store = s, .codec = codec, .identity = identity, .worker = undefined, .hkv = backend };
        s.disk = t;
        return t;
    }
    fn keying(t: *const Tier, q: radix.Query) chain.Keying {
        return names_.keying(t.store, t.identity, t.codec.page_bytes, q);
    }
    fn allowed(t: *Tier, q: radix.Query) bool {
        if (!names_.whole(q)) {
            t.counts.key_mismatch += 1;
            return false;
        }
        return true;
    }
    fn stateName(t: *const Tier, q: radix.Query, at: u32) Name {
        return names_.cut(t.store, t.keying(q), q, at);
    }
    pub fn requestName(t: *const Tier, q: radix.Query) Name {
        return chain.state(t.keying(q), q.key, &.{}, q.starts, q.prompt_len);
    }
    /// Keep callbacks only pin immutable sources; no disk or cross-rank operations can run inside a forward.
    pub fn kept(t: *Tier, q: radix.Query, node: *radix.Node) void {
        const ok = if (t.hkv != null) blk: {
            if (!hkv_tier.Backend.allowed(t.store, q)) {
                t.counts.key_mismatch += 1;
                break :blk false;
            }
            break :blk true;
        } else t.allowed(q);
        if (!ok or (node.entry == null and !t.store.page_only) or node.end % t.store.rules.page != 0) return;
        for (t.pending.items) |p| if (p.node == node) return;
        const bytes = (q.key.len + q.starts.len) * 4;
        const staging_cap = if (t.hkv != null) @as(u64, 64 << 20) else t.worker.limits.staging;
        if (t.pending.items.len >= 64 or bytes > staging_cap -| t.pending_bytes) {
            t.counts.budget += 1;
            return;
        }
        const key = t.store.tree.gpa.dupe(u32, q.key) catch return;
        const starts = t.store.tree.gpa.dupe(u32, q.starts) catch {
            t.store.tree.gpa.free(key);
            return;
        };
        var copy = q;
        copy.key = key;
        copy.starts = starts;
        copy.images = &.{};
        t.pending.append(t.store.tree.gpa, .{ .node = node, .key = key, .starts = starts, .q = copy }) catch {
            t.store.tree.gpa.free(key);
            t.store.tree.gpa.free(starts);
            return;
        };
        node.pins += 1;
        t.pending_bytes += bytes;
    }
    /// The outer backend returned: followers can now service state I/O, and staging owns bytes before unpinning.
    pub fn flush(t: *Tier) void {
        if (t.hkv) |backend| {
            while (t.pending.items.len > 0) {
                const p = t.pending.orderedRemove(0);
                backend.stage(t.store, t.codec, p.q, p.node) catch |err| t.miss(hkv_tier.reason(err));
                p.node.pins -= 1;
                t.pending_bytes -= (p.key.len + p.starts.len) * 4;
                t.store.tree.gpa.free(p.key);
                t.store.tree.gpa.free(p.starts);
            }
            return;
        }
        const failures = t.worker.reap();
        for (failures, 0..) |n, i| for (0..n) |_| t.miss(@fromBackingInt(@intCast(i)));
        var i: usize = 0;
        while (i < t.pending.items.len) {
            const p = t.pending.items[i];
            t.stage(p) catch |err| {
                if (err == error.StagingBusy) {
                    i += 1;
                    continue;
                }
                t.miss(work.fs.reason(err));
            };
            p.node.pins -= 1;
            t.pending_bytes -= (p.key.len + p.starts.len) * 4;
            t.store.tree.gpa.free(p.key);
            t.store.tree.gpa.free(p.starts);
            _ = t.pending.orderedRemove(i);
        }
    }

    fn enqueue(t: *Tier, name: Name, kind: @import("rows_file.zig").Kind, at: u32, payload: []u8, meta: []u8) !void {
        const j = try a.create(work.Job);
        j.* = .{ .tag = .write, .name = name, .kind = kind, .at = at, .payload = payload, .meta = meta };
        if (!t.worker.submit(j)) {
            a.destroy(j);
            return error.StagingBusy;
        }
    }
    fn page(t: *Tier, id: u32, name: Name) !void {
        if (t.worker.has(name)) return;
        if (!t.worker.fits(t.codec.page_bytes)) return error.StagingBusy;
        const bytes = try a.alloc(u8, @intCast(t.codec.page_bytes));
        errdefer a.free(bytes);
        try t.codec.read_page(t.codec.ctx, id, bytes);
        try t.enqueue(name, .block, 0, bytes, &.{});
    }
    fn stage(t: *Tier, p: Pending) !void {
        const s = t.store;
        const node = p.node;
        var empty: radix.Entry = .{ .saved = null, .bytes = 0, .born = p.q.prompt_len, .used = 0, .last = &.{}, .shared = false };
        const e = if (node.entry) |*entry| entry else &empty;
        const name = t.stateName(p.q, node.end);
        if (t.worker.has(name)) return;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.tree.gpa);
        try s.tree.take(node, &ids);
        defer for (ids.items) |id| s.tree.pages.vtable.release(s.tree.pages.ptr, id);
        const n = node.end / s.rules.page;
        var names: std.ArrayList(manifest.Ref) = .empty;
        defer names.deinit(a);
        try names.resize(a, ids.items.len);
        const temp = try a.alloc(Name, n);
        defer a.free(temp);
        for (0..s.tree.per) |g| {
            chain.blocks(t.keying(p.q), p.q.key, &.{}, p.q.starts, node.end, @intCast(g), @intCast(n), temp);
            for (temp, 0..) |v, i| names.items[i * s.tree.per + g] = .{ .name = v, .bytes = t.codec.page_bytes };
        }
        for (ids.items, names.items) |id, key| try t.page(id, key.name);
        for (e.parts, 0..) |part, g| for (part.ids, 0..) |id, i| {
            var sha = std.crypto.hash.sha2.Sha256.init(.{});
            sha.update("cut-part-page-v1");
            sha.update(&name);
            const gi = [_]u64{ g, i };
            sha.update(std.mem.sliceAsBytes(&gi));
            const key = sha.finalResult();
            try t.page(id, key);
            try names.append(a, .{ .name = key, .bytes = t.codec.page_bytes });
        };
        const saved = if (e.saved) |sv| try t.codec.state_size.?(t.codec.ctx, sv) else 0;
        var off: u64 = 0;
        while (off < saved) {
            const len = @min(t.codec.page_bytes, saved - off);
            var sha = std.crypto.hash.sha2.Sha256.init(.{});
            sha.update("cut-saved-page-v1");
            sha.update(&name);
            sha.update(std.mem.asBytes(&off));
            const key = sha.finalResult();
            try names.append(a, .{ .name = key, .bytes = len });
            if (!t.worker.has(key)) {
                if (!t.worker.fits(len)) return error.StagingBusy;
                const data = try a.alloc(u8, @intCast(len));
                errdefer a.free(data);
                try t.codec.read_state.?(t.codec.ctx, e.saved.?, off, data);
                try t.enqueue(key, .block, 0, data, &.{});
            }
            off += len;
        }
        const size = manifest.size(e.parts.len);
        if (!t.worker.fits(size + names.items.len * @sizeOf(manifest.Ref))) return error.StagingBusy;
        const payload = try manifest.encode(a, ids.items.len, saved, e.shared, e.parts);
        errdefer a.free(payload);
        const meta = try a.dupe(u8, std.mem.sliceAsBytes(names.items));
        errdefer a.free(meta);
        try t.enqueue(name, .state, node.end, payload, meta);
    }
    pub fn prefetch(t: *Tier, q: radix.Query) void {
        if (t.hkv != null) return;
        if (!t.allowed(q) or !t.store.on() or q.key.len <= t.store.rules.lookahead + 1) return;
        const request = t.requestName(q);
        if (t.worker.readJob(request) != null) return;
        const from: u32 = if (t.store.find(q)) |f| f.at() else 0;
        var candidates: std.ArrayList(work.Candidate) = .empty;
        defer candidates.deinit(a);
        const rules = t.store.rules;
        const page_ = rules.page;
        var at = (q.prompt_len - @max(1, rules.lookahead)) / page_ * page_;
        while (at > from) : (at -= page_) {
            if (!names_.resumes(t.store, q, @intCast(at))) continue;
            candidates.append(a, .{ .name = t.stateName(q, @intCast(at)), .at = @intCast(at), .pages = at / page_ * t.store.tree.per }) catch return;
        }
        if (candidates.items.len == 0) return;
        const j = a.create(work.Job) catch return;
        j.* = .{ .tag = .read, .name = request, .candidates = candidates.toOwnedSlice(a) catch {
            a.destroy(j);
            return;
        } };
        if (!t.worker.submit(j)) {
            a.free(j.candidates);
            a.destroy(j);
            t.counts.budget += 1;
        }
    }
    pub fn sweep(t: *Tier, ctx: *anyopaque, named: *const fn (*anyopaque, Name) bool) void {
        if (t.hkv != null) return;
        t.worker.sweep(ctx, named);
    }
    pub fn restore(t: *Tier, q: radix.Query) void {
        if (t.hkv) |backend| {
            backend.restore(t.store, t.codec, q, &t.counts);
            return;
        }
        t.prefetch(q);
        if (!t.allowed(q)) return;
        const request = t.requestName(q);
        const j = t.worker.readJob(request) orelse return;
        const until = clock.nowNs() + t.wait_ns;
        while (!j.done.load(.acquire) and clock.nowNs() < until) clock.nap();
        if (!j.done.load(.acquire)) {
            t.counts.budget += 1;
            return;
        }
        defer t.worker.remove(j);
        if (j.failure) |why| {
            t.miss(why);
            return;
        }
        if (j.bundle == null) {
            t.miss(.no_page);
            return;
        }
        t.hydrate(q, j) catch |err| {
            t.worker.reject(j);
            t.miss(work.fs.reason(err));
            return;
        };
        t.counts.restored += 1;
    }
    fn hydrate(t: *Tier, q: radix.Query, j: *work.Job) !void {
        try @import("prompt_page_hydrate.zig").into(t.store, t.codec, q, Loaded{ .at = j.at, .bundle = &j.bundle.? });
    }
    fn miss(t: *Tier, why: work.fs.Reason) void {
        switch (why) {
            .no_page => t.counts.no_page += 1,
            .key_mismatch => t.counts.key_mismatch += 1,
            .budget => t.counts.budget += 1,
            .corrupt => t.counts.corrupt += 1,
            .io => t.counts.io += 1,
        }
    }
    /// Memory pressure may abandon an unstaged cut; private writes can finish, and admission must keep working.
    pub fn pressure(t: *Tier) void {
        const gpa = t.store.tree.gpa;
        for (t.pending.items) |p| {
            p.node.pins -= 1;
            gpa.free(p.key);
            gpa.free(p.starts);
            t.counts.budget += 1;
        }
        t.pending.clearRetainingCapacity();
        t.pending_bytes = 0;
    }
    pub fn close(t: *Tier) void {
        const gpa = t.store.tree.gpa;
        t.pressure();
        t.pending.deinit(gpa);
        t.store.disk = null;
        if (t.hkv) |backend| backend.close() else t.worker.close();
        gpa.destroy(t);
    }
};
