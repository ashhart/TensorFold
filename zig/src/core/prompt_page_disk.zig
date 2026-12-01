//! An exact disk tier below the radix store: safe-boundary staging, file-only write-behind, checked read-ahead.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const radix = @import("prompt_radix.zig");
const chain = @import("rows_chain.zig");
const work = @import("page_disk_worker.zig");
const manifest = @import("page_disk_manifest.zig");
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
};
pub const Identity = struct { checkpoint: Name, profile: Name };
pub const Counts = struct { restored: u64 = 0, no_page: u64 = 0, key_mismatch: u64 = 0, budget: u64 = 0, corrupt: u64 = 0, io: u64 = 0 };
const Pending = struct { node: *radix.Node, key: []u32, starts: []u32, q: radix.Query };
pub const Tier = struct {
    store: *radix.Store,
    codec: Codec,
    identity: Identity,
    worker: *work.Worker,
    pending: std.ArrayList(Pending) = .empty,
    pending_bytes: u64 = 0,
    counts: Counts = .{},
    /// A native adapter can hydrate before it enters a linked backend's prompt operation.
    external_restore: bool = false,
    wait_ns: i128 = 30 * std.time.ns_per_s,

    pub fn open(s: *radix.Store, root: []const u8, identity: Identity, codec: Codec, limits: work.fs.Limits) !*Tier {
        if (s.disk != null) return error.PageDiskAlreadyAttached;
        if (s.legacy and (codec.state_size == null or codec.read_state == null or codec.state_blank == null or codec.write_state == null or codec.state_finish == null)) return error.PageDiskStateCodec;
        if (codec.page_bytes == 0 or s.tree.pages.vtable.hold == null) return error.PageDiskPageCodec;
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
    fn keying(t: *const Tier, q: radix.Query) chain.Keying {
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update("radix-page-context-v1");
        sha.update(&t.identity.checkpoint);
        sha.update(&t.identity.profile);
        const values = [_]u64{ q.namespace, @intFromBool(q.salt != null), q.salt orelse 0, q.frame, t.store.tree.per, t.codec.page_bytes, t.store.rules.grid };
        sha.update(std.mem.sliceAsBytes(&values));
        return .{ .identity = 0, .context = sha.finalResult(), .block = @intCast(t.store.rules.page), .lookahead = t.store.rules.lookahead, .planned = t.store.rules.planned, .grid = t.store.rules.grid };
    }
    fn allowed(t: *Tier, q: radix.Query) bool {
        if (q.key.len != q.prompt_len or q.images.len != 0 or q.frame != 0) {
            t.counts.key_mismatch += 1;
            return false;
        }
        return true;
    }
    fn stateName(t: *const Tier, q: radix.Query, at: u32) Name {
        return chain.state(t.keying(q), q.key[0 .. at + t.store.rules.lookahead], &.{}, q.starts, at);
    }
    pub fn requestName(t: *const Tier, q: radix.Query) Name {
        return chain.state(t.keying(q), q.key, &.{}, q.starts, q.prompt_len);
    }
    /// Keep callbacks only pin immutable sources; no disk or cross-rank operations can run inside a forward.
    pub fn kept(t: *Tier, q: radix.Query, node: *radix.Node) void {
        if (!t.allowed(q) or (node.entry == null and !t.store.page_only) or node.end % t.store.rules.page != 0) return;
        for (t.pending.items) |p| if (p.node == node) return;
        const bytes = (q.key.len + q.starts.len) * 4;
        if (t.pending.items.len >= 64 or bytes > t.worker.limits.staging -| t.pending_bytes) {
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
        const size = @sizeOf(manifest.Header) + e.parts.len * @sizeOf(manifest.Part);
        if (!t.worker.fits(size + names.items.len * @sizeOf(manifest.Ref))) return error.StagingBusy;
        const payload = try a.alloc(u8, size);
        errdefer a.free(payload);
        const h: manifest.Header = .{ .prefix = @intCast(ids.items.len), .parts = @intCast(e.parts.len), .saved = saved, .shared = @intFromBool(e.shared) };
        @memcpy(payload[0..@sizeOf(manifest.Header)], std.mem.asBytes(&h));
        for (e.parts, 0..) |part, i| {
            const d: manifest.Part = .{ .base = part.base, .count = @intCast(part.ids.len), .bytes = part.bytes };
            @memcpy(payload[@sizeOf(manifest.Header) + i * @sizeOf(manifest.Part) ..][0..@sizeOf(manifest.Part)], std.mem.asBytes(&d));
        }
        const meta = try a.dupe(u8, std.mem.sliceAsBytes(names.items));
        errdefer a.free(meta);
        try t.enqueue(name, .state, node.end, payload, meta);
    }
    pub fn prefetch(t: *Tier, q: radix.Query) void {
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
            const aligned = if (!rules.planned) true else if (q.starts.len > 0) std.mem.indexOfScalar(u32, q.starts, @intCast(at)) != null else at % rules.grid == 0;
            if (!aligned) continue;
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
        t.worker.sweep(ctx, named);
    }
    pub fn restore(t: *Tier, q: radix.Query) void {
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
        const s = t.store;
        const tree = &s.tree;
        const b = &j.bundle.?;
        const n = j.at / s.rules.page * tree.per;
        if (b.state.len < @sizeOf(manifest.Header)) return error.Corrupt;
        const header = std.mem.bytesToValue(manifest.Header, b.state.bytes[0..@sizeOf(manifest.Header)]);
        const saved_pages = header.saved / t.codec.page_bytes + @intFromBool(header.saved % t.codec.page_bytes != 0);
        if (saved_pages > b.pages.len) return error.Corrupt;
        const data_pages = b.pages.len - saved_pages;
        const view = try manifest.parse(tree.gpa, b.state.bytes[0..b.state.len], n, s.decl.specs.len, s.legacy, data_pages, tree.pages.bytes);
        defer tree.gpa.free(view.descriptors);
        for (b.pages[0..data_pages]) |bytes| if (bytes.len != t.codec.page_bytes) return error.Corrupt;
        for (view.descriptors, s.decl.specs, 0..) |d, spec, g| {
            if (spec.make == .copied) {
                const expected = s.decl.hooks.?.vtable.bytes(s.decl.hooks.?.ptr, @intCast(g), j.at);
                if (d.base != 0 or d.bytes != expected) return error.Corrupt;
            } else if (d.bytes != 0 or spec.rows == 0 or @as(u64, d.base) * spec.rows > j.at) return error.Corrupt;
        }
        if (if (s.find(q)) |f| f.at() >= j.at else false) return;
        const k: radix.Key = .{ .tokens = q.key, .images = q.images, .ns = .{ .namespace = q.namespace, .salt = q.salt, .frame = q.frame } };
        var prefix: std.ArrayList(u32) = .empty;
        defer prefix.deinit(tree.gpa);
        if (tree.deepestPage(k, j.at, s.resumableForDisk(q))) |hit| try tree.takeTo(hit, &prefix);
        const reused = prefix.items.len;
        defer for (prefix.items[0..reused]) |id| tree.pages.vtable.release(tree.pages.ptr, id);
        if (!s.diskRoom(q)) return error.Budget;
        const fresh = try tree.gpa.alloc(u32, data_pages - reused);
        defer tree.gpa.free(fresh);
        if (!tree.pages.vtable.hold.?(tree.pages.ptr, fresh)) return error.Budget;
        var adopted_parts = false;
        defer for (fresh, 0..) |id, i| {
            if (!adopted_parts or i < n - reused) tree.pages.vtable.release(tree.pages.ptr, id);
        };
        for (fresh, b.pages[reused..data_pages]) |id, bytes| try t.codec.write_page(t.codec.ctx, id, bytes.bytes[0..bytes.len]);
        try prefix.appendSlice(tree.gpa, fresh[0 .. n - reused]);
        var saved: ?pc.Saved = if (s.legacy) try t.codec.state_blank.?(t.codec.ctx, j.at, header.saved) else null;
        errdefer if (saved) |v| tree.family.vtable.drop(tree.family.ptr, v);
        if (saved) |sv| {
            var off: u64 = 0;
            for (b.pages[data_pages..]) |bytes| {
                if (bytes.len != @min(t.codec.page_bytes, header.saved - off)) return error.Corrupt;
                try t.codec.write_state.?(t.codec.ctx, sv, off, bytes.bytes[0..bytes.len]);
                off += bytes.len;
            }
            try t.codec.state_finish.?(t.codec.ctx, sv);
        }
        const last = try tree.gpa.dupe(u32, q.key);
        errdefer tree.gpa.free(last);
        const ps = try tree.gpa.alloc(radix.Parts.Part, view.descriptors.len);
        errdefer tree.gpa.free(ps);
        var done: usize = 0;
        errdefer for (ps[0..done]) |part| tree.gpa.free(part.ids);
        var index: usize = n;
        for (ps, view.descriptors) |*p, d| {
            p.* = .{ .base = d.base, .ids = try tree.gpa.dupe(u32, fresh[index - reused ..][0..d.count]), .bytes = d.bytes };
            index += d.count;
            done += 1;
        }
        try tree.holds.reserve(tree.gpa, index - n);
        const path = try tree.gpa.alloc(u32, n);
        defer tree.gpa.free(path);
        var key = k;
        key.tokens = q.key[0 .. j.at + s.rules.lookahead];
        const node = try tree.insert(key, prefix.items, path);
        if (node.entry != null) return error.PageDiskExisting;
        if (s.page_only) {
            tree.gpa.free(last);
            tree.gpa.free(ps);
            return;
        }
        for (fresh[n - reused ..]) |id| tree.holds.adoptHeldAssumeCapacity(id);
        node.entry = .{ .saved = saved, .parts = ps, .bytes = if (s.legacy) tree.family.vtable.bytes(tree.family.ptr, j.at) else 0, .born = q.prompt_len, .used = tree.clock, .last = last, .shared = view.header.shared != 0 };
        saved = null;
        adopted_parts = true;
        tree.snaps += 1;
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
        t.worker.close();
        gpa.destroy(t);
    }
};
