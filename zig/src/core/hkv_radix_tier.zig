//! HorizonKV `HkvColdStore` backend for `prompt_radix.Store` via `prompt_page_disk.Codec` and `prompt_page_hydrate`.
const std = @import("std");
const radix = @import("prompt_radix.zig");
const disk = @import("prompt_page_disk.zig");
const manifest = @import("page_disk_manifest.zig");
const names_ = @import("prompt_page_names.zig");
const hkv = @import("hkv_cold_tier.zig");
const work = @import("page_disk_worker.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

const CUT_MAGIC: [4]u8 = .{ 'H', 'K', 'V', 'C' };

/// Maps a HorizonKV staging/restore error to `page_disk_files.Reason` for `PageDisk.Tier.counts`.
pub fn reason(err: anyerror) work.fs.Reason {
    return switch (err) {
        error.NodeNotFound, error.FileNotFound => .no_page,
        error.Budget, error.OutOfMemory => .budget,
        error.Corrupt,
        error.BadMagic,
        error.TooShort,
        error.UnsupportedVersion,
        error.MalformedHeader,
        error.KeyMismatch,
        error.LengthMismatch,
        error.ChecksumMismatch,
        error.InvalidRegistry,
        error.PageDiskExisting,
        => .corrupt,
        else => .io,
    };
}

/// Exact page-disk backend storing bit-identical radix pages and cut-point snapshots in `HkvColdStore`.
pub const Backend = struct {
    gpa: Allocator,
    store: hkv.HkvColdStore,
    max_disk_bytes: u64,

    pub fn open(
        gpa: Allocator,
        io: std.Io,
        s: *const radix.Store,
        root: []const u8,
        identity: names_.Identity,
        page_bytes: u64,
        max_disk_bytes: u64,
    ) !*Backend {
        const schema = schemaHash(s, identity.profile, page_bytes);
        const b = try gpa.create(Backend);
        errdefer gpa.destroy(b);
        b.* = .{
            .gpa = gpa,
            .store = try hkv.HkvColdStore.open(gpa, io, root, .{
                .page_tokens = @intCast(s.rules.page),
                .model_fingerprint = identity.checkpoint,
                .layer_schema_hash = schema,
            }),
            .max_disk_bytes = max_disk_bytes,
        };
        return b;
    }

    pub fn close(b: *Backend) void {
        const gpa = b.gpa;
        b.store.deinit();
        gpa.destroy(b);
    }

    /// Only unsalted, default-namespace whole-token queries with zero lookahead map to shared radix chains.
    pub fn allowed(s: *const radix.Store, q: radix.Query) bool {
        return names_.whole(q) and q.salt == null and q.namespace == 0 and q.starts.len == 0 and s.rules.lookahead == 0;
    }

    /// Stage one pinned radix cut into content-addressed `.hkvnode` files outside any forward pass.
    pub fn stage(b: *Backend, s: *radix.Store, codec: disk.Codec, q: radix.Query, node: *radix.Node) !void {
        const gpa = b.gpa;
        var empty: radix.Entry = .{ .saved = null, .bytes = 0, .born = q.prompt_len, .used = 0, .last = &.{}, .shared = false };
        const e = if (node.entry) |*entry| entry else &empty;

        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.tree.gpa);
        try s.tree.take(node, &ids);
        defer for (ids.items) |id| s.tree.pages.vtable.release(s.tree.pages.ptr, id);

        const page_tokens: usize = @intCast(s.rules.page);
        const n_logical: usize = @intCast(node.end / s.rules.page);
        if (n_logical == 0 or ids.items.len != n_logical * s.tree.per) return error.Corrupt;

        const pb: usize = @intCast(codec.page_bytes);
        const cut_blob = try encodeCutBlob(gpa, codec, ids.items.len, e);
        defer gpa.free(cut_blob);

        const kv_buf = try gpa.alloc(u8, s.tree.per * pb);
        defer gpa.free(kv_buf);

        var cur_key = b.store.root_key;
        for (0..n_logical) |p| {
            for (0..s.tree.per) |g| {
                const pid = ids.items[p * s.tree.per + g];
                try codec.read_page(codec.ctx, pid, kv_buf[g * pb .. (g + 1) * pb]);
            }
            const tok_slice = q.key[p * page_tokens .. (p + 1) * page_tokens];
            const rec_slice: []const u8 = if (p + 1 == n_logical) cut_blob else &.{};
            cur_key = try b.store.putNode(cur_key, tok_slice, kv_buf, &.{}, rec_slice);
        }

        if (b.max_disk_bytes > 0 and b.store.totalDiskBytes() > b.max_disk_bytes) {
            const evicted = try b.store.evictLru(gpa, b.max_disk_bytes);
            gpa.free(evicted);
        }
    }

    /// Look up the deepest SHA-256-verified resumable cut on disk and hydrate it into `s`.
    pub fn restore(b: *Backend, s: *radix.Store, codec: disk.Codec, q: radix.Query, counts: *disk.Counts) void {
        if (!allowed(s, q)) {
            counts.key_mismatch += 1;
            return;
        }
        if (!s.on() or q.key.len <= s.past()) return;
        const from: u32 = if (s.find(q)) |f| f.at() else 0;
        const page: u32 = @intCast(s.rules.page);
        const max_at: u32 = (q.prompt_len -| s.past()) / page * page;
        if (max_at <= from) return;

        var match = b.store.lookupPrefix(b.gpa, q.key[0..max_at]) catch |err| {
            bump(counts, reason(err));
            return;
        };
        defer match.deinit(b.gpa);
        if (match.keys.len == 0) {
            counts.no_page += 1;
            return;
        }

        var idx = match.keys.len;
        while (idx > 0) : (idx -= 1) {
            const at: u32 = @as(u32, @intCast(idx)) * page;
            if (at <= from) return;
            if (!names_.resumes(s, q, at)) continue;
            const entry = b.store.nodes.get(match.keys[idx - 1]) orelse continue;
            if (!entry.has_recurrent_snapshot) continue;

            b.hydrateCut(s, codec, q, match.keys[0..idx], at) catch |err| {
                bump(counts, reason(err));
                return;
            };
            counts.restored += 1;
            return;
        }
        counts.no_page += 1;
    }

    fn hydrateCut(b: *Backend, s: *radix.Store, codec: disk.Codec, q: radix.Query, keys: []const [32]u8, at: u32) !void {
        const gpa = b.gpa;
        const per = s.tree.per;
        const pb: usize = @intCast(codec.page_bytes);

        var recs = try gpa.alloc(hkv.NodeRecord, keys.len);
        var loaded_n: usize = 0;
        defer {
            for (recs[0..loaded_n]) |*r| r.deinit(gpa);
            gpa.free(recs);
        }
        for (keys, 0..) |k, i| {
            recs[i] = try b.store.getNode(gpa, k);
            loaded_n = i + 1;
            if (recs[i].kv_bytes.len != per * pb) return error.Corrupt;
        }

        const cut_blob = recs[keys.len - 1].recurrent_bytes;
        if (cut_blob.len < 8 or !std.mem.eql(u8, cut_blob[0..4], &CUT_MAGIC)) return error.Corrupt;
        const man_len: usize = std.mem.readInt(u32, cut_blob[4..8], .little);
        if (man_len < @sizeOf(manifest.Header) or 8 + man_len > cut_blob.len) return error.Corrupt;
        const man_bytes = cut_blob[8 .. 8 + man_len];
        const hdr = std.mem.bytesToValue(manifest.Header, man_bytes[0..@sizeOf(manifest.Header)]);

        const rem = cut_blob[8 + man_len ..];
        const saved_len: usize = std.math.cast(usize, hdr.saved) orelse return error.Corrupt;
        if (saved_len > rem.len) return error.Corrupt;
        const part_bytes = rem.len - saved_len;
        if (part_bytes % pb != 0) return error.Corrupt;

        const loaded: Loaded = .{
            .at = at,
            .per = per,
            .page_bytes = pb,
            .recs = recs,
            .man_bytes = man_bytes,
            .part_bytes = rem[0..part_bytes],
            .saved_bytes = rem[part_bytes..],
        };
        try @import("prompt_page_hydrate.zig").into(s, codec, q, loaded);
    }
};

const Loaded = struct {
    at: u32,
    per: usize,
    page_bytes: usize,
    recs: []const hkv.NodeRecord,
    man_bytes: []const u8,
    part_bytes: []const u8,
    saved_bytes: []const u8,

    pub fn state(l: Loaded) []const u8 {
        return l.man_bytes;
    }

    pub fn pages(l: Loaded) usize {
        const prefix_pages = l.recs.len * l.per;
        const part_pages = l.part_bytes.len / l.page_bytes;
        const saved_pages = l.saved_bytes.len / l.page_bytes + @intFromBool(l.saved_bytes.len % l.page_bytes != 0);
        return prefix_pages + part_pages + saved_pages;
    }

    pub fn size(l: Loaded, i: usize) u64 {
        const data_pages = l.recs.len * l.per + l.part_bytes.len / l.page_bytes;
        if (i < data_pages) return l.page_bytes;
        const off = (i - data_pages) * l.page_bytes;
        return @min(l.page_bytes, l.saved_bytes.len - off);
    }

    pub fn page(l: Loaded, i: usize) ![]const u8 {
        const prefix_pages = l.recs.len * l.per;
        if (i < prefix_pages) {
            const p = i / l.per;
            const g = i % l.per;
            return l.recs[p].kv_bytes[g * l.page_bytes .. (g + 1) * l.page_bytes];
        }
        const part_pages = l.part_bytes.len / l.page_bytes;
        const data_pages = prefix_pages + part_pages;
        if (i < data_pages) {
            const pi = i - prefix_pages;
            return l.part_bytes[pi * l.page_bytes .. (pi + 1) * l.page_bytes];
        }
        const off = (i - data_pages) * l.page_bytes;
        const len = @min(l.page_bytes, l.saved_bytes.len - off);
        return l.saved_bytes[off .. off + len];
    }
};

fn encodeCutBlob(a: Allocator, codec: disk.Codec, prefix_pages: usize, e: *const radix.Entry) ![]u8 {
    const saved_len: u64 = if (e.saved) |sv| try codec.state_size.?(codec.ctx, sv) else 0;
    const saved_usize: usize = std.math.cast(usize, saved_len) orelse return error.OutOfMemory;
    const man = try manifest.encode(a, prefix_pages, saved_len, e.shared, e.parts);
    defer a.free(man);

    var part_count: usize = 0;
    for (e.parts) |part| part_count += part.ids.len;
    const pb: usize = @intCast(codec.page_bytes);
    const total = 8 + man.len + part_count * pb + saved_usize;
    const out = try a.alloc(u8, total);
    errdefer a.free(out);

    @memcpy(out[0..4], &CUT_MAGIC);
    std.mem.writeInt(u32, out[4..8], @intCast(man.len), .little);
    @memcpy(out[8 .. 8 + man.len], man);

    var off: usize = 8 + man.len;
    for (e.parts) |part| {
        for (part.ids) |pid| {
            try codec.read_page(codec.ctx, pid, out[off .. off + pb]);
            off += pb;
        }
    }
    if (saved_usize > 0) {
        var so: u64 = 0;
        while (so < saved_len) {
            const chunk: usize = @intCast(@min(codec.page_bytes, saved_len - so));
            try codec.read_state.?(codec.ctx, e.saved.?, so, out[off .. off + chunk]);
            off += chunk;
            so += chunk;
        }
    }
    return out;
}

fn schemaHash(s: *const radix.Store, profile: [32]u8, page_bytes: u64) [32]u8 {
    var sha = Sha256.init(.{});
    sha.update("hkv-tf-radix-v1\x00");
    sha.update(&profile);
    const vals = [_]u64{
        s.tree.per,
        page_bytes,
        s.rules.grid,
        s.rules.lookahead,
        @intFromBool(s.rules.planned),
        @intFromBool(s.legacy),
        @intFromBool(s.page_only),
        s.decl.specs.len,
    };
    sha.update(std.mem.sliceAsBytes(&vals));
    return sha.finalResult();
}

fn bump(counts: *disk.Counts, why: work.fs.Reason) void {
    switch (why) {
        .no_page => counts.no_page += 1,
        .key_mismatch => counts.key_mismatch += 1,
        .budget => counts.budget += 1,
        .corrupt => counts.corrupt += 1,
        .io => counts.io += 1,
    }
}
