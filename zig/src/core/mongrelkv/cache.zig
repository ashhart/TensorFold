//! Startup HMAC/fingerprint cache, TOCTOU-safe digest LRU, opt-in immutable path LRU, and GPU hydrated LRU.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const sec = @import("security.zig");

/// Cached verified summary for a MongrelKV page bundle (including compact 4 B/tok mhsp_tok_hist_le32).
pub const VerifiedSummary = struct {
    format: types.Format,
    n_tokens: u32,
    n_layers: u32,
    n_kv_heads: u32,
    mkkv_version: u32 = 0,
    mkkv_scope: types.c.mk_mkkv_scope_t = 0,
    has_local_swa_layers: bool = false,
    is_sparse_global_only: bool = false,
    crc32: u32 = 0,
    page_sha256: [64]u8 = @splat(0),
    manifest: ?types.ManifestSummary = null,
    has_hybrid_envelope: bool = false,
    envelope_model_fp: [32]u8 = @splat(0),
    envelope_tokenizer_fp: [32]u8 = @splat(0),
    envelope_adapter_fp: [32]u8 = @splat(0),
    envelope_prefix_sha: [32]u8 = @splat(0),
    /// Compact little-endian i32 bytes (`4 B/tok`, F5) for MHSP `tok_hist`.
    mhsp_tok_hist_le32: []u8 = &.{},
    /// Confined source dir/path (owned when stored in immutable path cache).
    source_dir: []u8 = &.{},
    source_path: []u8 = &.{},

    pub fn deinit(self: *VerifiedSummary, gpa: Allocator) void {
        if (self.mhsp_tok_hist_le32.len > 0) gpa.free(self.mhsp_tok_hist_le32);
        if (self.source_dir.len > 0) gpa.free(self.source_dir);
        if (self.source_path.len > 0) gpa.free(self.source_path);
        self.* = undefined;
    }

    pub fn clone(self: *const VerifiedSummary, gpa: Allocator) Allocator.Error!VerifiedSummary {
        var out = self.*;
        out.mhsp_tok_hist_le32 = &.{};
        out.source_dir = &.{};
        out.source_path = &.{};
        errdefer out.deinit(gpa);
        if (self.mhsp_tok_hist_le32.len > 0) out.mhsp_tok_hist_le32 = try gpa.dupe(u8, self.mhsp_tok_hist_le32);
        if (self.source_dir.len > 0) out.source_dir = try gpa.dupe(u8, self.source_dir);
        if (self.source_path.len > 0) out.source_path = try gpa.dupe(u8, self.source_path);
        return out;
    }

    pub fn memoryBytes(self: *const VerifiedSummary) usize {
        return @sizeOf(VerifiedSummary) + self.mhsp_tok_hist_le32.len + self.source_dir.len + self.source_path.len;
    }
};

pub const DigestKey = struct {
    page_sha256: [64]u8,
    crc32: u32,
    manifest_sha256: [32]u8,
    raw_sha256: [32]u8,
    has_manifest: bool,
    has_raw: bool,
    policy_digest: [32]u8,
};

const DigestEntry = struct {
    key: DigestKey,
    summary: VerifiedSummary,
    bytes: usize,
    last_used: u64,
};

const ImmutableEntry = struct {
    tenant_id: []u8,
    page_path: []u8,
    manifest_path: []u8,
    policy_digest: [32]u8,
    generation: u64,
    summary: VerifiedSummary,
    bytes: usize,
    last_used: u64,

    fn deinit(self: *ImmutableEntry, gpa: Allocator) void {
        gpa.free(self.tenant_id);
        gpa.free(self.page_path);
        if (self.manifest_path.len > 0) gpa.free(self.manifest_path);
        self.summary.deinit(gpa);
    }
};

/// Thread-safe server-lifetime cache for startup policy, TOCTOU digest LRU, and opt-in immutable path LRU.
pub const RuntimeCache = struct {
    gpa: Allocator,
    mutex: std.atomic.Mutex = .unlocked,
    hmac_key_owned: ?[]u8 = null,
    hmac_key_slice: []const u8 = "",
    base_fingerprint: ?types.BaseFingerprint = null,
    policy_digest: [32]u8 = @splat(0),
    immutable_enabled: bool = false,
    immutable_generation: u64 = 1,

    digest_max_entries: usize = 512,
    digest_max_bytes: usize = 64 * 1024 * 1024,
    digest_used_bytes: usize = 0,
    digest_entries: std.ArrayList(DigestEntry) = .empty,

    immutable_max_entries: usize = 256,
    immutable_max_bytes: usize = 64 * 1024 * 1024,
    immutable_used_bytes: usize = 0,
    immutable_entries: std.ArrayList(ImmutableEntry) = .empty,

    clock: u64 = 0,
    digest_hits: u64 = 0,
    digest_misses: u64 = 0,
    immutable_hits: u64 = 0,
    immutable_misses: u64 = 0,

    fn lock(self: *RuntimeCache) void {
        while (!self.mutex.tryLock()) std.Thread.yield() catch {};
    }

    fn unlock(self: *RuntimeCache) void {
        self.mutex.unlock();
    }

    /// Load & validate HMAC key file and base_fingerprint file ONCE at startup; computes `policy_digest`.
    pub fn init(gpa: Allocator, cfg: types.Config, diag: ?*types.Diag) types.Error!RuntimeCache {
        var out: RuntimeCache = .{
            .gpa = gpa,
            .immutable_enabled = cfg.immutable_page_cache,
            .digest_max_entries = cfg.digest_cache_max_entries,
            .digest_max_bytes = cfg.digest_cache_max_bytes,
            .immutable_max_entries = cfg.immutable_cache_max_entries,
            .immutable_max_bytes = cfg.immutable_cache_max_bytes,
        };
        errdefer out.deinit();

        if (cfg.hmac_key_file) |kpath| {
            const k = try sec.readHmacKeyFileStrict(gpa, kpath, diag);
            out.hmac_key_owned = k;
            out.hmac_key_slice = k;
        } else if (cfg.hmac_key_raw) |raw_k| {
            out.hmac_key_slice = raw_k;
        }

        if (cfg.base_fingerprint_file) |bfp_path| {
            const sp = types.splitParentAndName(bfp_path);
            var roots_buf: [1][]const u8 = .{sp.dir};
            const roots = if (sp.dir.len > 0) roots_buf[0..] else cfg.allowed_dirs;
            const bfp_bytes = try sec.readConfinedMulti(gpa, roots, sp.name, types.max_manifest_bytes, null, diag);
            defer gpa.free(bfp_bytes);
            out.base_fingerprint = try sec.parseBaseFingerprintJson(bfp_bytes, diag);
        }

        out.policy_digest = computePolicyDigest(cfg, out.hmac_key_slice, out.base_fingerprint);
        return out;
    }

    pub fn deinit(self: *RuntimeCache) void {
        for (self.digest_entries.items) |*e| e.summary.deinit(self.gpa);
        self.digest_entries.deinit(self.gpa);
        for (self.immutable_entries.items) |*e| e.deinit(self.gpa);
        self.immutable_entries.deinit(self.gpa);
        if (self.hmac_key_owned) |k| {
            std.crypto.secureZero(u8, k);
            self.gpa.free(k);
        }
        self.* = undefined;
    }

    /// Return a `Config` augmented with cached startup HMAC key & base_fingerprint (zero per-request disk reads).
    pub fn applyToConfig(self: *const RuntimeCache, cfg: types.Config) types.Config {
        var out = cfg;
        if (self.hmac_key_slice.len > 0) out.cached_hmac_key = self.hmac_key_slice;
        if (self.base_fingerprint) |bf| out.cached_base_fingerprint = bf;
        return out;
    }

    /// Atomically bump immutable cache generation and purge all cached path snapshots.
    pub fn invalidateImmutableCache(self: *RuntimeCache) void {
        self.lock();
        defer self.unlock();
        self.immutable_generation +%= 1;
        if (self.immutable_generation == 0) self.immutable_generation = 1;
        for (self.immutable_entries.items) |*e| e.deinit(self.gpa);
        self.immutable_entries.clearRetainingCapacity();
        self.immutable_used_bytes = 0;
    }

    pub fn getDigest(self: *RuntimeCache, gpa: Allocator, key: DigestKey) Allocator.Error!?VerifiedSummary {
        if (self.digest_max_entries == 0 or self.digest_max_bytes == 0) return null;
        self.lock();
        defer self.unlock();
        for (self.digest_entries.items) |*e| {
            if (digestKeyEql(e.key, key)) {
                self.clock += 1;
                e.last_used = self.clock;
                self.digest_hits += 1;
                return try e.summary.clone(gpa);
            }
        }
        self.digest_misses += 1;
        return null;
    }

    pub fn putDigest(self: *RuntimeCache, key: DigestKey, summary: *const VerifiedSummary) Allocator.Error!void {
        if (self.digest_max_entries == 0 or self.digest_max_bytes == 0) return;
        const entry_bytes = summary.memoryBytes() + @sizeOf(DigestEntry);
        if (entry_bytes > self.digest_max_bytes) return;
        var cloned = try summary.clone(self.gpa);
        errdefer cloned.deinit(self.gpa);

        self.lock();
        defer self.unlock();
        for (self.digest_entries.items) |*e| {
            if (digestKeyEql(e.key, key)) {
                self.digest_used_bytes -= e.bytes;
                e.summary.deinit(self.gpa);
                e.summary = cloned;
                e.bytes = entry_bytes;
                self.digest_used_bytes += entry_bytes;
                self.clock += 1;
                e.last_used = self.clock;
                return;
            }
        }
        while (self.digest_entries.items.len > 0 and
            (self.digest_entries.items.len >= self.digest_max_entries or
                self.digest_used_bytes + entry_bytes > self.digest_max_bytes))
        {
            var victim: usize = 0;
            for (self.digest_entries.items[1..], 1..) |e, idx| {
                if (e.last_used < self.digest_entries.items[victim].last_used) victim = idx;
            }
            var old = self.digest_entries.swapRemove(victim);
            self.digest_used_bytes -= old.bytes;
            old.summary.deinit(self.gpa);
        }
        self.clock += 1;
        try self.digest_entries.append(self.gpa, .{
            .key = key,
            .summary = cloned,
            .bytes = entry_bytes,
            .last_used = self.clock,
        });
        self.digest_used_bytes += entry_bytes;
    }

    pub fn getImmutable(
        self: *RuntimeCache,
        gpa: Allocator,
        tenant_id: []const u8,
        page_path: []const u8,
        manifest_path: []const u8,
    ) Allocator.Error!?VerifiedSummary {
        if (!self.immutable_enabled or self.immutable_max_entries == 0 or self.immutable_max_bytes == 0) return null;
        self.lock();
        defer self.unlock();
        const gen = self.immutable_generation;
        for (self.immutable_entries.items) |*e| {
            if (e.generation == gen and
                std.mem.eql(u8, &e.policy_digest, &self.policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path) and
                std.mem.eql(u8, e.manifest_path, manifest_path))
            {
                self.clock += 1;
                e.last_used = self.clock;
                self.immutable_hits += 1;
                return try e.summary.clone(gpa);
            }
        }
        self.immutable_misses += 1;
        return null;
    }

    pub fn putImmutable(
        self: *RuntimeCache,
        tenant_id: []const u8,
        page_path: []const u8,
        manifest_path: []const u8,
        summary: *const VerifiedSummary,
    ) Allocator.Error!void {
        if (!self.immutable_enabled or self.immutable_max_entries == 0 or self.immutable_max_bytes == 0) return;
        const entry_bytes = summary.memoryBytes() + @sizeOf(ImmutableEntry) + tenant_id.len + page_path.len + manifest_path.len;
        if (entry_bytes > self.immutable_max_bytes) return;

        var entry: ImmutableEntry = .{
            .tenant_id = try self.gpa.dupe(u8, tenant_id),
            .page_path = &.{},
            .manifest_path = &.{},
            .policy_digest = self.policy_digest,
            .generation = 0,
            .summary = undefined,
            .bytes = entry_bytes,
            .last_used = 0,
        };
        errdefer {
            self.gpa.free(entry.tenant_id);
            if (entry.page_path.len > 0) self.gpa.free(entry.page_path);
            if (entry.manifest_path.len > 0) self.gpa.free(entry.manifest_path);
        }
        entry.page_path = try self.gpa.dupe(u8, page_path);
        if (manifest_path.len > 0) entry.manifest_path = try self.gpa.dupe(u8, manifest_path);
        entry.summary = try summary.clone(self.gpa);
        errdefer entry.summary.deinit(self.gpa);

        self.lock();
        defer self.unlock();
        entry.generation = self.immutable_generation;
        for (self.immutable_entries.items) |*e| {
            if (e.generation == entry.generation and
                std.mem.eql(u8, &e.policy_digest, &entry.policy_digest) and
                std.mem.eql(u8, e.tenant_id, entry.tenant_id) and
                std.mem.eql(u8, e.page_path, entry.page_path) and
                std.mem.eql(u8, e.manifest_path, entry.manifest_path))
            {
                self.immutable_used_bytes -= e.bytes;
                e.deinit(self.gpa);
                self.clock += 1;
                entry.last_used = self.clock;
                e.* = entry;
                self.immutable_used_bytes += entry.bytes;
                return;
            }
        }
        while (self.immutable_entries.items.len > 0 and
            (self.immutable_entries.items.len >= self.immutable_max_entries or
                self.immutable_used_bytes + entry.bytes > self.immutable_max_bytes))
        {
            var victim: usize = 0;
            for (self.immutable_entries.items[1..], 1..) |e, idx| {
                if (e.last_used < self.immutable_entries.items[victim].last_used) victim = idx;
            }
            var old = self.immutable_entries.swapRemove(victim);
            self.immutable_used_bytes -= old.bytes;
            old.deinit(self.gpa);
        }
        self.clock += 1;
        entry.last_used = self.clock;
        try self.immutable_entries.append(self.gpa, entry);
        self.immutable_used_bytes += entry.bytes;
    }
};

fn digestKeyEql(a: DigestKey, b: DigestKey) bool {
    return a.crc32 == b.crc32 and
        a.has_manifest == b.has_manifest and
        a.has_raw == b.has_raw and
        std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
        std.mem.eql(u8, &a.manifest_sha256, &b.manifest_sha256) and
        std.mem.eql(u8, &a.raw_sha256, &b.raw_sha256) and
        std.mem.eql(u8, &a.policy_digest, &b.policy_digest);
}

pub fn computePolicyDigest(cfg: types.Config, hmac_key: []const u8, cached_bf: ?types.BaseFingerprint) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tf-mongrelkv-policy-v1");
    if (hmac_key.len > 0) {
        var kdig: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(hmac_key, &kdig, .{});
        h.update(&.{1});
        h.update(&kdig);
    } else {
        h.update(&.{0});
    }
    h.update(&.{
        @intFromBool(cfg.require_system_prompt_sha256),
        @intFromBool(cfg.require_base_fingerprint),
        if (cfg.runtime_oscar_rv_folded) |b| (@as(u8, 1) + @intFromBool(b)) else 0,
    });
    if (cfg.expected_system_prompt_sha256) |s| {
        h.update(&.{1});
        h.update(s);
    } else h.update(&.{0});
    if (cfg.expected_vo_basis_sha256) |s| {
        h.update(&.{1});
        h.update(s);
    } else h.update(&.{0});
    if (cached_bf) |bf| {
        h.update(&.{1});
        h.update(&bf.vo_basis_sha256);
        h.update(&.{@intFromBool(bf.is_oscar_rv_folded)});
    } else h.update(&.{0});
    var lim: [8]u8 = undefined;
    std.mem.writeInt(u64, &lim, cfg.max_page_bytes, .little);
    h.update(&lim);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Strictly isolated key for backend GPU hydrated snapshot caches (zero cross-tenant or cross-RoPE aliasing).
pub const HydratedKey = struct {
    page_sha256: [64]u8,
    crc32: u32,
    cache_salt: [74]u8,
    pos_offset: u32,
    captured_token_origin: u32,
    slice_start: u32 = 0,
    slice_len: u32 = 0,
    format: types.Format,

    pub fn eql(a: HydratedKey, b: HydratedKey) bool {
        return a.crc32 == b.crc32 and
            a.pos_offset == b.pos_offset and
            a.captured_token_origin == b.captured_token_origin and
            a.slice_start == b.slice_start and
            a.slice_len == b.slice_len and
            a.format == b.format and
            std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
            std.mem.eql(u8, &a.cache_salt, &b.cache_salt);
    }

    pub fn fromStaged(page: *const types.StagedPage, slice_start: u32, slice_len: u32) HydratedKey {
        return .{
            .page_sha256 = page.page_sha256,
            .crc32 = page.crc32,
            .cache_salt = page.cache_salt,
            .pos_offset = page.pos_offset,
            .captured_token_origin = page.captured_token_origin,
            .slice_start = slice_start,
            .slice_len = slice_len,
            .format = page.format,
        };
    }
};

/// Bounded refcounted LRU cache for immutable backend GPU hydrated snapshots (pinned while refs > 0).
pub fn HydratedCache(comptime Val: type) type {
    return struct {
        const Self = @This();
        pub const Entry = struct {
            key: HydratedKey,
            value: Val,
            at: u32,
            bytes: u64,
            refs: u32 = 0,
            last_used: u64 = 0,
            evicted: bool = false,
        };

        gpa: Allocator,
        max_bytes: u64 = 256 * 1024 * 1024,
        max_entries: usize = 16,
        used_bytes: u64 = 0,
        clock: u64 = 0,
        hits: u64 = 0,
        misses: u64 = 0,
        entries: std.ArrayList(*Entry) = .empty,
        evicted_pinned: std.ArrayList(*Entry) = .empty,

        pub fn init(gpa: Allocator, max_bytes: u64, max_entries: usize) Self {
            return .{ .gpa = gpa, .max_bytes = max_bytes, .max_entries = max_entries };
        }

        pub fn clear(self: *Self, ctx: anytype, comptime dropFn: fn (@TypeOf(ctx), Val) void) void {
            for (self.entries.items) |e| {
                dropFn(ctx, e.value);
                self.gpa.destroy(e);
            }
            self.entries.clearRetainingCapacity();
            for (self.evicted_pinned.items) |e| {
                dropFn(ctx, e.value);
                self.gpa.destroy(e);
            }
            self.evicted_pinned.clearRetainingCapacity();
            self.used_bytes = 0;
        }

        pub fn deinit(self: *Self, ctx: anytype, comptime dropFn: fn (@TypeOf(ctx), Val) void) void {
            self.clear(ctx, dropFn);
            self.entries.deinit(self.gpa);
            self.evicted_pinned.deinit(self.gpa);
        }

        /// Acquire a cached snapshot matching `key` (increments refcount); caller MUST call `release`.
        pub fn acquire(self: *Self, key: HydratedKey) ?struct { value: Val, at: u32 } {
            if (self.max_bytes == 0 or self.max_entries == 0) return null;
            for (self.entries.items) |e| {
                if (HydratedKey.eql(e.key, key)) {
                    self.clock += 1;
                    e.last_used = self.clock;
                    e.refs += 1;
                    self.hits += 1;
                    return .{ .value = e.value, .at = e.at };
                }
            }
            self.misses += 1;
            return null;
        }

        /// Insert a snapshot and acquire 1 refcount; returns false if uncacheable (too big or disabled).
        pub fn insertAndAcquire(
            self: *Self,
            key: HydratedKey,
            value: Val,
            at: u32,
            bytes: u64,
            ctx: anytype,
            comptime dropFn: fn (@TypeOf(ctx), Val) void,
        ) Allocator.Error!bool {
            if (self.max_bytes == 0 or self.max_entries == 0 or bytes == 0 or bytes > self.max_bytes) return false;
            // Evict unpinned LRU entries until budget allows insertion.
            while (self.entries.items.len > 0 and
                (self.entries.items.len >= self.max_entries or self.used_bytes + bytes > self.max_bytes))
            {
                var victim: ?usize = null;
                for (self.entries.items, 0..) |e, idx| {
                    if (e.refs != 0) continue;
                    if (victim == null or e.last_used < self.entries.items[victim.?].last_used) victim = idx;
                }
                const vi = victim orelse return false; // all resident entries are currently in-flight
                const old = self.entries.swapRemove(vi);
                self.used_bytes -= old.bytes;
                dropFn(ctx, old.value);
                self.gpa.destroy(old);
            }
            const node = try self.gpa.create(Entry);
            self.clock += 1;
            node.* = .{
                .key = key,
                .value = value,
                .at = at,
                .bytes = bytes,
                .refs = 1,
                .last_used = self.clock,
            };
            errdefer self.gpa.destroy(node);
            try self.entries.append(self.gpa, node);
            self.used_bytes += bytes;
            return true;
        }

        /// Release an acquired snapshot; returns true if owned by this cache, false if uncached.
        pub fn release(
            self: *Self,
            value: Val,
            ctx: anytype,
            comptime dropFn: fn (@TypeOf(ctx), Val) void,
        ) bool {
            for (self.entries.items) |e| {
                if (e.value == value) {
                    if (e.refs > 0) e.refs -= 1;
                    return true;
                }
            }
            for (self.evicted_pinned.items, 0..) |e, idx| {
                if (e.value == value) {
                    if (e.refs > 0) e.refs -= 1;
                    if (e.refs == 0) {
                        _ = self.evicted_pinned.swapRemove(idx);
                        dropFn(ctx, e.value);
                        self.gpa.destroy(e);
                    }
                    return true;
                }
            }
            return false;
        }
    };
}
