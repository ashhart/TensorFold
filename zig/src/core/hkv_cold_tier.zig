//! HorizonKV radix cold-tier store (`HkvColdStore`) interoperable with HorizonKV Python `RadixColdStore`.
const std = @import("std");
const hkv_radix = @import("hkv_radix.zig");
const handoff = @import("hkv_qwen4_handoff.zig");
const registry = @import("hkv_radix_registry.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const Qwen4HandoffExporter = handoff.Qwen4HandoffExporter;
pub const NodeEntry = registry.NodeEntry;
pub const RootEntry = registry.RootEntry;
pub const RADIX_FORMAT_VERSION: u32 = hkv_radix.RADIX_FORMAT_VERSION;
pub const NODE_HEADER_BYTES: usize = hkv_radix.NODE_HEADER_BYTES;
pub const FLAG_HAS_INDEX: u32 = hkv_radix.FLAG_HAS_INDEX;
pub const FLAG_HAS_RECURRENT: u32 = hkv_radix.FLAG_HAS_RECURRENT;

const keyToHex = handoff.keyToHex;
const nowSeconds = handoff.nowSeconds;
const atomicWriteFile = handoff.atomicWriteFile;

pub const OpenOptions = struct {
    page_tokens: u32,
    model_fingerprint: [32]u8,
    layer_schema_hash: [32]u8,
    require_qsa_alignment: bool = false,
};

pub const NodeRecord = struct {
    header: hkv_radix.RadixNodeHeader,
    kv_bytes: []u8,
    index_bytes: []u8,
    recurrent_bytes: []u8,

    pub fn deinit(self: *NodeRecord, a: Allocator) void {
        a.free(self.kv_bytes);
        a.free(self.index_bytes);
        a.free(self.recurrent_bytes);
    }
};

pub const PrefixMatch = struct {
    keys: [][32]u8,
    matched_tokens: u64,

    pub fn deinit(self: *PrefixMatch, a: Allocator) void {
        a.free(self.keys);
    }
};

pub const RecurrentResumePlan = struct {
    target_node_key: [32]u8,
    snapshot_node_key: ?[32]u8,
    snapshot_bytes: ?[]u8,
    gap_node_keys: [][32]u8,
    gap_tokens: u64,
    snapshot_prefix_tokens: u64,
    target_prefix_tokens: u64,

    pub fn deinit(self: *RecurrentResumePlan, a: Allocator) void {
        if (self.snapshot_bytes) |b| a.free(b);
        a.free(self.gap_node_keys);
    }
};

pub const XqSurvivor = struct {
    node_key: [32]u8,
    local_key_idx: usize,
    lo: f64,
    hi: f64,
};

/// Persistent content-addressed radix cold-tier store interoperable with HorizonKV `RadixColdStore`.
pub const HkvColdStore = struct {
    gpa: Allocator,
    io: Io,
    root_dir: []u8,
    page_tokens: u32,
    model_fingerprint: [32]u8,
    layer_schema_hash: [32]u8,
    root_key: [32]u8,
    roots: registry.RootMap = .empty,
    nodes: registry.NodeMap = .empty,
    pins: std.AutoHashMapUnmanaged([32]u8, u32) = .empty,
    write_seq: u64 = 0,

    pub fn open(gpa: Allocator, io: Io, root_dir: []const u8, opts: OpenOptions) !HkvColdStore {
        if (opts.page_tokens == 0) return error.InvalidPageSize;
        if (opts.require_qsa_alignment and (opts.page_tokens % 4 != 0)) {
            return error.QsaAlignmentRequired;
        }
        const rk = hkv_radix.computeRootKey(
            RADIX_FORMAT_VERSION,
            opts.page_tokens,
            &opts.model_fingerprint,
            &opts.layer_schema_hash,
        );
        const owned_root = try gpa.dupe(u8, root_dir);
        errdefer gpa.free(owned_root);

        var store = HkvColdStore{
            .gpa = gpa,
            .io = io,
            .root_dir = owned_root,
            .page_tokens = opts.page_tokens,
            .model_fingerprint = opts.model_fingerprint,
            .layer_schema_hash = opts.layer_schema_hash,
            .root_key = rk,
        };
        errdefer store.deinit();

        const cwd = Io.Dir.cwd();
        try cwd.createDirPath(io, root_dir);
        const nodes_dir = try std.fs.path.join(gpa, &.{ root_dir, "nodes" });
        defer gpa.free(nodes_dir);
        try cwd.createDirPath(io, nodes_dir);

        const reg_path = try store.registryPath(gpa);
        defer gpa.free(reg_path);
        try registry.loadIfExists(gpa, io, reg_path, &store.roots, &store.nodes);

        if (store.roots.get(rk)) |existing| {
            if (existing.page_tokens != opts.page_tokens) return error.PageTokensMismatch;
        } else {
            try store.roots.put(gpa, rk, .{
                .page_tokens = opts.page_tokens,
                .model_hash = opts.model_fingerprint,
                .layer_schema_hash = opts.layer_schema_hash,
                .created_at = nowSeconds(io),
            });
            try store.saveRegistry();
        }
        return store;
    }

    pub fn deinit(self: *HkvColdStore) void {
        self.roots.deinit(self.gpa);
        self.nodes.deinit(self.gpa);
        self.pins.deinit(self.gpa);
        self.gpa.free(self.root_dir);
    }

    fn registryPath(self: *const HkvColdStore, a: Allocator) ![]u8 {
        return std.fs.path.join(a, &.{ self.root_dir, "registry.json" });
    }

    pub fn nodeFilePath(self: *const HkvColdStore, a: Allocator, node_key: [32]u8) ![]u8 {
        const hex = keyToHex(node_key);
        return std.fs.path.join(a, &.{ self.root_dir, "nodes", hex[0..2], &hex, "node.hkvnode" });
    }

    fn nodeDirPath(self: *const HkvColdStore, a: Allocator, node_key: [32]u8) ![]u8 {
        const hex = keyToHex(node_key);
        return std.fs.path.join(a, &.{ self.root_dir, "nodes", hex[0..2], &hex });
    }

    fn saveRegistry(self: *HkvColdStore) !void {
        const reg_path = try self.registryPath(self.gpa);
        defer self.gpa.free(reg_path);
        try registry.save(self.gpa, self.io, reg_path, &self.roots, &self.nodes, &self.write_seq);
    }

    pub fn chainKey(parent_key: [32]u8, page_token_ids: []const u32) [32]u8 {
        return hkv_radix.computeChainKey(&parent_key, page_token_ids);
    }

    pub fn chainPages(self: *const HkvColdStore, a: Allocator, token_ids: []const u32) ![][32]u8 {
        if (token_ids.len == 0) return try a.alloc([32]u8, 0);
        const pt: usize = @intCast(self.page_tokens);
        const n_pages = (token_ids.len + pt - 1) / pt;
        const out = try a.alloc([32]u8, n_pages);
        errdefer a.free(out);
        _ = try hkv_radix.chainPages(&self.root_key, token_ids, self.page_tokens, out);
        return out;
    }

    pub fn hasNode(self: *const HkvColdStore, node_key: [32]u8) bool {
        const entry = self.nodes.get(node_key) orelse return false;
        if (!std.mem.eql(u8, &entry.root_key, &self.root_key)) return false;
        const p = self.nodeFilePath(self.gpa, node_key) catch return false;
        defer self.gpa.free(p);
        if (Io.Dir.cwd().statFile(self.io, p, .{})) |_| return true else |_| return false;
    }

    pub fn putNode(
        self: *HkvColdStore,
        parent_key: [32]u8,
        page_token_ids: []const u32,
        kv_bytes: []const u8,
        index_bytes: []const u8,
        recurrent_bytes: []const u8,
    ) ![32]u8 {
        if (page_token_ids.len == 0 or page_token_ids.len > self.page_tokens) {
            return error.InvalidTokenCount;
        }
        const n_tokens: u32 = @intCast(page_token_ids.len);
        const node_key = hkv_radix.computeChainKey(&parent_key, page_token_ids);

        var depth_pages: u32 = 1;
        var prefix_tokens: u64 = n_tokens;
        if (!std.mem.eql(u8, &parent_key, &self.root_key)) {
            const p_entry = self.nodes.get(parent_key) orelse return error.MissingParentNode;
            if (!std.mem.eql(u8, &p_entry.root_key, &self.root_key)) return error.RootMismatch;
            depth_pages = p_entry.depth_pages + 1;
            prefix_tokens = p_entry.prefix_tokens + n_tokens;
        }

        // Preserve previously attached index/recurrent payloads on monotonic upgrade.
        var eff_idx: []const u8 = index_bytes;
        var eff_rec: []const u8 = recurrent_bytes;
        var prev_rec: ?NodeRecord = null;
        defer if (prev_rec) |*pr| pr.deinit(self.gpa);

        if (self.nodes.getPtr(node_key)) |existing| {
            if (!std.mem.eql(u8, &existing.root_key, &self.root_key)) return error.RootCollision;
            const upgrade_idx = index_bytes.len > 0 and !existing.has_index;
            const upgrade_rec = recurrent_bytes.len > 0 and !existing.has_recurrent_snapshot;
            if (!upgrade_idx and !upgrade_rec) {
                existing.last_access = nowSeconds(self.io);
                try self.saveRegistry();
                return node_key;
            }
            prev_rec = try self.getNode(self.gpa, node_key);
            if (eff_idx.len == 0 and prev_rec.?.index_bytes.len > 0) eff_idx = prev_rec.?.index_bytes;
            if (eff_rec.len == 0 and prev_rec.?.recurrent_bytes.len > 0) eff_rec = prev_rec.?.recurrent_bytes;
        }

        var flags: u32 = 0;
        if (eff_idx.len > 0) flags |= FLAG_HAS_INDEX;
        if (eff_rec.len > 0) flags |= FLAG_HAS_RECURRENT;

        const payload_len = kv_bytes.len + eff_idx.len + eff_rec.len;
        const rec_buf = try self.gpa.alloc(u8, NODE_HEADER_BYTES + payload_len);
        defer self.gpa.free(rec_buf);

        var off: usize = NODE_HEADER_BYTES;
        @memcpy(rec_buf[off .. off + kv_bytes.len], kv_bytes);
        off += kv_bytes.len;
        @memcpy(rec_buf[off .. off + eff_idx.len], eff_idx);
        off += eff_idx.len;
        @memcpy(rec_buf[off .. off + eff_rec.len], eff_rec);

        const payload_sha = hkv_radix.computePayloadSha256(rec_buf[NODE_HEADER_BYTES..]);
        hkv_radix.encodeHeader(.{
            .format_version = RADIX_FORMAT_VERSION,
            .page_tokens = self.page_tokens,
            .n_tokens = n_tokens,
            .flags = flags,
            .depth_pages = depth_pages,
            .prefix_tokens = prefix_tokens,
            .kv_bytes = kv_bytes.len,
            .index_bytes = eff_idx.len,
            .recurrent_bytes = eff_rec.len,
            .node_key = node_key,
            .parent_key = parent_key,
            .payload_sha256 = payload_sha,
        }, rec_buf[0..NODE_HEADER_BYTES]);

        const npath = try self.nodeFilePath(self.gpa, node_key);
        defer self.gpa.free(npath);
        try atomicWriteFile(self.io, self.gpa, npath, rec_buf, &self.write_seq);

        try self.nodes.put(self.gpa, node_key, .{
            .root_key = self.root_key,
            .parent_key = parent_key,
            .page_tokens = self.page_tokens,
            .n_tokens = n_tokens,
            .depth_pages = depth_pages,
            .prefix_tokens = prefix_tokens,
            .disk_bytes = rec_buf.len,
            .has_index = eff_idx.len > 0,
            .has_recurrent_snapshot = eff_rec.len > 0,
            .last_access = nowSeconds(self.io),
        });
        try self.saveRegistry();
        return node_key;
    }

    pub fn getNode(self: *const HkvColdStore, a: Allocator, node_key: [32]u8) !NodeRecord {
        const entry = self.nodes.get(node_key) orelse return error.NodeNotFound;
        if (!std.mem.eql(u8, &entry.root_key, &self.root_key)) return error.NodeNotFound;

        const npath = try self.nodeFilePath(a, node_key);
        defer a.free(npath);
        const raw = try Io.Dir.cwd().readFileAlloc(self.io, npath, a, .limited(256 << 20));
        defer a.free(raw);

        const hdr = try hkv_radix.verifyRecord(raw, &node_key);
        const kv_len: usize = @intCast(hdr.kv_bytes);
        const idx_len: usize = @intCast(hdr.index_bytes);
        const rec_len: usize = @intCast(hdr.recurrent_bytes);

        const kv_off = NODE_HEADER_BYTES;
        const idx_off = kv_off + kv_len;
        const rec_off = idx_off + idx_len;

        const kv_out = try a.dupe(u8, raw[kv_off .. kv_off + kv_len]);
        errdefer a.free(kv_out);
        const idx_out = try a.dupe(u8, raw[idx_off .. idx_off + idx_len]);
        errdefer a.free(idx_out);
        const rec_out = try a.dupe(u8, raw[rec_off .. rec_off + rec_len]);
        return .{
            .header = hdr,
            .kv_bytes = kv_out,
            .index_bytes = idx_out,
            .recurrent_bytes = rec_out,
        };
    }

    pub fn lookupPrefix(self: *const HkvColdStore, a: Allocator, token_ids: []const u32) !PrefixMatch {
        const all_keys = try self.chainPages(a, token_ids);
        defer a.free(all_keys);

        var matched: std.ArrayList([32]u8) = .empty;
        errdefer matched.deinit(a);
        var matched_tokens: u64 = 0;

        for (all_keys) |k| {
            const entry = self.nodes.get(k) orelse break;
            if (!std.mem.eql(u8, &entry.root_key, &self.root_key)) break;
            if (!self.hasNode(k)) break;
            try matched.append(a, k);
            matched_tokens += entry.n_tokens;
        }
        return .{
            .keys = try matched.toOwnedSlice(a),
            .matched_tokens = matched_tokens,
        };
    }

    /// Walk parent pointers from `target_key` to find the nearest cut-point carrying a recurrent snapshot.
    pub fn findNearestRecurrentAncestor(self: *const HkvColdStore, a: Allocator, target_key: [32]u8) !RecurrentResumePlan {
        const target_entry = self.nodes.get(target_key) orelse return error.NodeNotFound;
        if (!std.mem.eql(u8, &target_entry.root_key, &self.root_key)) return error.NodeNotFound;

        var gap_rev: std.ArrayList([32]u8) = .empty;
        defer gap_rev.deinit(a);
        var gap_tokens: u64 = 0;
        var cur = target_key;
        var steps: usize = 0;
        const max_steps = self.nodes.count() + 1;

        while (!std.mem.eql(u8, &cur, &self.root_key)) {
            if (steps > max_steps) return error.ParentCycle;
            steps += 1;
            const entry = self.nodes.get(cur) orelse return error.BrokenParentChain;
            if (!std.mem.eql(u8, &entry.root_key, &self.root_key)) return error.BrokenParentChain;

            if (entry.has_recurrent_snapshot) {
                const rec = try self.getNode(a, cur);
                defer a.free(rec.kv_bytes);
                defer a.free(rec.index_bytes);
                errdefer a.free(rec.recurrent_bytes);

                const gap_fwd = try a.alloc([32]u8, gap_rev.items.len);
                for (gap_rev.items, 0..) |gk, idx| gap_fwd[gap_rev.items.len - 1 - idx] = gk;
                return .{
                    .target_node_key = target_key,
                    .snapshot_node_key = cur,
                    .snapshot_bytes = rec.recurrent_bytes,
                    .gap_node_keys = gap_fwd,
                    .gap_tokens = gap_tokens,
                    .snapshot_prefix_tokens = entry.prefix_tokens,
                    .target_prefix_tokens = target_entry.prefix_tokens,
                };
            }
            try gap_rev.append(a, cur);
            gap_tokens += entry.n_tokens;
            cur = entry.parent_key;
        }

        const gap_fwd = try a.alloc([32]u8, gap_rev.items.len);
        for (gap_rev.items, 0..) |gk, idx| gap_fwd[gap_rev.items.len - 1 - idx] = gk;
        return .{
            .target_node_key = target_key,
            .snapshot_node_key = null,
            .snapshot_bytes = null,
            .gap_node_keys = gap_fwd,
            .gap_tokens = gap_tokens,
            .snapshot_prefix_tokens = 0,
            .target_prefix_tokens = target_entry.prefix_tokens,
        };
    }

    /// Certified SIMD `[lo, hi]` screening across shared radix nodes' `.xq` payloads (`Di + 4` bytes/key).
    pub fn screenNodesXq(
        self: *const HkvColdStore,
        a: Allocator,
        node_keys: []const [32]u8,
        q_f: []const f32,
        h_idx: usize,
        di: usize,
        k_top: usize,
        inv_sq: f64,
    ) ![]XqSurvivor {
        if (node_keys.len == 0 or k_top == 0) return try a.alloc(XqSurvivor, 0);
        const stride = di + 4;

        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(a);
        const Origin = struct { key: [32]u8, local_idx: usize };
        var origins: std.ArrayList(Origin) = .empty;
        defer origins.deinit(a);

        for (node_keys) |nk| {
            var rec = try self.getNode(a, nk);
            defer rec.deinit(a);
            if (rec.index_bytes.len == 0) continue;
            if (rec.index_bytes.len % stride != 0) return error.InvalidXqStride;
            const n_k = rec.index_bytes.len / stride;
            try combined.appendSlice(a, rec.index_bytes);
            for (0..n_k) |li| try origins.append(a, .{ .key = nk, .local_idx = li });
        }
        const n_total = origins.items.len;
        if (n_total == 0) return try a.alloc(XqSurvivor, 0);

        const lo = try a.alloc(f64, n_total);
        defer a.free(lo);
        const hi = try a.alloc(f64, n_total);
        defer a.free(hi);

        if (hkv_radix.scoreXqBounds(q_f, h_idx, di, combined.items, stride, n_total, inv_sq, lo, hi) != 0) {
            return error.XqScoreFailed;
        }

        const k_eff = @min(k_top, n_total);
        var tau: f64 = -std.math.inf(f64);
        if (k_eff < n_total) {
            const lo_sorted = try a.dupe(f64, lo);
            defer a.free(lo_sorted);
            std.mem.sort(f64, lo_sorted, {}, std.sort.asc(f64));
            tau = lo_sorted[n_total - k_eff];
        }

        var out: std.ArrayList(XqSurvivor) = .empty;
        errdefer out.deinit(a);
        for (0..n_total) |i| {
            if (hi[i] >= tau) {
                try out.append(a, .{
                    .node_key = origins.items[i].key,
                    .local_key_idx = origins.items[i].local_idx,
                    .lo = lo[i],
                    .hi = hi[i],
                });
            }
        }
        return out.toOwnedSlice(a);
    }

    pub fn pinNode(self: *HkvColdStore, node_key: [32]u8) !void {
        if (!self.nodes.contains(node_key)) return error.NodeNotFound;
        const gop = try self.pins.getOrPut(self.gpa, node_key);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
    }

    pub fn unpinNode(self: *HkvColdStore, node_key: [32]u8) void {
        if (self.pins.getPtr(node_key)) |cnt| {
            if (cnt.* <= 1) {
                _ = self.pins.remove(node_key);
            } else {
                cnt.* -= 1;
            }
        }
    }

    pub fn totalDiskBytes(self: *const HkvColdStore) u64 {
        var total: u64 = 0;
        var it = self.nodes.valueIterator();
        while (it.next()) |e| total += e.disk_bytes;
        return total;
    }

    /// Evict unpinned leaf nodes oldest-first until `totalDiskBytes() <= max_disk_bytes`, preserving parents.
    pub fn evictLru(self: *HkvColdStore, a: Allocator, max_disk_bytes: u64) ![][32]u8 {
        var child_counts: std.AutoHashMapUnmanaged([32]u8, u32) = .empty;
        defer child_counts.deinit(a);

        var total: u64 = 0;
        var it = self.nodes.iterator();
        while (it.next()) |kv| {
            total += kv.value_ptr.disk_bytes;
            const pk = kv.value_ptr.parent_key;
            if (self.nodes.contains(pk)) {
                const gop = try child_counts.getOrPut(a, pk);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }

        var evicted: std.ArrayList([32]u8) = .empty;
        errdefer evicted.deinit(a);

        while (total > max_disk_bytes) {
            var best_key: ?[32]u8 = null;
            var best_time: f64 = std.math.inf(f64);

            var nit = self.nodes.iterator();
            while (nit.next()) |kv| {
                const nk = kv.key_ptr.*;
                if ((child_counts.get(nk) orelse 0) != 0) continue;
                if ((self.pins.get(nk) orelse 0) != 0) continue;
                if (best_key == null or kv.value_ptr.last_access < best_time) {
                    best_key = nk;
                    best_time = kv.value_ptr.last_access;
                }
            }
            const victim = best_key orelse break;
            const ventry = self.nodes.fetchRemove(victim).?.value;
            total -|= ventry.disk_bytes;
            if (child_counts.getPtr(ventry.parent_key)) |pc| {
                if (pc.* > 0) pc.* -= 1;
            }
            const npath = try self.nodeFilePath(a, victim);
            defer a.free(npath);
            Io.Dir.cwd().deleteFile(self.io, npath) catch {};
            const ndir = try self.nodeDirPath(a, victim);
            defer a.free(ndir);
            Io.Dir.cwd().deleteTree(self.io, ndir) catch {};
            try evicted.append(a, victim);
        }

        if (evicted.items.len > 0) try self.saveRegistry();
        return evicted.toOwnedSlice(a);
    }
};
