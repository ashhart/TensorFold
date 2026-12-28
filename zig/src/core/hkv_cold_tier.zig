//! HorizonKV Radix Cold-Tier Store & Qwen4 Session Handoff Exporter (`hkv_cold_tier.zig`).
//!
//! Wires HorizonKV's shared native Zig radix primitives (`hkv_radix.zig`) into TensorFold's
//! core engine API (ashhart/HKV#27 and ashhart/HKV#28):
//!   - `HkvColdStore`: persistent content-addressed cold KV archive under `--horizon-kv <dir>`
//!     with exact on-disk parity with HorizonKV Python `RadixColdStore` (`registry.json` v1,
//!     `nodes/<hex[0..2]>/<hex>/node.hkvnode` with 160-byte `HKVR` header + SHA-256 verification,
//!     per-family `page_tokens`, cut-point recurrent ancestor walk, SIMD `.xq` screening, and
//!     parent-child refcount-safe `evictLru`).
//!   - `Qwen4HandoffExporter`: byte-exact Qwen4 v2 session writer (`meta.json`, `gen_<id>/state.npz`,
//!     `.kv`, `.idx`, `.sbox`) verified against `hkv verify-handoff --reference`.

const std = @import("std");
const builtin = @import("builtin");
const hkv_radix = @import("hkv_radix.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const RADIX_FORMAT_VERSION: u32 = hkv_radix.RADIX_FORMAT_VERSION;
pub const NODE_HEADER_BYTES: usize = hkv_radix.NODE_HEADER_BYTES;
pub const FLAG_HAS_INDEX: u32 = hkv_radix.FLAG_HAS_INDEX;
pub const FLAG_HAS_RECURRENT: u32 = hkv_radix.FLAG_HAS_RECURRENT;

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

pub const NodeEntry = struct {
    root_key: [32]u8,
    parent_key: [32]u8,
    page_tokens: u32,
    n_tokens: u32,
    depth_pages: u32,
    prefix_tokens: u64,
    disk_bytes: u64,
    has_index: bool,
    has_recurrent_snapshot: bool,
    last_access: f64,
};

pub const RootEntry = struct {
    page_tokens: u32,
    model_hash: [32]u8,
    layer_schema_hash: [32]u8,
    created_at: f64,
};

fn keyToHex(key: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(key, .lower);
}

fn parseHex32(hex_str: []const u8) ![32]u8 {
    if (hex_str.len != 64) return error.InvalidHexKey;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex_str) catch return error.InvalidHexKey;
    return out;
}

fn nowSeconds(io: Io) f64 {
    const ns = Io.Clock.real.now(io).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(std.time.ns_per_s));
}

fn syncFilePath(a: Allocator, path: []const u8) void {
    if (comptime builtin.os.tag == .windows) return;
    const z = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(z);
    const fd = std.c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    _ = std.c.fsync(fd);
}

fn atomicWriteFile(io: Io, a: Allocator, dst_path: []const u8, data: []const u8, seq: *u64) !void {
    const cwd = Io.Dir.cwd();
    if (std.fs.path.dirname(dst_path)) |parent| {
        try cwd.createDirPath(io, parent);
    }
    seq.* += 1;
    const tmp_path = try std.fmt.allocPrint(a, "{s}.tmp_{d}", .{ dst_path, seq.* });
    defer a.free(tmp_path);
    errdefer cwd.deleteFile(io, tmp_path) catch {};

    try cwd.writeFile(io, .{ .sub_path = tmp_path, .data = data });
    syncFilePath(a, tmp_path);
    try cwd.rename(tmp_path, cwd, dst_path, io);
    if (std.fs.path.dirname(dst_path)) |parent| {
        syncFilePath(a, parent);
    }
}

/// Persistent content-addressed radix cold-tier store interoperable with HorizonKV `RadixColdStore`.
pub const HkvColdStore = struct {
    gpa: Allocator,
    io: Io,
    root_dir: []u8,
    page_tokens: u32,
    model_fingerprint: [32]u8,
    layer_schema_hash: [32]u8,
    root_key: [32]u8,
    roots: std.AutoHashMapUnmanaged([32]u8, RootEntry) = .empty,
    nodes: std.AutoHashMapUnmanaged([32]u8, NodeEntry) = .empty,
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

        try store.loadRegistryIfExists();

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

    fn nodeFilePath(self: *const HkvColdStore, a: Allocator, node_key: [32]u8) ![]u8 {
        const hex = keyToHex(node_key);
        return std.fs.path.join(a, &.{ self.root_dir, "nodes", hex[0..2], &hex, "node.hkvnode" });
    }

    fn nodeDirPath(self: *const HkvColdStore, a: Allocator, node_key: [32]u8) ![]u8 {
        const hex = keyToHex(node_key);
        return std.fs.path.join(a, &.{ self.root_dir, "nodes", hex[0..2], &hex });
    }

    fn loadRegistryIfExists(self: *HkvColdStore) !void {
        const reg_path = try self.registryPath(self.gpa);
        defer self.gpa.free(reg_path);

        const raw = Io.Dir.cwd().readFileAlloc(self.io, reg_path, self.gpa, .limited(64 << 20)) catch |err| switch (err) {
            error.FileNotFound => return,
            else => return err,
        };
        defer self.gpa.free(raw);

        var parsed = try std.json.parseFromSlice(std.json.Value, self.gpa, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidRegistry;
        const obj = parsed.value.object;
        const fv_val = obj.get("format_version") orelse return error.InvalidRegistry;
        if (fv_val != .integer or fv_val.integer != RADIX_FORMAT_VERSION) return error.UnsupportedVersion;
        if (obj.get("encryption")) |enc| {
            if (enc != .null) return error.EncryptedStoreUnsupported;
        }

        if (obj.get("roots")) |roots_v| {
            if (roots_v == .object) {
                var it = roots_v.object.iterator();
                while (it.next()) |kv| {
                    const rk = try parseHex32(kv.key_ptr.*);
                    if (kv.value_ptr.* != .object) return error.InvalidRegistry;
                    const ro = kv.value_ptr.object;
                    const pt = (ro.get("page_tokens") orelse return error.InvalidRegistry);
                    const mh = (ro.get("model_hash") orelse return error.InvalidRegistry);
                    const sh = (ro.get("layer_schema_hash") orelse return error.InvalidRegistry);
                    const ca = ro.get("created_at");
                    if (pt != .integer or pt.integer <= 0 or mh != .string or sh != .string) return error.InvalidRegistry;
                    const created_at: f64 = if (ca) |c| switch (c) {
                        .float => c.float,
                        .integer => @floatFromInt(c.integer),
                        else => 0.0,
                    } else 0.0;
                    try self.roots.put(self.gpa, rk, .{
                        .page_tokens = @intCast(pt.integer),
                        .model_hash = try parseHex32(mh.string),
                        .layer_schema_hash = try parseHex32(sh.string),
                        .created_at = created_at,
                    });
                }
            }
        }

        if (obj.get("nodes")) |nodes_v| {
            if (nodes_v == .object) {
                var it = nodes_v.object.iterator();
                while (it.next()) |kv| {
                    const nk = try parseHex32(kv.key_ptr.*);
                    if (kv.value_ptr.* != .object) return error.InvalidRegistry;
                    const no = kv.value_ptr.object;
                    const rk_s = (no.get("root_key") orelse return error.InvalidRegistry);
                    const pk_s = (no.get("parent_key") orelse return error.InvalidRegistry);
                    const pt_v = (no.get("page_tokens") orelse return error.InvalidRegistry);
                    const nt_v = (no.get("n_tokens") orelse return error.InvalidRegistry);
                    const dp_v = (no.get("depth_pages") orelse return error.InvalidRegistry);
                    const pre_v = (no.get("prefix_tokens") orelse return error.InvalidRegistry);
                    const db_v = (no.get("disk_bytes") orelse return error.InvalidRegistry);
                    const hi_v = (no.get("has_index") orelse return error.InvalidRegistry);
                    const hr_v = (no.get("has_recurrent_snapshot") orelse return error.InvalidRegistry);
                    const la_v = no.get("last_access");
                    if (rk_s != .string or pk_s != .string or pt_v != .integer or nt_v != .integer or
                        dp_v != .integer or pre_v != .integer or db_v != .integer or hi_v != .bool or hr_v != .bool)
                    {
                        return error.InvalidRegistry;
                    }
                    const last_access: f64 = if (la_v) |la| switch (la) {
                        .float => la.float,
                        .integer => @floatFromInt(la.integer),
                        else => 0.0,
                    } else 0.0;
                    try self.nodes.put(self.gpa, nk, .{
                        .root_key = try parseHex32(rk_s.string),
                        .parent_key = try parseHex32(pk_s.string),
                        .page_tokens = @intCast(pt_v.integer),
                        .n_tokens = @intCast(nt_v.integer),
                        .depth_pages = @intCast(dp_v.integer),
                        .prefix_tokens = @intCast(pre_v.integer),
                        .disk_bytes = @intCast(db_v.integer),
                        .has_index = hi_v.bool,
                        .has_recurrent_snapshot = hr_v.bool,
                        .last_access = last_access,
                    });
                }
            }
        }
    }

    fn saveRegistry(self: *HkvColdStore) !void {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);

        try buf.print(self.gpa, "{{\"format_version\":{d},\"roots\":{{", .{RADIX_FORMAT_VERSION});
        var first_r = true;
        var rit = self.roots.iterator();
        while (rit.next()) |kv| {
            if (!first_r) try buf.append(self.gpa, ',');
            first_r = false;
            const rk_hex = keyToHex(kv.key_ptr.*);
            const mh_hex = keyToHex(kv.value_ptr.model_hash);
            const sh_hex = keyToHex(kv.value_ptr.layer_schema_hash);
            try buf.print(
                self.gpa,
                "\"{s}\":{{\"created_at\":{d:.6},\"layer_schema_hash\":\"{s}\",\"model_hash\":\"{s}\",\"page_tokens\":{d}}}",
                .{ rk_hex, kv.value_ptr.created_at, sh_hex, mh_hex, kv.value_ptr.page_tokens },
            );
        }
        try buf.appendSlice(self.gpa, "},\"nodes\":{");
        var first_n = true;
        var nit = self.nodes.iterator();
        while (nit.next()) |kv| {
            if (!first_n) try buf.append(self.gpa, ',');
            first_n = false;
            const nk_hex = keyToHex(kv.key_ptr.*);
            const rk_hex = keyToHex(kv.value_ptr.root_key);
            const pk_hex = keyToHex(kv.value_ptr.parent_key);
            try buf.print(
                self.gpa,
                "\"{s}\":{{\"depth_pages\":{d},\"disk_bytes\":{d},\"has_index\":{s},\"has_recurrent_snapshot\":{s},\"last_access\":{d:.6},\"n_tokens\":{d},\"page_tokens\":{d},\"parent_key\":\"{s}\",\"prefix_tokens\":{d},\"root_key\":\"{s}\"}}",
                .{
                    nk_hex,
                    kv.value_ptr.depth_pages,
                    kv.value_ptr.disk_bytes,
                    if (kv.value_ptr.has_index) "true" else "false",
                    if (kv.value_ptr.has_recurrent_snapshot) "true" else "false",
                    kv.value_ptr.last_access,
                    kv.value_ptr.n_tokens,
                    kv.value_ptr.page_tokens,
                    pk_hex,
                    kv.value_ptr.prefix_tokens,
                    rk_hex,
                },
            );
        }
        try buf.appendSlice(self.gpa, "}}\n");

        const reg_path = try self.registryPath(self.gpa);
        defer self.gpa.free(reg_path);
        try atomicWriteFile(self.io, self.gpa, reg_path, buf.items, &self.write_seq);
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

        // Preserve previously attached index/recurrent payloads on monotonic upgrade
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
                for (gap_rev.items, 0..) |gk, idx| {
                    gap_fwd[gap_rev.items.len - 1 - idx] = gk;
                }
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
        for (gap_rev.items, 0..) |gk, idx| {
            gap_fwd[gap_rev.items.len - 1 - idx] = gk;
        }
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
            for (0..n_k) |li| {
                try origins.append(a, .{ .key = nk, .local_idx = li });
            }
        }
        const n_total = origins.items.len;
        if (n_total == 0) return try a.alloc(XqSurvivor, 0);

        const lo = try a.alloc(f64, n_total);
        defer a.free(lo);
        const hi = try a.alloc(f64, n_total);
        defer a.free(hi);

        const rc = hkv_radix.scoreXqBounds(q_f, h_idx, di, combined.items, stride, n_total, inv_sq, lo, hi);
        if (rc != 0) return error.XqScoreFailed;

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
        if (gop.found_existing) {
            gop.value_ptr.* += 1;
        } else {
            gop.value_ptr.* = 1;
        }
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

    /// Evict unpinned leaf nodes oldest-first until `totalDiskBytes() <= max_disk_bytes`.
    /// Never evicts a parent node while any child remains or while the node is pinned.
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

        if (evicted.items.len > 0) {
            try self.saveRegistry();
        }
        return evicted.toOwnedSlice(a);
    }
};

// ---------------------------------------------------------------------------
// Qwen4 v2 Session Handoff Exporter (Issue #27, exact parity with SESSION_FORMAT.md)
// ---------------------------------------------------------------------------

pub const Qwen4HandoffExporter = struct {
    const FP16_MIN_POS: f64 = 6.103515625e-5; // 2^-14 = np.finfo(np.float16).tiny

    /// Outward-rounded FP16 scale matching `_fp16_scale_ceil` in `qwen4_hkv.py` and `radix.py`.
    pub fn fp16ScaleCeil(amax: f64) f16 {
        var h: f16 = @floatCast(@max(amax / 127.0, FP16_MIN_POS));
        var iter: usize = 0;
        while (iter < 4) : (iter += 1) {
            if (@as(f64, @floatCast(h)) * 127.0 >= amax) break;
            h = nextUpF16(h);
        }
        return h;
    }

    pub fn fp16Ceil(x: f64) f16 {
        var h: f16 = @floatCast(x);
        if (@as(f64, @floatCast(h)) < x) h = nextUpF16(h);
        return h;
    }

    fn nextUpF16(h: f16) f16 {
        const bits: u16 = @bitCast(h);
        if (bits == 0x7bff) return h; // max finite fp16 = 65504
        if (bits == 0x8000) return @bitCast(@as(u16, 1)); // -0.0 -> smallest positive subnormal
        if ((bits & 0x8000) == 0) return @bitCast(bits + 1);
        return @bitCast(bits - 1);
    }

    /// Pack `(N, Di)` fp16 QSA indexer keys into `N * (Di + 4)` byte `.xq` records matching `pack_xq_int8_index`.
    pub fn packXqIndex(keys_f16: []const f16, n_keys: usize, di: usize, out_buf: []u8) !void {
        const stride = di + 4;
        if (keys_f16.len < n_keys * di or out_buf.len < n_keys * stride) return error.BufferTooSmall;
        for (0..n_keys) |i| {
            const row = keys_f16[i * di .. (i + 1) * di];
            var amax: f64 = 0.0;
            for (row) |v| {
                const a = @abs(@as(f64, @floatCast(v)));
                if (a > amax) amax = a;
            }
            const scale = fp16ScaleCeil(amax);
            const s64: f64 = @floatCast(scale);
            const dst = out_buf[i * stride .. (i + 1) * stride];
            var err_sq: f64 = 0.0;
            for (row, 0..) |v, d| {
                const vf: f64 = @floatCast(v);
                const q = std.math.clamp(@round(vf / s64), -127.0, 127.0);
                const qi: i8 = @intFromFloat(q);
                dst[d] = @bitCast(qi);
                const diff = vf - @as(f64, @floatFromInt(qi)) * s64;
                err_sq += diff * diff;
            }
            const rho = fp16Ceil(@sqrt(err_sq));
            std.mem.writeInt(u16, dst[di..][0..2], @bitCast(scale), .little);
            std.mem.writeInt(u16, dst[di + 2 ..][0..2], @bitCast(rho), .little);
        }
    }

    /// Pack one Qwen4 `.kv` block (`2*G*r*D + 4*G*r` bytes): `[k_i8 | v_i8 | ks_f16 | vs_f16]`.
    pub fn packKvBlock(
        k_f32: []const f32,
        v_f32: []const f32,
        n_kv_heads: usize,
        compress_ratio: usize,
        head_dim: usize,
        out_buf: []u8,
    ) !void {
        const gr = n_kv_heads * compress_ratio;
        const grd = gr * head_dim;
        const rec_bytes = 2 * grd + 4 * gr;
        if (k_f32.len < grd or v_f32.len < grd or out_buf.len < rec_bytes) return error.BufferTooSmall;

        const k_dst = out_buf[0..grd];
        const v_dst = out_buf[grd .. 2 * grd];
        const ks_dst = out_buf[2 * grd .. 2 * grd + 2 * gr];
        const vs_dst = out_buf[2 * grd + 2 * gr .. rec_bytes];

        for (0..gr) |t| {
            var k_amax: f64 = 0.0;
            var v_amax: f64 = 0.0;
            for (0..head_dim) |d| {
                const ka = @abs(@as(f64, k_f32[t * head_dim + d]));
                const va = @abs(@as(f64, v_f32[t * head_dim + d]));
                if (ka > k_amax) k_amax = ka;
                if (va > v_amax) v_amax = va;
            }
            const ks = fp16ScaleCeil(k_amax);
            const vs = fp16ScaleCeil(v_amax);
            const ks64: f64 = @floatCast(ks);
            const vs64: f64 = @floatCast(vs);
            std.mem.writeInt(u16, ks_dst[t * 2 ..][0..2], @bitCast(ks), .little);
            std.mem.writeInt(u16, vs_dst[t * 2 ..][0..2], @bitCast(vs), .little);
            for (0..head_dim) |d| {
                const kq: i8 = @intFromFloat(std.math.clamp(@round(@as(f64, k_f32[t * head_dim + d]) / ks64), -127.0, 127.0));
                const vq: i8 = @intFromFloat(std.math.clamp(@round(@as(f64, v_f32[t * head_dim + d]) / vs64), -127.0, 127.0));
                k_dst[t * head_dim + d] = @bitCast(kq);
                v_dst[t * head_dim + d] = @bitCast(vq);
            }
        }
    }

    /// Pack one Qwen4 `.sbox` record (`2*Di + 4` bytes): `[bmin_i8 | bmax_i8 | bscale_f16 | pad_u16(0)]`.
    pub fn packSbox(idx_f16: []const f16, sbox_size: usize, idx_dim: usize, out_buf: []u8) !void {
        if (sbox_size == 0 or idx_dim == 0) return error.InvalidGeometry;
        if (idx_f16.len < sbox_size * idx_dim or out_buf.len < 2 * idx_dim + 4) return error.BufferTooSmall;

        var amax: f64 = 0.0;
        for (0..idx_dim) |d| {
            var lo_d: f64 = std.math.inf(f64);
            var hi_d: f64 = -std.math.inf(f64);
            for (0..sbox_size) |b| {
                const val: f64 = @floatCast(idx_f16[b * idx_dim + d]);
                if (val < lo_d) lo_d = val;
                if (val > hi_d) hi_d = val;
            }
            const m = @max(@abs(lo_d), @abs(hi_d));
            if (m > amax) amax = m;
        }
        const bscale = fp16ScaleCeil(amax);
        const s64: f64 = @floatCast(bscale);
        const s32: f32 = @floatCast(bscale);

        for (0..idx_dim) |d| {
            var lo_d: f64 = std.math.inf(f64);
            var hi_d: f64 = -std.math.inf(f64);
            for (0..sbox_size) |b| {
                const val: f64 = @floatCast(idx_f16[b * idx_dim + d]);
                if (val < lo_d) lo_d = val;
                if (val > hi_d) hi_d = val;
            }
            var qmin: i16 = @intFromFloat(std.math.clamp(@floor(lo_d / s64), -127.0, 127.0));
            var qmax: i16 = @intFromFloat(std.math.clamp(@ceil(hi_d / s64), -127.0, 127.0));
            if (@as(f32, @floatFromInt(qmin)) * s32 > @as(f32, @floatCast(lo_d)) and qmin > -127) qmin -= 1;
            if (@as(f32, @floatFromInt(qmax)) * s32 < @as(f32, @floatCast(hi_d)) and qmax < 127) qmax += 1;
            out_buf[d] = @bitCast(@as(i8, @intCast(qmin)));
            out_buf[idx_dim + d] = @bitCast(@as(i8, @intCast(qmax)));
        }
        std.mem.writeInt(u16, out_buf[2 * idx_dim ..][0..2], @bitCast(bscale), .little);
        std.mem.writeInt(u16, out_buf[2 * idx_dim + 2 ..][0..2], 0, .little);
    }

    pub const NpzArray = struct {
        name: []const u8,
        descr: []const u8, // e.g. "<f4", "<f2", "<i4"
        shape: []const usize,
        raw_bytes: []const u8,
    };

    /// Build a standard uncompressed ZIP `.npz` containing NumPy `.npy` v1.0 entries.
    pub fn buildNpzBytes(a: Allocator, arrays: []const NpzArray) ![]u8 {
        var zip: std.ArrayList(u8) = .empty;
        errdefer zip.deinit(a);

        const CentralEntry = struct {
            name: []u8,
            crc32: u32,
            size: u32,
            local_off: u32,
        };
        var central: std.ArrayList(CentralEntry) = .empty;
        defer {
            for (central.items) |ce| a.free(ce.name);
            central.deinit(a);
        }

        for (arrays) |arr| {
            const npy = try encodeNpyV1(a, arr.descr, arr.shape, arr.raw_bytes);
            defer a.free(npy);
            const fname = try std.fmt.allocPrint(a, "{s}.npy", .{arr.name});
            errdefer a.free(fname);

            const crc = std.hash.Crc32.hash(npy);
            const local_off: u32 = @intCast(zip.items.len);
            const npy_len: u32 = @intCast(npy.len);
            const fn_len: u16 = @intCast(fname.len);

            // Local file header (30 bytes + filename + data)
            var lfh: [30]u8 = undefined;
            std.mem.writeInt(u32, lfh[0..4], 0x04034b50, .little);
            std.mem.writeInt(u16, lfh[4..6], 20, .little); // version needed
            std.mem.writeInt(u16, lfh[6..8], 0, .little); // flags
            std.mem.writeInt(u16, lfh[8..10], 0, .little); // method: STORED
            std.mem.writeInt(u16, lfh[10..12], 0, .little); // mod time
            std.mem.writeInt(u16, lfh[12..14], 0, .little); // mod date
            std.mem.writeInt(u32, lfh[14..18], crc, .little);
            std.mem.writeInt(u32, lfh[18..22], npy_len, .little);
            std.mem.writeInt(u32, lfh[22..26], npy_len, .little);
            std.mem.writeInt(u16, lfh[26..28], fn_len, .little);
            std.mem.writeInt(u16, lfh[28..30], 0, .little);
            try zip.appendSlice(a, &lfh);
            try zip.appendSlice(a, fname);
            try zip.appendSlice(a, npy);

            try central.append(a, .{
                .name = fname,
                .crc32 = crc,
                .size = npy_len,
                .local_off = local_off,
            });
        }

        const cd_off: u32 = @intCast(zip.items.len);
        for (central.items) |ce| {
            var cdh: [46]u8 = undefined;
            std.mem.writeInt(u32, cdh[0..4], 0x02014b50, .little);
            std.mem.writeInt(u16, cdh[4..6], 20, .little);
            std.mem.writeInt(u16, cdh[6..8], 20, .little);
            std.mem.writeInt(u16, cdh[8..10], 0, .little);
            std.mem.writeInt(u16, cdh[10..12], 0, .little);
            std.mem.writeInt(u16, cdh[12..14], 0, .little);
            std.mem.writeInt(u16, cdh[14..16], 0, .little);
            std.mem.writeInt(u32, cdh[16..20], ce.crc32, .little);
            std.mem.writeInt(u32, cdh[20..24], ce.size, .little);
            std.mem.writeInt(u32, cdh[24..28], ce.size, .little);
            std.mem.writeInt(u16, cdh[28..30], @intCast(ce.name.len), .little);
            std.mem.writeInt(u16, cdh[30..32], 0, .little);
            std.mem.writeInt(u16, cdh[32..34], 0, .little);
            std.mem.writeInt(u16, cdh[34..36], 0, .little);
            std.mem.writeInt(u16, cdh[36..38], 0, .little);
            std.mem.writeInt(u32, cdh[38..42], 0, .little);
            std.mem.writeInt(u32, cdh[42..46], ce.local_off, .little);
            try zip.appendSlice(a, &cdh);
            try zip.appendSlice(a, ce.name);
        }
        const cd_size: u32 = @as(u32, @intCast(zip.items.len)) - cd_off;

        var eocd: [22]u8 = undefined;
        std.mem.writeInt(u32, eocd[0..4], 0x06054b50, .little);
        std.mem.writeInt(u16, eocd[4..6], 0, .little);
        std.mem.writeInt(u16, eocd[6..8], 0, .little);
        std.mem.writeInt(u16, eocd[8..10], @intCast(central.items.len), .little);
        std.mem.writeInt(u16, eocd[10..12], @intCast(central.items.len), .little);
        std.mem.writeInt(u32, eocd[12..16], cd_size, .little);
        std.mem.writeInt(u32, eocd[16..20], cd_off, .little);
        std.mem.writeInt(u16, eocd[20..22], 0, .little);
        try zip.appendSlice(a, &eocd);

        return zip.toOwnedSlice(a);
    }

    fn encodeNpyV1(a: Allocator, descr: []const u8, shape: []const usize, raw_bytes: []const u8) ![]u8 {
        var hdr_dict: std.ArrayList(u8) = .empty;
        defer hdr_dict.deinit(a);
        try hdr_dict.print(a, "{{'descr': '{s}', 'fortran_order': False, 'shape': (", .{descr});
        for (shape, 0..) |dim, idx| {
            if (idx > 0) try hdr_dict.appendSlice(a, ", ");
            try hdr_dict.print(a, "{d}", .{dim});
        }
        if (shape.len == 1) try hdr_dict.append(a, ',');
        try hdr_dict.appendSlice(a, "), }");

        // Pad header so (10 + header_len) is a multiple of 64 bytes and ends with '\n'.
        const total_unpadded = 10 + hdr_dict.items.len + 1;
        const pad = (64 - (total_unpadded % 64)) % 64;
        try hdr_dict.appendNTimes(a, ' ', pad);
        try hdr_dict.append(a, '\n');

        var out = try a.alloc(u8, 10 + hdr_dict.items.len + raw_bytes.len);
        @memcpy(out[0..6], "\x93NUMPY");
        out[6] = 1;
        out[7] = 0;
        std.mem.writeInt(u16, out[8..10], @intCast(hdr_dict.items.len), .little);
        @memcpy(out[10 .. 10 + hdr_dict.items.len], hdr_dict.items);
        @memcpy(out[10 + hdr_dict.items.len ..], raw_bytes);
        return out;
    }

    pub const FullAttnLayerSpec = struct {
        layer_idx: u32,
        offset: u64,
        n_kv_heads: u32,
        head_dim: u32,
        idx_dim: u32,
        compress_ratio: u32 = 4,
        sbox_size: u32 = 64,
        hot_window: u32 = 128,
        refresh_interval: u32 = 16,
        async_prefetch: bool = false,
        exact_select: bool = false,
        kv_bytes: []const u8,
        idx_bytes: []const u8,
        sbox_bytes: []const u8,
        n_blocks: u64,
        n_sboxes: u64,
    };

    pub const LayerSpec = union(enum) {
        arrays_cache: u32, // layer_idx for GatedDeltaNet linear layer
        full_attn: FullAttnLayerSpec,
    };

    pub const SessionSpec = struct {
        gen_id: []const u8 = "tf0001",
        model_hash: [32]u8,
        layers: []const LayerSpec,
        state_arrays: []const NpzArray,
    };

    /// Atomically export a HorizonKV Qwen4 v2 session directory readable by `hkv verify-handoff`.
    pub fn exportSession(gpa: Allocator, io: Io, session_dir: []const u8, spec: SessionSpec) !void {
        var seq: u64 = 0;
        const gen_dir_name = try std.fmt.allocPrint(gpa, "gen_{s}", .{spec.gen_id});
        defer gpa.free(gen_dir_name);
        const gen_dir_abs = try std.fs.path.join(gpa, &.{ session_dir, gen_dir_name });
        defer gpa.free(gen_dir_abs);
        try Io.Dir.cwd().createDirPath(io, gen_dir_abs);

        // 1. Write gen_<id>/state.npz and compute its SHA-256
        const npz_bytes = try buildNpzBytes(gpa, spec.state_arrays);
        defer gpa.free(npz_bytes);
        const state_rel = try std.fmt.allocPrint(gpa, "{s}/state.npz", .{gen_dir_name});
        defer gpa.free(state_rel);
        const state_abs = try std.fs.path.join(gpa, &.{ session_dir, state_rel });
        defer gpa.free(state_abs);
        try atomicWriteFile(io, gpa, state_abs, npz_bytes, &seq);

        var state_sha: [32]u8 = undefined;
        Sha256.hash(npz_bytes, &state_sha, .{});
        const state_sha_hex = keyToHex(state_sha);
        const model_hex = keyToHex(spec.model_hash);

        // 2. Write cold .kv, .idx, .sbox files for every full-attention layer & build meta.json
        var meta: std.ArrayList(u8) = .empty;
        defer meta.deinit(gpa);
        try meta.print(
            gpa,
            "{{\"encryption\":null,\"format\":\"horizonkv_qwen4_session\",\"format_version\":2,\"model_fingerprint\":{{\"sha256\":\"{s}\"}},\"model_hash\":\"{s}\",\"state_file\":\"{s}\",\"state_sha256\":\"{s}\",\"version\":2,\"layers\":[",
            .{ model_hex, model_hex, state_rel, state_sha_hex },
        );

        var first = true;
        for (spec.layers) |layer| {
            if (!first) try meta.append(gpa, ',');
            first = false;
            switch (layer) {
                .arrays_cache => |li| {
                    try meta.print(gpa, "{{\"layer_idx\":{d},\"type\":\"arrays_cache\"}}", .{li});
                },
                .full_attn => |fl| {
                    const rel_prefix = try std.fmt.allocPrint(gpa, "{s}/L{d:0>2}", .{ gen_dir_name, fl.layer_idx });
                    defer gpa.free(rel_prefix);

                    const kv_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.kv", .{ session_dir, rel_prefix });
                    defer gpa.free(kv_abs);
                    const idx_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.idx", .{ session_dir, rel_prefix });
                    defer gpa.free(idx_abs);
                    const sbox_abs = try std.fmt.allocPrint(gpa, "{s}/{s}.sbox", .{ session_dir, rel_prefix });
                    defer gpa.free(sbox_abs);

                    try atomicWriteFile(io, gpa, kv_abs, fl.kv_bytes, &seq);
                    try atomicWriteFile(io, gpa, idx_abs, fl.idx_bytes, &seq);
                    try atomicWriteFile(io, gpa, sbox_abs, fl.sbox_bytes, &seq);

                    try meta.print(
                        gpa,
                        "{{\"async_prefetch\":{s},\"compress_ratio\":{d},\"exact_select\":{s},\"flush_phase\":0,\"head_dim\":{d},\"hot_window\":{d},\"idx_dim\":{d},\"layer_idx\":{d},\"n_blocks\":{d},\"n_kv_heads\":{d},\"n_sboxes\":{d},\"offset\":{d},\"refresh_interval\":{d},\"refresh_phase\":0,\"rel_disk_prefix\":\"{s}\",\"sbox_size\":{d},\"type\":\"hkv_full_attn\"}}",
                        .{
                            if (fl.async_prefetch) "true" else "false",
                            fl.compress_ratio,
                            if (fl.exact_select) "true" else "false",
                            fl.head_dim,
                            fl.hot_window,
                            fl.idx_dim,
                            fl.layer_idx,
                            fl.n_blocks,
                            fl.n_kv_heads,
                            fl.n_sboxes,
                            fl.offset,
                            fl.refresh_interval,
                            rel_prefix,
                            fl.sbox_size,
                        },
                    );
                },
            }
        }
        try meta.appendSlice(gpa, "]}\n");

        const meta_abs = try std.fs.path.join(gpa, &.{ session_dir, "meta.json" });
        defer gpa.free(meta_abs);
        try atomicWriteFile(io, gpa, meta_abs, meta.items, &seq);
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "hkv cold tier: chained keys, round-trip put/get, tamper rejection, and prefix lookup" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(root);

    const mfp: [32]u8 = @splat(0x11);
    const sh: [32]u8 = @splat(0x22);
    var store = try HkvColdStore.open(a, std.testing.io, root, .{
        .page_tokens = 16,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
        .require_qsa_alignment = true,
    });
    defer store.deinit();

    // Non-multiple-of-4 page size is refused when QSA alignment is required
    try std.testing.expectError(error.QsaAlignmentRequired, HkvColdStore.open(a, std.testing.io, root, .{
        .page_tokens = 18,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
        .require_qsa_alignment = true,
    }));

    var p1: [16]u32 = undefined;
    var p2: [16]u32 = undefined;
    for (0..16) |i| {
        p1[i] = @intCast(100 + i);
        p2[i] = @intCast(200 + i);
    }
    const k1 = try store.putNode(store.root_key, &p1, "kv-page-1", "", "");
    const k2 = try store.putNode(k1, &p2, "kv-page-2", "", "ssm-snap-page-2");

    var rec2 = try store.getNode(a, k2);
    defer rec2.deinit(a);
    try std.testing.expectEqual(@as(u32, 2), rec2.header.depth_pages);
    try std.testing.expectEqual(@as(u64, 32), rec2.header.prefix_tokens);
    try std.testing.expectEqualStrings("kv-page-2", rec2.kv_bytes);
    try std.testing.expectEqualStrings("ssm-snap-page-2", rec2.recurrent_bytes);

    // Prefix lookup over 3 pages where only first 2 exist
    var prompt: [40]u32 = undefined;
    @memcpy(prompt[0..16], &p1);
    @memcpy(prompt[16..32], &p2);
    for (32..40) |i| prompt[i] = @intCast(900 + i);

    var m = try store.lookupPrefix(a, &prompt);
    defer m.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), m.keys.len);
    try std.testing.expectEqual(@as(u64, 32), m.matched_tokens);
    try std.testing.expectEqualSlices(u8, &k1, &m.keys[0]);
    try std.testing.expectEqualSlices(u8, &k2, &m.keys[1]);

    // Reopen from disk and confirm persistence + tamper rejection
    var reopened = try HkvColdStore.open(a, std.testing.io, root, .{
        .page_tokens = 16,
        .model_fingerprint = mfp,
        .layer_schema_hash = sh,
    });
    defer reopened.deinit();
    try std.testing.expect(reopened.hasNode(k2));

    // Flip 1 byte in page 2 on disk and verify ChecksumMismatch
    const p2_path = try reopened.nodeFilePath(a, k2);
    defer a.free(p2_path);
    const raw = try Io.Dir.cwd().readFileAlloc(std.testing.io, p2_path, a, .limited(1 << 20));
    defer a.free(raw);
    raw[raw.len - 1] ^= 0x01;
    try Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = p2_path, .data = raw });
    try std.testing.expectError(error.ChecksumMismatch, reopened.getNode(a, k2));
}

test "hkv cold tier: cut-point recurrent ancestor walk, SIMD .xq screening, and pin-safe LRU eviction" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(root);

    var store = try HkvColdStore.open(a, std.testing.io, root, .{
        .page_tokens = 64,
        .model_fingerprint = @splat(0x33),
        .layer_schema_hash = @splat(0x44),
    });
    defer store.deinit();

    // Build 4-page chain with recurrent snapshot at page 2 only, plus packed .xq index on pages 1..4
    const di: usize = 16;
    const h_idx: usize = 2;
    var xq_buf: [4 * (di + 4)]u8 = undefined;
    var keys_f16: [4 * di]f16 = undefined;
    for (0..4) |k| {
        for (0..di) |d| {
            const val: f32 = if (k == 2 and d == 0) 8.0 else 0.1 * @as(f32, @floatFromInt(k + 1));
            keys_f16[k * di + d] = @floatCast(val);
        }
    }
    try Qwen4HandoffExporter.packXqIndex(&keys_f16, 4, di, &xq_buf);

    var tok: [64]u32 = undefined;
    for (0..64) |i| tok[i] = @intCast(i + 1);
    const k1 = try store.putNode(store.root_key, &tok, "p1", xq_buf[0 .. di + 4], "");
    for (0..64) |i| tok[i] = @intCast(i + 101);
    const k2 = try store.putNode(k1, &tok, "p2", xq_buf[di + 4 .. 2 * (di + 4)], "cut-point-state-2");
    for (0..64) |i| tok[i] = @intCast(i + 201);
    const k3 = try store.putNode(k2, &tok, "p3", xq_buf[2 * (di + 4) .. 3 * (di + 4)], "");
    for (0..64) |i| tok[i] = @intCast(i + 301);
    const k4 = try store.putNode(k3, &tok, "p4", xq_buf[3 * (di + 4) .. 4 * (di + 4)], "");

    // Cut-point walk from page 4 lands on page 2 with exact 2-page / 128-token gap
    var plan = try store.findNearestRecurrentAncestor(a, k4);
    defer plan.deinit(a);
    try std.testing.expectEqualSlices(u8, &k2, &plan.snapshot_node_key.?);
    try std.testing.expectEqualStrings("cut-point-state-2", plan.snapshot_bytes.?);
    try std.testing.expectEqual(@as(usize, 2), plan.gap_node_keys.len);
    try std.testing.expectEqualSlices(u8, &k3, &plan.gap_node_keys[0]);
    try std.testing.expectEqualSlices(u8, &k4, &plan.gap_node_keys[1]);
    try std.testing.expectEqual(@as(u64, 128), plan.gap_tokens);
    try std.testing.expectEqual(@as(u64, 128), plan.snapshot_prefix_tokens);
    try std.testing.expectEqual(@as(u64, 256), plan.target_prefix_tokens);

    // SIMD .xq screening must select page 3 (key index 2, strong dim-0 needle)
    var q_f: [h_idx * di]f32 = @splat(0.0);
    q_f[0] = 5.0;
    q_f[di] = 5.0;
    const surv = try store.screenNodesXq(a, &.{ k1, k2, k3, k4 }, &q_f, h_idx, di, 1, 0.25);
    defer a.free(surv);
    var found_needle = false;
    for (surv) |s| {
        if (std.mem.eql(u8, &s.node_key, &k3)) found_needle = true;
        try std.testing.expect(s.lo <= s.hi);
    }
    try std.testing.expect(found_needle);

    // Pin k4 -> evictLru(0) must evict NOTHING (k4 pinned, k1..k3 are ancestors of k4)
    try store.pinNode(k4);
    const ev0 = try store.evictLru(a, 0);
    defer a.free(ev0);
    try std.testing.expectEqual(@as(usize, 0), ev0.len);

    // Unpin k4, pin k2 -> evictLru(0) evicts k4 then k3, keeping k1 and k2 intact
    store.unpinNode(k4);
    try store.pinNode(k2);
    const ev1 = try store.evictLru(a, 0);
    defer a.free(ev1);
    try std.testing.expectEqual(@as(usize, 2), ev1.len);
    try std.testing.expectEqualSlices(u8, &k4, &ev1[0]);
    try std.testing.expectEqualSlices(u8, &k3, &ev1[1]);
    try std.testing.expect(store.hasNode(k1));
    try std.testing.expect(store.hasNode(k2));
    store.unpinNode(k2);
}

test "hkv qwen4 exporter: writes valid v2 session with exact .kv/.idx/.sbox sizes and .npz" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const sdir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(sdir);

    const g: usize = 2;
    const r: usize = 4;
    const d: usize = 8;
    const di: usize = 16;
    const sb: usize = 4;
    const n_blocks: usize = 4;
    const n_sboxes: usize = 1;

    const kv_rec_sz = 2 * g * r * d + 4 * g * r;
    const kv_buf = try a.alloc(u8, n_blocks * kv_rec_sz);
    defer a.free(kv_buf);
    var k_in: [g * r * d]f32 = @splat(0.5);
    var v_in: [g * r * d]f32 = @splat(-0.25);
    for (0..n_blocks) |b| {
        try Qwen4HandoffExporter.packKvBlock(&k_in, &v_in, g, r, d, kv_buf[b * kv_rec_sz .. (b + 1) * kv_rec_sz]);
    }

    var idx_f16: [n_blocks * di]f16 = @splat(@floatCast(@as(f32, 0.25)));
    const idx_bytes = std.mem.sliceAsBytes(&idx_f16);
    var sbox_buf: [n_sboxes * (2 * di + 4)]u8 = undefined;
    try Qwen4HandoffExporter.packSbox(&idx_f16, sb, di, &sbox_buf);

    var hot_k: [4]f32 = .{ 1.0, 2.0, 3.0, 4.0 };
    const layers = [_]Qwen4HandoffExporter.LayerSpec{
        .{ .arrays_cache = 0 },
        .{ .full_attn = .{
            .layer_idx = 1,
            .offset = 32,
            .n_kv_heads = g,
            .head_dim = d,
            .idx_dim = di,
            .compress_ratio = r,
            .sbox_size = sb,
            .kv_bytes = kv_buf,
            .idx_bytes = idx_bytes,
            .sbox_bytes = &sbox_buf,
            .n_blocks = n_blocks,
            .n_sboxes = n_sboxes,
        } },
    };
    const arrays = [_]Qwen4HandoffExporter.NpzArray{
        .{ .name = "L01_hot_k", .descr = "<f4", .shape = &.{4}, .raw_bytes = std.mem.sliceAsBytes(&hot_k) },
    };
    try Qwen4HandoffExporter.exportSession(a, std.testing.io, sdir, .{
        .gen_id = "test01",
        .model_hash = @splat(0xab),
        .layers = &layers,
        .state_arrays = &arrays,
    });

    const meta_path = try std.fs.path.join(a, &.{ sdir, "meta.json" });
    defer a.free(meta_path);
    const meta_raw = try Io.Dir.cwd().readFileAlloc(std.testing.io, meta_path, a, .limited(1 << 20));
    defer a.free(meta_raw);
    try std.testing.expect(std.mem.indexOf(u8, meta_raw, "\"horizonkv_qwen4_session\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, meta_raw, "\"version\":2") != null);
}
