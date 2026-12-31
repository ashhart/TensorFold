//! HorizonKV `registry.json` v1 serialization and persistence helpers for `HkvColdStore`.
const std = @import("std");
const hkv_radix = @import("hkv_radix.zig");
const handoff = @import("hkv_qwen4_handoff.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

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

pub const RootMap = std.AutoHashMapUnmanaged([32]u8, RootEntry);
pub const NodeMap = std.AutoHashMapUnmanaged([32]u8, NodeEntry);

/// Load `registry.json` v1 into `roots` and `nodes` if it exists; rejects unknown versions or encrypted stores.
pub fn loadIfExists(gpa: Allocator, io: Io, reg_path: []const u8, roots: *RootMap, nodes: *NodeMap) !void {
    const raw = Io.Dir.cwd().readFileAlloc(io, reg_path, gpa, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer gpa.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRegistry;
    const obj = parsed.value.object;
    const fv_val = obj.get("format_version") orelse return error.InvalidRegistry;
    if (fv_val != .integer or fv_val.integer != hkv_radix.RADIX_FORMAT_VERSION) return error.UnsupportedVersion;
    if (obj.get("encryption")) |enc| {
        if (enc != .null) return error.EncryptedStoreUnsupported;
    }
    try loadRoots(gpa, obj.get("roots"), roots);
    try loadNodes(gpa, obj.get("nodes"), nodes);
}

fn loadRoots(gpa: Allocator, roots_opt: ?std.json.Value, roots: *RootMap) !void {
    const roots_v = roots_opt orelse return;
    if (roots_v != .object) return;
    var it = roots_v.object.iterator();
    while (it.next()) |kv| {
        const rk = try handoff.parseHex32(kv.key_ptr.*);
        if (kv.value_ptr.* != .object) return error.InvalidRegistry;
        const ro = kv.value_ptr.object;
        const pt = ro.get("page_tokens") orelse return error.InvalidRegistry;
        const mh = ro.get("model_hash") orelse return error.InvalidRegistry;
        const sh = ro.get("layer_schema_hash") orelse return error.InvalidRegistry;
        if (pt != .integer or pt.integer <= 0 or mh != .string or sh != .string) return error.InvalidRegistry;
        const created_at: f64 = if (ro.get("created_at")) |c| switch (c) {
            .float => c.float,
            .integer => @floatFromInt(c.integer),
            else => 0.0,
        } else 0.0;
        try roots.put(gpa, rk, .{
            .page_tokens = @intCast(pt.integer),
            .model_hash = try handoff.parseHex32(mh.string),
            .layer_schema_hash = try handoff.parseHex32(sh.string),
            .created_at = created_at,
        });
    }
}

fn loadNodes(gpa: Allocator, nodes_opt: ?std.json.Value, nodes: *NodeMap) !void {
    const nodes_v = nodes_opt orelse return;
    if (nodes_v != .object) return;
    var it = nodes_v.object.iterator();
    while (it.next()) |kv| {
        const nk = try handoff.parseHex32(kv.key_ptr.*);
        if (kv.value_ptr.* != .object) return error.InvalidRegistry;
        const no = kv.value_ptr.object;
        const rk_s = no.get("root_key") orelse return error.InvalidRegistry;
        const pk_s = no.get("parent_key") orelse return error.InvalidRegistry;
        const pt_v = no.get("page_tokens") orelse return error.InvalidRegistry;
        const nt_v = no.get("n_tokens") orelse return error.InvalidRegistry;
        const dp_v = no.get("depth_pages") orelse return error.InvalidRegistry;
        const pre_v = no.get("prefix_tokens") orelse return error.InvalidRegistry;
        const db_v = no.get("disk_bytes") orelse return error.InvalidRegistry;
        const hi_v = no.get("has_index") orelse return error.InvalidRegistry;
        const hr_v = no.get("has_recurrent_snapshot") orelse return error.InvalidRegistry;
        if (rk_s != .string or pk_s != .string or pt_v != .integer or nt_v != .integer or
            dp_v != .integer or pre_v != .integer or db_v != .integer or hi_v != .bool or hr_v != .bool)
        {
            return error.InvalidRegistry;
        }
        const last_access: f64 = if (no.get("last_access")) |la| switch (la) {
            .float => la.float,
            .integer => @floatFromInt(la.integer),
            else => 0.0,
        } else 0.0;
        try nodes.put(gpa, nk, .{
            .root_key = try handoff.parseHex32(rk_s.string),
            .parent_key = try handoff.parseHex32(pk_s.string),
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

/// Atomically persist `roots` and `nodes` to `registry.json` with fsync + rename.
pub fn save(gpa: Allocator, io: Io, reg_path: []const u8, roots: *const RootMap, nodes: *const NodeMap, seq: *u64) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    try buf.print(gpa, "{{\"format_version\":{d},\"roots\":{{", .{hkv_radix.RADIX_FORMAT_VERSION});
    var first_r = true;
    var rit = roots.iterator();
    while (rit.next()) |kv| {
        if (!first_r) try buf.append(gpa, ',');
        first_r = false;
        const rk_hex = handoff.keyToHex(kv.key_ptr.*);
        const mh_hex = handoff.keyToHex(kv.value_ptr.model_hash);
        const sh_hex = handoff.keyToHex(kv.value_ptr.layer_schema_hash);
        try buf.print(
            gpa,
            "\"{s}\":{{\"created_at\":{d:.6},\"layer_schema_hash\":\"{s}\",\"model_hash\":\"{s}\",\"page_tokens\":{d}}}",
            .{ rk_hex, kv.value_ptr.created_at, sh_hex, mh_hex, kv.value_ptr.page_tokens },
        );
    }
    try buf.appendSlice(gpa, "},\"nodes\":{");
    var first_n = true;
    var nit = nodes.iterator();
    while (nit.next()) |kv| {
        if (!first_n) try buf.append(gpa, ',');
        first_n = false;
        const nk_hex = handoff.keyToHex(kv.key_ptr.*);
        const rk_hex = handoff.keyToHex(kv.value_ptr.root_key);
        const pk_hex = handoff.keyToHex(kv.value_ptr.parent_key);
        try buf.print(
            gpa,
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
    try buf.appendSlice(gpa, "}}\n");
    try handoff.atomicWriteFile(io, gpa, reg_path, buf.items, seq);
}
