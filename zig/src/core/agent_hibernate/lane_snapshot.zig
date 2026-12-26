//! GPU lane `.tfsnap` export/import over `LaneHibernateVTable`: named parts, fail-closed checks, self-verify.
const std = @import("std");
const format = @import("format.zig");
const cow = @import("cow_fork.zig");
const Allocator = std.mem.Allocator;

/// The recurrent section of a lane snapshot: this table, then each named part's bytes padded to 4 bytes.
pub const parts_magic: [4]u8 = "TFLP".*;
pub const parts_version: u32 = 1;
pub const max_parts: usize = 32;
const table_head: usize = 16;
const entry_bytes: usize = 16;

pub const Tag = [8]u8;

/// An 8-byte part name, zero padded.
pub fn tag(comptime name: []const u8) Tag {
    comptime std.debug.assert(name.len > 0 and name.len <= 8);
    var out: Tag = @splat(0);
    @memcpy(out[0..name.len], name);
    return out;
}

/// One named piece of a lane's state (recurrent, SSM, conv, index rows, logits, cursor) as raw device bytes.
pub const Part = struct {
    tag: Tag,
    bytes: []const u8,
};

/// What a live lane accepts: a snapshot of another shape is refused before any device byte changes.
pub const Shape = struct {
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    max_seq: u32,
};

pub const Error = error{
    LanePartsCorrupt,
    LanePartMissing,
    LanePartShape,
    LaneBackendMismatch,
    LaneLayoutMismatch,
    LaneShapeMismatch,
    LaneRoundTripMismatch,
    TooManyLaneParts,
};

fn pad4(n: usize) usize {
    return (n + 3) & ~@as(usize, 3);
}

/// Packs named parts into one canonical 4-byte aligned blob (zero padding, no duplicate tags).
pub fn packParts(a: Allocator, parts: []const Part) (Allocator.Error || Error)![]u8 {
    if (parts.len > max_parts) return error.TooManyLaneParts;
    var total: usize = table_head + parts.len * entry_bytes;
    for (parts, 0..) |p, i| {
        for (parts[0..i]) |q| if (std.mem.eql(u8, &p.tag, &q.tag)) return error.LanePartsCorrupt;
        total += pad4(p.bytes.len);
    }
    const out = try a.alloc(u8, total);
    @memset(out, 0);
    out[0..4].* = parts_magic;
    std.mem.writeInt(u32, out[4..8], parts_version, .little);
    std.mem.writeInt(u32, out[8..12], @intCast(parts.len), .little);
    var off: usize = table_head + parts.len * entry_bytes;
    for (parts, 0..) |p, i| {
        const e = out[table_head + i * entry_bytes ..][0..entry_bytes];
        e[0..8].* = p.tag;
        std.mem.writeInt(u64, e[8..16], p.bytes.len, .little);
        @memcpy(out[off..][0..p.bytes.len], p.bytes);
        off += pad4(p.bytes.len);
    }
    return out;
}

/// A checked part table over a borrowed blob.
pub const PartsView = struct {
    blob: []const u8,
    count: usize,

    fn entry(v: PartsView, i: usize) struct { tag: Tag, len: u64 } {
        const e = v.blob[table_head + i * entry_bytes ..][0..entry_bytes];
        return .{ .tag = e[0..8].*, .len = std.mem.readInt(u64, e[8..16], .little) };
    }

    /// The bytes of part `t`, or null when the table has no such part.
    pub fn get(v: PartsView, t: Tag) ?[]const u8 {
        var off: usize = table_head + v.count * entry_bytes;
        for (0..v.count) |i| {
            const e = v.entry(i);
            const len: usize = @intCast(e.len);
            if (std.mem.eql(u8, &e.tag, &t)) return v.blob[off..][0..len];
            off += pad4(len);
        }
        return null;
    }

    /// The bytes of part `t`, refused unless present with exactly `len` bytes.
    pub fn expect(v: PartsView, t: Tag, len: usize) Error![]const u8 {
        const b = v.get(t) orelse return error.LanePartMissing;
        if (b.len != len) return error.LanePartShape;
        return b;
    }
};

/// Parses a blob from `packParts`, refusing any table, bound, padding or duplicate it could not have written.
pub fn parseParts(blob: []const u8) Error!PartsView {
    if (blob.len < table_head or !std.mem.eql(u8, blob[0..4], &parts_magic)) return error.LanePartsCorrupt;
    if (std.mem.readInt(u32, blob[4..8], .little) != parts_version) return error.LanePartsCorrupt;
    const count: usize = std.mem.readInt(u32, blob[8..12], .little);
    if (count > max_parts or std.mem.readInt(u32, blob[12..16], .little) != 0) return error.LanePartsCorrupt;
    const head = table_head + count * entry_bytes;
    if (head > blob.len) return error.LanePartsCorrupt;
    const v: PartsView = .{ .blob = blob, .count = count };
    var off: usize = head;
    for (0..count) |i| {
        const e = v.entry(i);
        for (0..i) |j| if (std.mem.eql(u8, &v.entry(j).tag, &e.tag)) return error.LanePartsCorrupt;
        if (e.len > blob.len - off) return error.LanePartsCorrupt;
        const len: usize = @intCast(e.len);
        if (pad4(len) > blob.len - off) return error.LanePartsCorrupt;
        for (blob[off + len .. off + pad4(len)]) |b| if (b != 0) return error.LanePartsCorrupt;
        off += pad4(len);
    }
    if (off != blob.len) return error.LanePartsCorrupt;
    return v;
}

/// Refuses a header of another backend, KV layout or lane shape, read before any page is decompressed.
pub fn checkHeader(h: format.Header, backend: format.BackendKind, layout: format.KvLayout, shape: Shape) Error!void {
    if (h.backend != backend) return error.LaneBackendMismatch;
    if (h.kv_layout != layout) return error.LaneLayoutMismatch;
    if (h.layers != shape.layers or h.kv_heads != shape.kv_heads or h.head_dim != shape.head_dim) return error.LaneShapeMismatch;
    if (h.vocab_size != shape.vocab_size or h.seq_len > shape.max_seq or h.prompt_len > h.seq_len) return error.LaneShapeMismatch;
    if (h.token_count != 0 and h.token_count != h.seq_len) return error.LaneShapeMismatch;
}

fn sameState(want: format.SessionState, got: format.SessionState) bool {
    const eql = std.mem.eql;
    if (!eql(u32, want.tokens, got.tokens) or !eql(u8, want.tool_state_json, got.tool_state_json)) return false;
    if (!eql(u8, want.recurrent_bytes, got.recurrent_bytes) or !eql(u8, want.kv_bytes, got.kv_bytes)) return false;
    return eql(u8, want.logits_bytes, got.logits_bytes);
}

/// Freezes a captured lane state and thaws the result back, returning it only when every byte and the hash match.
pub fn exportState(
    gpa: Allocator,
    state: format.SessionState,
    backend: format.BackendKind,
    layout: format.KvLayout,
    contract: [32]u8,
) !format.FreezeResult {
    if (state.backend != backend) return error.LaneBackendMismatch;
    if (state.kv_layout != layout) return error.LaneLayoutMismatch;
    if (!std.mem.eql(u8, &state.contract_digest, &contract)) return error.ContractDigestMismatch;
    if (state.tokens.len != 0 and state.tokens.len != state.seq_len) return error.LaneShapeMismatch;
    _ = try parseParts(state.recurrent_bytes);
    var frozen = try format.freeze(gpa, state);
    errdefer frozen.deinit();
    var back = try format.thaw(gpa, frozen.bytes, state.model_digest, contract);
    defer back.deinit();
    const want_sha = format.computeStateSha256(state);
    if (!std.mem.eql(u8, &want_sha, &frozen.state_sha256)) return error.LaneRoundTripMismatch;
    if (!std.mem.eql(u8, &want_sha, &back.header.state_sha256)) return error.LaneRoundTripMismatch;
    if (!sameState(state, back.view())) return error.LaneRoundTripMismatch;
    return frozen;
}

/// Thaws `bytes` after checking backend, layout and shape in the header, then model, contract and every hash.
pub fn thawChecked(
    gpa: Allocator,
    bytes: []const u8,
    backend: format.BackendKind,
    layout: format.KvLayout,
    shape: Shape,
    model: [32]u8,
    contract: [32]u8,
) !format.ThawedSession {
    const info = try format.inspect(bytes);
    try checkHeader(info.header, backend, layout, shape);
    var thawed = try format.thaw(gpa, bytes, model, contract);
    errdefer thawed.deinit();
    _ = try parseParts(thawed.recurrent_bytes);
    return thawed;
}

/// Lane `lane`'s live state (KV pages, recurrent parts, RNG, token cursor) as a self-verified `.tfsnap`.
pub fn exportLaneSnapshot(vt: cow.LaneHibernateVTable, gpa: Allocator, lane: u32) !format.FreezeResult {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const state = try vt.evict_lane(vt.ctx, lane, arena.allocator());
    return exportState(gpa, state, vt.backend_kind, vt.kv_layout, vt.contract_digest(vt.ctx));
}

/// Restores a `.tfsnap` into `lane`; a backend, layout, shape, model, contract or hash mismatch refuses first.
pub fn importLaneSnapshot(
    vt: cow.LaneHibernateVTable,
    gpa: Allocator,
    lane: u32,
    bytes: []const u8,
    shape: Shape,
    model: [32]u8,
) !format.ThawedSession {
    var thawed = try thawChecked(gpa, bytes, vt.backend_kind, vt.kv_layout, shape, model, vt.contract_digest(vt.ctx));
    errdefer thawed.deinit();
    const view = thawed.view();
    try vt.restore_lane(vt.ctx, lane, &view);
    return thawed;
}
