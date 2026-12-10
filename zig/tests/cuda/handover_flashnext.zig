//! #2349's Flash Next half: served lanes keep, read back and resume a prompt state; its digest equals a fresh pass.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const flash = @import("flashnext");
const api = @import("engine_api");
const cuda_disk = @import("cuda_disk");
const check = @import("check.zig");
const pc = api.prompt_cache;
const F = flash.native;
const Sha = std.crypto.hash.sha2.Sha256;

/// The served window, as the Nemotron half's: a prompt of 3,000 tokens or more and its first token within it.
const context = 16384;
/// Raw indexer keys stay BF16; pooled rows follow the admitted QSA cache representation.
const raw_index_row = F.Cuda.qsa_raw_index_row_bytes;
const pooled_index_row = F.Cuda.qsa_pooled_row_bytes;
const ratio = 4;

/// What native/cuda.zig gives Flash Next's prompt cache: the lanes' snap_* copies and their disk image (cuda_kept.zig).
const vtable: pc.Snapshots.VTable = .{
    .bytes = F.snap_bytes,
    .save = F.snap_save,
    .restore = F.snap_restore,
    .drop = F.snap_drop,
    .rows = &cuda_disk.keptDisk(F).?.image,
    .charged = if (@hasDecl(F, "snap_charged")) F.snap_charged else null,
    .spare = if (@hasDecl(F, "snap_spare")) F.snap_spare else null,
    .trim = if (@hasDecl(F, "snap_trim")) F.snap_trim else null,
    .reuses = if (@hasDecl(F, "snap_reuses")) F.snap_reuses else null,
};

/// The lane host's hook: each mark the pass reaches kept by the store, the stream its owner.
const Keeper = struct {
    store: *pc.Store,
    ids: []const u32,
    kept: bool = false,
    fn at(ctx: *anyopaque, s: *lanes.Stream, mark: u32) void {
        const k: *Keeper = @ptrCast(@alignCast(ctx));
        k.kept = k.store.keep(k.ids, mark, s, &.{}, &.{}) or k.kept;
    }
};

pub const Run = struct {
    ids: []u32,
    loaded: F.Loaded,

    pub fn init(gpu: check.Gpu, model: []const u8, ids_path: []const u8) !*Run {
        const gpa = gpu.gpa;
        const r = try gpa.create(Run);
        errdefer gpa.destroy(r);
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, ids_path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        var it = std.mem.tokenizeAny(u8, text, ", \n");
        while (it.next()) |t| try list.append(gpa, try std.fmt.parseInt(u32, t, 10));
        if (list.items.len < 3000) return error.PromptTooShort;
        if (list.items.len >= context) return error.PromptTooLong;
        const loaded = try F.open(gpa, gpu.io, gpu.ctx, model, null, .{ .context = context, .drafts = true });
        errdefer loaded.deinit(loaded.ctx);
        if (lanesOf(loaded.target).head == null) return error.NoDraftHead; // the gate's checkpoint carries its MTP head
        r.* = .{ .ids = try list.toOwnedSlice(gpa), .loaded = loaded };
        return r;
    }

    pub fn deinit(r: *Run, gpa: std.mem.Allocator) void {
        r.loaded.deinit(r.loaded.ctx);
        gpa.free(r.ids);
        gpa.destroy(r);
    }

    pub fn family(r: *Run) pc.Snapshots {
        return .{ .ptr = r.loaded.target, .vtable = &vtable };
    }

    /// One stream's prompt pass as the lane host runs it, its first token drawn, digested, then released.
    fn pass(r: *Run, gpa: std.mem.Allocator, s: *lanes.Stream) ![32]u8 {
        const b = r.loaded.backend;
        defer b.release(s);
        try b.prefill(s);
        const first = try b.read(try b.first(s, s.prompt_len));
        return digest(gpa, lanesOf(r.loaded.target), s, r.ids.len, first);
    }

    pub fn fresh(r: *Run, gpa: std.mem.Allocator) ![32]u8 {
        var s = try lanes.Stream.init(gpa, .{ .id = "fresh", .prompt = r.ids, .max_new = 1 });
        defer s.deinit(gpa);
        return r.pass(gpa, &s);
    }

    /// The prompt again, the store keeping its state at `at` on the way (in the pass or where it cuts, as served).
    pub fn keep(r: *Run, store: *pc.Store, at: u32) !bool {
        const gpa = store.gpa;
        var keeper: Keeper = .{ .store = store, .ids = r.ids };
        const marks = [_]u32{at};
        var s = try lanes.Stream.init(gpa, .{ .id = "keep", .prompt = r.ids, .max_new = 1, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &keeper, .at = Keeper.at } } });
        defer s.deinit(gpa);
        const b = r.loaded.backend;
        defer b.release(&s);
        try b.prefill(&s);
        return keeper.kept;
    }

    /// `saved` resumed as a served request does (its lane restores it, then passes from `at`) after another prompt.
    pub fn resumed(r: *Run, gpa: std.mem.Allocator, saved: pc.Saved, at: u32) ![32]u8 {
        const other = try gpa.dupe(u32, r.ids);
        defer gpa.free(other);
        std.mem.reverse(u32, other);
        {
            // the engine's scratch, and the lane blocks it gives back for the next stream, hold another prompt's rows
            var o = try lanes.Stream.init(gpa, .{ .id = "other", .prompt = other, .max_new = 1 });
            defer o.deinit(gpa);
            defer r.loaded.backend.release(&o);
            try r.loaded.backend.prefill(&o);
        }
        var s = try lanes.Stream.init(gpa, .{ .id = "resumed", .prompt = r.ids, .max_new = 1, .reuse = .{ .saved = saved, .at = at } });
        defer s.deinit(gpa);
        const b = r.loaded.backend;
        defer b.release(&s);
        try b.prefill(&s);
        try check.expect(!s.reuse_failed and s.cached == at, "the lane resumed {d} tokens of the state at {d}{s}", .{ s.cached, at, if (s.reuse_failed) ", its restore refused" else "" });
        const first = try b.read(try b.first(&s, s.prompt_len));
        return digest(gpa, lanesOf(r.loaded.target), &s, r.ids.len, first);
    }
};

fn lanesOf(target: *anyopaque) *F.Cuda {
    return @ptrCast(@alignCast(target));
}

fn add(s: *Sha, gpa: std.mem.Allocator, c: *F.Cuda, ptr: u64, len: usize) !void {
    if (len == 0) return;
    const host = try gpa.alloc(u8, len);
    defer gpa.free(host);
    try cuda.memory.download(c.engine.driver, ptr, host);
    s.update(host);
}

/// A kept state's bytes at `at`: DeltaNet conv windows and states, attention rows by token, the n-gram tail.
fn ownBytes(q: *const flash.prompt.Seq, at: usize) usize {
    var n: usize = q.tail.len;
    for (q.conv) |b| n += b.len;
    for (q.state) |b| n += b.len;
    return n + q.kc.len * at * (2 * q.heads.kvRow() + raw_index_row) + q.kc.len * (at / ratio) * pooled_index_row;
}

/// The MTP head's cache over `at` rows: its own layer, whole on every rank.
fn headBytes(at: usize) usize {
    return at * (2 * flash.Heads.full.kvRow() + raw_index_row) + at / ratio * pooled_index_row;
}

/// A `len`-token prompt's lane: a kept state's pieces (head a row short), n-gram history, hidden row, logits, token.
pub fn digest(gpa: std.mem.Allocator, c: *F.Cuda, s: *lanes.Stream, len: usize, first: u32) ![32]u8 {
    const l = try c.lane(s);
    const q = &l.seq;
    const d = if (l.draft) |*x| x else return error.NoDraftHead;
    try c.ops().flushLate(q, d); // pending DeltaNet rows into the states, as a kept state's save takes them
    try c.stream.synchronize();
    if (l.filled != null or q.fed != len or d.len + 1 != len) return error.PositionMismatch;
    if (q.paged != null or d.pg.pt != 0) return error.PagedLane; // pool lanes lay rows by page: not this digest's
    if (ownBytes(q, len) + headBytes(len) != F.snap_bytes(c, @intCast(len))) return error.DigestShape;
    var sha = Sha.init(.{});
    for ([_][]cuda.DeviceBuffer{ q.conv, q.state }) |bufs| for (bufs) |b| try add(&sha, gpa, c, b.ptr, b.len);
    const kv = q.heads.kvRow();
    for ([_][]cuda.DeviceBuffer{ q.kc, q.vc }) |bufs| for (bufs) |b| try add(&sha, gpa, c, b.ptr, len * kv);
    for (q.ikc) |b| try add(&sha, gpa, c, b.ptr, len * raw_index_row);
    for (q.pooled) |b| try add(&sha, gpa, c, b.ptr, len / ratio * pooled_index_row); // complete blocks, as a state keeps
    try add(&sha, gpa, c, q.tail.ptr, q.tail.len);
    const hk = flash.Heads.full.kvRow();
    for ([_]cuda.DeviceBuffer{ d.kc, d.vc }) |b| try add(&sha, gpa, c, b.ptr, d.len * hk);
    try add(&sha, gpa, c, d.ikc.ptr, d.len * raw_index_row);
    try add(&sha, gpa, c, d.pooled.ptr, d.len / ratio * pooled_index_row);
    try add(&sha, gpa, c, d.prompt_last, d.streams.len / d.rows_cap);
    sha.update(std.mem.asBytes(&q.history));
    sha.update(q.logits);
    sha.update(std.mem.asBytes(&first));
    var out: [32]u8 = undefined;
    sha.final(&out);
    return out;
}
