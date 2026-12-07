//! Prompt rows for the MTP head, held on the engine stream until the draft cache needs them.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const hc = @import("cuda_batch_hc.zig");
const zs = @import("cuda_zero_slice.zig");

pub const wide = wt.wide;
pub const dims = wt.dims;
pub const streams = wt.streams;
pub const eps = wt.eps;
pub const row_bytes = wide * 2;
pub const pss_n = (wt.dims / 256) * wt.streams;
pub const pss_bytes = pss_n * 4;
pub const record_bytes = row_bytes + pss_bytes;
pub const max_rows: usize = 65_536;

/// Hooks for deferring layer-47 query and MLP replay until the MTP flush.
pub const Layer47Hook = struct {
    deferred: bool = false,
    buffer: u64 = 0,
    base: usize = 0,
};

pub fn pssPtr(storage: u64, row: usize) u64 {
    return storage + max_rows * row_bytes + row * pss_bytes;
}

pub const Buffer = struct {
    gpa: std.mem.Allocator = std.heap.page_allocator,
    storage: ?cuda.DeviceBuffer = null,
    ids: []u32 = &.{},
    cap: usize = 0,
    n: usize = 0,
    from: usize = 0,
    owner: ?u64 = null,
    /// Rows whose layer-47 query and MLP work is still pending in the stream and norm-sum planes.
    layer47_n: usize = 0,

    pub fn deinit(b: *Buffer) void {
        if (b.storage) |*s| s.free();
        if (b.ids.len != 0) b.gpa.free(b.ids);
        b.* = undefined;
    }

    pub fn discard(b: *Buffer, owner: u64) void {
        if (b.owner == owner) {
            b.owner = null;
            b.n = 0;
            b.layer47_n = 0;
        }
    }
};

/// Reserve up to 1.26 GiB for stream rows and layer-47 norm sums; on failure keep eager replay.
pub fn reserve(gpa: std.mem.Allocator, d: *cuda.Driver) !Buffer {
    var b: Buffer = .{ .gpa = gpa };
    b.storage = cuda.DeviceBuffer.alloc(d, max_rows * record_bytes) catch return b;
    b.ids = gpa.alloc(u32, max_rows) catch {
        b.storage.?.free();
        b.storage = null;
        return b;
    };
    b.cap = max_rows;
    return b;
}

/// Capture layer-47 inputs and fill only its KV/indexer/pool cache during a deferred prompt chunk.
pub fn deferLayer47(self: anytype, lw: anytype, keep: anytype) !void {
    const s = self.s;
    const n = self.rows;
    try self.writeback(0, n);
    const buffer_ptr = self.hooks.layer47.buffer;
    const base = self.hooks.layer47.base;
    if (buffer_ptr == 0 or base + n > max_rows) return error.UnexpectedTensor;
    try self.copy(buffer_ptr + base * wide * 2, s.h, n * wide * 2);
    try self.copy(pssPtr(buffer_ptr, base), s.pss, n * pss_n * 4);
    try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
    self.zero_slices = zs.usable(s.part_zero, keep.mix_branch, self.m.collective != null, lw.out.native != null);
    try self.attnBlockCache(lw, wt.attnIndex(wt.layers_n - 1));
    self.zero_slices = false;
    self.deferred_layer47 = true;
}

/// Finish layer 47 after its cache-only prompt pass, restoring the saved streams and norm sums.
pub fn replayLayer47Pass(self: anytype, lw: anytype, output_row: usize) !void {
    const s = self.s;
    const n = self.rows;
    const layer = wt.layers_n - 1;
    try self.readoutKeep(lw.attn_hc, 0, n, .{});
    self.zero_slices = zs.usable(s.part_zero, 0, self.m.collective != null, lw.out.native != null);
    try self.attnBlock(lw, wt.attnIndex(layer));
    const sl = zs.slices(self.zero_slices, s.cap, n, self.out_slices);
    self.zero_slices = false;
    if (hc.fuses(self, lw.mlp_hc, n, .{})) {
        try self.tri.hcWritebackNorm(s.h, s.h, s.pss, s.part, s.inj, s.dummy, s.dummy, lw.mlp_hc.scale.ptr, s.norm, eps, sl.stride, n, dims, streams, 4, 1, 1, sl.count);
        try hc.readoutNative(self, lw.mlp_hc, 0, n);
    } else {
        try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", sl.stride, n, dims, streams, 4, 1, 1, sl.count);
        try self.readoutKeep(lw.mlp_hc, 0, n, .{});
    }
    try self.moeBlock(lw);
    try self.moeAdds(layer, .{});
    self.pending = layer;
    try self.writeback(0, n);
    try self.copy(row_bytes * output_row + self.hooks.layer47.buffer, s.h, n * wide * 2);
}

/// Stage non-paged prompt-head rows into the engine's deferred buffer until flush.
pub fn stageHead(o: anytype, d: *mtp.Draft, next: []const u32, rows: u64) !void {
    const b = &o.e.mtp_deferred;
    if (next.len == 0) return;
    if (d.pg.pt != 0 or b.storage == null or b.cap == 0) return o.forwardHeadImpl(d, next, rows, false, mtp.prefillLean());
    if (b.owner) |owner| if (owner != d.kc.ptr) return o.forwardHeadImpl(d, next, rows, false, mtp.prefillLean());
    if (d.len + next.len > d.cap) return error.PromptTooLong;
    if (b.n + next.len > b.cap) try flushDeferred(o, d);
    const room = b.cap - b.n;
    const queued = @min(next.len, room);
    const inline_n = next.len - queued;
    if (inline_n > 0) {
        try o.forwardHeadImpl(d, next[0..inline_n], rows, false, mtp.prefillLean());
        if (queued == 0) return;
    }
    if (b.owner == null) {
        b.from = d.len;
        b.owner = d.kc.ptr;
        d.mtp_deferred = b;
    }
    const start = b.n;
    const st = d.stream orelse return error.MissingStream;
    if (b.layer47_n < start + queued) try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(b.storage.?.ptr + start * row_bytes, rows + inline_n * wide * 2, queued * row_bytes, st.handle), "cuMemcpyDtoDAsync");
    @memcpy(b.ids[start..][0..queued], next[inline_n..]);
    b.n += queued;
    d.len += queued;
}

/// Replay any deferred layer-47 rows and flush all staged prompt-head rows into the draft cache.
pub fn flushDeferred(o: anytype, d: *mtp.Draft) !void {
    const b = &o.e.mtp_deferred;
    if (b.owner == null or b.n == 0 or b.owner.? != d.kc.ptr) return;
    const end = d.len;
    const n = b.n;
    if (b.layer47_n > 0) try replayLayer47(o, d, b);
    b.owner = null;
    b.n = 0;
    b.layer47_n = 0;
    d.len = b.from;
    try o.forwardHeadImpl(d, b.ids[0..n], b.storage.?.ptr, false, mtp.prefillLean());
    if (d.len != end) return error.PositionMismatch;
}

fn replayLayer47(o: anytype, d: *mtp.Draft, b: *Buffer) !void {
    const seq = d.prompt_seq orelse return error.MissingSequence;
    const e = o.e;
    const n = b.layer47_n;
    if (n == 0 or n > b.cap or b.from + n > seq.cap) return error.UnexpectedTensor;
    const chunk_rows = @min(e.chunk, d.rows_cap);
    const s = try e.reserve(@min(chunk_rows, n));
    const scores = try e.reserveScores(seq.cap, s.cap);
    var p = o.layer47Pass(seq, s, scores, b.storage.?.ptr);
    const lw = &p.m.layers[wt.layers_n - 1];
    var at: usize = 0;
    while (at < n) {
        const m = @min(chunk_rows, n - at);
        p.rows = m;
        p.pos0 = b.from + at;
        try p.copy(s.h, b.storage.?.ptr + at * row_bytes, m * wide * 2);
        try p.copy(s.pss, pssPtr(b.storage.?.ptr, at), m * pss_n * 4);
        try p.stage(b.ids[at..][0..m]);
        try replayLayer47Pass(&p, lw, at);
        at += m;
    }
    b.layer47_n = 0;
}

/// Prepare layer-47 deferral state for a prompt chunk and return the hook for forwardMain.
pub fn beginChunk(o: anytype, d: *mtp.Draft, last: bool, count: usize) Layer47Hook {
    const b = &o.e.mtp_deferred;
    const deferred = !last and d.pg.pt == 0 and o.main == null and b.storage != null and
        (b.owner == null or b.owner.? == d.kc.ptr) and b.n + count <= b.cap;
    if (deferred and b.owner == null) {
        b.from = d.len;
        b.owner = d.kc.ptr;
        d.mtp_deferred = b;
    }
    return .{ .deferred = deferred, .buffer = if (deferred) b.storage.?.ptr else 0, .base = b.n };
}
