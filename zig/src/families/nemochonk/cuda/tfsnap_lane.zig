// NemoChonk CUDA lane state as `.tfsnap`: BF16 DSA KV pages, GDP S/conv, IX and MTP rows, h_last, logits, cursor.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("../config.zig");
const state_mod = @import("state.zig");
const snapshot = @import("snapshot.zig");

const hib = core.agent_hibernate;
const ls = hib.lane_snapshot;
const A = std.mem.Allocator;
const Snap = snapshot.Snap;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Bytes of one token's DSA KV row and indexer row, as `snapshot.save` copies them.
pub const kv_row: usize = 1024;
pub const ix_row: usize = 132;
/// A KV row is framed as K and V halves of `kv_head_dim` BF16 words for the `.tfsnap` KV section.
pub const kv_head_dim: u32 = @intCast(kv_row / 4);
pub const cursor_bytes: usize = 24;

pub const tags = struct {
    pub const gdp_s = ls.tag("gdp_s");
    pub const gdp_conv = ls.tag("gdp_conv");
    pub const dsa_ix = ls.tag("dsa_ix");
    pub const mtp_kv = ls.tag("mtp_kv");
    pub const mtp_ix = ls.tag("mtp_ix");
    pub const h_last = ls.tag("h_last");
    pub const logits = ls.tag("logits");
    pub const cursor = ls.tag("cursor");
};
const part_count = 8;

/// Byte lengths of every part a lane holds after `at` tokens.
pub const Lens = struct {
    gdp_s: usize,
    gdp_conv: usize,
    dsa_kv: usize,
    dsa_ix: usize,
    mtp_rows: u32,
    mtp_kv: usize,
    mtp_ix: usize,
    h_last: usize,
    logits: usize,
};

/// What a lane's state layout depends on; its digest is the `.tfsnap` contract (context size is not part of it).
pub const Geometry = struct {
    num_gdp: u32,
    local_gdp_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    householder: u32,
    conv: u32,
    num_dsa: u32,
    hidden: u32,
    vocab: u32,
    max_ctx: u32,
    has_mtp: bool,
    world: u32,
    fp8_kv_cache: bool,
    fp8_indexer: bool,

    pub fn of(st: *const state_mod.State) Geometry {
        return fromConfig(&st.c, st.local_gdp_heads, st.limits.max_ctx, st.mtp_dsa != null, st.world);
    }

    pub fn fromConfig(c: *const config.Config, local_heads: u32, max_ctx: u32, has_mtp: bool, world: u32) Geometry {
        return .{
            .num_gdp = c.num_gdp,
            .local_gdp_heads = local_heads,
            .qk_dim = c.gdp_qk_dim,
            .v_dim = c.gdp_v_dim,
            .householder = c.gdp_householder,
            .conv = c.gdp_conv,
            .num_dsa = c.num_dsa,
            .hidden = c.hidden,
            .vocab = c.vocab,
            .max_ctx = max_ctx,
            .has_mtp = has_mtp,
            .world = world,
            .fp8_kv_cache = c.fp8_kv_cache,
            .fp8_indexer = c.fp8_indexer,
        };
    }

    pub fn lens(g: Geometry, at: u32) Lens {
        const h: usize = g.local_gdp_heads;
        const dk: usize = g.qk_dim;
        const dv: usize = g.v_dim;
        const nh: usize = g.householder;
        const head_ch = dk + nh * dk + nh * dv;
        const rows: u32 = if (g.has_mtp and at > 0) at - 1 else 0;
        return .{
            .gdp_s = @as(usize, g.num_gdp) * h * dv * dk * 4,
            .gdp_conv = @as(usize, g.num_gdp) * h * (@as(usize, g.conv) - 1) * head_ch * 2,
            .dsa_kv = @as(usize, g.num_dsa) * at * kv_row,
            .dsa_ix = @as(usize, g.num_dsa) * at * ix_row,
            .mtp_rows = rows,
            .mtp_kv = @as(usize, rows) * kv_row,
            .mtp_ix = @as(usize, rows) * ix_row,
            .h_last = @as(usize, g.hidden) * 2,
            .logits = @as(usize, g.vocab) * 4,
        };
    }

    pub fn shape(g: Geometry) ls.Shape {
        return .{ .layers = g.num_dsa, .kv_heads = 1, .head_dim = kv_head_dim, .vocab_size = g.vocab, .max_seq = g.max_ctx };
    }

    /// SHA-256 over the backend, row sizes, quantization flags and every dimension the part lengths use.
    pub fn contract(g: Geometry) [32]u8 {
        var h = Sha256.init(.{});
        h.update("tensorfold-nemochonk-cuda-lane-v1\n");
        var w: [4]u8 = undefined;
        const words = [_]u32{
            g.num_gdp,                   g.local_gdp_heads,       g.qk_dim,         g.v_dim,
            g.householder,               g.conv,                  g.num_dsa,        g.hidden,
            g.vocab,                     @intFromBool(g.has_mtp), g.world,          @intFromBool(g.fp8_kv_cache),
            @intFromBool(g.fp8_indexer), @intCast(kv_row),        @intCast(ix_row),
        };
        for (words) |x| {
            std.mem.writeInt(u32, &w, x, .little);
            h.update(&w);
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }
};

/// What the lane's owner knows beyond the device: the token cursor's ids, the prompt length and the sampler RNG.
pub const Meta = struct {
    tokens: []const u32 = &.{},
    prompt_len: u32 = 0,
    sampling: hib.SamplingState = .{},
    key: u64 = 0,
};

fn checkSnap(g: Geometry, snap: *const Snap) !void {
    if (snap.at > g.max_ctx) return error.LaneShapeMismatch;
    if (snap.has_mtp != g.has_mtp or snap.df2 != null) return error.LanePartShape;
    const l = g.lens(snap.at);
    const got = [_]usize{ snap.gdp_s.len, snap.gdp_conv.len, snap.dsa_kv.len, snap.dsa_ix.len, snap.mtp_kv.len, snap.mtp_ix.len, snap.h_last.len, snap.last_logits.len * 4 };
    const want = [_]usize{ l.gdp_s, l.gdp_conv, l.dsa_kv, l.dsa_ix, l.mtp_kv, l.mtp_ix, l.h_last, l.logits };
    for (got, want) |x, y| if (x != y) return error.LanePartShape;
}

/// `snap` as a session state borrowing every tensor from it; only the part table is allocated in `a`.
pub fn stateOfSnap(a: A, g: Geometry, snap: *const Snap, model: [32]u8, meta: Meta) !hib.SessionState {
    try checkSnap(g, snap);
    if (meta.tokens.len != 0 and meta.tokens.len != snap.at) return error.LaneShapeMismatch;
    if (meta.prompt_len > snap.at) return error.LaneShapeMismatch;
    const cursor = try a.alloc(u8, cursor_bytes);
    std.mem.writeInt(u32, cursor[0..4], snap.at, .little);
    std.mem.writeInt(u32, cursor[4..8], snap.last_argmax, .little);
    std.mem.writeInt(u32, cursor[8..12], g.lens(snap.at).mtp_rows, .little);
    std.mem.writeInt(u32, cursor[12..16], @intFromBool(snap.has_mtp), .little);
    std.mem.writeInt(u64, cursor[16..24], meta.key, .little);
    const parts = [part_count]ls.Part{
        .{ .tag = tags.gdp_s, .bytes = snap.gdp_s },
        .{ .tag = tags.gdp_conv, .bytes = snap.gdp_conv },
        .{ .tag = tags.dsa_ix, .bytes = snap.dsa_ix },
        .{ .tag = tags.mtp_kv, .bytes = snap.mtp_kv },
        .{ .tag = tags.mtp_ix, .bytes = snap.mtp_ix },
        .{ .tag = tags.h_last, .bytes = snap.h_last },
        .{ .tag = tags.logits, .bytes = std.mem.sliceAsBytes(snap.last_logits) },
        .{ .tag = tags.cursor, .bytes = cursor },
    };
    return .{
        .backend = .cuda_bf16,
        .kv_layout = .bf16,
        .model_digest = model,
        .contract_digest = g.contract(),
        .layers = g.num_dsa,
        .kv_heads = 1,
        .head_dim = kv_head_dim,
        .seq_len = snap.at,
        .prompt_len = meta.prompt_len,
        .vocab_size = g.vocab,
        .sampling = meta.sampling,
        .tokens = meta.tokens,
        .recurrent_bytes = try ls.packParts(a, &parts),
        .kv_bytes = snap.dsa_kv,
    };
}

/// A new `Snap` holding `view`'s bytes once every header field, part length and the cursor match `g`.
pub fn snapOfState(a: A, g: Geometry, view: *const hib.SessionState, key: ?u64) !*Snap {
    if (view.backend != .cuda_bf16) return error.LaneBackendMismatch;
    if (view.kv_layout != .bf16) return error.LaneLayoutMismatch;
    if (!std.mem.eql(u8, &view.contract_digest, &g.contract())) return error.ContractDigestMismatch;
    const sh = g.shape();
    if (view.layers != sh.layers or view.kv_heads != sh.kv_heads or view.head_dim != sh.head_dim) return error.LaneShapeMismatch;
    if (view.vocab_size != sh.vocab_size or view.seq_len > sh.max_seq) return error.LaneShapeMismatch;
    if (view.logits_bytes.len != 0) return error.LanePartsCorrupt;
    const at = view.seq_len;
    const l = g.lens(at);
    if (view.kv_bytes.len != l.dsa_kv) return error.LanePartShape;
    const v = try ls.parseParts(view.recurrent_bytes);
    if (v.count != part_count) return error.LanePartsCorrupt;
    const cur = try v.expect(tags.cursor, cursor_bytes);
    if (std.mem.readInt(u32, cur[0..4], .little) != at) return error.LanePartShape;
    if (std.mem.readInt(u32, cur[8..12], .little) != l.mtp_rows) return error.LanePartShape;
    if (std.mem.readInt(u32, cur[12..16], .little) != @intFromBool(g.has_mtp)) return error.LanePartShape;
    if (key) |k| if (std.mem.readInt(u64, cur[16..24], .little) != k) return error.LaneKeyMismatch;
    const logits = try v.expect(tags.logits, l.logits);

    const snap = try a.create(Snap);
    errdefer a.destroy(snap);
    const gdp_s = try a.dupe(u8, try v.expect(tags.gdp_s, l.gdp_s));
    errdefer a.free(gdp_s);
    const gdp_conv = try a.dupe(u8, try v.expect(tags.gdp_conv, l.gdp_conv));
    errdefer a.free(gdp_conv);
    const dsa_kv = try a.dupe(u8, view.kv_bytes);
    errdefer a.free(dsa_kv);
    const dsa_ix = try a.dupe(u8, try v.expect(tags.dsa_ix, l.dsa_ix));
    errdefer a.free(dsa_ix);
    const mtp_kv = try a.dupe(u8, try v.expect(tags.mtp_kv, l.mtp_kv));
    errdefer a.free(mtp_kv);
    const mtp_ix = try a.dupe(u8, try v.expect(tags.mtp_ix, l.mtp_ix));
    errdefer a.free(mtp_ix);
    const h_last = try a.dupe(u8, try v.expect(tags.h_last, l.h_last));
    errdefer a.free(h_last);
    const last_logits = try a.alloc(f32, g.vocab);
    @memcpy(std.mem.sliceAsBytes(last_logits), logits);
    snap.* = .{
        .at = at,
        .has_mtp = g.has_mtp,
        .last_argmax = std.mem.readInt(u32, cur[4..8], .little),
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return snap;
}

/// `LaneHibernateVTable` over a live backend's slots: the real `CudaBackend`, or a type with its state and slots.
pub fn Lanes(comptime B: type) type {
    return struct {
        gpa: A,
        be: *B,
        model_digest: [32]u8,
        /// Per lane: the token ids, prompt length and RNG its owner keeps beside the device state (empty: none).
        meta: []const Meta = &.{},

        const Self = @This();

        pub fn vtable(self: *Self) hib.LaneHibernateVTable {
            return .{ .ctx = self, .backend_kind = .cuda_bf16, .kv_layout = .bf16, .evict_lane = evict, .restore_lane = restore, .fork_lane = fork, .contract_digest = contract };
        }

        pub fn shape(self: *const Self) ls.Shape {
            return Geometry.of(&self.be.state).shape();
        }

        /// Lane `lane` as a self-verified `.tfsnap` (the lane keeps running; clearing it is the caller's).
        pub fn exportLaneSnapshot(self: *Self, lane: u32) !hib.FreezeResult {
            return ls.exportLaneSnapshot(self.vtable(), self.gpa, lane);
        }

        /// A `.tfsnap` restored into lane `lane`; the thawed tokens and RNG go back to the lane's owner.
        pub fn importLaneSnapshot(self: *Self, lane: u32, bytes: []const u8) !hib.ThawedSession {
            return ls.importLaneSnapshot(self.vtable(), self.gpa, lane, bytes, self.shape(), self.model_digest);
        }

        fn of(ctx: *anyopaque) *Self {
            return @ptrCast(@alignCast(ctx));
        }

        fn check(self: *Self, lane: u32) !void {
            const st = &self.be.state;
            if (lane >= st.streams.len or lane >= self.be.slots.len) return error.UnknownLane;
            if (st.world != 1) return error.LaneTensorParallel;
            if (@hasField(B, "on_restore")) if (self.be.on_restore != null) return error.LaneDrafterState;
            if (@hasDecl(B, "ensureCtx")) try self.be.ensureCtx();
        }

        fn evict(ctx: *anyopaque, lane: u32, a: A) anyerror!hib.SessionState {
            const self = of(ctx);
            try self.check(lane);
            const st = &self.be.state;
            const ss = st.streams[lane];
            if (ss.kept != 0) return error.LaneNotSettled;
            const snap = try snapshot.save(a, st, lane, ss.pos, self.be.hLastBytes(lane), self.be.logits(lane), self.be.slots[lane].last_argmax);
            const m: Meta = if (lane < self.meta.len) self.meta[lane] else .{};
            return stateOfSnap(a, Geometry.of(st), snap, self.model_digest, m);
        }

        fn restore(ctx: *anyopaque, lane: u32, view: *const hib.SessionState) anyerror!void {
            const self = of(ctx);
            try self.check(lane);
            const st = &self.be.state;
            const snap = try snapOfState(self.gpa, Geometry.of(st), view, null);
            defer snap.deinit(self.gpa);
            try snapshot.restore(st, lane, snap, self.be.hLastBytes(lane), self.be.logits(lane));
            self.be.slots[lane].last_argmax = snap.last_argmax;
            self.be.slots[lane].mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
            if (@hasField(@TypeOf(self.be.slots[0]), "held_count")) self.be.slots[lane].held_count = 0;
        }

        fn copyDevAsync(buf: cuda.DeviceBuffer, dst_off: usize, src_off: usize, n: usize, stream: cuda.abi.Stream) !void {
            if (n == 0) return;
            if (dst_off > buf.len or n > buf.len - dst_off) return error.Invalid;
            if (src_off > buf.len or n > buf.len - src_off) return error.Invalid;
            try buf.d.check(buf.d.api.cuMemcpyDtoDAsync_v2(buf.ptr + dst_off, buf.ptr + src_off, n, stream), "cuMemcpyDtoDAsync");
        }

        fn fork(ctx: *anyopaque, src: u32, dst: u32) anyerror!void {
            const self = of(ctx);
            if (src == dst) return;
            try self.check(src);
            try self.check(dst);
            const st = &self.be.state;
            const ss = st.streams[src];
            if (ss.kept != 0) return error.LaneNotSettled;
            const at = ss.pos;
            if (at > st.limits.max_ctx) return error.LaneShapeMismatch;

            const g = Geometry.of(st);
            const l = g.lens(at);
            const h: usize = g.local_gdp_heads;
            const dk: usize = g.qk_dim;
            const dv: usize = g.v_dim;
            const head_ch: usize = dk + @as(usize, g.householder) * (dk + dv);
            const s_one = h * dv * dk * 4;
            const c_one = h * (@as(usize, g.conv) - 1) * head_ch * 2;
            const kv_slot = @as(usize, st.limits.max_ctx) * kv_row;
            const ix_slot = @as(usize, st.limits.max_ctx) * ix_row;
            const used_kv = @as(usize, at) * kv_row;
            const used_ix = @as(usize, at) * ix_row;
            const mtp_rows: usize = l.mtp_rows;
            const src_sl: usize = src;
            const dst_sl: usize = dst;
            const st_handle: cuda.abi.Stream = if (@hasField(B, "stream")) self.be.stream.handle else null;

            for (st.gdp) |gd| {
                try copyDevAsync(gd.S, dst_sl * s_one, src_sl * s_one, s_one, st_handle);
                try copyDevAsync(gd.conv, dst_sl * c_one, src_sl * c_one, c_one, st_handle);
            }
            if (at > 0) {
                for (st.dsa) |da| {
                    try copyDevAsync(da.kv, dst_sl * kv_slot, src_sl * kv_slot, used_kv, st_handle);
                    try copyDevAsync(da.ix, dst_sl * ix_slot, src_sl * ix_slot, used_ix, st_handle);
                }
            }
            if (st.mtp_dsa) |md| if (mtp_rows > 0) {
                try copyDevAsync(md.kv, dst_sl * kv_slot, src_sl * kv_slot, mtp_rows * kv_row, st_handle);
                try copyDevAsync(md.ix, dst_sl * ix_slot, src_sl * ix_slot, mtp_rows * ix_row, st_handle);
            };
            try st.d.check(st.d.api.cuStreamSynchronize(st_handle), "cuStreamSynchronize");

            @memcpy(self.be.hLastBytes(dst), self.be.hLastBytes(src));
            @memcpy(self.be.logits(dst), self.be.logits(src));
            st.streams[dst] = .{ .pos = at, .kept = 0 };
            self.be.slots[dst].last_argmax = self.be.slots[src].last_argmax;
            self.be.slots[dst].mtp_pos = if (at > 0) at - 1 else 0;
            if (@hasField(@TypeOf(self.be.slots[0]), "held_count")) self.be.slots[dst].held_count = 0;
        }

        fn contract(ctx: *anyopaque) [32]u8 {
            return Geometry.of(&of(ctx).be.state).contract();
        }
    };
}
