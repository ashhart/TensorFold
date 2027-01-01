//! Bit-exact Level Zero recorded command-list replay for 1..16-row single-card Flash Next passes on stock BF16 KV.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const Format = @import("xpu_shape.zig").Format;

pub const max_tp: usize = 4;
pub const index_ratio: usize = 4;
pub const index_top: usize = 512;
pub const attn_dense_keys: usize = index_top * index_ratio + index_ratio - 1;
pub const max_verify_rows: usize = 16;
pub const max_attn_slices: u32 = 65;

pub const buckets: usize = 6;
pub const bucket_end = [buckets]usize{ attn_dense_keys, 8192, 32768, 65536, 131072, 262144 };

pub fn kvBucket(pos_end: usize) ?u8 {
    for (bucket_end, 0..) |end, i| if (pos_end <= end) return @intCast(i);
    return null;
}

pub fn bucketBlocks(bucket: u8) usize {
    return if (bucket == 0) 0 else bucket_end[bucket] / index_ratio;
}

pub fn poolGroups(rows: usize) u32 {
    return @intCast((rows + index_ratio - 1) / index_ratio + 1);
}

pub fn scoreColumns(bucket: u8, nb_max: usize) u32 {
    return @intCast((@min(bucketBlocks(bucket), nb_max) + 63) / 64);
}

pub const Conditions = struct {
    enabled: bool,
    format: Format,
    tp: usize,
    rows: usize,
    save_prompt_streams: bool,

    pub fn usable(c: Conditions) bool {
        return c.enabled and armed(true, c.tp, c.format) and c.rows >= 1 and c.rows <= max_verify_rows and !c.save_prompt_streams;
    }
};

pub const Key = struct {
    seq_ptr: usize,
    rows: u8,
    inplace: bool,
    logits_mode: u8,
    bucket: u8,
};

pub const Entry = struct {
    key: Key,
    lists: [max_tp]ze.H,
    last_used: u64,
};

/// LRU cache of closed in-order regular command lists; the caller destroys lists returned or dropped.
pub const GraphCache = struct {
    pub const capacity: usize = 64;

    entries: [capacity]Entry = undefined,
    len: usize = 0,
    clock: u64 = 0,

    pub fn get(self: *GraphCache, key: Key) ?[max_tp]ze.H {
        for (self.entries[0..self.len]) |*e| {
            if (std.meta.eql(e.key, key)) {
                self.clock += 1;
                e.last_used = self.clock;
                return e.lists;
            }
        }
        return null;
    }

    pub fn put(self: *GraphCache, key: Key, lists: [max_tp]ze.H) ?Entry {
        self.clock += 1;
        for (self.entries[0..self.len]) |*e| {
            if (std.meta.eql(e.key, key)) {
                const prev = e.*;
                e.* = .{ .key = key, .lists = lists, .last_used = self.clock };
                return prev;
            }
        }
        if (self.len < capacity) {
            self.entries[self.len] = .{ .key = key, .lists = lists, .last_used = self.clock };
            self.len += 1;
            return null;
        }
        var victim: usize = 0;
        for (self.entries[1..capacity], 1..) |e, i| {
            if (e.last_used < self.entries[victim].last_used) victim = i;
        }
        const evicted = self.entries[victim];
        self.entries[victim] = .{ .key = key, .lists = lists, .last_used = self.clock };
        return evicted;
    }

    pub fn invalidateSeq(self: *GraphCache, seq_ptr: usize, drop_cb: anytype) void {
        var i: usize = 0;
        while (i < self.len) {
            if (self.entries[i].key.seq_ptr == seq_ptr) {
                drop_cb.drop(self.entries[i].lists);
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
            } else {
                i += 1;
            }
        }
    }

    pub fn deinit(self: *GraphCache, drop_cb: anytype) void {
        for (self.entries[0..self.len]) |e| drop_cb.drop(e.lists);
        self.len = 0;
    }
};

pub const GraphKvKernels = struct {
    attn_prep: ze.H,
    qsa_pool: ze.H,
    qsa_scores: ze.H,
    qsa_select: ze.H,
};

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
    try d.g.indirect(k);
    return k;
}

/// Replay is opt-in and restricted to single-card stock MLX-Q4 kernels.
pub fn armed(want: bool, tp: usize, format: Format) bool {
    return want and tp == 1 and format == .mlx_q4;
}

pub fn initRunner(r: anytype) !void {
    if (!armed(true, r.tp, r.shp.model.format)) return;
    const d = &r.devs[0];
    const mk = try d.g.module(&kbin.flashnext_graphkv);
    const mc = try d.g.module(&kbin.flashnext_graphctrl);
    d.kf_graph = .{
        .attn_prep = try loadOne(d, mk, "fn_attn_prep_dpos", 256),
        .qsa_pool = try loadOne(d, mc, "fn_qsa_pool_dpos", 128),
        .qsa_scores = try loadOne(d, mc, "fn_qsa_scores_dpos", 256),
        .qsa_select = try loadOne(d, mc, "fn_qsa_select_dpos", 256),
    };
    d.reg_queue = try d.g.regularQueue(0, 0);
    r.acts[0].d_pos = try d.allocZero(64);
    const hp = try d.g.hostAlloc(64);
    r.host_pos = @as([*]i32, @ptrCast(@alignCast(hp)))[0..1];
    r.host_pos[0] = 0;
    r.gpus[0] = d.g;
    r.l0_graph = true;
}

pub fn dropLists(r: anytype, lists: [max_tp]ze.H) void {
    for (0..r.tp) |rk| if (lists[rk]) |l| {
        const d = &r.devs[rk];
        if (d.reg_queue != null) d.g.syncQueue(d.reg_queue) catch {};
        d.g.destroyList(l);
        r.gpus[rk] = d.g;
    };
}

pub fn Dropper(comptime R: type) type {
    return struct {
        r: *R,
        pub fn drop(self: @This(), lists: [max_tp]ze.H) void {
            dropLists(self.r, lists);
        }
    };
}

pub fn dropper(r: anytype) Dropper(@TypeOf(r.*)) {
    return .{ .r = r };
}

pub fn conditions(r: anytype, rows: usize, save_prompt_streams: bool) Conditions {
    return .{ .enabled = r.l0_graph, .format = r.shp.model.format, .tp = r.tp, .rows = rows, .save_prompt_streams = save_prompt_streams };
}

pub fn runPass(r: anytype, s: anytype, ids: []const u32, inplace: bool, logits_mode: anytype, pos0: usize) !bool {
    const rows = ids.len;
    const bucket = kvBucket(pos0 + rows) orelse return false;
    const key: Key = .{
        .seq_ptr = @intFromPtr(s),
        .rows = @intCast(rows),
        .inplace = inplace,
        .logits_mode = @backingInt(logits_mode),
        .bucket = bucket,
    };
    const lists = r.graphs.get(key) orelse recordGraph(r, s, ids, key, inplace, logits_mode, pos0) catch |err| {
        std.log.warn("L0 graph: recording {d}-row pass failed ({s}); using immediate lists", .{ rows, @errorName(err) });
        r.l0_graph = false;
        r.graphs.deinit(dropper(r));
        return false;
    };
    for (r.devs[0..r.tp]) |*d| if (d.imm_dirty) {
        try r.syncAll();
        break;
    };
    for (ids, 0..) |tok, i| r.host_ids[i] = @intCast(tok);
    r.host_pos[0] = @intCast(pos0);
    try r.ngram.rows(&s.history, ids, r.host_ple[0 .. rows * r.shp.model.hidden]);
    for (0..r.tp) |rk| try r.devs[rk].g.execList(r.devs[rk].reg_queue, lists[rk]);
    for (0..r.tp) |rk| try r.devs[rk].g.syncQueue(r.devs[rk].reg_queue);
    return true;
}

fn recordGraph(r: anytype, s: anytype, ids: []const u32, key: Key, inplace: bool, logits_mode: anytype, pos0: usize) ![max_tp]ze.H {
    var lists: [max_tp]ze.H = @splat(null);
    errdefer dropLists(r, lists);
    for (0..r.tp) |rk| {
        lists[rk] = try r.devs[rk].g.regularList(0);
        r.gpus[rk] = r.devs[rk].g;
    }
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        d.list = lists[rk];
        r.lists[rk] = lists[rk];
        d.graph_dpos = r.acts[rk].d_pos.?;
        d.graph_bucket = key.bucket;
    }
    defer {
        for (0..r.tp) |rk| {
            const d = &r.devs[rk];
            d.list = d.imm_list;
            r.lists[rk] = d.imm_list;
            d.graph_dpos = null;
            d.graph_bucket = 0;
        }
    }
    try r.passBody(s, ids, inplace, logits_mode, null, pos0, true);
    for (0..r.tp) |rk| try r.devs[rk].g.closeList(lists[rk]);
    if (r.graphs.put(key, lists)) |old| dropLists(r, old.lists);
    return lists;
}

/// Recorded BF16 attention sub-block: identical math to immediate attnRank with device-read pos0 and fixed grids.
pub fn attnRank(r: anytype, rk: usize, lw: anytype, kc: *anyopaque, vc: *anyopaque, ikc: *anyopaque, pooled: *anyopaque, rows: usize, eps: f32) !bool {
    const d = &r.devs[rk];
    const dpos = d.graph_dpos orelse return false;
    const kg = d.kf_graph orelse return false;
    const a = &r.acts[rk];
    const shp = r.shp;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const r_i: i32 = @intCast(rows);
    const inv = r.weights[rk].inv_freq;
    const nb_max: i32 = @intCast(@max((r.max_len + index_ratio - 1) / index_ratio, 64));

    try d.launch(kg.attn_prep, .{ .x = @intCast(rows), .y = @intCast(shp.nq + shp.nkv + 5) }, .{
        a.proj, dpos, lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, inv, a.q, kc, vc, a.iq, ikc, eps, pw_i, nq_i, nkv_i,
    });
    try d.launch(kg.qsa_pool, .{ .x = poolGroups(rows) }, .{
        ikc, pooled, dpos, lw.ik_scale.?, inv, eps, r_i,
    });
    if (d.graph_bucket > 0) {
        try d.launch(kg.qsa_scores, .{ .x = @intCast((rows + 15) / 16), .y = scoreColumns(d.graph_bucket, @intCast(nb_max)) }, .{
            a.iq, pooled, dpos, a.qsa_sc, nb_max, r_i,
        });
    }
    try d.launch(kg.qsa_select, .{ .x = @intCast(rows) }, .{
        a.qsa_sc, dpos, a.qsa_ids, a.qsa_nkr, a.qsa_spr, nb_max,
    });
    const ns_i: i32 = @intCast(max_attn_slices);
    try d.launch(d.k.attn_sparse, .{ .x = max_attn_slices, .y = @intCast(shp.nq), .z = @intCast(rows) }, .{
        a.q, kc, vc, a.qsa_ids, a.qsa_nkr, a.qsa_spr, a.pm, a.pl, a.po, ns_i, nq_i, nkv_i,
    });
    try d.launch(d.k.attn_merge, .{ .x = @intCast(shp.nq), .y = @intCast(rows) }, .{
        a.pm, a.pl, a.po, a.qsa_nkr, a.ao, ns_i, nq_i,
    });
    try d.launch(d.k.attn_gate, .{ .x = @intCast(rows), .y = @intCast(shp.nq) }, .{
        a.ao, a.proj, a.agated, pw_i, nq_i,
    });
    return true;
}
