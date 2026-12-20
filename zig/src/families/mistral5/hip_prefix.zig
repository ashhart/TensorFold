//! Per-slot exact prefix cache for Mistral 5 HIP (live turn-end reuse + Host-RAM GDP prefill checkpoint).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ReuseKind = enum { none, prefill_snap, live_end };

pub const PrefixMatch = struct {
    kind: ReuseKind = .none,
    prefix_len: usize = 0,
};

pub const SlotPrefix = struct {
    prefill_tokens: []u32 = &.{},
    end_tokens: []u32 = &.{},
    prefill_gdp_snap: [2][]u8 = .{ &.{}, &.{} },
    prefill_mtp_norm: [2][]u8 = .{ &.{}, &.{} },
    prefill_mtp_valid: bool = false,
    end_mtp_valid: bool = false,

    pub fn deinit(self: *SlotPrefix, a: Allocator) void {
        if (self.prefill_tokens.len > 0) a.free(self.prefill_tokens);
        if (self.end_tokens.len > 0) a.free(self.end_tokens);
        for (0..2) |ri| {
            if (self.prefill_gdp_snap[ri].len > 0) a.free(self.prefill_gdp_snap[ri]);
            if (self.prefill_mtp_norm[ri].len > 0) a.free(self.prefill_mtp_norm[ri]);
        }
        self.* = .{};
    }

    pub fn invalidate(self: *SlotPrefix, a: Allocator) void {
        if (self.prefill_tokens.len > 0) { a.free(self.prefill_tokens); self.prefill_tokens = &.{}; }
        if (self.end_tokens.len > 0) { a.free(self.end_tokens); self.end_tokens = &.{}; }
        self.prefill_mtp_valid = false;
        self.end_mtp_valid = false;
    }

    pub fn matchTokens(self: *const SlotPrefix, in_ids: []const u32) PrefixMatch {
        const min_prefix: usize = 16;
        if (self.end_tokens.len >= min_prefix and in_ids.len > self.end_tokens.len and
            std.mem.eql(u32, in_ids[0..self.end_tokens.len], self.end_tokens))
        {
            return .{ .kind = .live_end, .prefix_len = self.end_tokens.len };
        }
        if (self.prefill_tokens.len >= min_prefix and in_ids.len > self.prefill_tokens.len and
            self.prefill_gdp_snap[0].len > 0 and
            std.mem.eql(u32, in_ids[0..self.prefill_tokens.len], self.prefill_tokens))
        {
            return .{ .kind = .prefill_snap, .prefix_len = self.prefill_tokens.len };
        }
        return .{};
    }
};

pub const PrefixPool = struct {
    a: Allocator,
    slots: []SlotPrefix,

    pub fn init(a: Allocator, num_slots: usize) !PrefixPool {
        const s = try a.alloc(SlotPrefix, num_slots);
        @memset(s, .{});
        return .{ .a = a, .slots = s };
    }

    pub fn deinit(self: *PrefixPool) void {
        for (self.slots) |*s| s.deinit(self.a);
        self.a.free(self.slots);
    }

    pub fn invalidate(self: *PrefixPool, slot: usize) void {
        if (slot < self.slots.len) self.slots[slot].invalidate(self.a);
    }

    pub fn matchSlot(self: *const PrefixPool, slot: usize, in_ids: []const u32) PrefixMatch {
        if (slot >= self.slots.len) return .{};
        return self.slots[slot].matchTokens(in_ids);
    }

    fn gdpSnapBytes(eng: anytype, rk: anytype) usize {
        const nl = rk.slots[0].gdp_states.len;
        const h = rk.dims.gdp_heads;
        const qk = eng.cfg.gdp.qk_head_dim;
        const vd = eng.cfg.gdp.v_head_dim;
        const hh = eng.cfg.gdp.num_householder;
        const per = h * qk * vd * 4 + h * qk * 3 * 2 + h * qk * hh * 3 * 2 + h * vd * hh * 3 * 2;
        return nl * per;
    }

    /// Snapshots GPU GDP recurrent state + `mtp_last_norm` at end of prefill into Host RAM (~13.5 MiB/rank).
    pub fn savePrefillSnap(self: *PrefixPool, eng: anytype, slot: usize, in_ids: []const u32, mtp_valid: bool) !void {
        if (slot >= self.slots.len or in_ids.len < 16) return;
        const sp = &self.slots[slot];
        const norm_b: usize = eng.cfg.dim * 2;
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            const need = gdpSnapBytes(eng, rk);
            if (sp.prefill_gdp_snap[ri].len != need) {
                if (sp.prefill_gdp_snap[ri].len > 0) self.a.free(sp.prefill_gdp_snap[ri]);
                sp.prefill_gdp_snap[ri] = try self.a.alloc(u8, need);
            }
            if (sp.prefill_mtp_norm[ri].len != norm_b) {
                if (sp.prefill_mtp_norm[ri].len > 0) self.a.free(sp.prefill_mtp_norm[ri]);
                sp.prefill_mtp_norm[ri] = try self.a.alloc(u8, norm_b);
            }
            const h = rk.dims.gdp_heads;
            const s_b = h * eng.cfg.gdp.qk_head_dim * eng.cfg.gdp.v_head_dim * 4;
            const q_b = h * eng.cfg.gdp.qk_head_dim * 3 * 2;
            const k_b = q_b * eng.cfg.gdp.num_householder;
            const v_b = h * eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder * 3 * 2;
            var off: usize = 0;
            const cur_off = @as(u64, rk.slots[slot].gdp_cur_slot) * @as(u64, s_b);
            for (rk.slots[slot].gdp_states) |st| {
                try eng.hip.dtohAsync(sp.prefill_gdp_snap[ri][off .. off + s_b], st.s_mat + cur_off, rk.stream); off += s_b;
                try eng.hip.dtohAsync(sp.prefill_gdp_snap[ri][off .. off + q_b], st.q_conv, rk.stream); off += q_b;
                try eng.hip.dtohAsync(sp.prefill_gdp_snap[ri][off .. off + k_b], st.k_conv, rk.stream); off += k_b;
                try eng.hip.dtohAsync(sp.prefill_gdp_snap[ri][off .. off + v_b], st.v_conv, rk.stream); off += v_b;
            }
            if (rk.slots[slot].mtp_last_norm != 0) {
                try eng.hip.dtohAsync(sp.prefill_mtp_norm[ri], rk.slots[slot].mtp_last_norm, rk.stream);
            }
        }
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try eng.hip.syncStream(rk.stream);
        }
        const dup = try self.a.dupe(u32, in_ids);
        if (sp.prefill_tokens.len > 0) self.a.free(sp.prefill_tokens);
        sp.prefill_tokens = dup;
        sp.prefill_mtp_valid = mtp_valid;
        if (sp.end_tokens.len > 0) { self.a.free(sp.end_tokens); sp.end_tokens = &.{}; }
        sp.end_mtp_valid = false;
    }

    /// Restores GPU GDP recurrent state + `mtp_last_norm` from the saved prefill snapshot.
    pub fn restorePrefillSnap(self: *const PrefixPool, eng: anytype, slot: usize) !void {
        const sp = &self.slots[slot];
        for (eng.ranks, 0..) |*rk, ri| {
            try eng.hip.setDevice(rk.device_id);
            const h = rk.dims.gdp_heads;
            const s_b = h * eng.cfg.gdp.qk_head_dim * eng.cfg.gdp.v_head_dim * 4;
            const q_b = h * eng.cfg.gdp.qk_head_dim * 3 * 2;
            const k_b = q_b * eng.cfg.gdp.num_householder;
            const v_b = h * eng.cfg.gdp.v_head_dim * eng.cfg.gdp.num_householder * 3 * 2;
            var off: usize = 0;
            rk.slots[slot].gdp_cur_slot = 0;
            if (rk.d_gdp_cur_slot != 0) try eng.hip.zeroAsync(rk.d_gdp_cur_slot + slot * 4, 4, rk.stream);
            for (rk.slots[slot].gdp_states) |st| {
                try eng.hip.htodAsync(st.s_mat, sp.prefill_gdp_snap[ri][off .. off + s_b], rk.stream); off += s_b;
                try eng.hip.htodAsync(st.q_conv, sp.prefill_gdp_snap[ri][off .. off + q_b], rk.stream); off += q_b;
                try eng.hip.htodAsync(st.k_conv, sp.prefill_gdp_snap[ri][off .. off + k_b], rk.stream); off += k_b;
                try eng.hip.htodAsync(st.v_conv, sp.prefill_gdp_snap[ri][off .. off + v_b], rk.stream); off += v_b;
            }
            if (rk.slots[slot].mtp_last_norm != 0 and sp.prefill_mtp_norm[ri].len > 0) {
                try eng.hip.htodAsync(rk.slots[slot].mtp_last_norm, sp.prefill_mtp_norm[ri], rk.stream);
            }
        }
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try eng.hip.syncStream(rk.stream);
        }
    }

    pub fn saveEndTokens(self: *PrefixPool, slot: usize, fed_tokens: []const u32, mtp_valid: bool) !void {
        if (slot >= self.slots.len or fed_tokens.len < 16) return;
        const sp = &self.slots[slot];
        const dup = try self.a.dupe(u32, fed_tokens);
        if (sp.end_tokens.len > 0) self.a.free(sp.end_tokens);
        sp.end_tokens = dup;
        sp.end_mtp_valid = mtp_valid;
    }
};

test "hip_prefix: SlotPrefix prefers live_end match, falls back to prefill_snap, rejects cold nonce" {
    const a = std.testing.allocator;
    var sp: SlotPrefix = .{};
    defer sp.deinit(a);
    sp.prefill_tokens = try a.dupe(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 });
    sp.prefill_gdp_snap[0] = try a.alloc(u8, 8);
    sp.end_tokens = try a.dupe(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 });

    // Multi-turn with full assistant history hits live_end (18 tokens).
    const t2_full = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 99 };
    const m1 = sp.matchTokens(&t2_full);
    try std.testing.expectEqual(ReuseKind.live_end, m1.kind);
    try std.testing.expectEqual(@as(usize, 18), m1.prefix_len);

    // Multi-turn where client stripped [THINK] still hits prefill_snap (16 tokens).
    const t2_strip = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 42, 43 };
    const m2 = sp.matchTokens(&t2_strip);
    try std.testing.expectEqual(ReuseKind.prefill_snap, m2.kind);
    try std.testing.expectEqual(@as(usize, 16), m2.prefix_len);

    // Cold nonce at start misses completely.
    const cold = [_]u32{ 777, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    const m3 = sp.matchTokens(&cold);
    try std.testing.expectEqual(ReuseKind.none, m3.kind);
}
