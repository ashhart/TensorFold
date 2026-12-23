//! Prompt-cache KV snapshot save/restore for Muse Glimmer 1.5 (hybrid target KV + optional DFlash-2 KV).
const std = @import("std");
const config = @import("config.zig");
const State = @import("state.zig").State;
const dflash2 = @import("dflash2.zig");

pub const Snap = struct {
    at: u32,
    slide_kept: u32,
    df_kept: u32,
    last_argmax: u32,
    kv_bytes: []u8,
    logits: []f32,

    pub fn charge(s: *const Snap) u64 {
        return s.kv_bytes.len + s.logits.len * @sizeOf(f32);
    }

    pub fn deinit(s: *const Snap, a: std.mem.Allocator) void {
        a.free(s.kv_bytes);
        a.free(s.logits);
        a.destroy(s);
    }
};

pub fn bound(c: *const config.Config, dr: ?*const dflash2.Drafter, at: u32) u64 {
    const kv_row: u64 = @as(u64, c.n_kv) * c.head_dim * 2;
    const slide_kept: u64 = @min(at, c.sliding_window);
    const full_b: u64 = @as(u64, c.full_count) * at * kv_row * 2;
    const slide_b: u64 = @as(u64, c.sliding_count) * slide_kept * kv_row * 2;
    var df_b: u64 = 0;
    if (dr) |d| {
        const df_row: u64 = @as(u64, d.c.n_kv) * d.c.head_dim * 2;
        const df_kept: u64 = @min(at, d.c.sliding_window);
        df_b = @as(u64, d.c.layers) * df_kept * df_row * 2;
    }
    return full_b + slide_b + df_b + @as(u64, c.vocab) * @sizeOf(f32);
}

pub fn save(a: std.mem.Allocator, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
    const c = st.c;
    const kv_row: usize = @as(usize, c.n_kv) * c.head_dim * 2;
    const slide_kept: u32 = @min(at, c.sliding_window);
    const df_kept: u32 = if (dr) |d| @min(at, d.c.sliding_window) else 0;
    var total_kv: usize = (@as(usize, c.full_count) * at + @as(usize, c.sliding_count) * slide_kept) * kv_row * 2;
    if (dr) |d| {
        const df_row: usize = @as(usize, d.c.n_kv) * d.c.head_dim * 2;
        total_kv += @as(usize, d.c.layers) * df_kept * df_row * 2;
    }

    const snap = try a.create(Snap);
    errdefer a.destroy(snap);
    const kv_bytes = try a.alloc(u8, total_kv);
    errdefer a.free(kv_bytes);
    const logits = try a.dupe(f32, last_logits);
    errdefer a.free(logits);

    var off: usize = 0;
    const full_slot_bytes: usize = @as(usize, st.limits.max_ctx) * kv_row;
    const full_copy: usize = @as(usize, at) * kv_row;
    for (0..c.full_count) |fi| {
        const sk = st.full_k[fi].slice(u8, st.allocated_slots * full_slot_bytes)[slot * full_slot_bytes ..][0..full_copy];
        const sv = st.full_v[fi].slice(u8, st.allocated_slots * full_slot_bytes)[slot * full_slot_bytes ..][0..full_copy];
        @memcpy(kv_bytes[off .. off + full_copy], sk);
        off += full_copy;
        @memcpy(kv_bytes[off .. off + full_copy], sv);
        off += full_copy;
    }

    const slide_slot_bytes: usize = @as(usize, st.limits.ring_size) * kv_row;
    const ring_mask: u32 = st.limits.ring_size - 1;
    const k_start: u32 = at - slide_kept;
    for (0..c.sliding_count) |si| {
        const sk_base = st.slide_k[si].slice(u8, st.allocated_slots * slide_slot_bytes)[slot * slide_slot_bytes ..];
        const sv_base = st.slide_v[si].slice(u8, st.allocated_slots * slide_slot_bytes)[slot * slide_slot_bytes ..];
        for (0..slide_kept) |j| {
            const cpos: usize = (k_start + @as(u32, @intCast(j))) & ring_mask;
            @memcpy(kv_bytes[off .. off + kv_row], sk_base[cpos * kv_row ..][0..kv_row]);
            off += kv_row;
        }
        for (0..slide_kept) |j| {
            const cpos: usize = (k_start + @as(u32, @intCast(j))) & ring_mask;
            @memcpy(kv_bytes[off .. off + kv_row], sv_base[cpos * kv_row ..][0..kv_row]);
            off += kv_row;
        }
    }

    if (dr) |d| {
        const df_row: usize = @as(usize, d.c.n_kv) * d.c.head_dim * 2;
        const df_slot_bytes: usize = @as(usize, d.ring_size) * df_row;
        const df_mask: u32 = d.ring_size - 1;
        const df_start: u32 = at - df_kept;
        for (0..d.c.layers) |li| {
            const sk_base = d.kc[li].slice(u8, d.allocated_slots * df_slot_bytes)[slot * df_slot_bytes ..];
            const sv_base = d.vc[li].slice(u8, d.allocated_slots * df_slot_bytes)[slot * df_slot_bytes ..];
            for (0..df_kept) |j| {
                const cpos: usize = (df_start + @as(u32, @intCast(j))) & df_mask;
                @memcpy(kv_bytes[off .. off + df_row], sk_base[cpos * df_row ..][0..df_row]);
                off += df_row;
            }
            for (0..df_kept) |j| {
                const cpos: usize = (df_start + @as(u32, @intCast(j))) & df_mask;
                @memcpy(kv_bytes[off .. off + df_row], sv_base[cpos * df_row ..][0..df_row]);
                off += df_row;
            }
        }
    }

    snap.* = .{
        .at = at,
        .slide_kept = slide_kept,
        .df_kept = df_kept,
        .last_argmax = last_argmax,
        .kv_bytes = kv_bytes,
        .logits = logits,
    };
    return snap;
}

pub fn restore(st: *State, dr: ?*dflash2.Drafter, slot: u32, snap: *const Snap, dst_logits: []f32) !void {
    if (snap.at > st.limits.max_ctx) return error.ContextFull;
    const c = st.c;
    const kv_row: usize = @as(usize, c.n_kv) * c.head_dim * 2;
    var off: usize = 0;

    const full_slot_bytes: usize = @as(usize, st.limits.max_ctx) * kv_row;
    const full_copy: usize = @as(usize, snap.at) * kv_row;
    for (0..c.full_count) |fi| {
        const dk = st.full_k[fi].slice(u8, st.allocated_slots * full_slot_bytes)[slot * full_slot_bytes ..][0..full_copy];
        const dv = st.full_v[fi].slice(u8, st.allocated_slots * full_slot_bytes)[slot * full_slot_bytes ..][0..full_copy];
        @memcpy(dk, snap.kv_bytes[off .. off + full_copy]);
        off += full_copy;
        @memcpy(dv, snap.kv_bytes[off .. off + full_copy]);
        off += full_copy;
    }

    const slide_slot_bytes: usize = @as(usize, st.limits.ring_size) * kv_row;
    const ring_mask: u32 = st.limits.ring_size - 1;
    const k_start: u32 = snap.at - snap.slide_kept;
    for (0..c.sliding_count) |si| {
        const dk_base = st.slide_k[si].slice(u8, st.allocated_slots * slide_slot_bytes)[slot * slide_slot_bytes ..];
        const dv_base = st.slide_v[si].slice(u8, st.allocated_slots * slide_slot_bytes)[slot * slide_slot_bytes ..];
        for (0..snap.slide_kept) |j| {
            const cpos: usize = (k_start + @as(u32, @intCast(j))) & ring_mask;
            @memcpy(dk_base[cpos * kv_row ..][0..kv_row], snap.kv_bytes[off .. off + kv_row]);
            off += kv_row;
        }
        for (0..snap.slide_kept) |j| {
            const cpos: usize = (k_start + @as(u32, @intCast(j))) & ring_mask;
            @memcpy(dv_base[cpos * kv_row ..][0..kv_row], snap.kv_bytes[off .. off + kv_row]);
            off += kv_row;
        }
    }

    if (dr) |d| {
        const df_row: usize = @as(usize, d.c.n_kv) * d.c.head_dim * 2;
        const df_slot_bytes: usize = @as(usize, d.ring_size) * df_row;
        const df_mask: u32 = d.ring_size - 1;
        const df_start: u32 = snap.at - snap.df_kept;
        for (0..d.c.layers) |li| {
            const dk_base = d.kc[li].slice(u8, d.allocated_slots * df_slot_bytes)[slot * df_slot_bytes ..];
            const dv_base = d.vc[li].slice(u8, d.allocated_slots * df_slot_bytes)[slot * df_slot_bytes ..];
            for (0..snap.df_kept) |j| {
                const cpos: usize = (df_start + @as(u32, @intCast(j))) & df_mask;
                @memcpy(dk_base[cpos * df_row ..][0..df_row], snap.kv_bytes[off .. off + df_row]);
                off += df_row;
            }
            for (0..snap.df_kept) |j| {
                const cpos: usize = (df_start + @as(u32, @intCast(j))) & df_mask;
                @memcpy(dv_base[cpos * df_row ..][0..df_row], snap.kv_bytes[off .. off + df_row]);
                off += df_row;
            }
        }
    }

    @memcpy(dst_logits, snap.logits);
    st.streams[slot].pos = snap.at;
}
