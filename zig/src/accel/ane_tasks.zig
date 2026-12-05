//! H14 task-stream internals from omarchy-ane libane/ane_m2.c (MIT): task walk, BAR-ref roles, union/scratch merge.

const std = @import("std");
const format = @import("ane_format.zig");

const Error = format.Error;
const IoKind = format.IoKind;
const IoBind = format.IoBind;
const Ref = format.Ref;
const le16 = format.le16;
const le32 = format.le32;
const frame_bytes = format.frame_bytes;
const max_tasks = format.max_tasks;
const max_binds = format.max_binds;
const scratch_bufid = format.scratch_bufid;

pub const Task = struct {
    off: u64,
    words: u32,
};

/// H14 task-stream walk (ane_m2.c split_h14_tasks): word count in u16@+2 bits 10:0, 16-byte frames, zero filler.
pub fn splitH14Tasks(stream: []const u8, tasks: []Task) Error!usize {
    var n: usize = 0;
    var off: u64 = 0;
    const bytes = stream.len;
    while (off < bytes) {
        if (bytes - off < 4) {
            for (stream[@intCast(off)..]) |b| {
                if (b != 0) return Error.BadLayout; // nonzero trailing bytes
            }
            break;
        }
        const words = le16(stream, @intCast(off + 2)) & 0x7ff;
        if (words == 0) {
            off += frame_bytes;
            if (off > bytes) off = bytes;
            continue;
        }
        if (words < 8) return Error.BadLayout; // shorter than the 8-word header
        const task_bytes: u64 = @as(u64, words) * 4;
        if (task_bytes > bytes - off) return Error.BadLayout;
        var end = (off + task_bytes + 15) & ~@as(u64, 15);
        if (end > bytes) end = bytes;
        var i: u64 = off + task_bytes;
        while (i < end) : (i += 1) {
            if (stream[@intCast(i)] != 0) return Error.BadLayout; // dirty gap
        }
        if (n == max_tasks) return Error.BadLayout;
        tasks[n] = .{ .off = off, .words = words };
        n += 1;
        off = end;
    }
    return n;
}

const bar_slots = 0x40;

const SlotStat = struct {
    max_offset: u32 = 0,
    chunk: u32 = 0,
    off_a: u32 = 0,
    off_b: u32 = 0,
    off_n: u8 = 0,
};

fn noteOffset(stat: *SlotStat, p0: u32) void {
    if (stat.off_n == 0) {
        stat.off_a = p0;
        stat.off_n = 1;
    } else {
        const prev = if (stat.off_n == 1) stat.off_a else stat.off_b;
        const diff = if (p0 > prev) p0 - prev else prev - p0;
        if (stat.off_n == 1) {
            stat.chunk = diff;
        } else if (diff < stat.chunk) {
            stat.chunk = diff;
        }
        stat.off_b = p0;
        stat.off_n = 2;
    }
    if (p0 > stat.max_offset) stat.max_offset = p0;
}

const TD_KDMA_LO: u32 = 0x1900;
const TD_KDMA_HI: u32 = 0x1a40;
const TD_DST: u32 = 0x1508;
const TD_SRC_A: u32 = 0x1110;
const TD_SRC_B: u32 = 0x1128;

/// Record count from a dense record header.
fn recCount(h: u32) u32 {
    return if (h & 0x80000000 != 0)
        1 + @popCount((h >> 15) & 0xffff)
    else
        ((h >> 15) & 0x3f) + 1;
}

/// Smallest bound channel whose alloc >= reach, preferring exact fit; ties go to the lower channel id.
fn pickSmallestFit(io: []const IoBind, kind: IoKind, reach: u64) ?u32 {
    var best: u32 = std.math.maxInt(u32);
    var best_size: u64 = std.math.maxInt(u64);
    for (io) |e| {
        if (e.kind != kind) continue;
        if (e.size < reach) continue;
        if (e.size < best_size or (e.size == best_size and e.buffer_id < best)) {
            best = e.buffer_id;
            best_size = e.size;
        }
    }
    return if (best == std.math.maxInt(u32)) null else best;
}

/// Extents-fit BAR-ref role rule (ane_m2.c bar_ref_tag_extents).
fn barRefTagExtents(
    addr: u32,
    slot: u32,
    dst_stat: *const SlotStat,
    src_stat: *const SlotStat,
    max_in_alloc: u32,
    is_matmul: bool,
    io: []const IoBind,
) Error!u32 {
    if (addr >= TD_KDMA_LO and addr < TD_KDMA_HI) return 2;
    if (addr == TD_DST) {
        if (dst_stat.chunk == 0) {
            // Single-ref dst slot: smallest output channel with alloc > 0.
            return pickSmallestFit(io, .output, 1) orelse Error.BadLayout;
        }
        const reach: u64 = @as(u64, dst_stat.max_offset) + dst_stat.chunk;
        if (pickSmallestFit(io, .output, reach)) |t| return t;
        // Multi-ref dst over-count; retry with reach = max_offset only.
        if (pickSmallestFit(io, .output, dst_stat.max_offset)) |t| return t;
        return scratch_bufid; // merge at the cross-task union
    }
    if (addr == TD_SRC_A or addr == TD_SRC_B) {
        if (slot <= 1) return 2; // kernel-base convention
        if (is_matmul) return slot; // H14 channel-intrinsic matmul binding
        // Elementwise src slots 2/3: smallest input channel covering offset+chunk; chunk 0 = whole-surface read.
        var reach: u64 = @as(u64, src_stat.max_offset) + src_stat.chunk;
        if (src_stat.chunk == 0) reach += max_in_alloc;
        if (pickSmallestFit(io, .input, reach)) |t| return t;
        return scratch_bufid; // cross-task scratch surface
    }
    return Error.BadLayout; // register role not identified
}

/// Legacy slot-based rule (ane_m2.c bar_ref_tag_legacy); kept so the stage 1-4 fixtures stay byte-identical.
fn barRefTagLegacy(addr: u32, slot: u32) Error!u32 {
    if (addr >= TD_KDMA_LO and addr < TD_KDMA_HI) return 2;
    if (addr == TD_DST) return 4;
    if (addr == TD_SRC_A or addr == TD_SRC_B) {
        if (slot <= 1) return 2;
        if (slot <= 3) return Error.BadLayout;
        return if (addr == TD_SRC_A) 5 else 6;
    }
    return Error.BadLayout;
}

/// Internal ref keeping the patched register address for scratch eligibility (not part of the emitted bytes).
const TaskRef = struct {
    slot: u32,
    tag: u32,
    addr: u32,
};

/// Collect a task's BAR refs (deduped within the task), extents rule.
fn refsOfTask(
    tp: []const u8,
    words: u32,
    out: []TaskRef,
    dst_stats: *const [bar_slots]SlotStat,
    src_stats: *const [bar_slots]SlotStat,
    rank_blend: *const [bar_slots]u32,
    blend_mode: bool,
    is_matmul: bool,
    io: []const IoBind,
    max_in_alloc: u32,
) Error!usize {
    var n: usize = 0;
    var idx: u32 = if ((le32(tp, 28) & 3) == 3) 9 else 8;
    while (idx < words) {
        const h = le32(tp, idx * 4);
        const rc = recCount(h);
        if (idx + 1 + rc > words) return Error.BadLayout;
        if (h & 0x80000000 == 0 and h & 0x20000000 != 0) {
            if (h & 0x10000000 != 0) return Error.BadLayout; // undecided bit 28
            const slot = (h >> 23) & 0x3f;
            const addr = (h & 0x7fff) * 4;
            const is_src = addr == TD_SRC_A or addr == TD_SRC_B;
            // Blend-pipeline pure input slots take the blend rank; unmapped blend src slots are scratch.
            const tag: u32 = if (blend_mode and is_src and slot > 1) (if (rank_blend[slot] != std.math.maxInt(u32))
                rank_blend[slot]
            else
                scratch_bufid) else if (is_matmul or blend_mode or (is_src and (slot == 2 or slot == 3))) (try barRefTagExtents(addr, slot, &dst_stats[slot], &src_stats[slot], max_in_alloc, is_matmul, io)) else (try barRefTagLegacy(addr, slot));
            var found = false;
            for (out[0..n]) |r| {
                if (r.slot == slot) {
                    found = true; // first tag wins; dedupe
                    break;
                }
            }
            if (!found) {
                if (n == out.len) return Error.BadLayout;
                out[n] = .{ .slot = slot, .tag = tag, .addr = addr };
                n += 1;
            }
        }
        idx += 1 + rc;
    }
    return n;
}

fn scratchEligible(addr: u32) bool {
    return addr == TD_DST or (addr >= TD_KDMA_LO and addr < TD_KDMA_HI) or
        addr == TD_SRC_A or addr == TD_SRC_B;
}

pub const DerivedRefs = struct {
    refs: []Ref,
    scratch_used: bool,
};

/// Union {slot, tag} set across all tasks (ane_m2.c derive_refs, extents rule + scratch merge). Single-record model.
pub fn deriveRefs(
    gpa: std.mem.Allocator,
    stream: []const u8,
    tasks: []const Task,
    io: []const IoBind,
) Error!DerivedRefs {
    var union_tag: [bar_slots]u32 = @splat(std.math.maxInt(u32));
    var union_addr_any: [bar_slots]u32 = @splat(0);
    var union_slots: [bar_slots]u32 = undefined;
    var union_count: usize = 0;
    var dst_stats: [bar_slots]SlotStat = @splat(.{});
    var src_stats: [bar_slots]SlotStat = @splat(.{});
    var slot_has_dst: [bar_slots]bool = @splat(false);
    var rank_src_a: [bar_slots]u32 = @splat(std.math.maxInt(u32));
    var rank_src_b: [bar_slots]u32 = @splat(std.math.maxInt(u32));
    var rank_blend: [bar_slots]u32 = @splat(std.math.maxInt(u32));
    var src_a_slots: [bar_slots]u32 = undefined;
    var src_b_slots: [bar_slots]u32 = undefined;
    var src_a_count: usize = 0;
    var src_b_count: usize = 0;
    var max_in_alloc: u32 = 0;
    for (io) |e| {
        if (e.kind == .input and e.size <= std.math.maxInt(u32) and e.size > max_in_alloc) {
            max_in_alloc = @intCast(e.size);
        }
    }
    // Pass 1: per-(slot, register-class) offsets and src slot collection.
    for (tasks) |t| {
        const tp = stream[@intCast(t.off)..];
        var idx: u32 = if ((le32(tp, 28) & 3) == 3) 9 else 8;
        while (idx < t.words) {
            const h = le32(tp, idx * 4);
            const rc = recCount(h);
            if (idx + 1 + rc > t.words) return Error.BadLayout;
            if (h & 0x80000000 == 0 and h & 0x20000000 != 0) {
                if (h & 0x10000000 != 0) return Error.BadLayout;
                const slot = (h >> 23) & 0x3f;
                const addr = (h & 0x7fff) * 4;
                const p0 = le32(tp, (idx + 1) * 4);
                if (addr == TD_DST) {
                    slot_has_dst[slot] = true;
                    noteOffset(&dst_stats[slot], p0);
                } else if (addr == TD_SRC_A or addr == TD_SRC_B) {
                    noteOffset(&src_stats[slot], p0);
                    if (addr == TD_SRC_A and rank_src_a[slot] == std.math.maxInt(u32)) {
                        rank_src_a[slot] = 0; // seen; dedupe later refs
                        if (slot > 1 and !slot_has_dst[slot]) {
                            if (src_a_count == bar_slots) return Error.BadLayout;
                            src_a_slots[src_a_count] = slot;
                            src_a_count += 1;
                        }
                    }
                    if (addr == TD_SRC_B and rank_src_b[slot] == std.math.maxInt(u32)) {
                        if (slot > 1 and !slot_has_dst[slot]) {
                            if (src_b_count == bar_slots) return Error.BadLayout;
                            src_b_slots[src_b_count] = slot;
                            src_b_count += 1;
                        }
                    }
                }
            }
            idx += 1 + rc;
        }
    }
    std.mem.sort(u32, src_a_slots[0..src_a_count], {}, std.sort.asc(u32));
    std.mem.sort(u32, src_b_slots[0..src_b_count], {}, std.sort.asc(u32));
    for (src_a_slots[0..src_a_count], 0..) |s, r| rank_src_a[s] = @intCast(r);
    for (src_b_slots[0..src_b_count], 0..) |s, r| rank_src_b[s] = @intCast(r);
    // Blend-pipeline detection (srcB slots below srcA slots): srcB descending take ch5+, srcA ascending continue.
    var blend_mode = false;
    {
        var src_b_lo: u32 = std.math.maxInt(u32);
        var src_a_hi: u32 = 0;
        for (src_b_slots[0..src_b_count]) |s| {
            if (s > 1 and s < src_b_lo) src_b_lo = s;
        }
        for (src_a_slots[0..src_a_count]) |s| {
            if (s > src_a_hi) src_a_hi = s;
        }
        if (src_b_lo != std.math.maxInt(u32) and src_a_hi != 0 and src_b_lo < src_a_hi) {
            blend_mode = true;
            var rank: u32 = 0;
            var i: usize = src_b_count;
            while (i > 0) {
                i -= 1;
                if (src_b_slots[i] > 1) {
                    rank_blend[src_b_slots[i]] = 5 + rank;
                    rank += 1;
                }
            }
            for (src_a_slots[0..src_a_count]) |s| {
                rank_blend[s] = 5 + rank;
                rank += 1;
            }
        }
    }
    const is_matmul = src_a_count >= 2;
    // Pass 2: per-task refs unioned across tasks; scratch-eligible conflicts merge to scratch_bufid, else refuse.
    var task_refs: [max_binds]TaskRef = undefined;
    var scratch_used = false;
    for (tasks) |t| {
        const tp = stream[@intCast(t.off)..];
        const n = try refsOfTask(tp, t.words, &task_refs, &dst_stats, &src_stats, &rank_blend, blend_mode, is_matmul, io, max_in_alloc);
        for (task_refs[0..n]) |r| {
            const s = r.slot;
            if (union_tag[s] == std.math.maxInt(u32)) {
                union_tag[s] = r.tag;
                union_addr_any[s] = r.addr;
                union_slots[union_count] = s;
                union_count += 1;
                continue;
            }
            if (union_tag[s] == r.tag) continue;
            if (!scratchEligible(union_addr_any[s]) or !scratchEligible(r.addr)) {
                return Error.BadLayout; // non-mergeable mix
            }
            union_tag[s] = scratch_bufid;
            scratch_used = true;
        }
    }
    if (union_count == 0) return Error.BadLayout; // no BAR-ref record
    // Stable ascending-slot order (the proven add emission order).
    var refs = try gpa.alloc(Ref, union_count);
    for (union_slots[0..union_count], 0..) |s, i| {
        refs[i] = .{ .slot = s, .tag = union_tag[s] };
    }
    std.mem.sort(Ref, refs, {}, struct {
        fn lt(_: void, a: Ref, b: Ref) bool {
            return a.slot < b.slot;
        }
    }.lt);
    // Every ref must name the kernel section, the scratch buffer, or a bound channel; tag 3 is never legal.
    for (refs) |r| {
        var known = r.tag == 2 or r.tag == scratch_bufid;
        if (!known) {
            for (io) |e| {
                if (e.buffer_id == r.tag) {
                    known = true;
                    break;
                }
            }
        }
        if (!known) return Error.BadLayout;
    }
    return .{ .refs = refs, .scratch_used = scratch_used };
}

// scratch_size_bytes: scratch BO = max payload0 + output_size at the merged slot, 16 KiB aligned.
pub fn scratchSizeBytes(stream: []const u8, tasks: []const Task, slot: u32, output_size: u64) u64 {
    var max_payload: u64 = 0;
    for (tasks) |t| {
        const tp = stream[@intCast(t.off)..];
        var idx: u32 = if ((le32(tp, 28) & 3) == 3) 9 else 8;
        while (idx < t.words) {
            const h = le32(tp, idx * 4);
            const rc = recCount(h);
            if (idx + 1 + rc > t.words) break;
            if (h & 0x80000000 == 0 and h & 0x20000000 != 0) {
                if ((h >> 23) & 0x3f == slot and rc >= 1) {
                    const p0 = le32(tp, (idx + 1) * 4);
                    if (p0 > max_payload) max_payload = p0;
                }
            }
            idx += 1 + rc;
        }
    }
    const extent = (max_payload + output_size + 0x3fff) & ~@as(u64, 0x3fff);
    return extent;
}

// tdprop block walk (fw135 0x486a0): stride 0x30 if w0&4 else 0x10; block = ((u16@blk+2 & 0x7ff) << 2 + 0xf) & 0x3ff0.
pub fn tdpropBlockCount(desc: []const u8) Error!u32 {
    if (desc.len < 4) return Error.Truncated;
    const w0 = le32(desc, 0);
    const stride: u64 = if (w0 & 4 != 0) 0x30 else 0x10;
    var cur: u64 = stride;
    var walked: u32 = 0;
    var last: u64 = 0;
    while (cur < desc.len) {
        if (desc.len - cur < 4) return Error.Truncated;
        const blk = le16(desc, @intCast(cur + 2)) & 0x7ff;
        last = cur;
        if (blk == 0) return Error.BadLayout;
        cur += ((@as(u64, blk) << 2) + 0xf) & 0x3ff0;
        walked += 1;
    }
    if (w0 & 1 != 0 and desc.len > stride) {
        if (desc.len - last < 0x1c) return Error.Truncated;
        if (le32(desc, @intCast(last + 0x18)) != 0) return Error.BadLayout;
    }
    return walked;
}
