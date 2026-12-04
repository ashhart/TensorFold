//! H14 (T6021 / M2) anec program-format parser, ported from libane
//! (omarchy-ane libane/ane_m2.c ane_m2_program_build + ane_m2_program_digest,
//! originally from the lab builder tools/h14_sections.py). Device-independent
//! and host-usable: parse() decodes a full anec into the six LOAD_PROGRAM
//! section payloads plus the io binds; digest() produces the driver's
//! PROG_LOAD dedup key (ane_t6021_rtclient_main.c: sha256 over each section's
//! {u64 id, u64 size, bytes}, sections in ascending id order).
//!
//! Proven-envelope rules (each labelled in ane_m2.c, hardware boot receipts
//! 3ab812a3 / 8f468602) are enforced verbatim: the builder refuses anything
//! outside the decoded cases rather than guess.

const std = @import("std");

pub const header_size: u64 = 0x1000;
pub const frame_bytes: u64 = 16;
pub const tile_unit_shift: u6 = 14; // H14 tile counts are 0x4000-byte units
pub const max_binds: usize = 64; // ANE_M2_MAX_BINDS (uapi ane_accel.h)
pub const max_tasks: usize = 128; // ANE_M2_MAX_CALLS
pub const scratch_bufid: u32 = 0x40; // above the channel-id range, not 2/3
pub const section_count = 6;

/// Firmware section ids for LOAD_PROGRAM, ascending (the digest order).
pub const section_ids = [section_count]u32{ 1, 2, 3, 4, 5, 7 };

pub const Error = error{
    /// File shorter than (or a record reaching past) the H14 layout.
    Truncated,
    /// Header version word is not the emitted 1 (the format's magic/version).
    BadMagic,
    /// A structural rule of the proven envelope refused the program.
    BadLayout,
    OutOfMemory,
};

pub const IoKind = enum { input, output, scratch };

/// One runtime buffer: an ANEC channel id == tile index, its direction and
/// its allocation size. Emission order: inputs in ascending channel order,
/// then the output, then the scratch entry when the merge fired.
pub const IoBind = struct {
    buffer_id: u32,
    kind: IoKind,
    size: u64,
};

/// One operation-section ref: {slot, tag} pair the firmware's BAR patch
/// table binds for the call.
pub const Ref = struct {
    slot: u32,
    tag: u32,
};

/// One LOAD_PROGRAM section payload.
pub const Section = struct {
    id: u32,
    bytes: []const u8,
};

pub const Model = struct {
    io: []IoBind,
    /// Index of the scratch entry inside io, or null when no merge fired.
    scratch_io_index: ?usize,
    calls: u32,
    /// The union ref set of call 0 (single-record emission, calls == 1).
    refs: []Ref,
    /// The six section payloads, index i == section id section_ids[i].
    sections: [section_count]Section,

    pub fn deinit(m: *Model, gpa: std.mem.Allocator) void {
        for (m.sections) |s| if (s.bytes.len != 0) gpa.free(s.bytes);
        gpa.free(m.io);
        gpa.free(m.refs);
        m.* = undefined;
    }
};

fn le16(d: []const u8, off: usize) u32 {
    return std.mem.readInt(u16, d[off..][0..2], .little);
}

fn le32(d: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, d[off..][0..4], .little);
}

fn le64(d: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, d[off..][0..8], .little);
}

fn putLe32(buf: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, buf[off..][0..4], v, .little);
}

fn putLe64(buf: []u8, off: usize, v: u64) void {
    std.mem.writeInt(u64, buf[off..][0..8], v, .little);
}

const Task = struct {
    off: u64,
    words: u32,
};

/// H14 task-stream walk (ane_m2.c split_h14_tasks). A u16 at offset+2
/// carries the task word count in bits 10:0; zero marks a 16-byte filler
/// frame; a task ends on the next 16-byte boundary and every filler byte
/// must be zero.
fn splitH14Tasks(stream: []const u8, tasks: []Task) Error!usize {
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

/// Smallest bound channel whose alloc >= reach, preferring exact fit;
/// ties go to the lower channel id.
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
        // Elementwise src slots 2/3 (conv chains): smallest input channel
        // covering offset+chunk; chunk 0 means a whole-surface read.
        var reach: u64 = @as(u64, src_stat.max_offset) + src_stat.chunk;
        if (src_stat.chunk == 0) reach += max_in_alloc;
        if (pickSmallestFit(io, .input, reach)) |t| return t;
        return scratch_bufid; // cross-task scratch surface
    }
    return Error.BadLayout; // register role not identified
}

/// Legacy slot-based rule (ane_m2.c bar_ref_tag_legacy), preserved so the
/// stage 1-4 fixtures stay byte-identical.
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

/// Internal ref with the patched register address kept for the
/// scratch-eligibility check (not part of the emitted bytes).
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
            // Blend-pipeline pure input slots take the blend rank; unmapped
            // blend src slots are the scratch surface.
            const tag: u32 = if (blend_mode and is_src and slot > 1) (
                if (rank_blend[slot] != std.math.maxInt(u32))
                    rank_blend[slot]
                else
                    scratch_bufid
            ) else if (is_matmul or blend_mode or (is_src and (slot == 2 or slot == 3))) (
                try barRefTagExtents(addr, slot, &dst_stats[slot], &src_stats[slot], max_in_alloc, is_matmul, io)
            ) else (
                try barRefTagLegacy(addr, slot)
            );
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

const DerivedRefs = struct {
    refs: []Ref,
    scratch_used: bool,
};

/// Derive the union {slot, tag} set across all tasks (ane_m2.c derive_refs,
/// extents rule with the scratch merge enabled). Single-record model.
fn deriveRefs(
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
    // Blend-pipeline detection: some srcB slot numbers below some srcA slot.
    // Rank: srcB slots DESCENDING take ch5, ch6, ...; srcA ascending continue.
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
    // Pass 2: per-task refs, unioned across tasks; scratch-eligible conflicts
    // merge to scratch_bufid, anything else refuses.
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
    // Every ref must name the kernel section, the scratch buffer, or a
    // bound channel; tag 3 (descriptor) is never legal.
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

// Scratch BO bytes from BAR-ref extents at the merged slot (ane_m2.c
// scratch_size_bytes): max payload0 + output_size, 16 KiB aligned.
fn scratchSizeBytes(stream: []const u8, tasks: []const Task, slot: u32, output_size: u64) u64 {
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

// tdprop block walk (fw135 0x486a0): stride 0x30 when bit2 of word0, else
// 0x10; block size ((u16@[blk+2] & 0x7ff) << 2 + 0xf) & 0x3ff0.
fn tdpropBlockCount(desc: []const u8) Error!u32 {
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

/// Parse the H14 anec (ane_m2_program_build, the auto-port path: extents
/// rule, scratch merge enabled, no env overrides). Returns a Model whose
/// sections/io/refs are owned by `gpa` (free with Model.deinit).
pub fn parse(gpa: std.mem.Allocator, anec: []const u8) Error!Model {
    if (anec.len < header_size) return Error.Truncated;
    const d = anec;
    const payload = le64(d, 0);
    const first_task = le32(d, 0x08);
    const task_count = le32(d, 0x0c);
    const tsk_size = le64(d, 0x10);
    const krn_size = le64(d, 0x18);
    const input_count = le32(d, 0x20);
    const version = le32(d, 0x24);

    if (payload != anec.len - header_size) return Error.BadLayout;
    if (version != 1) return Error.BadMagic;
    // Proven for input_count in {1,2}; the 3-input case is INFERRED from the
    // Parakeet select-8head island; >3 has no receipt.
    if (input_count < 1 or input_count > 3) return Error.BadLayout;
    if (krn_size > payload) return Error.BadLayout;
    const const_off = payload - krn_size;
    if (const_off & 0x3f != 0) return Error.BadLayout; // not 64-byte aligned
    if (tsk_size > const_off) return Error.BadLayout;

    // io table: output = channel 4, input k = channel 5+k; inputs ascending,
    // then the output.
    var io: std.ArrayList(IoBind) = .empty;
    errdefer io.deinit(gpa);
    for (0..input_count + 1) |k| {
        const is_input = k < input_count;
        const b: u32 = if (is_input) @intCast(5 + k) else 4;
        // The call checker rejects io ids equal to the section ids 2/3.
        if (b >= 0x20 or b == 2 or b == 3) return Error.BadLayout;
        const tiles = le32(d, 0x28 + @as(usize, b) * 4);
        if (tiles == 0 or tiles > (1 << 20)) return Error.BadLayout;
        try io.append(gpa, .{
            .buffer_id = b,
            .kind = if (is_input) .input else .output,
            .size = @as(u64, tiles) << tile_unit_shift,
        });
    }

    if (tsk_size < frame_bytes) return Error.BadLayout;
    const stream = d[@intCast(header_size)..@intCast(header_size + tsk_size)];
    for (stream[0..@intCast(frame_bytes)]) |b| {
        if (b != 0) return Error.BadLayout; // task frame not zero
    }
    var tasks: [max_tasks]Task = undefined;
    const ntasks = try splitH14Tasks(stream, &tasks);
    if (ntasks == 0) return Error.BadLayout;
    if (ntasks != task_count) return Error.BadLayout;
    if (first_task != tasks[0].words * 4) return Error.BadLayout;

    const derived = try deriveRefs(gpa, stream, tasks[0..ntasks], io.items);
    errdefer gpa.free(derived.refs);
    var scratch_io_index: ?usize = null;
    // The scratch entry fires whenever any ref names scratch_bufid — via a
    // cross-task merge or a slot the extents rule resolved to scratch.
    var any_scratch = derived.scratch_used;
    for (derived.refs) |r| {
        if (r.tag == scratch_bufid) {
            any_scratch = true;
            break;
        }
    }
    if (any_scratch) scratch_io_index = io.items.len;

    if (scratch_io_index) |_| {
        // The merge fired: size the scratch BO from the BAR-ref extents at
        // the merged slot, floored by the header's declared tiles[3], plus
        // a guard page for kernel reads past end.
        var scratch_slot: u32 = undefined;
        var found = false;
        for (derived.refs) |r| {
            if (r.tag == scratch_bufid) {
                scratch_slot = r.slot;
                found = true;
                break;
            }
        }
        if (!found) return Error.BadLayout;
        var scratch_bytes = scratchSizeBytes(stream, tasks[0..ntasks], scratch_slot, io.items[input_count].size);
        const declared: u64 = @as(u64, le32(d, 0x28 + 3 * 4)) << tile_unit_shift;
        if (declared > scratch_bytes) scratch_bytes = declared;
        scratch_bytes += 0x4000;
        if (scratch_io_index.? >= max_binds) return Error.BadLayout;
        try io.append(gpa, .{
            .buffer_id = scratch_bufid,
            .kind = .scratch,
            .size = scratch_bytes,
        });
    }

    // Generic section: 0x208-byte header + 0x30-byte entries.
    const gen_size = 0x208 + 0x30 * io.items.len;
    const gen = try gpa.alloc(u8, gen_size);
    errdefer gpa.free(gen);
    @memset(gen, 0);
    putLe32(gen, 0x00, 1); // magic (fw135 0x481fc)
    putLe32(gen, 0x04, 0x10); // version <= 0x10 (0x48208)
    putLe32(gen, 0x204, @intCast(io.items.len));
    for (io.items, 0..) |e, k| {
        const at = 0x208 + 0x30 * k;
        // Scratch resolves as an input-side buffer (validateCall only
        // checks id!=2/3 and id uniqueness).
        const type_field: u32 = switch (e.kind) {
            .scratch => 0,
            .input => 0,
            .output => 1,
        };
        const dir_field: u32 = if (e.kind == .output) 2 else 1;
        putLe32(gen, at + 0x00, 1); // flags: present
        putLe32(gen, at + 0x04, e.buffer_id);
        putLe32(gen, at + 0x08, type_field);
        putLe32(gen, at + 0x10, dir_field);
        putLe64(gen, at + 0x20, e.size);
        putLe32(gen, at + 0x28, 0xffff); // sentinel, mirrored from h14conv
    }

    // Kernel/constant section: the raw constant region.
    const kern = try gpa.alloc(u8, @intCast(krn_size));
    errdefer gpa.free(kern);
    @memcpy(kern, d[@intCast(header_size + const_off)..][0..@intCast(krn_size)]);

    // Descriptor section: the raw task stream.
    const desc = try gpa.alloc(u8, @intCast(tsk_size));
    errdefer gpa.free(desc);
    @memcpy(desc, stream);

    // Operation section: u32 tot + N 0x40c-byte records; type 0 kernel op
    // with tdCount 0 short-circuits the kernel-ref resolver (fw135 0x48904).
    const oper = try gpa.alloc(u8, @intCast(4 + 0x40c));
    errdefer gpa.free(oper);
    @memset(oper, 0);
    putLe32(oper, 0, 1); // calls
    putLe32(oper, 0x0c, @intCast(derived.refs.len)); // rec+0x08, rec at +4
    for (derived.refs, 0..) |r, j| {
        putLe32(oper, 0x10 + 8 * j, r.slot);
        putLe32(oper, 0x10 + 8 * j + 4, r.tag);
    }

    // Procedure section: mirrors the h14conv procedure.bin (load-proven);
    // record +4 = 3 is eCSneCmdProgramProcedureContentType_3.
    const proc = try gpa.alloc(u8, 0x38);
    errdefer gpa.free(proc);
    @memset(proc, 0);
    putLe32(proc, 0x00, 1);
    putLe64(proc, 0x08, 0x18);
    putLe64(proc, 0x10, 0x20);
    putLe32(proc, 0x18, 1);
    putLe32(proc, 0x1c, 3);
    putLe32(proc, 0x28, 1);
    putLe32(proc, 0x30, 0xffffffff);
    putLe32(proc, 0x34, 4);

    // tdprop: one segment covering the whole descriptor, blockNbr from the
    // firmware block walk (must match, fw135 0x48798).
    const blocks = try tdpropBlockCount(desc);
    if (blocks == 0) return Error.BadLayout;
    const tdp = try gpa.alloc(u8, 40);
    errdefer gpa.free(tdp);
    @memset(tdp, 0);
    putLe32(tdp, 0x00, 1);
    putLe32(tdp, 0x0c, blocks);
    putLe64(tdp, 0x20, tsk_size);

    return .{
        .io = try io.toOwnedSlice(gpa),
        .scratch_io_index = scratch_io_index,
        .calls = 1,
        .refs = derived.refs,
        .sections = .{
            .{ .id = section_ids[0], .bytes = gen }, // generic
            .{ .id = section_ids[1], .bytes = kern }, // kernel
            .{ .id = section_ids[2], .bytes = desc }, // descriptor
            .{ .id = section_ids[3], .bytes = oper }, // operation
            .{ .id = section_ids[4], .bytes = proc }, // procedure
            .{ .id = section_ids[5], .bytes = tdp }, // tdprop
        },
    };
}

/// The driver's PROG_LOAD dedup key (ane_t6021_rtclient_main.c): SHA-256 of
/// {u64 id, u64 size, bytes} per section, sections in ascending id order.
/// The caller may pass sections in any order; duplicates refuse.
pub fn digest(gpa: std.mem.Allocator, sections: []const Section) Error![32]u8 {
    if (sections.len == 0) return Error.BadLayout;
    const sorted = try gpa.dupe(Section, sections);
    defer gpa.free(sorted);
    std.mem.sort(Section, sorted, {}, struct {
        fn lt(_: void, a: Section, b: Section) bool {
            return a.id < b.id;
        }
    }.lt);
    for (sorted, 0..) |s, i| {
        if (s.bytes.len == 0) return Error.BadLayout;
        if (i > 0 and sorted[i - 1].id == s.id) return Error.BadLayout;
    }
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [16]u8 = undefined;
    for (sorted) |s| {
        std.mem.writeInt(u64, hdr[0..8], s.id, .little);
        std.mem.writeInt(u64, hdr[8..16], s.bytes.len, .little);
        h.update(&hdr);
        h.update(s.bytes);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

// ---- host tests ----

const add_fixture = @embedFile("fixtures/h14/add.anec");
const kt_fixture = @embedFile("fixtures/h14/island-a-kt.anec");
const select_fixture = @embedFile("fixtures/h14/island-b-select-runtime.anec");
const rms_fixture = @embedFile("fixtures/h14/rms-c2048-gamma.anec");

fn hex(comptime N: usize, bytes: [N]u8) [N * 2]u8 {
    var out: [N * 2]u8 = undefined;
    const digits = "0123456789abcdef";
    for (bytes, 0..) |b, i| {
        out[i * 2] = digits[b >> 4];
        out[i * 2 + 1] = digits[b & 0xf];
    }
    return out;
}

fn expectDigest(comptime want_hex: []const u8, d: [32]u8) !void {
    var want: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&want, want_hex) catch unreachable;
    try std.testing.expectEqualSlices(u8, &want, &d);
}

// Digest pinning: values produced by libane ane_m2_program_build +
// ane_m2_program_digest on the same fixture bytes (verified 2026-12-04,
// libane.a at omarchy-ane 91d051c).
test "digest matches libane on the add fixture" {
    const a = std.testing.allocator;
    var m = try parse(a, add_fixture);
    defer m.deinit(a);
    try expectDigest("e2f7743fca69b3298cd6a586f330f751a3646e0677625f255fc3b0d430657e12", try digest(a, &m.sections));
}

test "digest matches libane on island fixtures with scratch merge" {
    const a = std.testing.allocator;
    var kt = try parse(a, kt_fixture);
    defer kt.deinit(a);
    try expectDigest("4f43239cf320e330f6f821d52471b97fd57efddab355c5c7ce5ef948b0bba028", try digest(a, &kt.sections));
    var sel = try parse(a, select_fixture);
    defer sel.deinit(a);
    try expectDigest("ddceab76b8b96388a728fcbae53d37705067b568e6032591cee669f8e152efd0", try digest(a, &sel.sections));
    var rms = try parse(a, rms_fixture);
    defer rms.deinit(a);
    try expectDigest("6c7ce245c56826a557a2d8592a1da6669a1ce61da3441d8bce8d6a8ffbd49c95", try digest(a, &rms.sections));
}

test "round trip: add fixture io binds and section shapes" {
    const a = std.testing.allocator;
    var m = try parse(a, add_fixture);
    defer m.deinit(a);
    // inputs ascending (ch 5, 6), then the output (ch 4).
    try std.testing.expectEqual(@as(usize, 3), m.io.len);
    try std.testing.expectEqual(@as(u32, 5), m.io[0].buffer_id);
    try std.testing.expectEqual(IoKind.input, m.io[0].kind);
    try std.testing.expectEqual(@as(u32, 6), m.io[1].buffer_id);
    try std.testing.expectEqual(IoKind.input, m.io[1].kind);
    try std.testing.expectEqual(@as(u32, 4), m.io[2].buffer_id);
    try std.testing.expectEqual(IoKind.output, m.io[2].kind);
    try std.testing.expectEqual(@as(u64, 0x8000), m.io[0].size); // 2 tiles << 14
    try std.testing.expect(m.scratch_io_index == null);
    try std.testing.expectEqual(@as(u32, 1), m.calls);
    // refs {slot 4 -> tag 5}{5 -> 4}{6 -> 6}, the proven add set.
    try std.testing.expectEqual(@as(usize, 3), m.refs.len);
    try std.testing.expectEqual(@as(u32, 4), m.refs[0].slot);
    try std.testing.expectEqual(@as(u32, 5), m.refs[0].tag);
    try std.testing.expectEqual(@as(u32, 5), m.refs[1].slot);
    try std.testing.expectEqual(@as(u32, 4), m.refs[1].tag);
    try std.testing.expectEqual(@as(u32, 6), m.refs[2].slot);
    try std.testing.expectEqual(@as(u32, 6), m.refs[2].tag);
    // Section ids ascending and payload shapes match the libane build
    // (order: generic, kernel, descriptor, operation, procedure, tdprop).
    for (m.sections, 0..) |s, i| try std.testing.expectEqual(section_ids[i], s.id);
    const want_sizes = [_]usize{ 664, 16384, 260, 1040, 56, 40 };
    for (m.sections, want_sizes) |s, want| try std.testing.expectEqual(want, s.bytes.len);
    // Generic-section magic + entry count, operation-record ref count.
    try std.testing.expectEqual(@as(u32, 1), le32(m.sections[0].bytes, 0));
    try std.testing.expectEqual(@as(u32, 3), le32(m.sections[0].bytes, 0x204));
    try std.testing.expectEqual(@as(u32, 1), le32(m.sections[3].bytes, 0));
    try std.testing.expectEqual(@as(u32, 3), le32(m.sections[3].bytes, 0x0c));
}

test "round trip: island select-runtime scratch merge shape" {
    const a = std.testing.allocator;
    var m = try parse(a, select_fixture);
    defer m.deinit(a);
    try std.testing.expectEqual(@as(usize, 5), m.io.len);
    try std.testing.expectEqual(@as(usize, 4), m.scratch_io_index.?);
    const s = m.io[4];
    try std.testing.expectEqual(scratch_bufid, s.buffer_id);
    try std.testing.expectEqual(IoKind.scratch, s.kind);
    try std.testing.expectEqual(@as(u64, 6897664), s.size);
    // Ascending inputs 5, 6, 7 then output 4.
    try std.testing.expectEqual(@as(u32, 7), m.io[2].buffer_id);
    try std.testing.expectEqual(IoKind.output, m.io[3].kind);
    // The scratch-merged slot 3 ref and the blend-rank refs.
    try std.testing.expectEqual(@as(usize, 6), m.refs.len);
    try std.testing.expectEqual(@as(u32, 3), m.refs[1].slot);
    try std.testing.expectEqual(scratch_bufid, m.refs[1].tag);
}

test "truncated anec refuses" {
    const a = std.testing.allocator;
    try std.testing.expectError(Error.Truncated, parse(a, add_fixture[0..header_size - 1]));
    try std.testing.expectError(Error.Truncated, parse(a, add_fixture[0..3]));
    // A record header whose payload runs past its task: inflate the first
    // task's declared word count (stream bytes 16.., words at +2).
    var bad = try a.dupe(u8, add_fixture);
    defer a.free(bad);
    std.mem.writeInt(u16, bad[header_size + 16 + 2 ..][0..2], 0x7ff, .little);
    try std.testing.expectError(Error.BadLayout, parse(a, bad));
}

test "bad magic (version word) refuses" {
    const a = std.testing.allocator;
    var bad = try a.dupe(u8, add_fixture);
    defer a.free(bad);
    std.mem.writeInt(u32, bad[0x24..][0..4], 2, .little);
    try std.testing.expectError(Error.BadMagic, parse(a, bad));
    std.mem.writeInt(u32, bad[0x24..][0..4], 0, .little);
    try std.testing.expectError(Error.BadMagic, parse(a, bad));
}

test "digest frames sections in ascending id order and refuses duplicates" {
    const a = std.testing.allocator;
    var one = [_]u8{ 1, 2, 3 };
    var two = [_]u8{ 9, 8 };
    const fwd = [_]Section{
        .{ .id = 1, .bytes = &one },
        .{ .id = 7, .bytes = &two },
    };
    const rev = [_]Section{
        .{ .id = 7, .bytes = &two },
        .{ .id = 1, .bytes = &one },
    };
    const d1 = try digest(a, &fwd);
    const d2 = try digest(a, &rev);
    try std.testing.expectEqualSlices(u8, &d1, &d2);
    // Framing pin against a hand-rolled hash: u64 id + u64 size + bytes.
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [16]u8 = undefined;
    std.mem.writeInt(u64, hdr[0..8], 1, .little);
    std.mem.writeInt(u64, hdr[8..16], 3, .little);
    h.update(&hdr);
    h.update(&one);
    std.mem.writeInt(u64, hdr[0..8], 7, .little);
    std.mem.writeInt(u64, hdr[8..16], 2, .little);
    h.update(&hdr);
    h.update(&two);
    var want: [32]u8 = undefined;
    h.final(&want);
    try std.testing.expectEqualSlices(u8, &want, &d1);
    // Empty and duplicate sections refuse.
    try std.testing.expectError(Error.BadLayout, digest(a, &[_]Section{ .{ .id = 1, .bytes = &one }, .{ .id = 1, .bytes = &one } }));
    try std.testing.expectError(Error.BadLayout, digest(a, &[_]Section{ .{ .id = 1, .bytes = &.{} } }));
}
