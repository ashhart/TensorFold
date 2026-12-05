//! H14 (T6021/M2) anec program-format parser, ported from omarchy-ane libane/ane_m2.c (MIT, proven-envelope refusals).

const std = @import("std");
const ane_tasks = @import("ane_tasks.zig");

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

/// One runtime buffer: ANEC channel id == tile index, direction, alloc size (emission: inputs asc, output, scratch).
pub const IoBind = struct {
    buffer_id: u32,
    kind: IoKind,
    size: u64,
};

/// One operation-section ref: the {slot, tag} pair the firmware's BAR patch table binds for the call.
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

pub fn le16(d: []const u8, off: usize) u32 {
    return std.mem.readInt(u16, d[off..][0..2], .little);
}

pub fn le32(d: []const u8, off: usize) u32 {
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

/// Parse the H14 anec (ane_m2_program_build: extents rule + scratch merge). Model fields are gpa-owned (Model.deinit).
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
    // Proven for input_count 1..2; the 3-input case is INFERRED from the Parakeet select island; >3 has no receipt.
    if (input_count < 1 or input_count > 3) return Error.BadLayout;
    if (krn_size > payload) return Error.BadLayout;
    const const_off = payload - krn_size;
    if (const_off & 0x3f != 0) return Error.BadLayout; // not 64-byte aligned
    if (tsk_size > const_off) return Error.BadLayout;

    // io table: output = channel 4, input k = channel 5+k; inputs ascending, then the output.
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
    var tasks: [max_tasks]ane_tasks.Task = undefined;
    const ntasks = try ane_tasks.splitH14Tasks(stream, &tasks);
    if (ntasks == 0) return Error.BadLayout;
    if (ntasks != task_count) return Error.BadLayout;
    if (first_task != tasks[0].words * 4) return Error.BadLayout;

    const derived = try ane_tasks.deriveRefs(gpa, stream, tasks[0..ntasks], io.items);
    errdefer gpa.free(derived.refs);
    var scratch_io_index: ?usize = null;
    // The scratch entry fires whenever any ref names scratch_bufid (cross-task merge or an extents-rule scratch slot).
    var any_scratch = derived.scratch_used;
    for (derived.refs) |r| {
        if (r.tag == scratch_bufid) {
            any_scratch = true;
            break;
        }
    }
    if (any_scratch) scratch_io_index = io.items.len;

    if (scratch_io_index) |_| {
        // Merge fired: scratch BO = BAR-ref extents at the merged slot, floored by tiles[3], plus a guard page.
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
        var scratch_bytes = ane_tasks.scratchSizeBytes(stream, tasks[0..ntasks], scratch_slot, io.items[input_count].size);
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
        // Scratch resolves as an input-side buffer (validateCall only checks id != 2/3 and id uniqueness).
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

    // Operation section: u32 tot + N 0x40c-byte records; tdCount 0 short-circuits the ref resolver (fw135 0x48904).
    const oper = try gpa.alloc(u8, @intCast(4 + 0x40c));
    errdefer gpa.free(oper);
    @memset(oper, 0);
    putLe32(oper, 0, 1); // calls
    putLe32(oper, 0x0c, @intCast(derived.refs.len)); // rec+0x08, rec at +4
    for (derived.refs, 0..) |r, j| {
        putLe32(oper, 0x10 + 8 * j, r.slot);
        putLe32(oper, 0x10 + 8 * j + 4, r.tag);
    }

    // Procedure section: mirrors the h14conv procedure.bin; record +4 = eCSneCmdProgramProcedureContentType_3.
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

    // tdprop: one segment over the whole descriptor; blockNbr from the firmware block walk (fw135 0x48798).
    const blocks = try ane_tasks.tdpropBlockCount(desc);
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

/// The PROG_LOAD dedup key: SHA-256 of {u64 id, u64 size, bytes} per section, ascending id order; duplicates refuse.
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

// Digest pinning: libane ane_m2_program_build + ane_m2_program_digest output on the same bytes (omarchy-ane 91d051c).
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
    // Section ids ascending; shapes match libane (generic, kernel, descriptor, operation, procedure, tdprop).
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
    try std.testing.expectError(Error.Truncated, parse(a, add_fixture[0 .. header_size - 1]));
    try std.testing.expectError(Error.Truncated, parse(a, add_fixture[0..3]));
    // A record header whose payload runs past its task: inflate task 0's word count (stream bytes 16.., words at +2).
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
    try std.testing.expectError(Error.BadLayout, digest(a, &[_]Section{.{ .id = 1, .bytes = &.{} }}));
}
