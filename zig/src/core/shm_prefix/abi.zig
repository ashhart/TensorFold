//! A shared prefix segment's bytes: one index file of fixed slots, and write-once extent files with the payloads.
const std = @import("std");

pub const Name = [32]u8;

pub const index_magic: [8]u8 = "TFSHPFX1".*;
pub const extent_magic: [8]u8 = "TFSHEXT1".*;
/// Any change to a struct here, or to what a field means, takes a new number; no other number is ever read.
pub const version: u32 = 1;
/// These four bytes read back as another number where the byte order differs.
pub const byte_order: u32 = 0x01020304;
/// Payloads start on this boundary, the largest VM page TensorFold runs on (16 KiB on Apple Silicon).
pub const alignment: u64 = 16384;
/// Where an index file's first slot starts.
pub const slots_at: u64 = 4096;
/// The slots a name may sit in, counted from its home: the most one lookup reads.
pub const probe: u32 = 32;
pub const least_slots: u32 = 64;
pub const most_slots: u32 = 1 << 22;
pub const most_extent: u64 = 1 << 40;
pub const header_bytes: u32 = 128;
pub const slot_bytes: u32 = 128;

/// A slot's kind, kept as a number: a damaged segment can hold any value, which an enum must not.
pub const free: u32 = 0;
/// One page payload of one prefix group: a node of the prefix tree, named by every token up to its end.
pub const page: u32 = 1;
/// A state a prompt can resume, at a page's end.
pub const cut: u32 = 2;

/// What a publisher and a reader must agree on before one byte of a page is used.
pub const Shape = struct {
    /// Digest of the checkpoint, the arithmetic and all else that decides a page's bits.
    identity: Name,
    page_tokens: u32,
    lookahead: u32,
    /// Payloads a logical page has, one for each prefix group.
    groups: u32,
    page_bytes: u64,

    pub fn valid(s: Shape) bool {
        return s.page_tokens > 0 and s.groups > 0 and s.page_bytes > 0 and s.page_bytes <= most_extent / 2;
    }
};

pub const Header = extern struct {
    magic: [8]u8 = index_magic,
    version: u32 = version,
    byte_order: u32 = byte_order,
    header_bytes: u32 = header_bytes,
    slot_bytes: u32 = slot_bytes,
    slots: u32,
    page_tokens: u32,
    lookahead: u32,
    groups: u32,
    page_bytes: u64,
    /// The publisher's random number, also in its files' names and in each extent's header; never 0.
    owner: u64,
    identity: Name,
    reserved: [5]u64 = @splat(0),
};

pub const Slot = extern struct {
    /// Odd while the publisher writes the slot, and two higher after each write (seqlock.zig); 0: never used.
    gen: u64 = 0,
    name: Name = @splat(0),
    extent: u64 = 0,
    offset: u64 = 0,
    bytes: u64 = 0,
    /// `sum` of the payload.
    sum: u64 = 0,
    kind: u32 = free,
    /// The tokens below the page's end, or below the cut.
    at: u32 = 0,
    /// A page's parent in the tree, as its slot's number plus one; 0 at a prompt's first page.
    parent: u32 = 0,
    /// How many cuts end at this page: a reader asks for a state's name only where there is one.
    cuts: u32 = 0,
    reserved: [5]u64 = @splat(0),
};

/// The first bytes of an extent file; its payloads follow from `alignment` on.
pub const Extent = extern struct {
    magic: [8]u8 = extent_magic,
    version: u32 = version,
    byte_order: u32 = byte_order,
    owner: u64,
    serial: u64,
    /// The file's whole length: a file cut short is refused before anything in it is read.
    bytes: u64,
    reserved: [3]u64 = @splat(0),
};

/// Where a payload lies and the sum its bytes give; a cut names its pages this way, in extents that outlive it.
pub const Ref = extern struct { extent: u64, offset: u64, bytes: u64, sum: u64 };

/// A cut's payload starts with this: `state` bytes follow, padded to 8, then `refs` of `Ref`, then nothing.
pub const CutHead = extern struct { state: u64, refs: u64 };

comptime {
    std.debug.assert(@sizeOf(Header) == header_bytes and @offsetOf(Header, "slots") == 24);
    std.debug.assert(@offsetOf(Header, "page_bytes") == 40 and @offsetOf(Header, "identity") == 56);
    std.debug.assert(@sizeOf(Slot) == slot_bytes and @offsetOf(Slot, "name") == 8);
    std.debug.assert(@offsetOf(Slot, "extent") == 40 and @offsetOf(Slot, "kind") == 72 and @offsetOf(Slot, "cuts") == 84);
    std.debug.assert(@sizeOf(Extent) == 64 and @sizeOf(Ref) == 32 and @sizeOf(CutHead) == 16);
    std.debug.assert(header_bytes <= slots_at and slots_at % slot_bytes == 0 and @sizeOf(Extent) <= alignment);
    std.debug.assert(probe <= least_slots);
}

/// The length of an index file of `slots` slots.
pub fn indexBytes(slots: u32) u64 {
    return slots_at + @as(u64, slots) * slot_bytes;
}

pub fn slotsValid(slots: u32) bool {
    return slots >= least_slots and slots <= most_slots and std.math.isPowerOfTwo(slots);
}

pub const Refusal = error{ SharedMagic, SharedByteOrder, SharedVersion, SharedLayout, SharedShape };

/// An index header held against this build's layout, its file's length and the reader's own shape.
pub fn checkHeader(h: *const Header, file_bytes: u64, want: Shape) Refusal!void {
    if (!std.mem.eql(u8, &h.magic, &index_magic)) return error.SharedMagic;
    if (h.byte_order != byte_order) return error.SharedByteOrder;
    if (h.version != version) return error.SharedVersion;
    if (h.header_bytes != header_bytes or h.slot_bytes != slot_bytes or !slotsValid(h.slots)) return error.SharedLayout;
    if (file_bytes != indexBytes(h.slots) or h.owner == 0) return error.SharedLayout;
    for (h.reserved) |r| if (r != 0) return error.SharedLayout;
    if (!std.mem.eql(u8, &h.identity, &want.identity) or h.page_tokens != want.page_tokens) return error.SharedShape;
    if (h.lookahead != want.lookahead or h.groups != want.groups or h.page_bytes != want.page_bytes) return error.SharedShape;
}

/// An extent's header held against its file's length, its owner and the serial its name carries.
pub fn checkExtent(e: *const Extent, file_bytes: u64, owner: u64, serial: u64) Refusal!void {
    if (!std.mem.eql(u8, &e.magic, &extent_magic)) return error.SharedMagic;
    if (e.byte_order != byte_order) return error.SharedByteOrder;
    if (e.version != version) return error.SharedVersion;
    if (e.bytes != file_bytes or e.owner != owner or e.serial != serial) return error.SharedLayout;
    for (e.reserved) |r| if (r != 0) return error.SharedLayout;
}

/// Whether `bytes` at `offset` lie aligned, past the header and whole inside an extent of `size` bytes.
pub fn inside(offset: u64, bytes: u64, size: u64) bool {
    if (offset < alignment or offset % alignment != 0 or bytes == 0) return false;
    return offset <= size and bytes <= size - offset;
}

/// Whether a slot read whole can be used: a known kind and a payload some extent could hold.
pub fn sound(s: *const Slot) bool {
    if ((s.kind != page and s.kind != cut) or s.extent == 0 or s.at == 0) return false;
    for (s.reserved) |r| if (r != 0) return false;
    return inside(s.offset, s.bytes, most_extent);
}

/// The bytes a cut's payload must have for `state` state bytes and `refs` refs; null when that overflows.
pub fn cutBytes(state: u64, refs: u64) ?u64 {
    const padded = std.math.add(u64, state, 7) catch return null;
    const table = std.math.mul(u64, refs, @sizeOf(Ref)) catch return null;
    const front = std.math.add(u64, @sizeOf(CutHead), padded & ~@as(u64, 7)) catch return null;
    return std.math.add(u64, front, table) catch null;
}

/// The first slot a name may sit in. Names are SHA-256 digests, so their first bytes spread evenly.
pub fn home(name: *const Name, slots: u32) u32 {
    return @intCast(std.mem.readInt(u64, name[0..8], .little) & (slots - 1));
}

/// The sum a payload is checked with before it is used: it finds damage, not a forger with this user's rights.
pub fn sum(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, bytes);
}

pub fn aligned(bytes: u64) u64 {
    return std.mem.alignForward(u64, bytes, alignment);
}
