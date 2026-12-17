const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const WeightFormat = enum(u16) { tfq = 1 };
pub const KvDtype = enum(u8) { bf16 = 1, f16 = 2, f32 = 3 };
pub const header_len = 59;
pub const payload_offset = header_len + 8 + Sha256.digest_length;

pub const Header = struct {
    model_sha: [32]u8,
    weight_format: WeightFormat,
    layer_id: u32,
    page_index: u64,
    token_count: u32,
    kv_dtype: KvDtype,
    byte_len: u64,

    pub fn validate(self: Header) !void {
        const width: u64 = if (self.kv_dtype == .f32) 4 else 2;
        if (self.token_count == 0 or self.byte_len == 0 or self.byte_len % width != 0)
            return error.InvalidGeometry;
    }

    /// Canonical wire header: fixed-width little-endian integers, no struct padding or float conversions.
    pub fn encode(self: Header) [header_len]u8 {
        var out: [header_len]u8 = undefined;
        out[0..32].* = self.model_sha;
        std.mem.writeInt(u16, out[32..34], @backingInt(self.weight_format), .little);
        std.mem.writeInt(u32, out[34..38], self.layer_id, .little);
        std.mem.writeInt(u64, out[38..46], self.page_index, .little);
        std.mem.writeInt(u32, out[46..50], self.token_count, .little);
        out[50] = @backingInt(self.kv_dtype);
        std.mem.writeInt(u64, out[51..59], self.byte_len, .little);
        return out;
    }

    pub fn decode(bytes: *const [header_len]u8) !Header {
        const header: Header = .{
            .model_sha = bytes[0..32].*,
            .weight_format = std.enums.fromInt(WeightFormat, std.mem.readInt(u16, bytes[32..34], .little)) orelse
                return error.UnsupportedWeightFormat,
            .layer_id = std.mem.readInt(u32, bytes[34..38], .little),
            .page_index = std.mem.readInt(u64, bytes[38..46], .little),
            .token_count = std.mem.readInt(u32, bytes[46..50], .little),
            .kv_dtype = std.enums.fromInt(KvDtype, bytes[50]) orelse return error.UnsupportedDtype,
            .byte_len = std.mem.readInt(u64, bytes[51..59], .little),
        };
        try header.validate();
        return header;
    }
};

fn digest(header: []const u8, payload: []const u8) [Sha256.digest_length]u8 {
    var hash = Sha256.init(.{});
    hash.update(header);
    hash.update(payload);
    var result: [Sha256.digest_length]u8 = undefined;
    hash.final(&result);
    return result;
}

pub const ReceivedPage = struct {
    allocator: Allocator,
    header: Header,
    payload: []const u8,

    pub fn deinit(self: *ReceivedPage) void {
        self.allocator.free(self.payload);
        self.* = undefined;
    }
};

/// The caller supplies an established link epoch and its exact expected page identity before allocating.
pub fn receive(allocator: Allocator, wire: []const u8, expected: Header, epoch: u64) !ReceivedPage {
    if (wire.len < payload_offset) return error.TruncatedFrame;
    if (epoch == 0 or std.mem.readInt(u64, wire[header_len..][0..8], .little) != epoch)
        return error.StaleEpoch;
    try expected.validate();
    const header = try Header.decode(wire[0..header_len]);
    const canonical = expected.encode();
    if (!std.mem.eql(u8, wire[0..header_len], &canonical)) return error.HeaderMismatch;
    const payload = wire[payload_offset..];
    if (header.byte_len != payload.len) return error.LengthMismatch;
    const checksum = digest(wire[0..header_len], payload);
    if (!std.mem.eql(u8, &checksum, wire[header_len + 8 .. payload_offset])) return error.ChecksumMismatch;
    return .{ .allocator = allocator, .header = header, .payload = try allocator.dupe(u8, payload) };
}

const Page = struct { id: u64, bytes: []const u8, pins: u32 = 0, retired: bool = false };
const Lease = struct { id: u64, page_id: u64, epoch: u64, abort_requested: bool = false };

/// One owner serializes this table, its guards and page reclamation; transfer workers only read pinned bytes.
pub const TransferPinTable = struct {
    allocator: Allocator,
    pages: std.ArrayList(Page) = .empty,
    leases: std.ArrayList(Lease) = .empty,
    next_lease: u64 = 1,

    pub fn init(allocator: Allocator) TransferPinTable {
        return .{ .allocator = allocator };
    }

    /// Shutdown refuses to free any page until every reader has completed or crossed an abort fence.
    pub fn deinit(self: *TransferPinTable) !void {
        if (self.leases.items.len != 0) return error.TransferInFlight;
        for (self.pages.items) |page| self.allocator.free(page.bytes);
        self.pages.deinit(self.allocator);
        self.leases.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn addPage(self: *TransferPinTable, id: u64, bytes: []const u8) !void {
        for (self.pages.items) |page| if (page.id == id) return error.DuplicatePage;
        const owned = try self.allocator.dupe(u8, bytes);
        errdefer self.allocator.free(owned);
        try self.pages.append(self.allocator, .{ .id = id, .bytes = owned });
    }

    fn pageIndex(self: *const TransferPinTable, id: u64) !usize {
        for (self.pages.items, 0..) |page, i| if (page.id == id) return i;
        return error.UnknownPage;
    }

    fn leaseIndex(self: *const TransferPinTable, id: u64) !usize {
        for (self.leases.items, 0..) |lease, i| if (lease.id == id) return i;
        return error.UnknownLease;
    }

    pub fn beginTransfer(self: *TransferPinTable, page_id: u64, epoch: u64) !LeaseGuard {
        if (epoch == 0) return error.StaleEpoch;
        const index = try self.pageIndex(page_id);
        if (self.pages.items[index].retired) return error.RetiredPage;
        const pins = try std.math.add(u32, self.pages.items[index].pins, 1);
        const next = try std.math.add(u64, self.next_lease, 1);
        try self.leases.append(self.allocator, .{ .id = self.next_lease, .page_id = page_id, .epoch = epoch });
        self.pages.items[index].pins = pins;
        const guard: LeaseGuard = .{ .table = self, .id = self.next_lease };
        self.next_lease = next;
        return guard;
    }

    /// Failure or cancellation retires a page, preventing new reads without revoking existing leases.
    pub fn retire(self: *TransferPinTable, page_id: u64) !void {
        self.pages.items[try self.pageIndex(page_id)].retired = true;
    }

    pub fn reclaim(self: *TransferPinTable, page_id: u64) !void {
        const index = try self.pageIndex(page_id);
        const page = self.pages.items[index];
        if (page.pins != 0) return error.TransferInFlight;
        if (!page.retired) return error.PageLive;
        self.allocator.free(page.bytes);
        _ = self.pages.swapRemove(index);
    }

    fn release(self: *TransferPinTable, index: usize) !void {
        const page_index = try self.pageIndex(self.leases.items[index].page_id);
        self.pages.items[page_index].pins -= 1;
        _ = self.leases.swapRemove(index);
    }
};

pub const LeaseGuard = struct {
    table: *TransferPinTable,
    id: u64,

    pub fn payload(self: LeaseGuard) ![]const u8 {
        const lease = self.table.leases.items[try self.table.leaseIndex(self.id)];
        return self.table.pages.items[try self.table.pageIndex(lease.page_id)].bytes;
    }

    /// The allocated wire image owns an exact snapshot; no numeric conversion touches the KV bytes.
    pub fn frame(self: LeaseGuard, allocator: Allocator, header: Header) ![]u8 {
        const lease = self.table.leases.items[try self.table.leaseIndex(self.id)];
        if (lease.abort_requested) return error.AbortPending;
        const bytes = try self.payload();
        try header.validate();
        if (header.byte_len != bytes.len) return error.LengthMismatch;
        const length = try std.math.add(usize, payload_offset, bytes.len);
        const out = try allocator.alloc(u8, length);
        out[0..header_len].* = header.encode();
        std.mem.writeInt(u64, out[header_len..][0..8], lease.epoch, .little);
        @memcpy(out[payload_offset..], bytes);
        out[header_len + 8 .. payload_offset].* = digest(out[0..header_len], out[payload_offset..]);
        return out;
    }

    /// Call only after the transport confirms that all reads for this transfer have completed.
    pub fn complete(self: LeaseGuard) !void {
        try self.table.release(try self.table.leaseIndex(self.id));
    }

    pub fn requestAbort(self: LeaseGuard) !void {
        self.table.leases.items[try self.table.leaseIndex(self.id)].abort_requested = true;
    }

    /// The caller must verify a transport fence proving no reader can access this transfer's page again.
    pub fn verifiedAbort(self: LeaseGuard) !void {
        const index = try self.table.leaseIndex(self.id);
        if (!self.table.leases.items[index].abort_requested) return error.AbortNotRequested;
        try self.table.release(index);
    }
};
