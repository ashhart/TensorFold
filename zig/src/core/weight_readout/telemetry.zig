const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const max_records = 1048576;
pub const max_line_bytes = 256;
pub const Error = error{ CapacityExceeded, NonFinite, BufferTooSmall };

pub const Record = struct {
    step_idx: u64,
    layer_idx: u32,
    score_f64: f64,
    top_class: u32,
    probe_sha256: [32]u8,
};

// Field order, shortest scientific FP64 text, lowercase hex and one LF define each sealed JSONL record.
pub fn formatRecord(record: Record, buffer: []u8) Error![]const u8 {
    if (!std.math.isFinite(record.score_f64)) return error.NonFinite;
    const hex = std.fmt.bytesToHex(record.probe_sha256, .lower);
    return std.fmt.bufPrint(
        buffer,
        "{{\"step_idx\":{d},\"layer_idx\":{d},\"score_f64\":{e},\"top_class\":{d},\"probe_sha256\":\"{s}\"}}\n",
        .{ record.step_idx, record.layer_idx, record.score_f64, record.top_class, hex },
    ) catch return error.BufferTooSmall;
}

// Full rings refuse new records; draining frees slots without removing bytes from the lifetime digest.
pub const Ring = struct {
    allocator: std.mem.Allocator,
    records: []Record,
    head: usize = 0,
    len: usize = 0,
    stream_hash: Sha256 = Sha256.init(.{}),

    pub fn init(allocator: std.mem.Allocator, capacity: usize) (Error || std.mem.Allocator.Error)!Ring {
        if (capacity == 0 or capacity > max_records) return error.CapacityExceeded;
        return .{ .allocator = allocator, .records = try allocator.alloc(Record, capacity) };
    }

    pub fn deinit(self: *Ring) void {
        self.allocator.free(self.records);
        self.* = undefined;
    }

    pub fn append(self: *Ring, record: Record) Error!void {
        var buffer: [max_line_bytes]u8 = undefined;
        const line = try formatRecord(record, &buffer);
        if (self.len == self.records.len) return error.CapacityExceeded;
        self.records[(self.head + self.len) % self.records.len] = record;
        self.len += 1;
        self.stream_hash.update(line);
    }

    pub fn pop(self: *Ring) ?Record {
        if (self.len == 0) return null;
        const record = self.records[self.head];
        self.head = (self.head + 1) % self.records.len;
        self.len -= 1;
        return record;
    }

    pub fn receiptDigest(self: *const Ring) [32]u8 {
        var hash = self.stream_hash;
        return hash.finalResult();
    }

    pub fn jsonlLen(self: *const Ring) Error!usize {
        var size: usize = 0;
        var buffer: [max_line_bytes]u8 = undefined;
        for (0..self.len) |i| {
            const line = try formatRecord(self.records[(self.head + i) % self.records.len], &buffer);
            size += line.len;
        }
        return size;
    }

    pub fn writeJsonl(self: *const Ring, output: []u8) Error![]const u8 {
        if (output.len < try self.jsonlLen()) return error.BufferTooSmall;
        var pos: usize = 0;
        for (0..self.len) |i| {
            const line = try formatRecord(self.records[(self.head + i) % self.records.len], output[pos..]);
            pos += line.len;
        }
        return output[0..pos];
    }

    pub fn allocJsonl(self: *const Ring, allocator: std.mem.Allocator) (Error || std.mem.Allocator.Error)![]u8 {
        const output = try allocator.alloc(u8, try self.jsonlLen());
        errdefer allocator.free(output);
        _ = try self.writeJsonl(output);
        return output;
    }
};
