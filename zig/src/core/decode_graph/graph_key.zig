const std = @import("std");

pub const Backend = enum(u8) { cuda_graph, metal_icb };
pub const Sampling = enum(u8) { greedy, keyed };
pub const max_buffers = 32;

pub const Buffer = struct {
    address: u64,
    bytes: u64,
    generation: u64,
};

pub const Signature = struct {
    backend: Backend,
    batch_size: u8,
    active_slots: u64,
    kv_table_generation: u64,
    rope_bucket: u64,
    attention_bucket: u64,
    draft_horizon: u32,
    sampling: Sampling,
    buffer_generation: u64,
    layers: u32,
    hidden_size: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    // Covers model, weights, kernels, arithmetic, routing, sampler settings, and capture patch ABI.
    execution_signature: u128,
};

pub const Key = struct {
    signature: Signature,
    buffer_count: u8,
    buffers: [max_buffers]Buffer = @splat(.{ .address = 0, .bytes = 0, .generation = 0 }),

    pub fn init(signature: Signature, buffers: []const Buffer) !Key {
        if (buffers.len == 0 or buffers.len > max_buffers) return error.InvalidBuffers;
        var key: Key = .{ .signature = signature, .buffer_count = @intCast(buffers.len) };
        @memcpy(key.buffers[0..buffers.len], buffers);
        try key.validate();
        return key;
    }

    pub fn validate(self: Key) !void {
        const s = self.signature;
        if (s.batch_size == 0 or s.batch_size > 64 or @popCount(s.active_slots) != s.batch_size)
            return error.InvalidBatch;
        if (s.layers == 0 or s.hidden_size == 0 or s.query_heads == 0 or s.kv_heads == 0 or s.head_dim == 0)
            return error.InvalidGeometry;
        if (s.query_heads % s.kv_heads != 0 or s.execution_signature == 0 or
            s.kv_table_generation == 0 or s.buffer_generation == 0) return error.InvalidSignature;
        if (self.buffer_count == 0 or self.buffer_count > max_buffers) return error.InvalidBuffers;
        for (self.buffers[0..self.buffer_count]) |buffer| {
            if (buffer.address == 0 or buffer.bytes == 0 or buffer.generation == 0 or
                buffer.bytes > std.math.maxInt(u64) - buffer.address) return error.InvalidBuffers;
        }
    }

    pub fn eql(self: Key, other: Key) bool {
        self.validate() catch return false;
        other.validate() catch return false;
        if (!std.meta.eql(self.signature, other.signature) or self.buffer_count != other.buffer_count) return false;
        for (self.buffers[0..self.buffer_count], other.buffers[0..other.buffer_count]) |a, b| {
            if (!std.meta.eql(a, b)) return false;
        }
        return true;
    }

    // Explicit little-endian fields exclude struct padding, native endianness, and unused binding capacity.
    pub fn hash(self: Key) u64 {
        var h = std.hash.Wyhash.init(0xdec0de_0001);
        h.update("decode-graph-key-v1");
        inline for (@typeInfo(Signature).@"struct".field_names) |field_name| {
            const value = @field(self.signature, field_name);
            switch (@typeInfo(@FieldType(Signature, field_name))) {
                .@"enum" => put(&h, u8, @backingInt(value)),
                .int => put(&h, @FieldType(Signature, field_name), value),
                else => unreachable,
            }
        }
        put(&h, u8, self.buffer_count);
        for (self.buffers[0..@min(self.buffer_count, max_buffers)]) |buffer| {
            put(&h, u64, buffer.address);
            put(&h, u64, buffer.bytes);
            put(&h, u64, buffer.generation);
        }
        return h.final();
    }
};

fn put(h: *std.hash.Wyhash, comptime T: type, value: T) void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, .little);
    h.update(&bytes);
}
