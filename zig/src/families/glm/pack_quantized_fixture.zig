//! Independent synthetic GLM safetensors headers, with bounded reusable storage for metadata-only checks.
const std = @import("std");
const core = @import("core");
const pq = @import("pack_quantized.zig");
const st = core.safetensors;
const a = std.testing.allocator;

pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    header: st.Header = .{},
    shapes: std.StringHashMapUnmanaged([16]u8) = .{},
    scratch: []u8 = &.{},
    data_len: usize = 0,
    max_tensor: usize = 0,
    expected: usize = 0,
    json: []const u8 = "",
    missing: ?[]const u8 = null,
    extra: ?[]const u8 = null,
    corrupt: ?[]const u8 = null,
    fault: enum { dtype, rank, shape, payload, shape_value } = .dtype,

    pub fn init(c: *const pq.Admission) !Fixture {
        var f: Fixture = .{ .arena = .init(a) };
        errdefer f.deinit();
        const s = c.shape;
        try f.add("model.embed_tokens.weight", .bf16, &.{ s.vocab, s.hidden });
        try f.add("model.norm.weight", .bf16, &.{s.hidden});
        try f.module(c, "lm_head", s.vocab, s.hidden);
        for (0..s.layers + s.mtp) |l| {
            try f.layer(c, l);
            if (l == s.layers) {
                for ([_][]const u8{ "enorm", "hnorm", "shared_head.norm" }) |part|
                    try f.add(try f.name("model.layers.{d}.{s}.weight", .{ l, part }), .bf16, &.{s.hidden});
                try f.module(c, try f.name("model.layers.{d}.eh_proj", .{l}), s.hidden, 2 * s.hidden);
            }
        }
        f.expected = f.data_len;
        // Roundtrip through the real safetensors JSON header parser; the logical data is never allocated.
        var json: std.ArrayList(u8) = .empty;
        const arena = f.arena.allocator();
        try json.append(arena, '{');
        for (f.header.keys(), f.header.values(), 0..) |tensor_name, e, i| {
            const dtype = switch (e.dtype) {
                .bf16 => "BF16",
                .i32 => "I32",
                .i64 => "I64",
                .f32 => "F32",
                else => unreachable,
            };
            try json.print(arena, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{
                if (i == 0) "" else ",", tensor_name, dtype,
            });
            for (e.shape[0..e.rank], 0..) |d, j| try json.print(arena, "{s}{d}", .{ if (j == 0) "" else ",", d });
            try json.print(arena, "],\"data_offsets\":[{d},{d}]}}", .{ e.begin, e.end });
        }
        try json.append(arena, '}');
        f.json = json.items;
        f.header = try st.parseHeader(arena, json.items, f.data_len);
        f.scratch = try arena.alloc(u8, f.max_tensor);
        return f;
    }

    pub fn deinit(f: *Fixture) void {
        f.arena.deinit();
    }

    /// Materialize only the small integration fixture, including all mandatory weight_shape payloads.
    pub fn image(f: *Fixture) ![]const u8 {
        const bytes = try f.arena.allocator().alloc(u8, 8 + f.json.len + f.data_len);
        @memset(bytes, 0);
        std.mem.writeInt(u64, bytes[0..8], f.json.len, .little);
        @memcpy(bytes[8..][0..f.json.len], f.json);
        const data = bytes[8 + f.json.len ..];
        var shapes = f.shapes.iterator();
        while (shapes.next()) |entry| {
            const e = f.header.get(entry.key_ptr.*).?;
            @memcpy(data[e.begin..e.end], entry.value_ptr);
        }
        return bytes;
    }

    fn name(f: *Fixture, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(f.arena.allocator(), fmt, args);
    }

    fn add(f: *Fixture, name_: []const u8, dtype: st.DType, dims: []const usize) !void {
        const name_copy = try f.arena.allocator().dupe(u8, name_);
        var e: st.Entry = .{
            .dtype = dtype,
            .rank = @intCast(dims.len),
            .shape = @splat(1),
            .begin = f.data_len,
            .end = 0,
        };
        var bytes = dtype.size();
        for (dims, 0..) |d, i| {
            e.shape[i] = d;
            bytes *= d;
        }
        f.data_len += bytes;
        e.end = f.data_len;
        f.max_tensor = @max(f.max_tensor, bytes);
        try f.header.put(f.arena.allocator(), name_copy, e);
    }

    fn module(f: *Fixture, c: *const pq.Admission, name_: []const u8, n: usize, k: usize) !void {
        if (c.quant.ignored(name_)) return f.add(try f.name("{s}.weight", .{name_}), .bf16, &.{ n, k });
        try f.add(try f.name("{s}.weight_packed", .{name_}), .i32, &.{ n, k / 8 });
        try f.add(try f.name("{s}.weight_scale", .{name_}), .bf16, &.{ n, k / 32 });
        const shape_name = try f.name("{s}.weight_shape", .{name_});
        try f.add(shape_name, .i64, &.{2});
        var shape: [16]u8 = undefined;
        std.mem.writeInt(u64, shape[0..8], n, .little);
        std.mem.writeInt(u64, shape[8..16], k, .little);
        try f.shapes.put(f.arena.allocator(), shape_name, shape);
        if (!c.quant.schemeOf(name_).?.symmetric)
            try f.add(try f.name("{s}.weight_zero_point", .{name_}), .i32, &.{ n / 8, k / 32 });
    }

    fn layer(f: *Fixture, c: *const pq.Admission, l: usize) !void {
        const s = c.shape;
        const h: usize = s.hidden;
        const parts = [_][]const u8{ "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj" };
        const dims = [_][2]usize{
            .{ s.q_lora, h },              .{ s.mla_heads * (s.nope + s.rope), s.q_lora },
            .{ s.kv_lora + s.rope, h },    .{ s.mla_heads * (s.nope + s.v_dim), s.kv_lora },
            .{ h, s.mla_heads * s.v_dim },
        };
        for (parts, dims) |p, d| try f.module(c, try f.name("model.layers.{d}.self_attn.{s}", .{ l, p }), d[0], d[1]);
        const norms = [_][]const u8{
            "input_layernorm", "post_attention_layernorm", "self_attn.q_a_layernorm", "self_attn.kv_a_layernorm",
        };
        for (norms, [_]usize{ h, h, s.q_lora, s.kv_lora }) |p, n|
            try f.add(try f.name("model.layers.{d}.{s}.weight", .{ l, p }), .bf16, &.{n});
        if (!s.shared.isSet(l)) {
            for ([_][]const u8{ "wq_b", "wk", "weights_proj" }, [_][2]usize{
                .{ s.i_heads * s.i_dim, s.q_lora }, .{ s.i_dim, h }, .{ s.i_heads, h },
            }) |p, d| try f.module(c, try f.name("model.layers.{d}.self_attn.indexer.{s}", .{ l, p }), d[0], d[1]);
            for ([_][]const u8{ "weight", "bias" }) |p|
                try f.add(try f.name("model.layers.{d}.self_attn.indexer.k_norm.{s}", .{ l, p }), .bf16, &.{s.i_dim});
        }
        const moe = l >= s.dense_layers;
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |p, j| {
            const inter: usize = if (moe) s.shared_inter else s.dense_inter;
            const name_ = try f.name("model.layers.{d}.mlp.{s}{s}", .{ l, if (moe) "shared_experts." else "", p });
            try f.module(c, name_, if (j == 2) h else inter, if (j == 2) inter else h);
            if (moe) for (0..s.experts) |e| {
                const expert = try f.name("model.layers.{d}.mlp.experts.{d}.{s}", .{ l, e, p });
                try f.module(c, expert, if (j == 2) h else s.moe_inter, if (j == 2) s.moe_inter else h);
            };
        }
        if (moe) {
            try f.module(c, try f.name("model.layers.{d}.mlp.gate", .{l}), s.experts, h);
            try f.add(try f.name("model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}), .f32, &.{s.experts});
        }
    }

    pub fn has(f: *const Fixture, name_: []const u8) bool {
        if (f.missing) |m| if (std.mem.eql(u8, m, name_)) return false;
        if (f.extra) |m| if (std.mem.eql(u8, m, name_)) return true;
        return f.header.contains(name_);
    }

    pub fn get(f: *Fixture, name_: []const u8) !st.Tensor {
        const e = f.header.get(name_) orelse return error.MissingTensor;
        const shape = f.shapes.getPtr(name_);
        var t: st.Tensor = .{
            .dtype = e.dtype,
            .rank = e.rank,
            .shape = e.shape,
            .bytes = if (shape) |p| p else f.scratch[0 .. e.end - e.begin],
        };
        if (f.corrupt) |m| if (std.mem.eql(u8, m, name_)) switch (f.fault) {
            .dtype => t.dtype = .u8,
            .rank => t.rank = if (t.rank == 1) 2 else 1,
            .shape => t.shape[0] += 1,
            .payload => t.bytes = t.bytes[0 .. t.bytes.len - 1],
            .shape_value => {
                t.bytes = f.scratch[0..16];
                @memset(f.scratch[0..16], 0);
            },
        };
        return t;
    }
};
