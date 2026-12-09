//! Analyze the production Small resident aggregate without creating a device.
export fn smallResident(instance: *const @import("src/families/inkling2/metal/small_model.zig").Model) u64 {
    return instance.residentBytes();
}

pub const exl3_projection = @import("src/core/exl3_projection.zig");
pub const exl3_format = @import("core_host").exl3_format;
pub const safetensors = @import("core_host").safetensors;
pub const checkpoint_host = @import("core_host").checkpoint_host;
pub const tfq6_format = @import("core_host").tfq6_format;
pub const tfq6_moe_layout = @import("core_host").tfq6_moe_layout;

const std = @import("std");
const model = @import("src/families/inkling2/metal/small_model.zig");
const cfg = @import("src/families/inkling2/config.zig");
const plan = @import("src/families/inkling2/plan.zig");
const Entry = struct { dtype: []const u8, shape: []usize, bytes: usize };
const HeaderCheckpoint = struct {
    entries: std.json.ArrayHashMap(Entry),
    fault: enum { none, dtype, shape } = .none,
    seen: usize = 0,
    pub fn get(self: *@This(), name: []const u8) !model.Tensor {
        const e = self.entries.map.get(name) orelse return error.MissingTensor;
        self.seen += 1;
        var t: model.Tensor = .{ .buffer = undefined, .offset = 0, .bytes = e.bytes, .dtype = if (std.mem.eql(u8, e.dtype, "F32")) .f32 else if (std.mem.eql(u8, e.dtype, "BF16")) .bf16 else return error.UnexpectedFixtureDtype, .rank = e.shape.len };
        @memcpy(t.shape[0..t.rank], e.shape);
        if (std.mem.eql(u8, name, "model.llm.attn_res.attn_queries.0")) switch (self.fault) {
            .none => {},
            .dtype => t.dtype = .bf16,
            .shape => t.shape[0] -= 1,
        };
        return t;
    }
};

test "published Small dense names and shapes walk the production loader at 95b03adaa4" {
    const a = std.testing.allocator;
    const headers = try std.json.parseFromSlice(std.json.ArrayHashMap(Entry), a, @embedFile("src/families/inkling2/fixtures/small-tfq6-95b03adaa4-headers.json"), .{});
    defer headers.deinit();
    var why: cfg.Why = .{};
    const config = try cfg.parse(a, @embedFile("src/families/inkling2/fixtures/small-tfq6-95b03adaa4.json"), &why);
    const formats: [48]plan.Precision = @splat(.tfq6);
    const wp = try plan.build(&config.text, &formats);
    var checkpoint: HeaderCheckpoint = .{ .entries = headers.value };
    const weights = try model.loadDenseWeights(a, &checkpoint, &config, &wp);
    defer a.free(weights.attn_queries);
    defer a.free(weights.mlp_queries);
    defer a.free(weights.layers);
    try std.testing.expectEqual(@as(usize, 996), checkpoint.seen);
    checkpoint.fault = .dtype;
    try std.testing.expectError(error.UnexpectedInkling2Tensor, model.loadDenseWeights(a, &checkpoint, &config, &wp));
    checkpoint.fault = .shape;
    try std.testing.expectError(error.UnexpectedInkling2Tensor, model.loadDenseWeights(a, &checkpoint, &config, &wp));
}

pub const checkpoint_file_cache = @import("core_host").checkpoint_file_cache;
pub const exl3_load = @import("core_host").exl3_load;
