test {
    _ = @import("src/families/flashnext/gx.zig");
    _ = @import("src/families/flashnext/backend.zig");
    _ = @import("src/families/flashnext/single_session_test.zig");
}

test {
    _ = @import("src/families/flashnext/grammar_host_test.zig");
    _ = @import("src/families/flashnext/penalties.zig");
}

test {
    _ = @import("src/families/flashnext/vision_contract.zig");
}

test {
    _ = @import("src/families/flashnext/window_config_test.zig");
}

test {
    _ = @import("flashnext_rotary_bounds_tests.zig");
    _ = @import("contract_bounds_host_test.zig");
}

test {
    _ = @import("flashnext_precise_rotary_test.zig");
    _ = @import("rotary_sweep_tests.zig");
    _ = @import("rotary_receipt_host_test.zig");
    _ = @import("src/families/flashnext/rotary_cache_test.zig");
}

test "Flash Next memory: construction and preflight consume the same prompt sizes" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const memory = @import("flashnext_memory");
    const Counter = struct {
        shape: memory.shape.Shape = memory.shape.flashnext_125b,
        total: u64 = 0,
        pub fn buffer(c: *@This(), n: usize) error{}!mtl.Buffer {
            c.total += @max(n, 64);
            return undefined;
        }
    };
    var counter: Counter = .{};
    _ = try fz.Prompt.buffers(&counter);
    try std.testing.expectEqual(memory.prompt.bytes(), counter.total);
    try std.testing.expectEqual(@as(u64, 4_400_765_252), counter.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * fz.WIDE * 2), memory.prompt.sizes.cin);

    var counter35: Counter = .{ .shape = memory.shape.qwen4_35b };
    _ = try fz.Prompt.buffers(&counter35);
    try std.testing.expectEqual(memory.prompt.bytesFor(memory.shape.qwen4_35b), counter35.total);
    try std.testing.expectEqual(@as(u64, 3_186_527_556), counter35.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * memory.shape.qwen4_35b.wide() * 2), memory.prompt.sizesFor(memory.shape.qwen4_35b).cin);
}

test {
    _ = @import("flashnext_memory_checkpoint_test.zig");
}

test {
    _ = @import("src/families/flashnext/load_weights_test.zig");
}

test {
    _ = @import("src/families/flashnext/variants_test.zig");
}

test {
    _ = @import("src/families/flashnext/shape_sources_test.zig");
}

test {
    _ = @import("src/families/flashnext/vis_prompt.zig");
}

test {
    _ = @import("flashnext_fsr_tests.zig");
}
