//! Attention kernel selection for Qwen CUDA vision towers: always the bit-exact scalar kernels.
const std = @import("std");
const cuda = @import("cuda");

pub const Launch = struct {
    function: cuda.Function,
    threads: u32,
};

/// A kernel symbol in the qwen_vision image and the block width it is launched with.
pub const Pick = struct {
    symbol: [:0]const u8,
    threads: u32,
};

pub const PickError = error{UnsupportedQwenVision};

pub fn pick(hd: usize) PickError!Pick {
    return switch (hd) {
        64 => .{ .symbol = "tf_qv_attention64", .threads = 64 },
        72 => .{ .symbol = "tf_qv_attention72", .threads = 64 },
        else => error.UnsupportedQwenVision,
    };
}

pub fn resolve(mod: cuda.Module, hd: usize) !Launch {
    const p = try pick(hd);
    return .{ .function = try mod.function(p.symbol), .threads = p.threads };
}

const Picker = fn (usize) PickError!Pick;
const Wrong = error{ WrongSymbol, WrongThreads, AcceptedHeadDim, RejectedHeadDim };

/// Every head size a tower might report: only 64 and 72 have kernels, and both are the scalar ones.
fn expectExact(comptime f: Picker) Wrong!void {
    const want = [_]struct { hd: usize, symbol: []const u8 }{
        .{ .hd = 64, .symbol = "tf_qv_attention64" },
        .{ .hd = 72, .symbol = "tf_qv_attention72" },
    };
    for (want) |w| {
        const p = f(w.hd) catch return error.RejectedHeadDim;
        if (!std.mem.eql(u8, p.symbol, w.symbol)) return error.WrongSymbol;
        if (p.threads != 64) return error.WrongThreads;
    }
    for ([_]usize{ 0, 1, 32, 48, 63, 65, 71, 73, 80, 96, 128, 256 }) |hd| {
        if (f(hd)) |_| return error.AcceptedHeadDim else |_| {}
    }
}

fn hasRule(name: []const u8) bool {
    for (@import("sys").environment.rules) |r| if (std.mem.eql(u8, r.name, name)) return true;
    return false;
}

test "Qwen vision attention: head_dim 64 and 72 select the exact scalar kernels" {
    try expectExact(pick);
}

test "Qwen vision attention: planted wrong selections are caught" {
    // the controls wrap their own copy of the exact table, so a broken pick() fails only the test above
    const controls = struct {
        fn exact(hd: usize) PickError!Pick {
            return switch (hd) {
                64 => .{ .symbol = "tf_qv_attention64", .threads = 64 },
                72 => .{ .symbol = "tf_qv_attention72", .threads = 64 },
                else => error.UnsupportedQwenVision,
            };
        }
        fn tensorCore(hd: usize) PickError!Pick {
            if (hd == 64) return .{ .symbol = "tf_qv_attention64_tc", .threads = 128 };
            return exact(hd);
        }
        fn wideBlock(hd: usize) PickError!Pick {
            if (hd == 64) return .{ .symbol = "tf_qv_attention64", .threads = 128 };
            return exact(hd);
        }
        fn swapped(hd: usize) PickError!Pick {
            if (hd == 64) return .{ .symbol = "tf_qv_attention72", .threads = 64 };
            return exact(hd);
        }
        fn fallback(hd: usize) PickError!Pick {
            return exact(hd) catch .{ .symbol = "tf_qv_attention72", .threads = 64 };
        }
        fn only72(hd: usize) PickError!Pick {
            if (hd == 64) return error.UnsupportedQwenVision;
            return exact(hd);
        }
    };
    try expectExact(controls.exact);
    try std.testing.expectError(error.WrongSymbol, expectExact(controls.tensorCore));
    try std.testing.expectError(error.WrongThreads, expectExact(controls.wideBlock));
    try std.testing.expectError(error.WrongSymbol, expectExact(controls.swapped));
    try std.testing.expectError(error.AcceptedHeadDim, expectExact(controls.fallback));
    try std.testing.expectError(error.RejectedHeadDim, expectExact(controls.only72));
}

test "Qwen vision attention: TF_QWEN_VISION_TC_ATTN has no environment row" {
    try std.testing.expect(!hasRule("TF_QWEN_VISION_TC_ATTN"));
    // control: the same scan finds a row that exists
    try std.testing.expect(hasRule(@import("sys").environment.rules[0].name));
}
