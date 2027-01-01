//! Generate a prompt-only translation unit from the exact production recurrence, before adding contract controls.
const std = @import("std");

pub const max_rows = 8192;

pub fn cuda(a: std.mem.Allocator) ![]u8 {
    return cudaWith(a, @import("flashnext_sources"));
}

pub fn cudaWith(a: std.mem.Allocator, sources: anytype) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const base = try sources.hybrid.Gdn.cuda(arena.allocator(), @embedFile("../../../kernels/cuda/flashnext_gdn.cu"));
    const prompt = try specializeWith(arena.allocator(), sources.geometry, base);
    return std.mem.concat(a, u8, &.{ prompt, "\n", @embedFile("../../../kernels/cuda/qwen4_prompt_wide.cuh") });
}

pub fn specialize(a: std.mem.Allocator, base: []const u8) ![]u8 {
    return specializeWith(a, @import("flashnext_sources").geometry, base);
}

pub fn specializeWith(a: std.mem.Allocator, edit: anytype, base: []const u8) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const named = try edit.once(mem, base, "qwen4_gdn_chain(", "qwen4_gdn_prompt(");
    const signature = try edit.once(mem, named, ", unsigned long long STATE_STRIDE) {", ") {");
    const store =
        \\        if (state_out != nullptr) {
        \\#pragma unroll
        \\            for (int j = 0; j < 4; ++j)
        \\#pragma unroll
        \\                for (int i = 0; i < 4; ++i)
        \\                    state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
        \\        }
        \\    }
        \\}
    ;
    if (std.mem.count(u8, signature, "state_out[") != 1) return error.HybridGeometrySourceChanged;
    return edit.once(a, signature, store, "    }\n" ++ @embedFile("../../../kernels/cuda/qwen4_prompt_state.cuh") ++ "}");
}
