//! Execute the actual baseline and staged CUDA partials under host collectives.
const std = @import("std");
pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/draft_attn_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    var s: []const u8 = @embedFile("../kernels/cuda/qwen35_draft_frame.cuh");
    const first = std.mem.indexOf(u8, s, "extern \"C\" __global__ void __launch_bounds__(128) tf_q35d_attn_partial(").?;
    const end = std.mem.indexOfPos(u8, s, first, "extern \"C\" __global__ void __launch_bounds__(32) tf_q35d_attn_merge(").?;
    const added = std.mem.indexOf(u8, s, "namespace tf_q35d_kv {").?;
    const added_end = std.mem.indexOfPos(u8, s, added, "#define TF_Q35D_KV_ARGS").?;
    s = std.mem.concat(b.allocator, u8, &.{ s[first..end], s[added..added_end] }) catch @panic("attn instrument allocation");
    const edits = [_][2][]const u8{
        .{ "extern \"C\" __global__ void __launch_bounds__(128)", "Task" },
        .{ "__device__ __forceinline__ void partial64", "Task partial64" },
        .{ "__syncthreads()", "co_await group_barrier()" },
        .{ "__syncwarp()", "co_await warp_barrier()" },
        .{ "warp_sum(sum)", "(co_await simd_sum(sum))" },
        .{ "__shfl_xor_sync(0xffffffffu, mx, o)", "(co_await cpu_shuffle(mx,o))" },
        .{ "__shfl_xor_sync(0xffffffffu, mx, q)", "(co_await cpu_shuffle(mx,q))" },
        .{ "return;", "co_return;" },
    };
    for (edits) |e| s = std.mem.replaceOwned(u8, b.allocator, s, e[0], e[1]) catch @panic("attn edit");
    var support: []const u8 = std.Io.Dir.cwd().readFileAlloc(b.graph.io, "zig/tests/qwen4/hc_native_support.h", b.allocator, .limited(1 << 20)) catch @panic("hc_native_support.h unreadable");
    support = std.mem.replaceOwned(u8, b.allocator, support, "kind==1||kind==3||kind==5", "kind==1||kind==3||kind==5||kind>=101") catch @panic("shuffle kind");
    support = std.mem.replaceOwned(u8, b.allocator, support, "if(kind==5){", "if(kind>=101){for(int i=0;i<32;++i)next[i]=v[i^(kind-100)];std::memcpy(v,next,sizeof(v));}\n            if(kind==5){") catch @panic("shuffle body");
    const text = b.fmt("{s}\n{s}\n{s}\n{s}", .{ support, @embedFile("draft_attn_prefix.cpp"), s, @embedFile("draft_attn_tail.cpp") });
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("draft_attn_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-qwen35-draft-staged-attn-host", "Actual staged-key partials equal baseline bytes with ring and chunk seams").dependOn(&run.step);
    all.dependOn(&run.step);
}
