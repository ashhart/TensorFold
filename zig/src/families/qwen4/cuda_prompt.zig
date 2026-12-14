//! Own the three extra CUDA modules for a qualified prompt. Decode retains its original function table.
const std = @import("std");
const images = @import("q4wide_kernels");
const wo = @import("core").weight_only;

pub fn Kernels(comptime C: type) type {
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    return struct {
        const Self = @This();
        dense: C.Module,
        project: C.Function,
        experts: C.Module,
        gdn: Gdn,

        pub fn load(g: anytype) !Self {
            if (g.c.quant.mode != .fp8_block or g.safetensors_moe == null) return error.Qwen4PromptFormat;
            const moe = &g.safetensors_moe.?;
            if (moe.kernels != .fp8g) return error.Qwen4PromptFormat;
            const driver = g.backend.driver;
            const ctx = g.backend.context orelse return error.Qwen4ContextMissing;
            const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
            var dense = try C.Module.load(driver, images.q4wide_dense);
            errdefer dense.unload();
            const project = try dense.function("tf_q4wide_dense");
            if (try project.occupancy(256, 0) == 0) return error.Qwen4PromptResources;
            var gdn = try Gdn.loadPrompt(driver, images.qwen4_prompt_state);
            errdefer gdn.module.unload();
            var experts = try C.Module.load(driver, images.q4wide_fp8);
            errdefer experts.unload();
            var fp = moe.kernels.fp8g;
            inline for (.{ C.experts.Epi.up, C.experts.Epi.down_bf16 }) |epi| {
                const f = try experts.function(if (epi == .up) "tf_q4wide_up" else "tf_q4wide_down");
                const active = try f.occupancy(128, 0);
                if (active == 0 or sms == 0) return error.Qwen4PromptResources;
                fp.fns[1][@backingInt(epi)] = f;
                fp.resident[1][@backingInt(epi)] = active * sms;
            }
            moe.kernels.fp8g = fp;
            return .{ .dense = dense, .project = project, .experts = experts, .gdn = gdn };
        }

        pub fn unload(k: *Self) void {
            k.experts.unload();
            k.gdn.module.unload();
            k.dense.unload();
        }

        fn range(driver: *const C.Driver, b: C.DeviceBuffer, offset: usize, len: usize) !wo.Range {
            if (len == 0) return .{ .address = 0, .len = 0 };
            if (b.d != driver or offset > b.len or len > b.len - offset) return error.WeightOnlyBuffer;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }

        pub fn encode(k: *const Self, backend: anytype, w: anytype, x: anytype, y: @TypeOf(x), col: usize) !void {
            var p = w.params;
            if (x.rows == 0 or x.rows > 8192 or x.rows != y.rows or x.kind != .bf16 or y.kind != .bf16 or
                x.width != p.k or col > y.width or y.width - col < p.n or y.width > std.math.maxInt(c_int) or
                w.exl3_halves != 0) return error.Qwen4ProjectionShape;
            if ((x.allocation_bytes != 0 and try x.bytes() > x.allocation_bytes) or
                (y.allocation_bytes != 0 and try y.bytes() > y.allocation_bytes)) return error.WeightOnlyBuffer;
            const d = backend.driver;
            const input = try range(d, x.buffer, x.offset, try x.bytes());
            const weight = try range(d, w.weight, 0, w.weight.len);
            const scales = try range(d, w.scales, 0, w.scales.len);
            const biases = try range(d, w.biases, 0, w.biases.len);
            const out = try range(d, y.buffer, y.offset, try y.bytes());
            // Validate matrix geometry at one row, checking aliases over both complete tensor spans.
            p.rows = 1;
            try wo.buffers(p, input, weight, scales, biases, out);
            p.rows = @intCast(x.rows);
            var args: C.Args = .{};
            for ([_]usize{ input.address, weight.address, scales.address, biases.address, out.address + 2 * col }) |ptr|
                args.add(@as(u64, @intCast(ptr)));
            args.add(p);
            args.add(@as(c_int, @intCast(y.width)));
            const n: usize = @intCast(p.n);
            try C.launch.launch(k.project, .{
                .grid = .{ .x = @intCast((n + 31) / 32), .y = @intCast((x.rows + 127) / 128) },
                .block = .{ .x = 256 },
            }, backend.stream, &args);
        }
    };
}
