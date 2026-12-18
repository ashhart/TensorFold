//! On-the-fly group-64 Q8 backbone and lm_head cache for Qwen4 Metal decode and speculative verify.
const std = @import("std");
const wo = @import("core").weight_only;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/q8_proj.metal");

const QuantArgs = extern struct { n: u32, k: u32 };
const Args = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, act_mode: u32 = 0, streams: u32 = 1, pad0: u32 = 0 };
const HcDownArgs = extern struct { rows: u32, n_down: u32, n_inj: u32, k: u32, ldy_down: u32, ldy_inj: u32, streams: u32, pad0: u32 = 0 };
const HcUpArgs = extern struct { rows: u32, hidden: u32, k: u32, streams: u32 };

fn rowSlot(rows: usize) usize {
    return if (rows <= 8) rows - 1 else 8;
}

pub fn Cache(comptime M: type) type {
    const supported = @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "buffer") and
        @hasDecl(M.Buffer, "gpuAddress") and @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional");
    return struct {
        const Self = @This();
        const CacheKey = struct { addr: u64, n: u32, k: u32 };
        const Entry = struct { wq: M.Buffer, sc: M.Buffer };
        const names = [_][]const u8{
            "qwen4_q8_quant",
            "qwen4_q8_gemv_r1",
            "qwen4_q8_gemv_r2",
            "qwen4_q8_gemv_r3",
            "qwen4_q8_gemv_r4",
            "qwen4_q8_gemv_r5",
            "qwen4_q8_gemv_r6",
            "qwen4_q8_gemv_r7",
            "qwen4_q8_gemv_r8",
            "qwen4_q8_gemv_r16",
            "qwen4_q8_ksplit_r1",
            "qwen4_q8_ksplit_r2",
            "qwen4_q8_ksplit_r3",
            "qwen4_q8_ksplit_r4",
            "qwen4_q8_ksplit_r5",
            "qwen4_q8_ksplit_r6",
            "qwen4_q8_ksplit_r7",
            "qwen4_q8_ksplit_r8",
            "qwen4_q8_ksplit_r16",
            "qwen4_q8_hc_down_r1",
            "qwen4_q8_hc_down_r2",
            "qwen4_q8_hc_down_r3",
            "qwen4_q8_hc_down_r4",
            "qwen4_q8_hc_down_r5",
            "qwen4_q8_hc_down_r6",
            "qwen4_q8_hc_down_r7",
            "qwen4_q8_hc_down_r8",
            "qwen4_q8_hc_down_r16",
            "qwen4_q8_gu_swiglu_r1",
            "qwen4_q8_gu_swiglu_r2",
            "qwen4_q8_gu_swiglu_r3",
            "qwen4_q8_gu_swiglu_r4",
            "qwen4_q8_gu_swiglu_r5",
            "qwen4_q8_gu_swiglu_r6",
            "qwen4_q8_gu_swiglu_r7",
            "qwen4_q8_gu_swiglu_r8",
            "qwen4_q8_gu_swiglu_r16",
            "qwen4_q8_hc_up_r1",
            "qwen4_q8_hc_up_r4",
            "qwen4_q8_hc_up_r8",
            "qwen4_q8_hc_up_r16",
        };
        const tg_threads = [_]usize{
            32,  128, 64,  64,  64,  64,  64,  64,  64,  64,
            128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
            128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
            128, 128, 128, 128, 128, 128, 128, 128, 64,  64,
            64,
        };
        comptime {
            if (tg_threads.len != names.len) @compileError("q8 tg_threads length mismatch");
        }
        device: M.Device,
        a: std.mem.Allocator,
        pipes: [names.len]M.Pipeline = undefined,
        count: usize = 0,
        map: std.AutoHashMapUnmanaged(CacheKey, Entry) = .empty,
        enabled: bool = false,

        pub fn load(a: std.mem.Allocator, device: M.Device) ?Self {
            if (comptime !supported) return null;
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(a, device) catch null;
            }
            return loadInner(a, device) catch null;
        }

        fn loadInner(a: std.mem.Allocator, device: M.Device) !Self {
            if (comptime !supported) return error.Unsupported;
            const lib = try M.Library.fromSourceNoLog(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = device, .a = a, .enabled = true };
            errdefer out.deinit();
            for (names, tg_threads, 0..) |name, need, i| {
                const pipe = try M.Pipeline.initOptional(device, lib, name, false);
                out.pipes[i] = pipe;
                out.count += 1;
                if (pipe.simdWidth() != 32 or pipe.maxThreads() < need) return error.PipelineLimit;
            }
            return out;
        }

        pub fn deinit(c: *Self) void {
            var it = c.map.valueIterator();
            while (it.next()) |e| {
                if (comptime @hasDecl(M.Buffer, "deinit")) {
                    e.sc.deinit();
                    e.wq.deinit();
                }
            }
            c.map.deinit(c.a);
            for (c.pipes[0..c.count]) |p| p.deinit();
            c.* = undefined;
        }

        fn getOrQuant(c: *Self, enc: M.ComputeEncoder, w_buf: M.Buffer, n: usize, k: usize) ?Entry {
            if (comptime !supported) return null;
            if (!c.enabled or n == 0 or k < 256 or (k & 63) != 0) return null;
            const key: CacheKey = .{ .addr = w_buf.gpuAddress(), .n = @intCast(n), .k = @intCast(k) };
            if (c.map.get(key)) |e| return e;
            c.map.ensureUnusedCapacity(c.a, 1) catch return null;
            const wq = c.device.buffer(n * k, M.ResourceOptions.private) catch return null;
            const sc = c.device.buffer(n * (k / 64) * 4, M.ResourceOptions.private) catch {
                if (comptime @hasDecl(M.Buffer, "deinit")) wq.deinit();
                return null;
            };
            const qargs: QuantArgs = .{ .n = @intCast(n), .k = @intCast(k) };
            enc.setPipeline(c.pipes[0]);
            enc.setBuffer(w_buf, 0, 0);
            enc.setBuffer(wq, 0, 1);
            enc.setBuffer(sc, 0, 2);
            enc.setBytes(std.mem.asBytes(&qargs), 3);
            enc.dispatchGroups(M.Size.of(k / 64, n, 1), M.Size.of(32, 1, 1));
            enc.barrier();
            const entry: Entry = .{ .wq = wq, .sc = sc };
            c.map.putAssumeCapacity(key, entry);
            return entry;
        }

        pub fn tryEncodeAct(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            y_buf: M.Buffer,
            y_off: usize,
            ldy: usize,
            col_off: usize,
            act_mode: u32,
            streams: u32,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            const rows: usize = @intCast(p.rows);
            const n: usize = @intCast(p.n);
            const k: usize = @intCast(p.k);
            if (!c.enabled or rows == 0 or rows > 16 or k < 256 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            // Keep MoE routers and tiny scalar projections (n <= 256 at k == 2048) in verbatim BF16.
            if (act_mode == 0 and n <= 256 and k == 2048) return false;
            const use_ksplit = n <= 640 and k >= 1024 and (k & 63) == 0;
            const entry = c.getOrQuant(enc, w_buf, n, k) orelse return false;
            const args: Args = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(ldy), .col_off = @intCast(col_off), .act_mode = act_mode, .streams = streams };
            const pipe_idx: usize = (if (use_ksplit) @as(usize, 10) else 1) + rowSlot(rows);
            const wide_tg = !use_ksplit and rows > 1 and n >= 2560 and c.pipes[pipe_idx].maxThreads() >= 128;
            const tg_t: usize = if (use_ksplit or rows == 1 or wide_tg) 128 else 64;
            const grid_x: usize = if (use_ksplit) n else if (rows == 1) (n + 7) / 8 else if (wide_tg) (n + 3) / 4 else (n + 1) / 2;
            enc.setPipeline(c.pipes[pipe_idx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(entry.wq, 0, 1);
            enc.setBuffer(entry.sc, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_t, 1, 1));
            if (with_barrier) enc.barrier();
            return true;
        }

        pub fn tryHcDownInject(
            c: *Self,
            enc: M.ComputeEncoder,
            down_p: wo.Params,
            inj_p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_down: M.Buffer,
            w_inj: M.Buffer,
            y_down: M.Buffer,
            y_down_off: usize,
            ldy_down: usize,
            y_inj: M.Buffer,
            y_inj_off: usize,
            ldy_inj: usize,
            streams: u32,
        ) bool {
            if (comptime !supported) return false;
            const rows: usize = @intCast(down_p.rows);
            const n_down: usize = @intCast(down_p.n);
            const n_inj: usize = @intCast(inj_p.n);
            const k: usize = @intCast(down_p.k);
            if (!c.enabled or rows == 0 or rows > 16 or n_down > 640 or k < 1024 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            const ed = c.getOrQuant(enc, w_down, n_down, k) orelse return false;
            const ei = c.getOrQuant(enc, w_inj, n_inj, k) orelse return false;
            const args: HcDownArgs = .{ .rows = @intCast(rows), .n_down = @intCast(n_down), .n_inj = @intCast(n_inj), .k = @intCast(k), .ldy_down = @intCast(ldy_down), .ldy_inj = @intCast(ldy_inj), .streams = streams };
            enc.setPipeline(c.pipes[19 + rowSlot(rows)]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(ed.wq, 0, 1);
            enc.setBuffer(ed.sc, 0, 2);
            enc.setBuffer(ei.wq, 0, 3);
            enc.setBuffer(ei.sc, 0, 4);
            enc.setBuffer(y_down, y_down_off, 5);
            enc.setBuffer(y_inj, y_inj_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.dispatchGroups(M.Size.of(n_down + n_inj, 1, 1), M.Size.of(128, 1, 1));
            enc.barrier();
            return true;
        }

        pub fn tryGuSwiglu(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            wg_buf: M.Buffer,
            wu_buf: M.Buffer,
            act_buf: M.Buffer,
            act_off: usize,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            const rows: usize = @intCast(p.rows);
            const n: usize = @intCast(p.n);
            const k: usize = @intCast(p.k);
            if (!c.enabled or rows == 0 or rows > 16 or k < 1024 or (k & 63) != 0 or (x_off & 15) != 0) return false;
            const eg = c.getOrQuant(enc, wg_buf, n, k) orelse return false;
            const eu = c.getOrQuant(enc, wu_buf, n, k) orelse return false;
            const args: Args = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n), .col_off = 0 };
            enc.setPipeline(c.pipes[28 + rowSlot(rows)]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(eg.wq, 0, 1);
            enc.setBuffer(eg.sc, 0, 2);
            enc.setBuffer(eu.wq, 0, 3);
            enc.setBuffer(eu.sc, 0, 4);
            enc.setBuffer(act_buf, act_off, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
            if (with_barrier) enc.barrier();
            return true;
        }

        pub fn tryHcUpMix(
            c: *Self,
            enc: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            k: usize,
            streams: usize,
            low_buf: M.Buffer,
            low_off: usize,
            w_buf: M.Buffer,
            normed_buf: M.Buffer,
            normed_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
        ) bool {
            if (comptime !supported) return false;
            if (!c.enabled or rows == 0 or rows > 16 or k < 256 or k > 512 or (k & 63) != 0 or streams != 4 or (low_off & 15) != 0) return false;
            const entry = c.getOrQuant(enc, w_buf, streams * hidden, k) orelse return false;
            const args: HcUpArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .k = @intCast(k), .streams = @intCast(streams) };
            const r_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
            const wide_tg = rows > 1 and hidden >= 2048 and c.pipes[37 + r_idx].maxThreads() >= 128;
            const tg_t: usize = if (rows == 1 or wide_tg) 128 else 64;
            const grid_x: usize = if (rows == 1) (hidden + 7) / 8 else if (wide_tg) (hidden + 3) / 4 else (hidden + 1) / 2;
            enc.setPipeline(c.pipes[37 + r_idx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(entry.wq, 0, 1);
            enc.setBuffer(entry.sc, 0, 2);
            enc.setBuffer(normed_buf, normed_off, 3);
            enc.setBuffer(y_buf, y_off, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(grid_x, 1, 1), M.Size.of(tg_t, 1, 1));
            enc.barrier();
            return true;
        }
    };
}
