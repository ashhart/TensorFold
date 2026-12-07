//! CUDA kernel bindings, device scratch, stream rings, and FITQ weight uploader for Qwen4 DFlash2.
const std = @import("std");
const core = @import("core");
const fitq_file = core.fitq;
const dfc = @import("dflash2_config.zig");

pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };
pub const CtxArgs = extern struct { rows: u32, pos0: u32, ring: u32, eps: f32, theta: f32 };
pub const BlockQkvArgs = extern struct { rows: u32, block: u32, pos0: u32, eps: f32, theta: f32 };
pub const AttendArgs = extern struct {
    rows: u32,
    anchor: u32,
    from: u32,
    lo: u32,
    retained: u32,
    keys: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    causal: u32,
    scale: f32,
};
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32 };

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

pub fn Support(comptime C: type) type {
    const fq = C.fitq;
    const fdense = fq.dense;
    const DeviceBuffer = C.DeviceBuffer;

    return struct {
        pub const Kernels = struct {
            mod: C.Module,
            build_resid: C.Function,
            norm16: C.Function,
            norm: C.Function,
            conv: C.Function,
            ctx_kv: C.Function,
            block_qkv: C.Function,
            attend: C.Function,
            attend_merge: C.Function,
            silu_mul_gu: C.Function,
            topk16: C.Function,
            walk: C.Function,

            pub fn load(d: *const C.Driver, img: []const u8) !Kernels {
                if (img.len == 0) return error.BuiltWithoutKernels;
                var mod = try C.Module.load(d, img);
                errdefer mod.unload();
                return .{
                    .mod = mod,
                    .build_resid = try mod.function("q4_df2_build_resid"),
                    .norm16 = try mod.function("q4_df2_norm16"),
                    .norm = try mod.function("q4_df2_norm"),
                    .conv = try mod.function("q4_df2_conv"),
                    .ctx_kv = try mod.function("q4_df2_ctx_kv"),
                    .block_qkv = try mod.function("q4_df2_block_qkv"),
                    .attend = try mod.function("q4_df2_attend"),
                    .attend_merge = try mod.function("q4_df2_attend_merge"),
                    .silu_mul_gu = try mod.function("q4_df2_silu_mul_gu"),
                    .topk16 = try mod.function("q4_df2_topk16"),
                    .walk = try mod.function("q4_df2_walk"),
                };
            }

            pub fn unload(k: *Kernels) void {
                k.mod.unload();
                k.* = undefined;
            }
        };

        pub const LayerTbl = struct {
            in_norm: u64,
            post_norm: u64,
            q_norm: u64,
            k_norm: u64,
            attn_conv_base: u64,
            mlp_conv_base: u64,
            ctx_kv_tbl: usize,
            qkv_tbl: usize,
            o_tbl: usize,
            gu_tbl: usize,
            down_tbl: usize,
            attn_conv_proj_tbl: usize,
            mlp_conv_proj_tbl: usize,
        };

        pub const Scratch = struct {
            buf: DeviceBuffer,
            taps_stage_off: usize,
            taps_stage: u64,
            fcx: u64,
            hctx: u64,
            ckv: u64,
            anc_emb: u64,
            mask_emb: u64,
            resid: u64,
            x: u64,
            dyn: u64,
            xc: u64,
            qkv: u64,
            q: u64,
            kb: u64,
            vb: u64,
            part: u64,
            attn: u64,
            y: u64,
            yc: u64,
            gu: u64,
            act: u64,
            logits: u64,
            uv: u64,
            ui: u64,
            hid: u64,
            seq: u64,

            pub fn init(d: *const C.Driver, vocab: usize) !Scratch {
                const take = struct {
                    fn at(cur: *usize, bytes: usize) usize {
                        const off = alignUp(cur.*, 256);
                        cur.* = off + bytes;
                        return off;
                    }
                }.at;
                const rows = dfc.block_size;
                const slots = dfc.max_depth;
                var cur: usize = 0;
                const o_taps = take(&cur, dfc.max_absorb_rows * dfc.taps_n * dfc.hidden_dim * 2);
                const o_fcx = take(&cur, dfc.max_absorb_rows * dfc.hidden_dim * 2);
                const o_hctx = take(&cur, dfc.max_absorb_rows * dfc.hidden_dim * 2);
                const o_ckv = take(&cur, dfc.max_absorb_rows * 2 * dfc.kv_width * 2);
                const o_anc = take(&cur, dfc.hidden_dim * 2);
                const o_mask = take(&cur, dfc.hidden_dim * 2);
                const o_resid = take(&cur, rows * dfc.hidden_dim * 4);
                const o_x = take(&cur, rows * dfc.hidden_dim * 2);
                const o_dyn = take(&cur, rows * dfc.dyn_width * 2);
                const o_xc = take(&cur, rows * dfc.hidden_dim * 2);
                const o_qkv = take(&cur, rows * (dfc.query_width + 2 * dfc.kv_width) * 2);
                const o_q = take(&cur, rows * dfc.query_width * 2);
                const o_kb = take(&cur, rows * dfc.kv_width * 2);
                const o_vb = take(&cur, rows * dfc.kv_width * 2);
                const o_part = take(&cur, rows * dfc.q_heads * dfc.max_attend_chunks * dfc.part_stride * 4);
                const o_attn = take(&cur, rows * dfc.query_width * 2);
                const o_y = take(&cur, rows * dfc.hidden_dim * 2);
                const o_yc = take(&cur, rows * dfc.hidden_dim * 2);
                const o_gu = take(&cur, rows * 2 * dfc.intermediate_dim * 2);
                const o_act = take(&cur, rows * dfc.intermediate_dim * 2);
                const o_logits = take(&cur, slots * vocab * 2);
                const o_uv = take(&cur, slots * dfc.top_k * 4);
                const o_ui = take(&cur, slots * dfc.top_k * 4);
                const o_hid = take(&cur, slots * dfc.rank * 2);
                const o_seq = take(&cur, (slots + 1) * 4);

                const buf = try DeviceBuffer.alloc(d, alignUp(cur, 256));
                const b = buf.ptr;
                return .{
                    .buf = buf,
                    .taps_stage_off = o_taps,
                    .taps_stage = b + o_taps,
                    .fcx = b + o_fcx,
                    .hctx = b + o_hctx,
                    .ckv = b + o_ckv,
                    .anc_emb = b + o_anc,
                    .mask_emb = b + o_mask,
                    .resid = b + o_resid,
                    .x = b + o_x,
                    .dyn = b + o_dyn,
                    .xc = b + o_xc,
                    .qkv = b + o_qkv,
                    .q = b + o_q,
                    .kb = b + o_kb,
                    .vb = b + o_vb,
                    .part = b + o_part,
                    .attn = b + o_attn,
                    .y = b + o_y,
                    .yc = b + o_yc,
                    .gu = b + o_gu,
                    .act = b + o_act,
                    .logits = b + o_logits,
                    .uv = b + o_uv,
                    .ui = b + o_ui,
                    .hid = b + o_hid,
                    .seq = b + o_seq,
                };
            }

            pub fn deinit(s: *Scratch) void {
                s.buf.free();
                s.* = undefined;
            }
        };

        pub const Entry = struct {
            buf: DeviceBuffer,
            k: [dfc.layers_n]u64,
            v: [dfc.layers_n]u64,
            started: bool = false,
            from: u64 = 0,
            end: u64 = 0,
            held: [dfc.max_depth]u32 = @splat(0),
            count: usize = 0,

            pub fn init(d: *const C.Driver, ring_len: usize) !Entry {
                const plane = ring_len * dfc.kv_width * 2;
                const total = dfc.layers_n * 2 * plane;
                const buf = try DeviceBuffer.alloc(d, total);
                var k: [dfc.layers_n]u64 = undefined;
                var v: [dfc.layers_n]u64 = undefined;
                for (0..dfc.layers_n) |i| {
                    k[i] = buf.ptr + (2 * i) * plane;
                    v[i] = buf.ptr + (2 * i + 1) * plane;
                }
                return .{ .buf = buf, .k = k, .v = v };
            }

            pub fn reset(e: *Entry) void {
                e.started = false;
                e.from = 0;
                e.end = 0;
                e.count = 0;
            }

            pub fn deinit(e: *Entry) void {
                e.buf.free();
                e.* = undefined;
            }
        };

        pub fn recordCode(r: *const fitq_file.Record) !fq.Code {
            return switch (r.kind) {
                .@"packed" => switch (r.code orelse return error.DrafterCodeUnexpected) {
                    .t2 => .t2,
                    .t2p5 => .t2p5,
                    .t3 => .t3,
                    .t3p5 => .t3p5,
                    .t4 => .t4,
                    .t5 => .t5,
                    .t6 => .t6,
                },
                .plain8 => .plain8,
                else => error.DrafterCodeUnexpected,
            };
        }

        pub const Uploader = struct {
            gpa: std.mem.Allocator,
            d: *const C.Driver,
            s: C.Stream,
            fk: *const fq.Kernels,
            f: *const fitq_file.File,
            buffers: *std.ArrayList(DeviceBuffer),
            stage: ?DeviceBuffer = null,
            ones: ?DeviceBuffer = null,
            signs: std.StringHashMapUnmanaged(u64) = .empty,

            pub fn deinit(u: *Uploader) void {
                if (u.ones) |*b| b.free();
                if (u.stage) |*b| b.free();
                u.signs.deinit(u.gpa);
            }

            fn allocBuf(u: *Uploader, len: usize) !u64 {
                var b = try DeviceBuffer.alloc(u.d, @max(len, 256));
                errdefer b.free();
                try u.buffers.append(u.gpa, b);
                return b.ptr;
            }

            fn uploadBytes(u: *Uploader, bytes: []const u8) !u64 {
                var b = try DeviceBuffer.alloc(u.d, @max(bytes.len, 256));
                errdefer b.free();
                if (bytes.len > 0) try b.upload(0, bytes);
                try u.buffers.append(u.gpa, b);
                return b.ptr;
            }

            pub fn raw(u: *Uploader, name: []const u8, dims: []const usize) !u64 {
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                const t = r.tensor() orelse return error.DFlash2TensorShape;
                if (t.dtype != .bf16 or r.rank != dims.len) return error.DFlash2TensorShape;
                for (dims, 0..) |n, i| if (r.shape[i] != n) return error.DFlash2TensorShape;
                return u.uploadBytes(t.bytes);
            }

            fn uploadSign(u: *Uploader, name: []const u8) !u64 {
                if (u.signs.get(name)) |ptr| return ptr;
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                if (r.kind != .signs or r.parts.bits.len == 0) return error.DFlash2TensorShape;
                const ptr = try u.uploadBytes(r.parts.bits);
                try u.signs.put(u.gpa, name, ptr);
                return ptr;
            }

            pub fn matrix(u: *Uploader, name: []const u8, n: usize, k: usize) !fdense.Mat {
                const r = u.f.record(name) orelse return error.DrafterTensorMissing;
                if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DFlash2TensorShape;
                const code = try recordCode(r);
                const raw_bytes = switch (r.kind) {
                    .@"packed" => r.parts.streams,
                    .plain8 => r.parts.u8,
                    else => return error.DrafterCodeUnexpected,
                };
                if (raw_bytes.len == 0 or r.parts.s_row.len == 0) return error.DFlash2TensorShape;
                if (u.stage == null or u.stage.?.len < raw_bytes.len) {
                    if (u.stage) |*old| {
                        try u.s.synchronize();
                        old.free();
                    }
                    u.stage = try DeviceBuffer.alloc(u.d, @max(alignUp(raw_bytes.len, 256), 256));
                }
                try u.stage.?.upload(0, raw_bytes);
                const w_bytes = try fq.layout(code, @intCast(n), @intCast(k));
                const w_ptr = try u.allocBuf(w_bytes);
                try u.fk.repack(u.s, code, u.stage.?.ptr, @intCast(n), @intCast(k), w_ptr);
                try u.s.synchronize();
                const srow_ptr = try u.uploadBytes(r.parts.s_row);
                const osign_ptr: u64 = if (r.rot_out > 1 and r.parts.out_signs.len > 0)
                    try u.uploadBytes(r.parts.out_signs)
                else
                    0;
                const isign_ptr: u64 = if (r.sign_in) |sn| try u.uploadSign(sn) else 0;
                var m: fq.Matrix = .{
                    .code = code,
                    .w = w_ptr,
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .srow = srow_ptr,
                    .osign = osign_ptr,
                    .unit = if (r.kind == .@"packed") r.unit else 1.0,
                    .rot_in = @intCast(r.rot_in),
                    .rot_out = @intCast(r.rot_out),
                    .vsum = 0,
                };
                if (code.hasVsum()) {
                    const pitch = fq.rowPitch(@intCast(k));
                    if (u.ones == null or u.ones.?.len < pitch) {
                        if (u.ones) |*old| old.free();
                        u.ones = try DeviceBuffer.alloc(u.d, @max(pitch, 256));
                        try u.ones.?.fill8(1, u.s.handle);
                    }
                    const vsum_ptr = try u.allocBuf(fq.host.rows128(@intCast(n)) * 4);
                    try fdense.rowSumsInto(u.s, u.fk, u.ones.?.ptr, m, vsum_ptr);
                    try u.s.synchronize();
                    m.vsum = vsum_ptr;
                }
                return .{ .m = m, .isign = isign_ptr };
            }
        };
    };
}
