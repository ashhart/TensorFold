//! Optional Metal 4.1 NAX and SiOQ v0.9.8 decode pipeline bundles for Qwen4 DenseHi.
const shaders = @import("metal_sioq_sources.zig");

pub fn NaxDense(comptime M: type) type {
    return struct {
        lib: M.Library,
        rot_a8: M.Pipeline,
        hi8: M.Pipeline,
        hi6: M.Pipeline,
        hsq4: M.Pipeline,
        a_i8_buf: M.Buffer,
        a_sc_buf: M.Buffer,

        pub fn load(device: M.Device, cap_elems: usize, max_r: usize) ?@This() {
            if (comptime !@hasDecl(M.Device, "tensorUnits")) return null;
            if (!device.tensorUnits()) return null;
            const lib = M.Library.fromSourceNoLog(device, shaders.hi_nax_metal_source, M.CompileOptions.mlx()) catch return null;
            errdefer lib.deinit();
            const rot_a8 = M.Pipeline.initOptional(device, lib, "q4_hi_rot_quant_a8", false) catch return null;
            errdefer rot_a8.deinit();
            const hi8 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hi8", false) catch return null;
            errdefer hi8.deinit();
            const hi6 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hi6", false) catch return null;
            errdefer hi6.deinit();
            const hsq4 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hsq4", false) catch return null;
            errdefer hsq4.deinit();
            const a_i8_buf = device.buffer(@max(@as(usize, 4096), cap_elems), M.ResourceOptions.private) catch return null;
            errdefer a_i8_buf.deinit();
            const a_sc_buf = device.buffer(@max(@as(usize, 4096), @max(@as(usize, 1), max_r) * 4), M.ResourceOptions.private) catch return null;
            return .{
                .lib = lib,
                .rot_a8 = rot_a8,
                .hi8 = hi8,
                .hi6 = hi6,
                .hsq4 = hsq4,
                .a_i8_buf = a_i8_buf,
                .a_sc_buf = a_sc_buf,
            };
        }

        pub fn deinit(n: *@This()) void {
            n.a_sc_buf.deinit();
            n.a_i8_buf.deinit();
            n.hsq4.deinit();
            n.hi6.deinit();
            n.hi8.deinit();
            n.rot_a8.deinit();
            n.lib.deinit();
        }
    };
}

pub fn V098Decode(comptime M: type) type {
    return struct {
        lib: M.Library,
        hi6_lut64_dec: M.Pipeline,
        hsq4_g16_dec: M.Pipeline,
        slab_dec: M.Pipeline,
        rmsnorm_fwht_i8: M.Pipeline,
        bf16_fwht_i8: M.Pipeline,
        f32_to_bf16: M.Pipeline,
        left_unrot_bf16: M.Pipeline,
        act_i8_buf: M.Buffer,
        act_sc_buf: M.Buffer,
        out_f32_buf: M.Buffer,
        out_f32_cap: usize,

        pub fn load(device: M.Device, max_k: usize, max_n: usize) !@This() {
            const lib = try M.Library.fromSource(device, shaders.hi_v098_decode_metal_source, .{
                .math_mode = .safe,
                .language = M.CompileOptions.mlx().language,
                .math_functions = .precise,
            });
            errdefer lib.deinit();
            const hi6_lut64_dec = try M.Pipeline.init(device, lib, "k_sioq_hi6_lut64_decode", false);
            errdefer hi6_lut64_dec.deinit();
            const hsq4_g16_dec = try M.Pipeline.init(device, lib, "k_sioq_hsq4_g16_decode", false);
            errdefer hsq4_g16_dec.deinit();
            const slab_dec = try M.Pipeline.init(device, lib, "k_sioq_slab_trellis_decode", false);
            errdefer slab_dec.deinit();
            const rmsnorm_fwht_i8 = try M.Pipeline.init(device, lib, "k_sioq_rmsnorm_fwht128_quant_i8_blk128", false);
            errdefer rmsnorm_fwht_i8.deinit();
            const bf16_fwht_i8 = try M.Pipeline.init(device, lib, "q4_sioq_bf16_fwht_quant_i8", false);
            errdefer bf16_fwht_i8.deinit();
            const f32_to_bf16 = try M.Pipeline.init(device, lib, "q4_sioq_f32_to_bf16", false);
            errdefer f32_to_bf16.deinit();
            const left_unrot_bf16 = try M.Pipeline.init(device, lib, "q4_sioq_fwht128_left_unrot_bf16", false);
            errdefer left_unrot_bf16.deinit();

            const act_i8_buf = try device.buffer(@max(@as(usize, 4096), 8 * @max(@as(usize, 128), max_k)), M.ResourceOptions.private);
            errdefer act_i8_buf.deinit();
            const act_sc_buf = try device.buffer(@max(@as(usize, 4096), 8 * (@max(@as(usize, 128), max_k) / 128) * @sizeOf(f32)), M.ResourceOptions.private);
            errdefer act_sc_buf.deinit();
            const out_cap = @max(@as(usize, 1024), 8 * @max(@as(usize, 128), max_n));
            const out_f32_buf = try device.buffer(out_cap * @sizeOf(f32), M.ResourceOptions.private);
            return .{
                .lib = lib,
                .hi6_lut64_dec = hi6_lut64_dec,
                .hsq4_g16_dec = hsq4_g16_dec,
                .slab_dec = slab_dec,
                .rmsnorm_fwht_i8 = rmsnorm_fwht_i8,
                .bf16_fwht_i8 = bf16_fwht_i8,
                .f32_to_bf16 = f32_to_bf16,
                .left_unrot_bf16 = left_unrot_bf16,
                .act_i8_buf = act_i8_buf,
                .act_sc_buf = act_sc_buf,
                .out_f32_buf = out_f32_buf,
                .out_f32_cap = out_cap,
            };
        }

        pub fn deinit(v: *@This()) void {
            v.out_f32_buf.deinit();
            v.act_sc_buf.deinit();
            v.act_i8_buf.deinit();
            v.left_unrot_bf16.deinit();
            v.f32_to_bf16.deinit();
            v.bf16_fwht_i8.deinit();
            v.rmsnorm_fwht_i8.deinit();
            v.slab_dec.deinit();
            v.hsq4_g16_dec.deinit();
            v.hi6_lut64_dec.deinit();
            v.lib.deinit();
        }
    };
}

pub fn tryProjectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    if (matrices.len == 0 or matrices.len > 8 or matrices[0].sioq_hi_id == 0) return false;
    var ids: [8]usize = undefined;
    for (matrices, 0..) |m, i| {
        if (m.sioq_hi_id == 0) return false;
        ids[i] = m.sioq_hi_id - 1;
    }
    const hi = if (g.sioq_hi) |*v| v else return error.Qwen4RoutedLayer;
    return hi.projectPacked(try g.encoder(), ids[0..matrices.len], x, out);
}
