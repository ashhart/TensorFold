//! Diffusion-local launcher for upstream GQA=4 causal prefill attention (prefill_attention.cu).
const cuda = @import("cuda");

const pattn_g4_sym = "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
const pattn_smem: u32 = 8 * 32 * 16 * 16;

pub const CausalGqa4 = struct {
    mod: cuda.Module,
    fn_g4: cuda.Function,

    pub fn load(d: *const cuda.Driver) !CausalGqa4 {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.prefill_attention);
        errdefer mod.unload();
        const f = try mod.function(pattn_g4_sym);
        try f.allowDynamicShared(pattn_smem);
        return .{ .mod = mod, .fn_g4 = f };
    }

    pub fn unload(a: *CausalGqa4) void {
        a.mod.unload();
    }

    pub fn run(a: *const CausalGqa4, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, w: usize, h: usize, hk: usize, scale: f32) !void {
        if (w == 0) return;
        const g: usize = @divExact(h, hk);
        if (g != 4) return error.UnsupportedShape;
        var args: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, out }) |p| args.add(p);
        for ([_]usize{ p0, w, h, hk, g }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(scale);
        args.add(@as(u64, 0));
        args.add(@as(i64, 0));
        const rows_per_block: usize = 32;
        const gx: u32 = @intCast((w + rows_per_block - 1) / rows_per_block);
        try cuda.launch.launch(a.fn_g4, .{ .grid = .{ .x = gx, .y = @intCast(hk) }, .block = .{ .x = 256 }, .shared = pattn_smem }, s, &args);
    }
};
