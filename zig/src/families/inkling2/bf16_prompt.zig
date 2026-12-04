//! BF16 prompt projections on cuBLASLt: one algorithm per (n, k, output), chosen at a full prompt chunk, K never split.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("pack_weights.zig");

const cublaslt = cuda.cublaslt;
const Buf = cuda.DeviceBuffer;

/// Rows each algorithm is chosen at: a full prompt chunk (engine.prompt_rows); a shorter chunk keeps it.
pub const reference_rows = 2048;
/// Rows from which a BF16 projection runs here: the EXL3 prompt GEMM's bound, above a decode call's 16 rows.
pub const min_rows = @import("prompt_dense.zig").min_rows;
const workspace_bytes = 32 << 20;

/// An algorithm's split-K factor and its reduction scheme.
pub const Config = struct { splitk: c_int, scheme: c_int };

/// Whether an algorithm keeps a row's K sums in one order: split-K 1, no reduction scheme.
pub fn oneOrder(x: Config) bool {
    return x.splitk <= 1 and x.scheme == 0;
}

/// D[rows, n] = X[rows, k] . W[n, k]^T, bf16 in, bf16 or fp32 out with fp32 sums, a row's bits the same at any count.
pub const Bf16Prompt = struct {
    const Key = struct { n: u32, k: u32, f32_out: bool };
    const Plan = struct { lin: cublaslt.Linear, checked: std.AutoHashMapUnmanaged(u64, void) = .empty };

    gpa: std.mem.Allocator,
    lt: *cublaslt.Library, // on the heap: each plan keeps a pointer to it, and the struct moves after its plans are made
    ws: Buf,
    plans: std.AutoHashMapUnmanaged(Key, Plan) = .empty,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) !Bf16Prompt {
        const lt = try gpa.create(cublaslt.Library);
        errdefer gpa.destroy(lt);
        lt.* = try cublaslt.Library.open();
        errdefer lt.close();
        const ws = try Buf.alloc(d, workspace_bytes);
        return .{ .gpa = gpa, .lt = lt, .ws = ws };
    }

    pub fn deinit(p: *Bf16Prompt) void {
        var it = p.plans.valueIterator();
        while (it.next()) |x| {
            x.checked.deinit(p.gpa);
            x.lin.deinit();
        }
        p.plans.deinit(p.gpa);
        p.ws.free();
        p.lt.close();
        p.gpa.destroy(p.lt);
    }

    /// A weight's plans for both outputs, made now so an algorithm that splits K is refused before any request.
    pub fn prepare(p: *Bf16Prompt, w: weights.Bf16Linear) !void {
        _ = try p.plan(w.n, w.k, false);
        _ = try p.plan(w.n, w.k, true);
    }

    pub fn run(p: *Bf16Prompt, s: cuda.Stream, w: weights.Bf16Linear, x: u64, rows: usize, y: u64, out_f32: bool) !void {
        if (rows == 0) return;
        const pl = try p.plan(w.n, w.k, out_f32);
        try setCols(p.lt, &pl.lin, rows);
        if (!pl.checked.contains(rows)) try p.check(pl, w.n, w.k, rows);
        try pl.lin.run(x, w.ptr, y, p.ws.ptr, p.ws.len, s.handle);
    }

    fn plan(p: *Bf16Prompt, n: u32, k: u32, f32_out: bool) !*Plan {
        const got = try p.plans.getOrPut(p.gpa, .{ .n = n, .k = k, .f32_out = f32_out });
        if (got.found_existing) return got.value_ptr;
        errdefer p.plans.removeByPtr(got.key_ptr);
        var lin = try cublaslt.Linear.init(p.lt, reference_rows, n, k, if (f32_out) .f32 else .bf16, workspace_bytes);
        errdefer lin.deinit();
        try accept(p.lt, n, k, lin.algo);
        got.value_ptr.* = .{ .lin = lin };
        try p.check(got.value_ptr, n, k, reference_rows);
        return got.value_ptr;
    }

    /// The algorithm checked at `rows` rows, its workspace counted; a count already checked is not asked again.
    fn check(p: *Bf16Prompt, pl: *Plan, n: u32, k: u32, rows: usize) !void {
        var got = std.mem.zeroes(cublaslt.Heuristic); // read only when the check returned success
        const l = &pl.lin;
        if (p.lt.api.cublasLtMatmulAlgoCheck(l.handle, l.desc, l.a, l.b, l.c, l.c, &l.algo, &got) != 0 or got.state != 0) {
            std.log.err("inkling2: the bf16 (n {d}, k {d}) algorithm does not run {d} rows' product", .{ n, k, rows });
            return error.AlgorithmMismatch;
        }
        if (got.workspace_size > workspace_bytes) return error.WorkspaceTooSmall;
        l.workspace_need = @max(l.workspace_need, got.workspace_size);
        try pl.checked.put(p.gpa, rows, {});
    }
};

/// An algorithm's config as cuBLASLt reads it back; null when it will not say.
fn config(lt: *const cublaslt.Library, algo: cublaslt.Algo) ?Config {
    var c: Config = .{ .splitk = 1, .scheme = 0 };
    if (!attribute(lt, &algo, cublaslt.algo_config_splitk, &c.splitk)) return null;
    if (!attribute(lt, &algo, cublaslt.algo_config_reduction, &c.scheme)) return null;
    return c;
}

fn attribute(lt: *const cublaslt.Library, algo: *const cublaslt.Algo, id: c_int, out: *c_int) bool {
    var written: usize = 0; // cuBLASLt writes a size_t here
    if (lt.api.cublasLtMatmulAlgoConfigGetAttribute(algo, id, out, @sizeOf(c_int), &written) != 0) return false;
    return written == @sizeOf(c_int);
}

/// Refuses an algorithm whose K sums are split or reduced: a prompt chunk's rows must keep a fresh pass's bits.
fn accept(lt: *const cublaslt.Library, n: u32, k: u32, algo: cublaslt.Algo) !void {
    const x = config(lt, algo) orelse return error.SplitKUnreadable;
    if (!oneOrder(x)) {
        std.log.err("inkling2: the bf16 (n {d}, k {d}) algorithm splits K {d} ways with reduction {d}", .{ n, k, x.splitk, x.scheme });
        return error.SplitKAlgorithm;
    }
}

/// Sets a plan's X and D layouts to `rows` rows: cuBLASLt's column-major X is k x rows, D is n x rows.
fn setCols(lt: *const cublaslt.Library, l: *const cublaslt.Linear, rows: usize) !void {
    const cols: u64 = @intCast(rows);
    for ([_]cublaslt.Layout{ l.b, l.c }) |x| try lt.check(lt.api.cublasLtMatrixLayoutSetAttribute(x, cublaslt.layout_cols, &cols, @sizeOf(u64)), "set layout cols");
}

test "bf16 prompt projections keep one K order, choose at a full chunk and leave every decode call to rowdot" {
    try std.testing.expect(oneOrder(.{ .splitk = 1, .scheme = 0 }));
    try std.testing.expect(!oneOrder(.{ .splitk = 4, .scheme = 0 }));
    try std.testing.expect(!oneOrder(.{ .splitk = 1, .scheme = 3 }));
    const engine = @import("engine.zig");
    try std.testing.expectEqual(engine.prompt_rows, reference_rows);
    try std.testing.expect(min_rows > engine.shared_rows);
}
