//! Q4 projection dispatch; trimmed prefill retains the original chunk kernel and accumulation policy.
const cuda = @import("cuda");
pub const exact_verify_rows: u32 = 128;

pub fn launchGemm(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    w_mma: u64,
    w_so: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    out_f32: bool,
) !void {
    return o.launchGemmEx(s, x, w_mma, w_so, out, 0, m, n, k, out_f32, 1);
}

pub fn launchGemmEx(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    w_mma: u64,
    w_so: u64,
    out: u64,
    splitk_buf: u64,
    m: u32,
    n: u32,
    k: u32,
    out_f32: bool,
    req_splits: u32,
) !void {
    return o.launchGemmExRows(s, x, w_mma, w_so, out, splitk_buf, m, n, k, out_f32, req_splits, m);
}

pub fn launchGemmExRows(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    w_mma: u64,
    w_so: u64,
    out: u64,
    splitk_buf: u64,
    m: u32,
    n: u32,
    k: u32,
    out_f32: bool,
    req_splits: u32,
    dispatch_rows: u32,
) !void {
    if (m == 0 or n == 0 or k == 0) return;
    const splits: u32 = if (@max(m, dispatch_rows) <= exact_verify_rows and splitk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
    const dst: u64 = if (splits > 1) splitk_buf else out;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(w_mma);
    a.add(w_so);
    a.add(dst);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intFromBool(out_f32)));
    a.add(@as(i32, @intCast(splits)));
    if (dispatch_rows > 16) {
        const gx: u32 = (m + 63) >> 6;
        const gy: u32 = (n + 63) >> 6;
        try cuda.launch.launch(o.gemm_mma_m64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 128 } }, s, &a);
    } else if (n >= 32768 and splits == 1) {
        const gx: u32 = (n + 127) >> 7;
        const gy: u32 = (m + 15) >> 4;
        try cuda.launch.launch(o.gemm_mma, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
    } else {
        const gx: u32 = (n + 63) >> 6;
        const gy: u32 = (m + 15) >> 4;
        try cuda.launch.launch(o.gemm_mma_bn64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
    }
    if (splits > 1) {
        const elems: i64 = @as(i64, m) * @as(i64, n);
        const gx_r: u32 = @intCast((@as(u64, @intCast(elems)) + 255) >> 8);
        var ar: cuda.Args = .{};
        ar.add(splitk_buf);
        ar.add(out);
        ar.add(elems);
        ar.add(@as(i32, @intCast(splits)));
        ar.add(@as(i32, @intFromBool(out_f32)));
        try cuda.launch.launch(o.splitk_reduce, .{ .grid = .{ .x = gx_r }, .block = .{ .x = 256 } }, s, &ar);
    }
}

/// Launch GEMM into `splitk_buf` without reduction when `m <= 128` and `splits > 1`; returns effective splits.
pub fn launchGemmRawSplitk(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    w_mma: u64,
    w_so: u64,
    out: u64,
    splitk_buf: u64,
    m: u32,
    n: u32,
    k: u32,
    out_f32: bool,
    req_splits: u32,
) !u32 {
    if (m == 0 or n == 0 or k == 0) return 1;
    const splits: u32 = if (m <= exact_verify_rows and splitk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
    const dst: u64 = if (splits > 1) splitk_buf else out;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(w_mma);
    a.add(w_so);
    a.add(dst);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intFromBool(out_f32)));
    a.add(@as(i32, @intCast(splits)));
    if (m > 16) {
        const gx: u32 = (m + 63) >> 6;
        const gy: u32 = (n + 63) >> 6;
        try cuda.launch.launch(o.gemm_mma_m64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 128 } }, s, &a);
    } else {
        const gx: u32 = (n + 63) >> 6;
        const gy: u32 = (m + 15) >> 4;
        try cuda.launch.launch(o.gemm_mma_bn64, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
    }
    return splits;
}

pub fn launchQkvg(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    wq: u64,
    soq: u64,
    oq: u64,
    nq: u32,
    wk: u64,
    sok: u64,
    ok: u64,
    nk: u32,
    wv: u64,
    sov: u64,
    ov: u64,
    nv: u32,
    wg: u64,
    sog: u64,
    og: u64,
    ng: u32,
    m: u32,
    k: u32,
) !void {
    return o.launchQkvgEx(s, x, wq, soq, oq, nq, wk, sok, ok, nk, wv, sov, ov, nv, wg, sog, og, ng, 0, m, k, 1);
}

pub fn launchQkvgEx(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    wq: u64,
    soq: u64,
    oq: u64,
    nq: u32,
    wk: u64,
    sok: u64,
    ok: u64,
    nk: u32,
    wv: u64,
    sov: u64,
    ov: u64,
    nv: u32,
    wg: u64,
    sog: u64,
    og: u64,
    ng: u32,
    sk_buf: u64,
    m: u32,
    k: u32,
    req_splits: u32,
) !void {
    return o.launchQkvgExRows(s, x, wq, soq, oq, nq, wk, sok, ok, nk, wv, sov, ov, nv, wg, sog, og, ng, sk_buf, m, k, req_splits, m);
}

pub fn launchQkvgExRows(
    o: anytype,
    s: cuda.Stream,
    x: u64,
    wq: u64,
    soq: u64,
    oq: u64,
    nq: u32,
    wk: u64,
    sok: u64,
    ok: u64,
    nk: u32,
    wv: u64,
    sov: u64,
    ov: u64,
    nv: u32,
    wg: u64,
    sog: u64,
    og: u64,
    ng: u32,
    sk_buf: u64,
    m: u32,
    k: u32,
    req_splits: u32,
    dispatch_rows: u32,
) !void {
    if (m == 0) return;
    const splits: u32 = if (@max(m, dispatch_rows) <= exact_verify_rows and sk_buf != 0 and req_splits > 1 and (k >> 8) >= req_splits) req_splits else 1;
    if (dispatch_rows > 16 and splits > 1 and ng > 0) {
        if (nq > 0) try launchGemmExRows(o, s, x, wq, soq, oq, sk_buf, m, nq, k, false, req_splits, dispatch_rows);
        if (nk > 0) try launchGemmExRows(o, s, x, wk, sok, ok, sk_buf, m, nk, k, false, req_splits, dispatch_rows);
        if (nv > 0) try launchGemmExRows(o, s, x, wv, sov, ov, sk_buf, m, nv, k, false, req_splits, dispatch_rows);
        try launchGemmExRows(o, s, x, wg, sog, og, sk_buf, m, ng, k, false, req_splits, dispatch_rows);
        return;
    }
    if (dispatch_rows > exact_verify_rows or (dispatch_rows > 16 and splits == 1)) {
        const gy_p: u32 = ((nq + 63) >> 6) + ((nk + 63) >> 6) + ((nv + 63) >> 6) + ((ng + 63) >> 6);
        const gx_p: u32 = (m + 63) >> 6;
        var ap: cuda.Args = .{};
        ap.add(x);
        ap.add(wq);
        ap.add(soq);
        ap.add(oq);
        ap.add(@as(i32, @intCast(nq)));
        ap.add(wk);
        ap.add(sok);
        ap.add(ok);
        ap.add(@as(i32, @intCast(nk)));
        ap.add(wv);
        ap.add(sov);
        ap.add(ov);
        ap.add(@as(i32, @intCast(nv)));
        ap.add(wg);
        ap.add(sog);
        ap.add(og);
        ap.add(@as(i32, @intCast(ng)));
        ap.add(@as(i32, @intCast(m)));
        ap.add(@as(i32, @intCast(k)));
        try cuda.launch.launch(o.qkvg_m64, .{ .grid = .{ .x = gx_p, .y = gy_p }, .block = .{ .x = 128 } }, s, &ap);
        return;
    }
    const gx: u32 = ((nq + 63) >> 6) + ((nk + 63) >> 6) + ((nv + 63) >> 6) + ((ng + 63) >> 6);
    const gy: u32 = (m + 15) >> 4;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(wq);
    a.add(soq);
    a.add(oq);
    a.add(@as(i32, @intCast(nq)));
    a.add(wk);
    a.add(sok);
    a.add(ok);
    a.add(@as(i32, @intCast(nk)));
    a.add(wv);
    a.add(sov);
    a.add(ov);
    a.add(@as(i32, @intCast(nv)));
    a.add(wg);
    a.add(sog);
    a.add(og);
    a.add(@as(i32, @intCast(ng)));
    a.add(sk_buf);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intCast(splits)));
    try cuda.launch.launch(o.qkvg_mma, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 256 } }, s, &a);
    if (splits > 1) {
        const n4: u32 = (nq + nk + nv + ng) >> 2;
        const gx_r: u32 = (n4 + 255) >> 8;
        var ar: cuda.Args = .{};
        ar.add(sk_buf);
        ar.add(oq);
        ar.add(@as(i32, @intCast(nq)));
        ar.add(ok);
        ar.add(@as(i32, @intCast(nk)));
        ar.add(ov);
        ar.add(@as(i32, @intCast(nv)));
        ar.add(og);
        ar.add(@as(i32, @intCast(ng)));
        ar.add(@as(i32, @intCast(m)));
        ar.add(@as(i32, @intCast(splits)));
        try cuda.launch.launch(o.qkvg_splitk_reduce, .{ .grid = .{ .x = gx_r, .y = m }, .block = .{ .x = 256 } }, s, &ar);
    }
}
