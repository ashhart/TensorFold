//! Drain-gated owner reset and teardown shared by Model, Context, C API, and host lifetime tests.

/// Releases a retained temporary splice buffer only once no committed GPU work remains pending.
pub fn releaseRetainedSplice(model: anytype) bool {
    if (!@hasField(@TypeOf(model.*), "retained_splice_buf")) return true;
    const buf = model.retained_splice_buf orelse return true;
    if (model.ctx.hasPendingWork()) return false;
    model.retained_splice_buf = null;
    model.ctx.freeBuffer(buf);
    return true;
}

/// Resets recurrent state only when the context is proven idle and unpoisoned; a refusal stays owed until one succeeds.
pub fn resetModel(model: anytype) bool {
    if (!model.ctx.canReset()) {
        model.reset_owed = true;
        return false;
    }
    _ = releaseRetainedSplice(model);
    @memset(model.gdn_state_buf.ptr[0..model.gdn_state_buf.len], 0);
    @memset(model.gdn_hist_buf.ptr[0..model.gdn_hist_buf.len], 0);
    @memset(model.gdn_hist_alt_buf.ptr[0..model.gdn_hist_alt_buf.len], 0);
    if (model.c.arch == .nemotron_h) {
        @memset(model.mamba_state_buf.ptr[0..model.mamba_state_buf.len], 0);
        @memset(model.mamba_hist_buf.ptr[0..model.mamba_hist_buf.len], 0);
        @memset(model.mamba_hist_alt_buf.ptr[0..model.mamba_hist_alt_buf.len], 0);
    }
    if (model.c.is_lfm) {
        @memset(model.lfm_hist_buf.ptr[0..model.lfm_hist_buf.len], 0);
    }
    model.pos = 0;
    model.reset_owed = false;
    return true;
}

/// Request-start reset that returns its refusal, so a caller cannot go on to stage over unproven or poisoned work.
pub fn resetChecked(model: anytype) error{ResetRefused}!void {
    if (!resetModel(model)) return error.ResetRefused;
}

/// Admits a staging or shared-state write only after proven GPU completion, no latched stage error and no owed reset.
pub fn admitStaging(model: anytype) error{ ModelBusy, ResetOwed }!void {
    if (!model.ctx.canReset()) return error.ModelBusy;
    if (model.reset_owed) return error.ResetOwed;
}

/// Frees model buffers/fences/pipelines/weights only after proven GPU completion; retains all resources on timeout.
pub fn deinitModel(model: anytype, timeout_ms: u64) bool {
    if (!model.ctx.ensureDrained(timeout_ms)) return false;
    _ = releaseRetainedSplice(model);
    model.freeScratch();
    model.fence.deinit();
    model.p.deinit();
    model.w.deinit();
    return true;
}

/// Destroys all C-API engine children, model, context and engine handle only after proven GPU completion.
pub fn deinitEngine(e: anytype, timeout_ms: u64) bool {
    if (!e.ctx.ensureDrained(timeout_ms)) return false;
    if (e.vision) |*v| v.deinit();
    if (@hasField(@TypeOf(e.*), "prefix_cache")) if (e.prefix_cache) |*pc| pc.deinit();
    if (e.fork_engine) |*fe| fe.deinit();
    if (e.dflash_dec) |*dd| dd.deinit();
    if (e.dflash) |*d| d.deinit();
    if (e.ergo_dspark) |*ed| ed.deinit();
    if (e.cross_dec) |*cd| cd.deinit();
    if (e.cross_model) |*cm| cm.deinit();
    e.copy_dec.deinit();
    e.model.deinit();
    e.tok.deinit();
    e.ctx.deinit();
    e.a.destroy(e);
    return true;
}

/// Releases Metal context handles only after constant teardown proves GPU drain; retains handles on timeout.
pub fn deinitContext(life: anytype, hooks: anytype, timeout_ms: u64) bool {
    if (!life.teardownConstants(hooks, timeout_ms)) return false;
    hooks.releaseHandles();
    return true;
}
