//! Where a GLM prompt pass resumes; kept DFlash rings retain their own restored origin.
const fw = @import("cuda_forward.zig");
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const Resume = @import("cuda_engine_types.zig").Resume;

/// Where a prompt pass of `len` ids starts: 0, or `from`'s position with its kept state restored.
pub fn prefillStart(e: *@import("cuda_engine.zig").Engine, len: usize, from: ?Resume) !usize {
    if (len == 0 or len + fw.window_rows >= e.cur.st.capacity) return error.PromptTooLong;
    const r = from orelse return 0;
    if (r.at == 0 or r.at >= len or !prompt_cuts.coldCut(len, e.cur.cuts.items, r.at)) return error.BadResume;
    const ring = if (e.snaps.get(r.id)) |s| s.drafter_from != null else false; // DFlash2's context kept with it
    try e.restoreState(r.id);
    if (!ring) if (e.drafter) |dr| try dr.restart(e.slot, r.at); // the rows before it were never tapped
    return r.at;
}
