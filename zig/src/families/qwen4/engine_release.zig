//! Drain published page tables before returning a paged request lease.
pub fn releaseDrained(e: anytype, slot: anytype) !void {
    if (slot.state.paged != null) {
        // Drain prefix adoption and table writes before dropping the lease for requeue.
        e.backend.drain() catch |err| {
            e.fail();
            return err;
        };
    }
    slot.state.clearPagedLane();
    slot.state.vision = null;
    slot.leased = false;
    slot.has_logits = false;
    slot.phase.reset();
}
