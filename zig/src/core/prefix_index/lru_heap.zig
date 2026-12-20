//! Lazy min-heap of unpinned slots keyed by (touch tick, physical id); popped entries are re-validated.
const std = @import("std");

pub const Item = struct { tick: u64, phys: u64, slot_idx: u32 };

fn less(a: Item, b: Item) bool {
    if (a.tick != b.tick) return a.tick < b.tick;
    if (a.phys != b.phys) return a.phys < b.phys;
    return a.slot_idx < b.slot_idx;
}

// A heap item still names a live unpinned entry iff the slot kept the pushed key.
fn keep(index: anytype, item: Item) bool {
    const slot = index.arena[item.slot_idx];
    return slot.active and slot.entry.ref_count == 0 and
        slot.entry.last_touch_tick == item.tick and
        slot.entry.physical_block_id == item.phys;
}

fn itemFor(index: anytype, slot_idx: u32) Item {
    const entry = index.arena[slot_idx].entry;
    return .{ .tick = entry.last_touch_tick, .phys = entry.physical_block_id, .slot_idx = slot_idx };
}

/// Push the slot's current key onto the index's LRU heap.
pub fn pushItem(index: anytype, slot_idx: u32) void {
    index.lru_heap.push(index, itemFor(index, slot_idx));
}

/// Mark the slot unpinned: count it and push its LRU key.
pub fn trackUnpinned(index: anytype, slot_idx: u32) void {
    index.unpinned_count += 1;
    pushItem(index, slot_idx);
}

/// Drop one ref; a slot that reaches zero joins the unpinned set.
pub fn releaseRef(index: anytype, slot_idx: u32) void {
    const entry = &index.arena[slot_idx].entry;
    entry.ref_count -= 1;
    if (entry.ref_count == 0) trackUnpinned(index, slot_idx);
}

/// Test door: set ref_count directly while keeping the unpinned set consistent.
pub fn forceRefCountForTest(index: anytype, slot_idx: u32, ref_count: u32) void {
    const entry = &index.arena[slot_idx].entry;
    if (entry.ref_count == 0) index.unpinned_count -= 1;
    if (ref_count == 0) trackUnpinned(index, slot_idx);
    entry.ref_count = ref_count;
}

/// Test door: forge an unpinned slot at `tick` while keeping the unpinned set consistent.
pub fn forceUnpinnedForTest(index: anytype, slot_idx: u32, tick: u64) void {
    const entry = &index.arena[slot_idx].entry;
    if (entry.ref_count != 0) index.unpinned_count += 1;
    entry.ref_count = 0;
    entry.last_touch_tick = tick;
    pushItem(index, slot_idx);
}

/// Binary min-heap over a caller buffer sized 2x max_entries; full pushes compact stale entries first.
pub const Heap = struct {
    items: []Item,
    len: usize = 0,

    pub fn push(self: *Heap, index: anytype, item: Item) void {
        if (self.len == self.items.len) self.compact(index);
        self.items[self.len] = item;
        self.siftUp(self.len);
        self.len += 1;
    }

    pub fn pop(self: *Heap) Item {
        const top = self.items[0];
        self.len -= 1;
        self.items[0] = self.items[self.len];
        if (self.len > 0) self.siftDown(0);
        return top;
    }

    /// Drops stale entries and restores heap order after a mass key change.
    pub fn compact(self: *Heap, index: anytype) void {
        var w: usize = 0;
        for (self.items[0..self.len]) |item| {
            if (keep(index, item)) {
                self.items[w] = item;
                w += 1;
            }
        }
        self.len = w;
        self.heapify();
    }

    /// Pops stale items and same-`skip_epoch` entries (stashed in `stash`, pushed back on exit).
    pub fn evictOne(self: *Heap, index: anytype, skip_epoch: u64, stash: []u32) ?Item {
        var stashed: usize = 0;
        defer for (stash[0..stashed]) |slot_idx| self.push(index, itemFor(index, slot_idx));
        while (self.len > 0) {
            const item = self.pop();
            if (!keep(index, item)) continue;
            if (skip_epoch != 0 and index.arena[item.slot_idx].insert_epoch == skip_epoch) {
                stash[stashed] = item.slot_idx;
                stashed += 1;
                continue;
            }
            return item;
        }
        return null;
    }

    fn heapify(self: *Heap) void {
        var i = self.len / 2;
        while (i > 0) {
            i -= 1;
            self.siftDown(i);
        }
    }

    fn siftUp(self: *Heap, start: usize) void {
        var c = start;
        while (c > 0) {
            const p = (c - 1) / 2;
            if (!less(self.items[c], self.items[p])) break;
            const t = self.items[c];
            self.items[c] = self.items[p];
            self.items[p] = t;
            c = p;
        }
    }

    fn siftDown(self: *Heap, start: usize) void {
        var p = start;
        while (true) {
            var m = p;
            const l = 2 * p + 1;
            const r = 2 * p + 2;
            if (l < self.len and less(self.items[l], self.items[m])) m = l;
            if (r < self.len and less(self.items[r], self.items[m])) m = r;
            if (m == p) break;
            const t = self.items[p];
            self.items[p] = self.items[m];
            self.items[m] = t;
            p = m;
        }
    }
};
