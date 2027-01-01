//! Representation compatibility for prompt cache lookups and learned-state reads.

pub fn draftCompatible(s: anytype, e: anytype) bool {
    return draftCompatibleFor(s, e, s.draft_query);
}

pub fn draftCompatibleFor(s: anytype, e: anytype, drafted: bool) bool {
    if (!drafted or !s.representationAware()) return true;
    return e.draftable;
}

pub fn representationAware(s: anytype) bool {
    return if (s.family.vtable.representation_aware) |f| f(s.family.ptr) else false;
}

pub fn representationSufficientFor(s: anytype, e: anytype, at: u32, drafted: bool) bool {
    if (!s.representationAware()) return true;
    return !s.draftableAt(at, drafted) or e.draftable;
}

pub fn draftableAt(s: anytype, at: u32, drafted: bool) bool {
    if (!s.representationAware()) return true;
    if (s.family.vtable.draftable_at) |f| return f(s.family.ptr, at, drafted);
    return true;
}

pub fn savedDraftable(s: anytype, saved: anytype) bool {
    if (!s.representationAware()) return true;
    return if (s.family.vtable.draftable) |f| f(s.family.ptr, saved) else true;
}

pub fn diskDraftCompatible(s: anytype, at: u32) bool {
    return diskDraftCompatibleFor(s, at, s.draft_query);
}

pub fn diskDraftCompatibleFor(s: anytype, at: u32, drafted: bool) bool {
    if (!drafted or !s.representationAware()) return true;
    return if (s.family.vtable.disk_draftable) |f| f(s.family.ptr, at) else true;
}
