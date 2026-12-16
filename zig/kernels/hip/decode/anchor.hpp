#pragma once

// Per-(layer, slot) device addresses for deferred anchor GDN replay and rolling conv ring.
struct AnchorSlot {
    unsigned long long conv;
    unsigned long long state;
    unsigned long long samples;
    unsigned long long prev_kept;
    unsigned long long cur_kept;
};

// Device-resident round plan uploaded once per round (inside the HIP graph) for all active slots.
struct AnchorRound {
    const int* first;
    const int* count;
    const int* prev_n;
    const int* prev_idx;
    const AnchorSlot* layer_slots;
};
