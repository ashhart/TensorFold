---- MODULE gdn_rollback_ring ----
EXTENDS Naturals, Sequences, FiniteSets

\* Clean-room TLA+ specification of TensorFold's hybrid GDN/SSM recurrent-state
\* rollback ring and cross-host speculative verify retransmission idempotence.
\* Together, (MAX_POS, MAX_EPOCH, RING_CAP, MAX_DRAFT, TOKENS) make the reachable
\* state graph strictly finite, including repeated zero-progress rejections.

CONSTANTS
    RING_CAP,     \* Number of recurrent-state checkpoint slots (must exceed MAX_DRAFT)
    MAX_DRAFT,    \* Maximum unverified speculative tokens in flight
    MAX_POS,      \* Bounded sequence horizon for finite-state model checking
    MAX_EPOCH,    \* Bounded verify-commit epoch horizon (bounds zero-progress rejections)
    TOKENS        \* Finite token alphabet (e.g. {0, 1})

ASSUME
    /\ RING_CAP \in Nat /\ RING_CAP >= 2
    /\ MAX_DRAFT \in Nat /\ MAX_DRAFT >= 1
    /\ RING_CAP > MAX_DRAFT
    /\ MAX_POS \in Nat /\ MAX_POS >= 1
    /\ MAX_EPOCH \in Nat /\ MAX_EPOCH >= 1

VARIABLES
    committed_pos,   \* Confirmed target-verified token position
    spec_pos,        \* Current speculative frontier (committed_pos <= spec_pos)
    history,         \* Sequence of active tokens of length spec_pos
    ring,            \* Function 0..(RING_CAP-1) -> [valid, pos, digest]
    coord_epoch,     \* Coordinator monotonically increasing verify-commit epoch
    worker_epoch,    \* Last verify-commit epoch applied by worker
    inflight         \* Bag/set of cross-host verify packets (may duplicate/reorder)

vars == <<committed_pos, spec_pos, history, ring, coord_epoch, worker_epoch, inflight>>

\* Deterministic canonical recurrent-state abstraction: the exact prefix sequence.
CanonicalState(seq) == seq

SlotOf(p) == p % RING_CAP

Init ==
    /\ committed_pos = 0
    /\ spec_pos = 0
    /\ history = <<>>
    /\ ring = [s \in 0..(RING_CAP - 1) |->
                IF s = 0
                THEN [valid |-> TRUE, pos |-> 0, digest |-> <<>>]
                ELSE [valid |-> FALSE, pos |-> 0, digest |-> <<>>]]
    /\ coord_epoch = 0
    /\ worker_epoch = 0
    /\ inflight = {}

\* Draft one speculative token, writing its recurrent checkpoint into the ring.
DraftStep(tok) ==
    /\ tok \in TOKENS
    /\ spec_pos - committed_pos < MAX_DRAFT
    /\ spec_pos < MAX_POS
    /\ LET next_p == spec_pos + 1
           next_h == Append(history, tok)
           slot == SlotOf(next_p)
       IN /\ slot /= SlotOf(committed_pos)
          /\ spec_pos' = next_p
          /\ history' = next_h
          /\ ring' = [ring EXCEPT ![slot] =
                        [valid |-> TRUE, pos |-> next_p, digest |-> CanonicalState(next_h)]]
          /\ UNCHANGED <<committed_pos, coord_epoch, worker_epoch, inflight>>

\* Coordinator emits a speculative verify commit for accept_len drafted tokens
\* plus an optional bonus token.
EmitVerifyCommit(accept_len, has_bonus, bonus_tok) ==
    /\ accept_len \in 0..(spec_pos - committed_pos)
    /\ has_bonus \in BOOLEAN
    /\ bonus_tok \in TOKENS
    /\ committed_pos + accept_len + (IF has_bonus THEN 1 ELSE 0) <= MAX_POS
    /\ coord_epoch < MAX_EPOCH
    /\ coord_epoch = worker_epoch
    /\ LET pkt == [epoch |-> coord_epoch + 1,
                   base_pos |-> committed_pos,
                   accept_len |-> accept_len,
                   has_bonus |-> has_bonus,
                   bonus_tok |-> bonus_tok]
       IN /\ coord_epoch' = coord_epoch + 1
          /\ inflight' = inflight \cup {pkt}
          /\ UNCHANGED <<committed_pos, spec_pos, history, ring, worker_epoch>>

\* Worker applies a fresh verify packet: restores ring checkpoint at
\* committed_pos + accept_len, optionally steps bonus_tok, and advances commit.
ApplyVerifyPacket(pkt) ==
    /\ pkt \in inflight
    /\ pkt.base_pos = committed_pos
    /\ pkt.epoch = worker_epoch + 1
    /\ pkt.accept_len <= spec_pos - committed_pos
    /\ LET keep_pos == committed_pos + pkt.accept_len
           keep_slot == SlotOf(keep_pos)
           restored == ring[keep_slot].digest
           new_pos == IF pkt.has_bonus THEN keep_pos + 1 ELSE keep_pos
           new_hist == IF pkt.has_bonus THEN Append(restored, pkt.bonus_tok) ELSE restored
           new_slot == SlotOf(new_pos)
       IN /\ ring[keep_slot].valid
          /\ ring[keep_slot].pos = keep_pos
          /\ committed_pos' = new_pos
          /\ spec_pos' = new_pos
          /\ history' = new_hist
          /\ worker_epoch' = pkt.epoch
          /\ ring' = IF pkt.has_bonus
                     THEN [ring EXCEPT ![new_slot] =
                            [valid |-> TRUE, pos |-> new_pos, digest |-> CanonicalState(new_hist)]]
                     ELSE ring
          /\ UNCHANGED <<coord_epoch, inflight>>

\* Duplicate or stale cross-host verify retransmission is an idempotent no-op.
VerifyRetransmitNoOp(pkt) ==
    /\ pkt \in inflight
    /\ (pkt.epoch <= worker_epoch \/ pkt.base_pos /= committed_pos)
    /\ UNCHANGED vars

\* Full rejection (accept_len = 0, no bonus) restores committed_pos anchor directly.
FullReject ==
    /\ spec_pos > committed_pos
    /\ coord_epoch = worker_epoch
    /\ LET anchor == SlotOf(committed_pos)
       IN /\ ring[anchor].valid
          /\ ring[anchor].pos = committed_pos
          /\ spec_pos' = committed_pos
          /\ history' = ring[anchor].digest
          /\ UNCHANGED <<committed_pos, ring, coord_epoch, worker_epoch, inflight>>

Next ==
    \/ \E tok \in TOKENS : DraftStep(tok)
    \/ \E a \in 0..MAX_DRAFT, hb \in BOOLEAN, bt \in TOKENS : EmitVerifyCommit(a, hb, bt)
    \/ \E pkt \in inflight : ApplyVerifyPacket(pkt)
    \/ \E pkt \in inflight : VerifyRetransmitNoOp(pkt)
    \/ FullReject

Spec == Init /\ [][Next]_vars

\* Safety Invariants

TypeOK ==
    /\ committed_pos \in 0..MAX_POS
    /\ spec_pos \in 0..MAX_POS
    /\ Len(history) = spec_pos
    /\ coord_epoch \in 0..MAX_EPOCH
    /\ worker_epoch \in 0..MAX_EPOCH
    /\ worker_epoch <= coord_epoch
    /\ Cardinality(inflight) <= MAX_EPOCH

WindowBounds ==
    /\ committed_pos <= spec_pos
    /\ spec_pos - committed_pos <= MAX_DRAFT

CommittedAnchorIntact ==
    LET s == SlotOf(committed_pos)
    IN /\ ring[s].valid
       /\ ring[s].pos = committed_pos
       /\ ring[s].digest = CanonicalState(SubSeq(history, 1, committed_pos))

RollbackBitExact ==
    \A k \in committed_pos..spec_pos :
        LET s == SlotOf(k)
        IN /\ ring[s].valid
           /\ ring[s].pos = k
           /\ ring[s].digest = CanonicalState(SubSeq(history, 1, k))

RetransmitIdempotent ==
    \A pkt \in inflight :
        pkt.epoch <= worker_epoch =>
            (committed_pos >= pkt.base_pos + pkt.accept_len)

====
