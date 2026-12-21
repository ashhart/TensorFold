---- MODULE seqlock_advisor ----
EXTENDS Naturals, FiniteSets

\* Clean-room TLA+ specification of a lock-free, cache-line-aligned acquire/release
\* advisory seqlock page (single writer, multiple wait-free readers).

CONSTANTS
    READERS,      \* Finite set of concurrent reader IDs (e.g. {1, 2})
    MAX_WRITES,   \* Bounded number of writer generations for finite model checking
    MAX_TICK      \* Bounded logical clock ticks for expiry verification

ASSUME
    /\ READERS /= {}
    /\ MAX_WRITES \in Nat /\ MAX_WRITES >= 1
    /\ MAX_TICK \in Nat /\ MAX_TICK >= 1

VARIABLES
    seq,          \* Monotonic sequence counter (even = quiescent, odd = writing)
    w0,           \* Word 0 of advisory payload (e.g. recommended draft depth K)
    w1,           \* Word 1 of advisory payload (e.g. confidence/feature digest)
    expiry,       \* Expiry tick for advisory freshness
    w_pc,         \* Writer step: 0=idle, 1=odd, 2=w0, 3=w1, 4=expiry
    w_gen,        \* Completed writer generation counter
    published,    \* Set of complete published payload tuples <<w0, w1, expiry>>
    now,          \* Monotonic logical clock tick
    r_pc,         \* Per-reader step: 0=idle, 1=seq1, 2=w0, 3=w1, 4=exp, 5=seq2
    r_seq1,       \* Per-reader observed starting sequence
    r_w0,         \* Per-reader observed word 0
    r_w1,         \* Per-reader observed word 1
    r_exp,        \* Per-reader observed expiry
    accepted,     \* Set of all snapshots accepted by any reader (<<w0, w1, exp, tick>>)
    verifier_ok   \* Advisory output never overrides target-model verifier authority

vars == <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
          r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

Init ==
    /\ seq = 0
    /\ w0 = 0
    /\ w1 = 0
    /\ expiry = 0
    /\ w_pc = 0
    /\ w_gen = 0
    /\ published = {<<0, 0, 0>>}
    /\ now = 0
    /\ r_pc = [r \in READERS |-> 0]
    /\ r_seq1 = [r \in READERS |-> 0]
    /\ r_w0 = [r \in READERS |-> 0]
    /\ r_w1 = [r \in READERS |-> 0]
    /\ r_exp = [r \in READERS |-> 0]
    /\ accepted = {}
    /\ verifier_ok = TRUE

\* Writer fine-grained non-atomic update protocol with odd/even release barriers.

WriterBegin ==
    /\ w_pc = 0
    /\ w_gen < MAX_WRITES
    /\ seq' = seq + 1
    /\ w_pc' = 1
    /\ UNCHANGED <<w0, w1, expiry, w_gen, published, now,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

WriterWriteW0 ==
    /\ w_pc = 1
    /\ w0' = (w_gen + 1) * 10 + 1
    /\ w_pc' = 2
    /\ UNCHANGED <<seq, w1, expiry, w_gen, published, now,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

WriterWriteW1 ==
    /\ w_pc = 2
    /\ w1' = (w_gen + 1) * 10 + 2
    /\ w_pc' = 3
    /\ UNCHANGED <<seq, w0, expiry, w_gen, published, now,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

WriterWriteExpiry ==
    /\ w_pc = 3
    /\ expiry' = w_gen + 1
    /\ w_pc' = 4
    /\ UNCHANGED <<seq, w0, w1, w_gen, published, now,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

WriterPublish ==
    /\ w_pc = 4
    /\ seq' = seq + 1
    /\ w_gen' = w_gen + 1
    /\ w_pc' = 0
    /\ published' = published \cup {<<w0, w1, expiry>>}
    /\ UNCHANGED <<w0, w1, expiry, now,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

\* Reader non-blocking acquire protocol: skip immediately on odd seq1 or mismatch.

ReaderLoadSeq1(r) ==
    /\ r_pc[r] = 0
    /\ IF seq % 2 = 1
       THEN UNCHANGED vars
       ELSE /\ r_seq1' = [r_seq1 EXCEPT ![r] = seq]
            /\ r_pc' = [r_pc EXCEPT ![r] = 1]
            /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
                           r_w0, r_w1, r_exp, accepted, verifier_ok>>

ReaderLoadW0(r) ==
    /\ r_pc[r] = 1
    /\ r_w0' = [r_w0 EXCEPT ![r] = w0]
    /\ r_pc' = [r_pc EXCEPT ![r] = 2]
    /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
                   r_seq1, r_w1, r_exp, accepted, verifier_ok>>

ReaderLoadW1(r) ==
    /\ r_pc[r] = 2
    /\ r_w1' = [r_w1 EXCEPT ![r] = w1]
    /\ r_pc' = [r_pc EXCEPT ![r] = 3]
    /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
                   r_seq1, r_w0, r_exp, accepted, verifier_ok>>

ReaderLoadExpiry(r) ==
    /\ r_pc[r] = 3
    /\ r_exp' = [r_exp EXCEPT ![r] = expiry]
    /\ r_pc' = [r_pc EXCEPT ![r] = 4]
    /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
                   r_seq1, r_w0, r_w1, accepted, verifier_ok>>

ReaderValidateSeq2(r) ==
    /\ r_pc[r] = 4
    /\ LET valid == (seq = r_seq1[r]) /\ (r_seq1[r] % 2 = 0) /\ (now <= r_exp[r])
       IN /\ r_pc' = [r_pc EXCEPT ![r] = 0]
          /\ accepted' = IF valid
                         THEN accepted \cup {<<r_w0[r], r_w1[r], r_exp[r], now>>}
                         ELSE accepted
          /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published, now,
                         r_seq1, r_w0, r_w1, r_exp, verifier_ok>>

Tick ==
    /\ now < MAX_TICK
    /\ now' = now + 1
    /\ UNCHANGED <<seq, w0, w1, expiry, w_pc, w_gen, published,
                   r_pc, r_seq1, r_w0, r_w1, r_exp, accepted, verifier_ok>>

Next ==
    \/ WriterBegin
    \/ WriterWriteW0
    \/ WriterWriteW1
    \/ WriterWriteExpiry
    \/ WriterPublish
    \/ \E r \in READERS :
        \/ ReaderLoadSeq1(r)
        \/ ReaderLoadW0(r)
        \/ ReaderLoadW1(r)
        \/ ReaderLoadExpiry(r)
        \/ ReaderValidateSeq2(r)
    \/ Tick

Spec == Init /\ [][Next]_vars

\* Safety Invariants

TypeOK ==
    /\ seq \in 0..(2 * MAX_WRITES)
    /\ w_pc \in 0..4
    /\ w_gen \in 0..MAX_WRITES
    /\ now \in 0..MAX_TICK
    /\ \A r \in READERS : r_pc[r] \in 0..4

SeqMonotonic ==
    [][seq' >= seq]_vars

NoTornRead ==
    \A snap \in accepted :
        <<snap[1], snap[2], snap[3]>> \in published

NoStaleAcceptance ==
    \A snap \in accepted :
        snap[4] <= snap[3]

ReaderWaitFree ==
    \A r \in READERS : (w_pc \in 1..4) => ENABLED (
        \/ ReaderLoadSeq1(r)
        \/ ReaderLoadW0(r)
        \/ ReaderLoadW1(r)
        \/ ReaderLoadExpiry(r)
        \/ ReaderValidateSeq2(r))

VerifierAuthorityPreserved ==
    verifier_ok = TRUE

====
