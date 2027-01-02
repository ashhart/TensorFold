import Std

-- One retained prefix, all non-salt identity fields fixed. Each loan carries its borrower's salt.
abbrev Salt := Option (BitVec 64)

structure Slot where
  owner : Salt
  visible : Bool
  loans : List Salt

inductive Event where
  | keep (salt : Salt)
  | borrow (salt : Salt)
  | forget (salt : Salt)
  | clear
  | release
  | fail

def empty : Slot := ⟨none, false, []⟩

-- A hidden slot is reclaimed after the last reader. Its old owner is then unobservable.
def collect (s : Slot) : Slot :=
  if !s.visible && s.loans.isEmpty then empty else s

def step (s : Slot) : Event → Slot
  | .keep k => if s.loans.isEmpty then ⟨k, true, []⟩ else s
  | .borrow k =>
    if s.visible && s.owner == k then { s with loans := k :: s.loans } else s
  | .forget k => if s.owner == k then collect { s with visible := false } else s
  | .clear => collect { s with visible := false }
  | .release => collect { s with loans := s.loans.drop 1 }
  | .fail => if s.loans.isEmpty then s else collect ⟨s.owner, false, s.loans.drop 1⟩

def Safe (s : Slot) : Prop := ∀ k ∈ s.loans, k = s.owner

theorem safe_collect (s : Slot) (h : Safe s) : Safe (collect s) := by
  unfold collect
  split
  · simp [Safe, empty]
  · exact h

theorem safe_step (s : Slot) (e : Event) (h : Safe s) : Safe (step s e) := by
  cases e <;> simp only [step]
  · split
    · simp [Safe]
    · exact h
  · split
    · rename_i ok
      simp at ok
      simp [Safe, ok.2]
      exact fun k hk => (h k hk).trans ok.2
    · exact h
  · split
    · exact safe_collect _ h
    · exact h
  · exact safe_collect _ h
  · apply safe_collect
    exact fun k hk => h k (List.mem_of_mem_drop hk)
  · split
    · exact h
    · apply safe_collect
      exact fun k hk => h k (List.mem_of_mem_drop hk)

theorem safe_trace (events : List Event) : Safe (events.foldl step empty) := by
  suffices ∀ s : Slot, Safe s → Safe (events.foldl step s) from this empty (by simp [Safe, empty])
  induction events with
  | nil => exact fun _ h => h
  | cons e _ ih => exact fun s h => ih _ (safe_step s e h)

theorem last_release (s : Slot) (hidden : s.visible = false) (last : s.loans.length = 1) :
    step s .release = empty := by
  have done : s.loans.drop 1 = [] := List.drop_eq_nil_of_le (by omega)
  unfold step
  rw [done]
  simp [collect, hidden]

theorem cancelled (s : Slot) (k : Salt) (live : s.visible = true) (owner : s.owner = k) :
    step (step s (.borrow k)) .release = s := by
  cases s
  simp_all [step, collect]

theorem draining (s : Slot) (busy : s.loans ≠ []) :
    (step s .clear).loans = s.loans ∧ (step s .clear).visible = false := by
  simp [step, collect, busy]

theorem pinned (s : Slot) (k : Salt) (busy : s.loans ≠ []) : step s (.keep k) = s := by
  simp [step, busy]

theorem miss (s : Slot) (k : Salt) (other : s.owner ≠ k) : step s (.borrow k) = s := by
  simp [step, other]

def mark (mask word : BitVec 32) := 0x80000000#32 ||| ((word ^^^ mask) &&& 0x7fffffff#32)

theorem marked (m x : BitVec 32) : mark m x &&& 0x80000000#32 = 0x80000000#32 := by
  unfold mark
  bv_decide

theorem injective (m x y : BitVec 32) (hx : x < 0x80000000#32) (hy : y < 0x80000000#32)
    (eq : mark m x = mark m y) : x = y := by
  unfold mark at eq
  bv_decide

-- Low two bits are the tenant, next two the loan count, bit four means draining.
def salts : List Salt := [none, some 0, some 0x8000000000000000]
def events := salts.map Event.keep ++ salts.map Event.borrow ++ salts.map Event.forget ++
  [.clear, .release, .fail]

def encode (s : Slot) : Nat :=
  if !s.visible && s.loans.isEmpty then 0 else
    salts.idxOf s.owner + 1 + 4 * s.loans.length + (if s.visible then 0 else 16)

def main : IO Unit := do
  let mut states := [empty]
  for k in salts do
    for n in [0:3] do
      let loans := List.replicate n k
      states := ⟨k, true, loans⟩ :: states
      if n > 0 then states := ⟨k, false, loans⟩ :: states
  for s in states do
    IO.println (String.intercalate " " ((encode s :: events.map (fun e => encode (step s e))).map toString))
