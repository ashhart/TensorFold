import { useAuthoredText } from '../../lib/preferences/useAuthoredText'
import { useEffect, useRef, useState } from 'react'
import { useStore } from '../../lib/store'
import type { Thread } from '../../lib/types'
import { PanelSection } from './primitives'

type PendingNote = { id: string; text: string }
type SaveNote = (id: string, patch: { notepad: string }) => Promise<void>

// Save a pending edit at most once, to the thread it was typed in, and observe a failed save.
function flushNote(pending: { current: PendingNote | null }, save: { current: SaveNote }): void {
  const note = pending.current
  pending.current = null
  if (note) void save.current(note.id, { notepad: note.text }).catch(() => {})
}

// Notepad: free-form per-thread notes, saved with the thread (debounced).
export function NotepadSection({ thread }: { thread: Thread }) {
  const tx = useAuthoredText()
  const patchThread = useStore((s) => s.patchThread)
  const [draft, setDraft] = useState({ id: thread.id, text: thread.notepad ?? '' })
  const savedRef = useRef(thread.notepad ?? '')
  const pendingRef = useRef<PendingNote | null>(null)
  const saveRef = useRef<SaveNote>(patchThread)
  saveRef.current = patchThread
  // Reset the draft only when switching threads — not on every patch echo; leaving a thread saves its last edit.
  useEffect(() => {
    setDraft({ id: thread.id, text: thread.notepad ?? '' })
    savedRef.current = thread.notepad ?? ''
    return () => flushNote(pendingRef, saveRef)
  }, [thread.id])
  useEffect(() => {
    if (draft.id !== thread.id || draft.text === savedRef.current) { pendingRef.current = null; return }
    pendingRef.current = draft
    const t = setTimeout(() => { savedRef.current = draft.text; flushNote(pendingRef, saveRef) }, 600)
    return () => clearTimeout(t)
  }, [draft, thread.id])
  return (
    <PanelSection title={tx("Notepad")}>
      <textarea
        value={draft.text}
        onChange={(e) => setDraft({ id: thread.id, text: e.target.value })}
        placeholder={tx("Type here")}
        rows={4}
        className="scroll-thin w-full resize-y rounded-lg border border-line bg-transparent px-2.5 py-2 text-[13px] leading-snug text-ink placeholder:text-ink-4 focus:border-line-strong focus:outline-none"
      />
    </PanelSection>
  )
}
