import type { CliSessionStatus } from './types/cli'

const BELL = 0x07
/// OSC sequences (window title, working folder, links) can end in BEL; shells and CLIs send them at each prompt.
const OSC = /\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g

// Pure status transition on a chunk of PTY output. The debounce back to 'idle' after silence and
// the 'done' transition on PTY exit are driven by the runtime (timer / exit event), not here.
export function nextStatus(prev: CliSessionStatus, chunk: Uint8Array): CliSessionStatus {
  if (prev === 'done') return 'done'
  if (chunk.includes(BELL) && Buffer.from(chunk).toString('latin1').replace(OSC, '').includes('\x07')) return 'attention'
  if (prev === 'attention') return 'attention'
  return 'busy'
}
