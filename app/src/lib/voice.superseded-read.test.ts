import assert from 'node:assert/strict'
import type { KokoroSynthesisInput, VoiceSettings, VoiceSynthesisResult } from './types'

const pending = new Map<string, (result: VoiceSynthesisResult) => void>()
const audios: FakeAudio[] = []
const utterances: FakeUtterance[] = []
let lastRequest = ''
class FakeAudio {
  volume = 1
  onended: (() => void) | null = null
  onerror: (() => void) | null = null
  constructor(_url: string) { audios.push(this) }
  play() { return Promise.resolve() }
  pause() {}
}
class FakeUtterance {
  rate = 1; pitch = 1; volume = 1
  onend: (() => void) | null = null
  onerror: ((event: { error: string }) => void) | null = null
  constructor(readonly text: string) { utterances.push(this) }
}
Object.defineProperty(globalThis, 'Audio', { configurable: true, value: FakeAudio })
Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', { configurable: true, value: FakeUtterance })
Object.defineProperty(globalThis, 'window', { configurable: true, value: {
  tensorfoldStudio: {
    synthesizeKokoroVoice: (input: KokoroSynthesisInput) => { lastRequest = input.requestId; return new Promise<VoiceSynthesisResult>((resolve) => pending.set(input.requestId, resolve)) },
    cancelKokoroVoice: async () => ({ cancelled: true }),
  },
  // Chromium reports a cancelled utterance as an error event after cancel().
  speechSynthesis: { cancel() { for (const u of utterances.splice(0)) queueMicrotask(() => u.onerror?.({ error: 'interrupted' })) }, getVoices() { return [] }, speak() {} },
  dispatchEvent: () => true,
} })
const { speakText, stopSpeaking } = await import('./voice')
const kokoro = { enabled: true, ttsEnabled: true, ttsProvider: 'kokoro', kokoroVoice: 'af_heart', rate: 1, volume: 1, autoSummarizeBeforeRead: false } as VoiceSettings
const browser = { ...kokoro, ttsProvider: 'browser' } as VoiceSettings
const success = { ok: true, audioBase64: Buffer.from('RIFF test audio').toString('base64'), mimeType: 'audio/wav' }
const flush = () => new Promise((resolve) => setTimeout(resolve, 0))
const events: string[] = []
const track = (name: string) => ({ onEnd: () => { events.push(`${name}:end`) }, onError: (message: string) => { events.push(`${name}:error:${message}`) } })

// A playing read that a newer read replaces reports its end, so its row leaves the speaking state.
speakText('Message A', kokoro, track('A'))
pending.get(lastRequest)!(success)
await flush()
assert.equal(audios.length, 1)
speakText('Message B', kokoro, track('B'))
assert.deepEqual(events, ['A:end'])

// A read replaced while it is still being synthesized also ends, exactly once.
const b = lastRequest
speakText('Message C', kokoro, track('C'))
pending.get(b)!(success)
await flush()
assert.deepEqual(events, ['A:end', 'B:end'])

// The current read still ends once when its audio finishes; Stop afterwards reports nothing more.
pending.get(lastRequest)!(success)
await flush()
audios.at(-1)!.onended?.()
stopSpeaking()
assert.deepEqual(events, ['A:end', 'B:end', 'C:end'])

// Stop ends the current read once, and a playback failure reports only its error.
speakText('Message D', kokoro, track('D'))
stopSpeaking()
stopSpeaking()
speakText('Message E', kokoro, track('E'))
pending.get(lastRequest)!(success)
await flush()
audios.at(-1)!.onerror?.()
assert.deepEqual(events.slice(3), ['D:end', 'E:error:Speech playback failed.'])

// A system read replaced by a newer one ends instead of surfacing the browser's "interrupted" error.
events.length = 0
speakText('System F', browser, track('F'))
speakText('System G', browser, track('G'))
await flush()
assert.deepEqual(events, ['F:end'])
utterances.at(-1)!.onend?.()
assert.deepEqual(events, ['F:end', 'G:end'])

console.log('voice superseded reads: ok')
