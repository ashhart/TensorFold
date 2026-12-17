import assert from 'node:assert/strict'
import type { VoiceSettings } from '../../agent/types'
import { store } from '../state'
import { synthesizeElevenLabs, synthesizeOpenAiCompatible, transcribeOpenAiCompatible, type VoiceRuntimeDeps } from './voice-runtime'

store.settings = { voice: {
  enabled: true, ttsEnabled: true, sttEnabled: true, ttsProvider: 'openai', sttProvider: 'openai', voiceName: 'alloy', rate: 1, pitch: 1, volume: 1,
  autoSummarizeBeforeRead: false, summaryMaxChars: 900, autoReadRoomUpdates: false, apiBaseUrl: 'https://voice.example.invalid/v1',
  apiKey: 'synthetic-stored-key', ttsModel: 'tts-model', sttModel: 'stt-model', elevenLabsApiKey: 'synthetic-eleven-key', elevenLabsVoiceId: 'synthetic-voice',
  elevenLabsModelId: 'synthetic-model', elevenLabsStability: 0.4, elevenLabsStyle: 0.3, localTtsBaseUrl: '', localTtsVoice: '', localTtsEmotion: '',
} satisfies VoiceSettings } as any

let cancelled = 0
const unreadBody = (mime: string): Response => new Response(new ReadableStream<Uint8Array>({
  pull(controller) { controller.enqueue(new TextEncoder().encode('<html>synthetic proxy page</html>')) },
  cancel() { cancelled++ },
}), { status: 200, headers: { 'content-type': mime } })
const deps = (mime: string): VoiceRuntimeDeps => ({
  validateVoiceApiBaseUrl: async (raw) => raw,
  fetchImpl: (async () => unreadBody(mime)) as typeof fetch,
  audit: async () => {},
})

const cases: Array<[string, () => Promise<{ ok: boolean; error?: string }>, RegExp]> = [
  ['OpenAI-compatible speech', () => synthesizeOpenAiCompatible('synthetic text', deps('text/html')), /non-audio/],
  ['ElevenLabs speech', () => synthesizeElevenLabs('synthetic text', deps('application/json')), /non-audio/],
  ['transcription', () => transcribeOpenAiCompatible({ audioBase64: Buffer.from('synthetic audio').toString('base64'), mimeType: 'audio/webm' }, deps('text/html')), /non-JSON/],
]
for (const [name, run, error] of cases) {
  const before = cancelled
  const result = await run()
  assert.equal(result.ok, false, `${name}: a wrong content type is refused`)
  assert.match(String(result.error), error)
  assert.equal(cancelled, before + 1, `${name}: the refused response body is cancelled`)
}

let audioCancelled = false
const audio = await synthesizeOpenAiCompatible('synthetic text', {
  validateVoiceApiBaseUrl: async (raw) => raw,
  fetchImpl: (async () => new Response(new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(new Uint8Array([1, 2, 3])); controller.close() },
    cancel() { audioCancelled = true },
  }), { headers: { 'content-type': 'audio/mpeg' } })) as typeof fetch,
  audit: async () => {},
})
assert.equal(audio.ok, true, 'an audio response is still read')
assert.equal(audioCancelled, false)

console.log('PASS voice-runtime: a speech or transcription response with the wrong content type has its body cancelled')
