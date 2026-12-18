import assert from 'node:assert/strict'
import { buildLocalTtsRequest, localTtsModelsUrl } from './voice-synthesis'
import type { VoiceSettings } from './types'

const cfg = (localTtsBaseUrl: string) => ({ localTtsBaseUrl, localTtsVoice: '', localTtsEmotion: '', rate: 1 }) as unknown as VoiceSettings

for (const base of ['http://localhost:8880/v1', 'http://localhost:8880/v1/', ' http://localhost:8880/V1 ', 'http://localhost:8880']) {
  assert.equal(buildLocalTtsRequest('Hi', cfg(base)).url, 'http://localhost:8880/v1/audio/speech', base)
  assert.equal(localTtsModelsUrl(base), 'http://localhost:8880/v1/models', base)
}
assert.equal(buildLocalTtsRequest('Hi', cfg('http://localhost:8880/tts/v1')).url, 'http://localhost:8880/tts/v1/audio/speech')
assert.equal(localTtsModelsUrl('http://localhost:8880/tts/'), 'http://localhost:8880/tts/v1/models')
assert.equal(localTtsModelsUrl('http://localhost:8880/v10'), 'http://localhost:8880/v10/v1/models')
console.log('voice-synthesis: a local TTS base URL ending in /v1 is not doubled')
