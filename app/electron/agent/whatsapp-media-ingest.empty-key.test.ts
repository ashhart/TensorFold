import assert from 'node:assert/strict'
import { whatsappMediaDescriptor } from './whatsapp-media-ingest.ts'

// An empty mediaKey, as a string (protobuf JSON default for unset bytes) or as bytes, leaves nothing to decrypt.
assert.equal(whatsappMediaDescriptor({ imageMessage: { mimetype: 'image/jpeg', mediaKey: '' } }), null)
assert.equal(whatsappMediaDescriptor({ viewOnceMessageV2: { message: { videoMessage: { mimetype: 'video/mp4', mediaKey: '' } } } }), null)
assert.equal(whatsappMediaDescriptor({ documentMessage: { mimetype: 'application/pdf', mediaKey: new Uint8Array(0) } }), null)

// A non-empty key in either form is still a download candidate.
assert.equal(whatsappMediaDescriptor({ imageMessage: { mimetype: 'image/jpeg', mediaKey: 'AQID' } })?.mediaType, 'image')
assert.equal(whatsappMediaDescriptor({ audioMessage: { mimetype: 'audio/ogg', mediaKey: new Uint8Array([1]) } })?.mediaType, 'audio')
console.log('whatsapp-media-ingest: an empty mediaKey is not a download candidate')
