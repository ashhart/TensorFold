/** The server half of a WebSocket (RFC 6455) for small text messages, so the browser check needs no package. */
import { createHash } from 'node:crypto'

const TEXT = 1
const CLOSE = 8
const PING = 9
const PONG = 10

const acceptKey = (key) => createHash('sha1').update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest('base64')

/** One whole frame as a server sends it, without a mask. */
function frame(opcode, payload) {
  const size = payload.length
  const head = Buffer.alloc(size < 126 ? 2 : size < 65536 ? 4 : 10)
  head[0] = 0x80 | opcode
  head[1] = head.length === 2 ? size : head.length === 4 ? 126 : 127
  if (head.length === 4) head.writeUInt16BE(size, 2)
  if (head.length === 10) head.writeBigUInt64BE(BigInt(size), 2)
  return Buffer.concat([head, payload])
}

/** The first client frame in `data`, or null while part of it is still on its way. */
function readFrame(data) {
  if (data.length < 2) return null
  const short = data[1] & 127
  const mask = short === 127 ? 10 : short === 126 ? 4 : 2
  const start = mask + 4
  if (data.length < start) return null
  const size = short === 127 ? Number(data.readBigUInt64BE(2)) : short === 126 ? data.readUInt16BE(2) : short
  if (data.length < start + size) return null
  const payload = Buffer.from(data.subarray(start, start + size))
  for (let i = 0; i < size; i++) payload[i] ^= data[mask + (i & 3)]
  return { first: data[0], opcode: data[0] & 15, payload, size: start + size }
}

/** Accepts an upgrade request and calls `onText(text, send)` for each message until either side closes. */
export function acceptSocket(request, socket, head, onText) {
  const accept = `Sec-WebSocket-Accept: ${acceptKey(request.headers['sec-websocket-key'])}`
  const answer = ['HTTP/1.1 101 Switching Protocols', 'Upgrade: websocket', 'Connection: Upgrade', accept, '', '']
  socket.write(answer.join('\r\n'))
  const send = (text) => socket.write(frame(TEXT, Buffer.from(text)))
  let data = head
  const read = () => {
    for (let next = readFrame(data); next; next = readFrame(data)) {
      data = data.subarray(next.size)
      if (next.first === (0x80 | TEXT)) onText(next.payload.toString(), send)
      else if (next.opcode === PING) socket.write(frame(PONG, next.payload))
      else if (next.opcode !== PONG) {
        socket.end(frame(CLOSE, next.opcode === CLOSE ? next.payload.subarray(0, 2) : Buffer.from([0x03, 0xeb])))
        return
      }
    }
  }
  socket.on('error', () => socket.destroy())
  socket.on('data', (chunk) => {
    data = Buffer.concat([data, chunk])
    read()
  })
  read()
}
