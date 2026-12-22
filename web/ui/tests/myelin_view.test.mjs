import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  inspectGraphPayload,
  normalizeHiveGenome,
  normalizeHiveStatus,
  runtimeView,
} from '../src/myelinView.ts'

const OFF_MESSAGE = 'the Myelin Hive is off: turn it on in Settings (Myelin Hive) to publish, pull or activate genomes'

const HIVE_OFF = {
  enabled: false,
  message: OFF_MESSAGE,
  genomes: [],
  total_genomes: 0,
}

const HIVE_ON = {
  enabled: true,
  publisher_pubkey: 'a'.repeat(64),
  pinned_publishers: ['b'.repeat(64), 'c'.repeat(64)],
  peers_connected: 2,
  total_genomes: 1,
  matched_genomes: 1,
  config: {
    registry_url: 'https://registry.example',
    auto_pull: true,
    auto_publish: false,
    auto_activate_verified: true,
    idle_cadence_s: 45,
    thermal_budget_ms_per_min: 6500,
  },
  daemon: {
    running: true,
    ticks: 7,
    last_tick_ts: 1700000000000,
    last_sync_ts: 1700000001000,
    auto_activated: 1,
    auto_published: 2,
    budget_used_ms_last_60s: 1234.5,
    budget_cap_ms_per_min: 6500,
    budget_throttled: false,
    last_error: '',
    last_model_key: 'apple-m5-max|metal|qwen3_5|2|0',
  },
  genomes: [{
    genome_id: 'genome-1',
    published_at: 1700000002000,
    publisher_pubkey: 'd'.repeat(64),
    signed: true,
    hardware: { chip: 'Apple M5 Max', chip_norm: 'apple-m5-max', backend: 'metal', bandwidth_gbs: 546, tflops: 48 },
    target: { kind: 'matmul', arch: 'qwen3_5', role: 'mlp.gate', phase: 'decode', n: 64, k: 128, bits: 4, group: 64 },
    dna: 'M1·TN2',
    code_sha256: 'e'.repeat(64),
    proof: {
      bit_exact: true,
      baseline_us: 120.5,
      active_us: 96.25,
      gain_pct: 20.1,
      active_tgem: 2048,
      active_occ: 4,
      witness_calls: 32,
      receipt_hash: 'f'.repeat(64),
      bundle_sha256: '0123456789abcdef'.repeat(4),
    },
    verifications: 3,
    source_origin: 'local',
    matches_live: true,
    live_target: { kind: 'matmul', id: 2 },
  }],
  recent_verifications: [],
}

test('Hive-off fixture normalizes without touching absent config or daemon', () => {
  const view = normalizeHiveStatus(HIVE_OFF)
  assert.equal(view.enabled, false)
  assert.equal(view.message, OFF_MESSAGE)
  assert.equal(view.config.registry_url, '')
  assert.equal(view.config.idle_cadence_s, 30)
  assert.equal(view.daemon.running, false)
  assert.equal(view.daemon.ticks, 0)
  assert.deepEqual(view.genomes, [])
  assert.equal(view.statusLabel, 'Hive off')
  assert.equal(view.canConfigure, false)
  assert.equal(view.canSync, false)
  assert.equal(view.canPublish, false)
  assert.equal(view.canVerify, false)
  assert.equal(view.canTick, false)
  assert.match(view.settingsHint, /Settings/)
  assert.match(view.settingsHint, /pin publisher keys/)
  assert.doesNotThrow(() => normalizeHiveStatus(null))
})

test('Hive-on fixture keeps full config, daemon telemetry and genome summaries', () => {
  const view = normalizeHiveStatus(HIVE_ON)
  assert.equal(view.enabled, true)
  assert.equal(view.statusLabel, 'Hive on')
  assert.equal(view.message, '')
  assert.equal(view.publisherPubkey, 'a'.repeat(64))
  assert.deepEqual(view.pinnedPublishers, ['b'.repeat(64), 'c'.repeat(64)])
  assert.equal(view.peersConnected, 2)
  assert.equal(view.totalGenomes, 1)
  assert.equal(view.matchedGenomes, 1)
  assert.deepEqual(view.config, HIVE_ON.config)
  assert.equal(view.daemon.running, true)
  assert.equal(view.daemon.ticks, 7)
  assert.equal(view.daemon.last_sync_ts, 1700000001000)
  assert.equal(view.daemon.auto_activated, 1)
  assert.equal(view.daemon.auto_published, 2)
  assert.equal(view.daemon.budget_used_ms_last_60s, 1234.5)
  assert.equal(view.daemon.budget_cap_ms_per_min, 6500)
  assert.equal(view.daemon.budget_throttled, false)
  assert.equal(view.daemon.last_error, '')
  assert.equal(view.canConfigure, true)
  assert.equal(view.canSync, true)
  assert.equal(view.canPublish, true)
  assert.equal(view.canVerify, true)
  assert.equal(view.canTick, true)
  const genome = view.genomes[0]
  assert.equal(genome.genome_id, 'genome-1')
  assert.equal(genome.chipLabel, 'Apple M5 Max · metal')
  assert.equal(genome.publisherPubkey, 'd'.repeat(64))
  assert.equal(genome.gainLabel, '+20.1%')
  assert.equal(genome.timingLabel, '120.5→96.3 µs')
  assert.equal(genome.bundleShort, '0123456789ab')
  assert.equal(genome.signedLabel, 'Ed25519 ✓')
  assert.equal(genome.consensusLabel, '✓ 3 nodes')
  assert.equal(genome.verifyLabel, 'Verify & Activate')
})

test('missing proof.bundle_sha256 and hardware.chip render safe fallbacks', () => {
  const noBundle = normalizeHiveGenome({
    genome_id: 'genome-2',
    publisher_pubkey: '9'.repeat(64),
    signed: false,
    hardware: { chip_norm: 'apple-m5-max', backend: 'metal' },
    target: { kind: 'open', role: 'rmsnorm' },
    proof: { bit_exact: true, baseline_us: 12.5, active_us: 10, gain_pct: 5 },
    verifications: 1,
    source_origin: 'registry',
    matches_live: false,
  })
  assert.equal(noBundle.chip, 'apple-m5-max')
  assert.equal(noBundle.bundleSha256, '')
  assert.equal(noBundle.bundleShort, '—')
  assert.equal(noBundle.gainLabel, '+5.0%')
  assert.equal(noBundle.consensusLabel, '✓ 1 node')
  assert.equal(noBundle.verifyLabel, 'Different Chip/Shape')

  const sparse = normalizeHiveGenome({ genome_id: 'genome-3' })
  assert.equal(sparse.chip, 'unknown chip')
  assert.equal(sparse.chipLabel, 'unknown chip')
  assert.equal(sparse.gainLabel, '—')
  assert.equal(sparse.timingLabel, '—')
  assert.equal(sparse.bundleShort, '—')
  assert.equal(sparse.sourceOrigin, 'local')
})

test('inspectGraph payload is an empty object with no dir key', () => {
  const payload = inspectGraphPayload()
  assert.deepEqual(payload, {})
  assert.equal('dir' in payload, false)
  assert.equal(JSON.stringify(payload), '{}')
})

test('runtime labels show actual chip and backend and flag CUDA synthesizer status', () => {
  const apple = runtimeView({ chip: 'Apple M5 Max', backend: 'metal' })
  assert.equal(apple.chip, 'Apple M5 Max')
  assert.equal(apple.backend, 'metal')
  assert.equal(apple.chipLabel, 'Apple M5 Max · metal')
  assert.equal(apple.synthesizerNote, '')

  const cuda = runtimeView({ chip: 'NVIDIA GB10', backend: 'cuda' })
  assert.equal(cuda.chip, 'NVIDIA GB10')
  assert.equal(cuda.backend, 'cuda')
  assert.equal(cuda.chipLabel, 'NVIDIA GB10 · cuda')
  assert.match(cuda.synthesizerNote, /Metal-only synthesizer/)
  assert.match(cuda.synthesizerNote, /CUDA/)

  const inferred = runtimeView({ chip: 'NVIDIA GeForce RTX 5090' })
  assert.equal(inferred.backend, 'cuda')
  assert.equal(inferred.chipLabel, 'NVIDIA GeForce RTX 5090 · cuda')
})
