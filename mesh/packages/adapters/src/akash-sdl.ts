export type AkashBackend = 'cuda' | 'vulkan_tf';

export interface AkashSdlSpec {
  readonly serviceName?: string;
  readonly backend: AkashBackend;
  readonly image: string;
  readonly modelRepo: string;
  readonly modelCommitSha: string;
  readonly binarySha256: string;
  readonly gpuUnits: number;
  readonly cpuUnits: number;
  readonly memoryGi: number;
  readonly storageGi: number;
  readonly port: number;
  readonly ramScratchGi?: number;
  readonly gpuModels?: readonly string[];
  readonly pricingDenom?: string;
  readonly pricingAmount?: number;
}

export class AkashSdlValidationError extends Error {
  readonly field: string;
  constructor(field: string, message: string) {
    super(message);
    this.name = 'AkashSdlValidationError';
    this.field = field;
  }
}

const SERVICE_NAME_RE = /^[a-z][a-z0-9-]{0,62}$/;
const MODEL_REPO_SEG_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
const COMMIT_SHA40_RE = /^[0-9a-f]{40}$/;
const ALL_ZERO_SHA40_RE = /^0{40}$/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const ALL_ZERO_SHA256_RE = /^0{64}$/;
const PINNED_IMAGE_RE =
  /^(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?::[0-9]{1,5})?\/)?[a-z0-9]+(?:[._-][a-z0-9]+)*(?:\/[a-z0-9]+(?:[._-][a-z0-9]+)*)*@sha256:[0-9a-f]{64}$/;
const GPU_MODEL_RE = /^[a-z0-9][a-z0-9._-]{0,31}$/;
const DENOM_RE = /^[a-z][a-z0-9]{1,15}$/;
const FORBIDDEN_YAML_SHELL_RE = /[\x00-\x1f\x7f\s'"`\\$;|&<>(){}[\]#!%*?]/;

const DEFAULT_GPU_MODELS: Record<AkashBackend, readonly string[]> = {
  cuda: ['rtx5090', 'rtx4090', 'a100', 'h100', 'h200'],
  vulkan_tf: ['mi300x', 'mi250', 'mi210', 'rx7900xtx', 'w7900'],
};

interface ValidatedAkashSdlSpec {
  readonly serviceName: string;
  readonly backend: AkashBackend;
  readonly image: string;
  readonly modelRepo: string;
  readonly modelCommitSha: string;
  readonly binarySha256: string;
  readonly gpuUnits: number;
  readonly cpuUnits: number;
  readonly memoryGi: number;
  readonly storageGi: number;
  readonly ramScratchGi: number;
  readonly port: number;
  readonly gpuModels: readonly string[];
  readonly pricingDenom: string;
  readonly pricingAmount: number;
}

function assertCleanString(val: unknown, field: string, maxLen = 256): string {
  if (typeof val !== 'string' || val.length === 0 || val.length > maxLen) {
    throw new AkashSdlValidationError(field, `${field} must be a non-empty string (<= ${maxLen} chars)`);
  }
  if (FORBIDDEN_YAML_SHELL_RE.test(val)) {
    throw new AkashSdlValidationError(field, `${field} contains forbidden YAML, whitespace, or shell characters`);
  }
  return val;
}

function assertIntRange(val: unknown, field: string, min: number, max: number): number {
  if (typeof val !== 'number' || !Number.isFinite(val) || !Number.isSafeInteger(val) || val < min || val > max) {
    throw new AkashSdlValidationError(field, `${field} must be an integer in ${min}..${max}`);
  }
  return val;
}

function validateModelRepo(raw: unknown): string {
  const repo = assertCleanString(raw, 'modelRepo', 128);
  const segs = repo.split('/');
  if (
    segs.length !== 2 ||
    segs.some(
      (s) =>
        s === '.' ||
        s === '..' ||
        s.includes('..') ||
        s.startsWith('.') ||
        s.endsWith('.') ||
        !MODEL_REPO_SEG_RE.test(s),
    )
  ) {
    throw new AkashSdlValidationError('modelRepo', 'modelRepo must match org/repo without traversal segments');
  }
  return repo;
}

function validateSdlSpec(spec: AkashSdlSpec): ValidatedAkashSdlSpec {
  if (spec === null || typeof spec !== 'object' || Array.isArray(spec)) {
    throw new AkashSdlValidationError('spec', 'Akash SDL spec must be an object');
  }
  if (spec.backend !== 'cuda' && spec.backend !== 'vulkan_tf') {
    throw new AkashSdlValidationError('backend', "backend must be 'cuda' or 'vulkan_tf'");
  }
  const defaultName = spec.backend === 'cuda' ? 'tensorfold-cuda' : 'tensorfold-vulkan';
  const serviceName = spec.serviceName === undefined ? defaultName : assertCleanString(spec.serviceName, 'serviceName', 63);
  if (!SERVICE_NAME_RE.test(serviceName)) {
    throw new AkashSdlValidationError('serviceName', 'serviceName must match ^[a-z][a-z0-9-]{0,62}$');
  }
  const image = assertCleanString(spec.image, 'image', 256);
  if (image.includes('..') || !PINNED_IMAGE_RE.test(image)) {
    throw new AkashSdlValidationError('image', 'image must be pinned by @sha256:<64-hex> with no mutable tag');
  }
  const imageDigest = image.slice(image.lastIndexOf('@sha256:') + '@sha256:'.length);
  if (ALL_ZERO_SHA256_RE.test(imageDigest)) {
    throw new AkashSdlValidationError('image', 'image digest must not be an all-zero SHA-256');
  }
  const modelRepo = validateModelRepo(spec.modelRepo);
  const modelCommitSha = assertCleanString(spec.modelCommitSha, 'modelCommitSha', 40);
  if (!COMMIT_SHA40_RE.test(modelCommitSha) || ALL_ZERO_SHA40_RE.test(modelCommitSha)) {
    throw new AkashSdlValidationError('modelCommitSha', 'modelCommitSha must be a non-zero 40-char lowercase hex SHA');
  }
  const binarySha256 = assertCleanString(spec.binarySha256, 'binarySha256', 64);
  if (!SHA256_HEX_RE.test(binarySha256) || ALL_ZERO_SHA256_RE.test(binarySha256)) {
    throw new AkashSdlValidationError('binarySha256', 'binarySha256 must be a non-zero 64-char lowercase hex SHA-256');
  }
  const gpuUnits = assertIntRange(spec.gpuUnits, 'gpuUnits', 1, 8);
  if (typeof spec.cpuUnits !== 'number' || !Number.isFinite(spec.cpuUnits) || spec.cpuUnits <= 0 || spec.cpuUnits > 256) {
    throw new AkashSdlValidationError('cpuUnits', 'cpuUnits must be a finite number in (0, 256]');
  }
  const memoryGi = assertIntRange(spec.memoryGi, 'memoryGi', 1, 4096);
  const storageGi = assertIntRange(spec.storageGi, 'storageGi', 1, 65536);
  const ramScratchGi =
    spec.ramScratchGi === undefined ? Math.min(32, memoryGi) : assertIntRange(spec.ramScratchGi, 'ramScratchGi', 1, 4096);
  if (ramScratchGi > memoryGi) {
    throw new AkashSdlValidationError('ramScratchGi', `ramScratchGi (${ramScratchGi}) cannot exceed memoryGi (${memoryGi})`);
  }
  const port = assertIntRange(spec.port, 'port', 1, 65535);
  const rawModels = spec.gpuModels ?? DEFAULT_GPU_MODELS[spec.backend];
  if (!Array.isArray(rawModels) || rawModels.length === 0 || rawModels.length > 32) {
    throw new AkashSdlValidationError('gpuModels', 'gpuModels must be a non-empty list of 1..32 models');
  }
  const gpuModels = rawModels.map((m, idx) => {
    const clean = assertCleanString(m, `gpuModels[${idx}]`, 32);
    if (!GPU_MODEL_RE.test(clean)) {
      throw new AkashSdlValidationError(`gpuModels[${idx}]`, `Invalid GPU model identifier: ${clean}`);
    }
    return clean;
  });
  const pricingDenom = spec.pricingDenom === undefined ? 'uakt' : assertCleanString(spec.pricingDenom, 'pricingDenom', 16);
  if (!DENOM_RE.test(pricingDenom)) {
    throw new AkashSdlValidationError('pricingDenom', 'pricingDenom must be lowercase alphanumeric');
  }
  const pricingAmount = spec.pricingAmount === undefined ? 10000 : assertIntRange(spec.pricingAmount, 'pricingAmount', 1, 1_000_000_000);
  return {
    serviceName, backend: spec.backend, image, modelRepo, modelCommitSha, binarySha256,
    gpuUnits, cpuUnits: spec.cpuUnits, memoryGi, storageGi, ramScratchGi, port,
    gpuModels, pricingDenom, pricingAmount,
  };
}

export function generateAkashSdl(spec: AkashSdlSpec): string {
  const v = validateSdlSpec(spec);
  const vendor = v.backend === 'cuda' ? 'nvidia' : 'amd';
  const backendEnv =
    v.backend === 'cuda'
      ? ['      - CUDA_CACHE_DISABLE=1']
      : ['      - MESA_SHADER_CACHE_DISABLE=true', '      - VK_LOADER_DEBUG=none'];
  const gpuModelLines = v.gpuModels.map((m) => `                - model: ${m}`);
  const lines = [
    '---',
    'version: "2.0"',
    'services:',
    `  ${v.serviceName}:`,
    `    image: ${v.image}`,
    '    args:',
    '      - "--no-request-log"',
    '      - "--no-journal"',
    '      - "--no-saved-conversations"',
    '      - "--no-vision-urls"',
    '      - "--confidential"',
    '      - "--execution-witness"',
    '    env:',
    `      - TENSORFOLD_BACKEND=${v.backend}`,
    `      - TENSORFOLD_MODEL=${v.modelRepo}@${v.modelCommitSha}`,
    `      - TENSORFOLD_MODEL_COMMIT=${v.modelCommitSha}`,
    `      - TENSORFOLD_BINARY_SHA256=${v.binarySha256}`,
    `      - TENSORFOLD_EXPECTED_BIN_SHA256=${v.binarySha256}`,
    '      - TENSORFOLD_IPC_MODE=tcp',
    '      - TENSORFOLD_BIND_HOST=0.0.0.0',
    `      - TENSORFOLD_PORT=${v.port}`,
    '      - TENSORFOLD_ZERO_LOG=1',
    '      - TENSORFOLD_PRIVACY_MODE=strict',
    '      - TENSORFOLD_REQUIRE_API_KEY=1',
    '      - TENSORFOLD_API_KEY=',
    '      - TENSORFOLD_ULIMIT_CORE=0',
    '      - HF_HOME=/tmp/hf-cache',
    '      - HF_HUB_DISABLE_TELEMETRY=1',
    '      - DO_NOT_TRACK=1',
    ...backendEnv,
    '    params:',
    '      storage:',
    '        ram-scratch:',
    '          mount: /tmp',
    '          readOnly: false',
    '        ram-ipc:',
    '          mount: /run/tensorfold',
    '          readOnly: false',
    '    expose:',
    `      - port: ${v.port}`,
    `        as: ${v.port}`,
    '        proto: tcp',
    '        to:',
    '          - global: true',
    'profiles:',
    '  compute:',
    `    ${v.serviceName}:`,
    '      resources:',
    `        cpu:\n          units: ${v.cpuUnits}`,
    `        memory:\n          size: ${v.memoryGi}Gi`,
    '        storage:',
    `          - size: ${v.storageGi}Gi`,
    `          - name: ram-scratch\n            size: ${v.ramScratchGi}Gi`,
    '            attributes:\n              persistent: false\n              class: ram',
    '          - name: ram-ipc\n            size: 16Mi',
    '            attributes:\n              persistent: false\n              class: ram',
    `        gpu:\n          units: ${v.gpuUnits}`,
    `          attributes:\n            vendor:\n              ${vendor}:`,
    ...gpuModelLines,
    '  placement:\n    dcloud:\n      pricing:',
    `        ${v.serviceName}:\n          denom: ${v.pricingDenom}\n          amount: ${v.pricingAmount}`,
    `deployment:\n  ${v.serviceName}:\n    dcloud:\n      profile: ${v.serviceName}\n      count: 1`,
  ];
  return `${lines.join('\n')}\n`;
}
