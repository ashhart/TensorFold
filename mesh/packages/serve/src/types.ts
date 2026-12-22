import type { IncomingMessage, ServerResponse } from 'node:http';
import type { LookupFn, ZeroLogLogger } from '@tensorfold/core';
import type { ServeBackendTarget, ServeConfig } from './config.js';
import type { HeaderStageState } from './pool.js';

export type ServeErrorCode = 'AlreadyStopped';

export class ServeError extends Error {
  readonly code: ServeErrorCode;
  constructor(code: ServeErrorCode, message: string) {
    super(message);
    this.name = 'ServeError';
    this.code = code;
  }
}

export type InferenceEndpoint = '/v1/chat/completions' | '/v1/completions' | '/v1/responses';

export interface SwarmRouteContext {
  readonly endpoint: InferenceEndpoint;
  readonly model: string;
  readonly body: Record<string, unknown> | null;
  readonly rawBody: Buffer;
  readonly target: ServeBackendTarget;
  readonly e2eHeaders: Readonly<Record<string, string>>;
  readonly res: ServerResponse;
  readonly signal: AbortSignal;
  readonly stageState: HeaderStageState;
}

export type SwarmInferenceHandler = (ctx: SwarmRouteContext) => Promise<void>;

export interface ServeRouteHandler {
  readonly name?: string;
  handleRequest(req: IncomingMessage, res: ServerResponse): Promise<boolean> | boolean;
}

export interface ServeListenAddress {
  readonly host?: string;
  readonly port?: number;
  readonly unixSocketPath?: string;
  readonly url?: string;
}

export interface TensorFoldServeOptions {
  readonly config: ServeConfig | unknown;
  readonly logger?: ZeroLogLogger;
  readonly swarmHandler?: SwarmInferenceHandler;
  readonly adapterHandlers?: readonly ServeRouteHandler[];
  readonly allowedHosts?: readonly string[];
  readonly now?: () => number;
  readonly lookup?: LookupFn;
  readonly skipInitialProbe?: boolean;
}
