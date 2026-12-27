import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAssistantMessageEventStream, type Api, type AssistantMessage, type Model } from '@earendil-works/pi-ai';
import { ModelRegistry, ModelRuntime } from '@earendil-works/pi-coding-agent';
import { cacheRequestPayload, cacheResponsesPayload, supportsResponsesBreakpoints } from '../src/core/cache.ts';
import { createCompressor } from '../src/compactor.ts';
import { Memory } from '../src/memory.ts';
import { emptyUsage, formatCacheSummary, roleCacheStats, UsageLedger } from '../src/usage.ts';

function fakeModel(overrides: Partial<Model<Api>> & { id: string; provider: string; api: Api }): Model<Api> {
  return {
    name: overrides.id,
    baseUrl: 'https://invalid.local',
    reasoning: true,
    input: ['text'],
    cost: { input: 1, output: 5, cacheRead: 0.05, cacheWrite: 1.25 },
    contextWindow: 200_000,
    maxTokens: 16_000,
    ...overrides,
  };
}

test('supportsResponsesBreakpoints enables Azure/OpenAI/Copilot GPT-6.x and skips GPT-5.5 and ChatGPT Codex', () => {
  const openaiCatalog = new Map<string, Model<Api>>([
    ['gpt-6.3-astra', fakeModel({ id: 'gpt-6.3-astra', provider: 'openai', api: 'openai-responses', compat: { supportsExplicitPromptCacheMode: true } as Model<Api>['compat'] })],
    ['gpt-6.1-terra', fakeModel({ id: 'gpt-6.1-terra', provider: 'openai', api: 'openai-responses', compat: { supportsExplicitPromptCacheMode: true } as Model<Api>['compat'] })],
    ['gpt-5.5', fakeModel({ id: 'gpt-5.5', provider: 'openai', api: 'openai-responses', compat: {} as Model<Api>['compat'] })],
  ]);
  const lookup = (id: string) => openaiCatalog.get(id);

  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-6.3-astra', provider: 'azure', api: 'azure-openai-responses' }), lookup), true);
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-6.1-terra', provider: 'azure-sweden', api: 'azure-openai-responses' }), lookup), true);
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-6.1-terra', provider: 'github-copilot', api: 'openai-responses' }), lookup), true);
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-6.1-terra', provider: 'openai', api: 'openai-responses', compat: { supportsExplicitPromptCacheMode: true } as Model<Api>['compat'] }), lookup), true);

  // Older models and ChatGPT Codex must not receive prompt_cache_breakpoint (HTTP 400).
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-5.5', provider: 'github-copilot', api: 'openai-responses' }), lookup), false);
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'gpt-6.3-astra', provider: 'openai-codex', api: 'openai-codex-responses' }), lookup), false);
  assert.equal(supportsResponsesBreakpoints(fakeModel({ id: 'claude-sonnet-5-5', provider: 'anthropic', api: 'anthropic-messages' }), lookup), false);
});

test('cacheResponsesPayload marks stable 4-line view cuts in hybrid mode (main) and explicit-only mode (compactor)', () => {
  const lines = Array.from({ length: 180 }, (_, i) => `${i}+1|talk: synthetic line ${i}`).join('\n');
  const view = `<chat>\n${lines}\n</chat>`;

  // Main / subagent mode: hybrid (view breakpoints without prompt_cache_options so tool loops still auto-cache).
  const mainPayload = {
    model: 'gpt-6.3-astra',
    input: [
      { role: 'developer', content: 'system prompt' },
      { role: 'user', content: [{ type: 'input_text', text: view }, { type: 'input_text', text: '\n\nUser prompt', prompt_cache_breakpoint: { mode: 'explicit' } }] },
    ],
  };
  cacheResponsesPayload(mainPayload, { explicitOnly: false });
  assert.equal('prompt_cache_options' in mainPayload, false, 'main keeps implicit end-of-turn tool-loop caching');
  const mainParts = mainPayload.input[1].content as Array<{ type: string; text: string; prompt_cache_breakpoint?: { mode: string } }>;
  assert.equal(mainParts.slice(0, -1).map(p => p.text).join(''), view, 'view text is preserved byte-for-byte');
  assert.equal(mainParts.at(-1)!.text, '\n\nUser prompt');
  assert.equal(mainParts.at(-1)!.prompt_cache_breakpoint, undefined, 'stale non-view breakpoint is cleared');
  const mainMarked = mainParts.filter(p => p.prompt_cache_breakpoint?.mode === 'explicit');
  assert.equal(mainMarked.length, 3, 'places up to 3 aligned view breakpoints');

  // Compactor mode: explicit-only sets prompt_cache_options and places adjacent fallback marks even on a compact ~38-line view.
  const shortLines = Array.from({ length: 38 }, (_, i) => `${i}+1|talk: compact line ${i}`).join('\n');
  const shortView = `<chat>\n${shortLines}\n</chat>`;
  const compPayload: Record<string, unknown> = {
    model: 'gpt-6.1-terra',
    input: [
      { role: 'developer', content: 'compact prompt' },
      { role: 'user', content: [{ type: 'input_text', text: shortView }, { type: 'input_text', text: '\n\n<input>raw</input>' }] },
    ],
  };
  cacheResponsesPayload(compPayload, { explicitOnly: true });
  assert.deepEqual(compPayload.prompt_cache_options, { mode: 'explicit' });
  const compParts = (compPayload.input as Array<{ content: Array<{ prompt_cache_breakpoint?: { mode: string } }> }>)[1].content;
  const compMarkedIndices = compParts.flatMap((p, idx) => p.prompt_cache_breakpoint?.mode === 'explicit' ? [idx] : []);
  assert.ok(compMarkedIndices.length >= 3 && compMarkedIndices.length <= 4, 'places 3–4 aligned fallback marks on a 10-block compaction view');
  assert.ok(compMarkedIndices.includes(compMarkedIndices.at(-1)! - 1), 'keeps previous 4-line block marked so 4-line growth hits cache');

  // Exhaustive zero-lookback exact-breakpoint simulation: every growth step must reuse at least one previously marked prefix.
  const markedPrefixes = (lineCount: number, explicitOnly: boolean) => {
    const v = `<chat>\n${Array.from({ length: lineCount }, (_, i) => `${i}+1|talk: line ${i}`).join('\n')}\n</chat>`;
    const p = { input: [{ role: 'user', content: [{ type: 'input_text', text: v }, { type: 'input_text', text: '\n\nq' }] }] };
    cacheResponsesPayload(p, { explicitOnly });
    const parts = p.input[0].content as Array<{ text: string; prompt_cache_breakpoint?: { mode: string } }>;
    const prefixes = new Set<string>();
    let acc = '';
    for (const part of parts) {
      acc += part.text;
      if (part.prompt_cache_breakpoint?.mode === 'explicit') prefixes.add(acc);
    }
    return prefixes;
  };
  for (let start = 80; start < 144; start++) {
    const prev = markedPrefixes(start, false);
    for (let grow = 1; grow <= 60; grow++) {
      const next = markedPrefixes(start + grow, false);
      assert.ok([...next].some(k => prev.has(k)), `main zero-lookback hit failed for start=${start}, grow=+${grow} lines`);
    }
  }
  for (let start = 24; start < 48; start++) {
    const prev = markedPrefixes(start, true);
    for (let grow = 1; grow <= 16; grow++) {
      const next = markedPrefixes(start + grow, true);
      assert.ok([...next].some(k => prev.has(k)), `compactor zero-lookback hit failed for start=${start}, grow=+${grow} lines`);
    }
  }

  // Chained continuation requests (previous_response_id) are left untouched.
  const chained = { previous_response_id: 'resp_1', input: [{ role: 'user', content: [{ type: 'input_text', text: view }] }] };
  cacheResponsesPayload(chained, { explicitOnly: false });
  assert.equal(chained.input[0].content.length, 1);

  // cacheRequestPayload dispatches to Responses breakpoints for Azure GPT-6.3 Astra.
  const azureModel = fakeModel({ id: 'gpt-6.3-astra', provider: 'azure', api: 'azure-openai-responses' });
  const lookup = (id: string) => id === 'gpt-6.3-astra' ? fakeModel({ id, provider: 'openai', api: 'openai-responses', compat: { supportsExplicitPromptCacheMode: true } as Model<Api>['compat'] }) : undefined;
  const dispatched = { input: [{ role: 'user', content: [{ type: 'input_text', text: view }, { type: 'input_text', text: '\n\nhello' }] }] };
  cacheRequestPayload(dispatched, azureModel, { lookupOpenAIModel: lookup });
  assert.ok((dispatched.input[0].content as Array<{ prompt_cache_breakpoint?: unknown }>).some(p => p.prompt_cache_breakpoint));
});

test('compactor primes cold Azure Responses views, marks explicit breakpoints, and skips rapid retries on quota limits', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'optchat-resp-comp-'));
  try {
    const sent: Array<{ parts: unknown[]; options: unknown }> = [];
    let errorMode: 'none' | 'quota' | 'tpm429' = 'none';
    let failCount = 0;
    const runtime = await ModelRuntime.create({ authPath: join(dir, 'auth.json'), modelsPath: null, modelsStorePath: join(dir, 'models.json'), refreshOnCreate: false });
    runtime.registerProvider('openai', {
      baseUrl: 'https://invalid.local', apiKey: 'synthetic', api: 'openai-responses',
      models: [fakeModel({ id: 'gpt-6.1-terra', provider: 'openai', api: 'openai-responses', compat: { supportsExplicitPromptCacheMode: true } as Model<Api>['compat'] })],
    });
    runtime.registerProvider('azure-sweden', {
      baseUrl: 'https://invalid.local', apiKey: 'synthetic', api: 'azure-openai-responses',
      models: [fakeModel({ id: 'gpt-6.1-terra', provider: 'azure-sweden', api: 'azure-openai-responses' })],
      streamSimple(model, context, options) {
        const stream = createAssistantMessageEventStream();
        void (async () => {
          const req = context.messages.find(m => m.role === 'user')!;
          const content = Array.isArray(req.content) ? req.content.flatMap(c => c.type === 'text' ? [{ type: 'input_text', text: c.text }] : []) : [];
          const payload = await options?.onPayload?.({ model: model.id, input: [{ role: 'user', content }] }, model) as { input: Array<{ content: unknown[] }>; prompt_cache_options?: unknown };
          sent.push({ parts: payload.input[0].content, options: payload.prompt_cache_options });
          const errorMessage = errorMode === 'quota' ? '429 Codex error: The usage limit has been reached'
            : errorMode === 'tpm429' ? '429 Rate limit reached for TPM; retry after 1s' : undefined;
          const message: AssistantMessage = {
            role: 'assistant', content: [{ type: 'text', text: 'compact summary' }], api: model.api, provider: model.provider,
            model: model.id, timestamp: Date.now(), stopReason: errorMessage ? 'error' : 'stop',
            ...(errorMessage ? { errorMessage } : {}),
            usage: emptyUsage(),
          };
          stream.push({ type: 'start', partial: message });
          await new Promise(resolve => setTimeout(resolve, 25));
          if (errorMessage) {
            failCount++;
            stream.push({ type: 'error', reason: 'error', error: message });
            stream.end();
            return;
          }
          stream.push({ type: 'text_delta', contentIndex: 0, delta: 'compact summary', partial: message });
          stream.push({ type: 'done', reason: 'stop', message });
          stream.end();
        })();
        return stream;
      },
    });
    const compress = createCompressor(new ModelRegistry(runtime), () => ({ provider: 'azure-sweden', model: 'gpt-6.1-terra', thinking: 'medium' }), { retryDelays: [10, 20] });
    const view = `<chat>\n${'0+1|user: an old remembered line\n'.repeat(60)}</chat>`;
    const run = (tag: string) => compress({ context: view, source: `${'x'.repeat(600)}\n${tag}`, part: { l: 0, i: 0 }, images: [] }, new AbortController().signal);

    // Parallel calls on a cold Azure view wait for the primer first.
    const parallel = ['a', 'b', 'c'].map(run);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(sent.length, 1, 'only the primer starts while the Azure view is cold');
    await Promise.all(parallel);
    assert.equal(sent.length, 3);
    assert.deepEqual(sent[0].options, { mode: 'explicit' });
    assert.ok(sent[0].parts.some(p => JSON.stringify(p).includes('"prompt_cache_breakpoint":{"mode":"explicit"}')));

    // Quota exhaustion surfaces immediately without burning retryTransient's extra 2 retries.
    errorMode = 'quota';
    await assert.rejects(() => run('d'), /usage limit has been reached/i);
    assert.equal(failCount, 1, 'quota limit error skips rapid transient retries');

    // Short per-minute 429 rate limits still use retryTransient's fast retries (1 initial + 2 retries = 3).
    failCount = 0;
    errorMode = 'tpm429';
    await assert.rejects(() => run('e'), /Rate limit reached/i);
    assert.equal(failCount, 3, 'transient per-minute 429 still uses fast transient retries');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Memory applies exponential retry backoff and retryNow() resets backoff immediately', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'optchat-backoff-'));
  const timestamps: number[] = [];
  let shouldFail = true;
  const memory = new Memory(dir, async () => {
    timestamps.push(Date.now());
    if (shouldFail) throw new Error('transient backend error');
    return 'user: recovered summary';
  }, () => {}, 128_000, 8, 40);
  try {
    memory.append('user', 'long content '.repeat(80));
    // Wait through 3 failed attempts: initial (t0), +40ms (t1), +80ms (t2)
    for (const deadline = Date.now() + 2000; timestamps.length < 3 && Date.now() < deadline;) {
      await new Promise(r => setTimeout(r, 10));
    }
    assert.ok(timestamps.length >= 3, 'ran at least 3 attempts');
    const gap1 = timestamps[1] - timestamps[0];
    const gap2 = timestamps[2] - timestamps[1];
    assert.ok(gap2 >= gap1, `second backoff (${gap2}ms) should be >= first (${gap1}ms)`);

    // Now switch to healthy and call retryNow(): should recover promptly without waiting for full backoff.
    shouldFail = false;
    const before = Date.now();
    memory.retryNow();
    await memory.settle(AbortSignal.timeout(1000));
    assert.ok(memory.ready);
    assert.equal(memory.lastError, undefined);
    assert.ok(Date.now() - before < 250, 'retryNow() bypassed pending backoff');
  } finally {
    await memory.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('roleCacheStats, formatCacheSummary, and UsageLedger.sessionCacheSummary track main and compactor cache hits', () => {
  const dir = mkdtempSync(join(tmpdir(), 'optchat-cache-stats-'));
  try {
    const ledger = new UsageLedger(dir);
    const s = 'sess-1';
    const mk = (input: number, cacheRead: number, cacheWrite = 0) => ({
      ...emptyUsage(), input, cacheRead, cacheWrite, totalTokens: input + cacheRead + cacheWrite,
    });
    // Zero-token failures must not distort cache percentages.
    ledger.add({ id: 'z1', date: new Date().toISOString(), role: 'compactor', session: s, provider: 'openai-c', model: 'gpt-6.1-sol', usage: emptyUsage() });
    assert.equal(ledger.sessionCacheSummary(s), '');

    ledger.add({ id: 'm1', date: new Date().toISOString(), role: 'main', session: s, provider: 'azure', model: 'gpt-6.3-astra', usage: mk(1000, 0, 0) });
    ledger.add({ id: 'm2', date: new Date().toISOString(), role: 'main', session: s, provider: 'azure', model: 'gpt-6.3-astra', usage: mk(100, 900, 0) });
    ledger.add({ id: 'c1', date: new Date().toISOString(), role: 'compactor', session: s, provider: 'azure-sweden', model: 'gpt-6.1-terra', usage: mk(200, 800, 0) });
    ledger.add({ id: 'other', date: new Date().toISOString(), role: 'main', session: 'sess-2', provider: 'azure', model: 'gpt-6.3-astra', usage: mk(5000, 0, 0) });

    assert.equal(ledger.sessionCacheSummary(s), 'cache main 45% (last 90%) · comp 80% (last 80%)');
    assert.deepEqual(roleCacheStats(ledger.select('This session', s), 'main'), { calls: 2, recentPct: 45, lastPct: 90 });
    assert.deepEqual(roleCacheStats(ledger.select('This session', s), 'compactor'), { calls: 1, recentPct: 80, lastPct: 80 });
    assert.equal(formatCacheSummary({ calls: 2, recentPct: 94, lastPct: 96 }, undefined), 'cache main 94% (last 96%)');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
