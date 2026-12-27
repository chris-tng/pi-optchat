import { randomUUID } from 'node:crypto';
import { appendFileSync, closeSync, openSync, readSync } from 'node:fs';
import type { AssistantMessage } from '@earendil-works/pi-ai';
import { parseSessionEntries, type FileEntry, type SessionEntry } from '@earendil-works/pi-coding-agent';
import { appendJson } from './store.ts';
import { formatCacheSummary, loadUsage, selectUsage, usageFile, usageWarnings, validEntry, type RoleCacheStats, type UsageEntry, type UsageRange, type UsageRole } from './usage-record.ts';
export { cacheShare, emptyUsage, formatCacheSummary, ranges, roleCacheStats, summarizeUsage, type RoleCacheStats, type UsageEntry, type UsageRange, type UsageRole } from './usage-record.ts';

interface RoleCacheSample { sent: number; read: number }
const CACHE_WINDOW = 20;

/** One profile's ledger. Stable message IDs make resume/backfill idempotent. */
export class UsageLedger {
  readonly entries: UsageEntry[];
  private invalid: number;
  private readonly ids: Set<string>;
  private readonly cursors = new Map<string, number>();
  private readonly sessionCache = new Map<string, Partial<Record<UsageRole, RoleCacheSample[]>>>();
  private readonly file: string;
  constructor(directory: string) {
    this.file = usageFile(directory);
    const { entries, ids, invalid, torn } = loadUsage(directory, true);
    this.entries = entries; this.ids = ids; this.invalid = invalid;
    if (torn) appendFileSync(this.file, '\n');
  }
  get warnings() { return usageWarnings(this.invalid); }
  private trackCache(entry: UsageEntry) {
    if (!entry.session) return;
    const bucket = this.sessionCache.get(entry.session);
    if (!bucket) return;
    const s = entry.usage.input + entry.usage.cacheRead + entry.usage.cacheWrite;
    if (s <= 0) return;
    const ring = bucket[entry.role] ?? (bucket[entry.role] = []);
    ring.push({ sent: s, read: entry.usage.cacheRead });
    if (ring.length > CACHE_WINDOW) ring.shift();
  }
  /** O(1) rolling recent cache stats (last 20 non-zero calls per role in this session, seeded once then updated in `add()`). */
  sessionCacheSummary(session: string): string {
    let bucket = this.sessionCache.get(session);
    if (!bucket) {
      bucket = {};
      this.sessionCache.set(session, bucket);
      for (const entry of this.entries) if (entry.session === session) this.trackCache(entry);
    }
    const toStats = (ring?: RoleCacheSample[]): RoleCacheStats | undefined => {
      if (!ring?.length) return undefined;
      let sent = 0, read = 0;
      for (const sample of ring) { sent += sample.sent; read += sample.read; }
      const last = ring[ring.length - 1];
      return { calls: ring.length, recentPct: Math.round(100 * read / sent), lastPct: Math.round(100 * last.read / last.sent) };
    };
    return formatCacheSummary(toStats(bucket.main), toStats(bucket.compactor));
  }
  add(entry: UsageEntry) {
    if (!validEntry(entry)) { this.invalid++; return; }
    if (entry.id && this.ids.has(entry.id)) return;
    appendJson(this.file, entry);
    this.entries.push(entry); if (entry.id) this.ids.add(entry.id);
    this.trackCache(entry);
  }
  compression(message: AssistantMessage, role: 'compactor' | 'import', session: string) {
    this.add({ id: randomUUID(), date: new Date().toISOString(), role, session, provider: message.provider, model: message.model, usage: message.usage });
  }
  backfill(entries: SessionEntry[], session: string, role: 'main' | 'subagent' = 'main', runId?: string) {
    const cursorKey = `${session}:${runId ?? ''}`;
    const cursor = this.cursors.get(cursorKey) ?? 0;
    this.record(entries.slice(cursor <= entries.length ? cursor : 0), session, role, runId);
    this.cursors.set(cursorKey, entries.length);
  }
  /** Backfill a completed download without loading its whole transcript (including images) into memory. */
  backfillFile(file: string, session: string, runId: string) {
    const buffer = Buffer.allocUnsafe(256 * 1024), decoder = new TextDecoder();
    const fd = openSync(file, 'r');
    let tail = '';
    try {
      for (let n; (n = readSync(fd, buffer)) > 0;) {
        const chunk = decoder.decode(buffer.subarray(0, n), { stream: true }), end = chunk.lastIndexOf('\n') + 1;
        if (!end) { tail += chunk; continue; }
        this.record(parseSessionEntries(tail + chunk.slice(0, end)), session, 'subagent', runId);
        tail = chunk.slice(end);
      }
      this.record(parseSessionEntries(tail + decoder.decode()), session, 'subagent', runId);
    } finally { closeSync(fd); }
  }
  private record(entries: FileEntry[], session: string, role: 'main' | 'subagent', runId?: string) {
    for (const entry of entries) {
      // Pi forks preserve entry IDs/timestamps. Never count inherited responses twice.
      const id = `entry:${entry.id}:${entry.timestamp}`;
      if (entry.type === 'message') {
        const message = entry.message;
        if ((message.role === 'assistant' || message.role === 'toolResult') && message.usage) this.add({ id,
          date: new Date(message.timestamp).toISOString(), role, session, runId,
          provider: message.role === 'assistant' ? message.provider : undefined,
          model: message.role === 'assistant' ? message.model : 'tool usage (model unavailable)', usage: message.usage });
      }
      else if ((entry.type === 'usage' || entry.type === 'compaction' || entry.type === 'branch_summary') && entry.usage) {
        this.add({ id, date: entry.timestamp, role, session, runId, model: 'session overhead', usage: entry.usage });
      }
    }
  }
  select(range: UsageRange, session: string, now = Date.now()) { return selectUsage(this.entries, range, now, session); }
}
