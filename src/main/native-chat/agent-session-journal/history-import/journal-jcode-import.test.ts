import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { prepareJcodeImport } from './journal-jcode-import'
import {
  LEGACY_IMPORT_BLOCK_LIMITS,
  MAX_LEGACY_IMPORT_RETAINED_BYTES
} from './journal-transcript-import-limits'

let dir = ''
const id = 'session_sheep_1795887171124_193de0e33504e169'

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'jcode-import-'))
})
afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
})

const writeSnapshot = (body: unknown) => writeFile(join(dir, `${id}.json`), JSON.stringify(body))
const prepare = (filePath: string) =>
  prepareJcodeImport(id, { filePath }, LEGACY_IMPORT_BLOCK_LIMITS, MAX_LEGACY_IMPORT_RETAINED_BYTES)

describe('jcode transcript import', () => {
  it('imports prompts, replies, reasoning and tools while skipping injected context', async () => {
    await writeSnapshot({
      id,
      working_dir: dir,
      messages: [
        {
          id: 'system',
          role: 'user',
          display_role: 'system',
          content: [{ type: 'text', text: '<system-reminder>context</system-reminder>' }]
        },
        {
          id: 'prompt',
          role: 'user',
          content: [{ type: 'text', text: 'Reply with exactly OK' }],
          timestamp: '2026-11-28T17:32:54Z'
        },
        {
          id: 'answer',
          role: 'assistant',
          content: [
            { type: 'text', text: 'OK' },
            { type: 'reasoning', text: 'It is a simple prompt.' },
            { type: 'tool_use', id: 'call-1', name: 'read', input: { path: 'a.txt' } }
          ],
          timestamp: '2026-11-28T17:32:56Z'
        },
        {
          id: 'result',
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'call-1', content: 'contents' }],
          timestamp: '2026-11-28T17:32:57Z'
        }
      ]
    })

    const imported = await prepare(join(dir, `${id}.json`))
    expect(imported.ok).toBe(true)
    if (!imported.ok) {
      return
    }
    expect(imported.items.map((item) => item.identity)).toEqual([
      { provider: 'legacy', agent: 'jcode', sessionId: id, recordId: 'prompt:0' },
      { provider: 'legacy', agent: 'jcode', sessionId: id, recordId: 'answer:0' },
      { provider: 'legacy', agent: 'jcode', sessionId: id, recordId: 'answer:1' },
      { provider: 'legacy', agent: 'jcode', sessionId: id, recordId: 'answer:2' },
      { provider: 'legacy', agent: 'jcode', sessionId: id, recordId: 'result:0' }
    ])
    expect(imported.items.map((item) => item.body)).toEqual([
      { kind: 'message', role: 'user', blocks: [{ type: 'text', text: 'Reply with exactly OK' }] },
      { kind: 'message', role: 'assistant', blocks: [{ type: 'text', text: 'OK' }] },
      {
        kind: 'message',
        role: 'reasoning',
        blocks: [{ type: 'text', text: 'It is a simple prompt.' }]
      },
      {
        kind: 'tool-call',
        name: 'read',
        input: { path: 'a.txt' },
        callId: 'call-1',
        state: 'completed'
      },
      {
        kind: 'message',
        role: 'tool',
        blocks: [{ type: 'tool-result', output: 'contents', callId: 'call-1' }]
      }
    ])
    expect(imported.items[0]?.observedAt).toBe(Date.parse('2026-11-28T17:32:54Z'))
  })

  it('refuses a snapshot whose id and file name are another session', async () => {
    await writeFile(
      join(dir, 'session_other_1_abc.json'),
      JSON.stringify({ id: 'session_other_1_abc', working_dir: dir, messages: [] })
    )
    const imported = await prepareJcodeImport(
      id,
      { filePath: join(dir, 'session_other_1_abc.json') },
      LEGACY_IMPORT_BLOCK_LIMITS,
      MAX_LEGACY_IMPORT_RETAINED_BYTES
    )
    expect(imported).toMatchObject({
      ok: false,
      error: 'The saved conversation does not match the requested provider identity.'
    })
  })

  it('reports an empty snapshot as sourceEmpty', async () => {
    await writeSnapshot({ id, working_dir: dir, messages: [] })
    const imported = await prepare(join(dir, `${id}.json`))
    expect(imported).toMatchObject({ ok: true, items: [], sourceEmpty: true })
  })
})
