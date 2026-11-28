import { readFile, stat } from 'node:fs/promises'
import { sessionIdFromFileName } from '../../../ai-vault/parsing/session-scanner-accumulator'
import { arrayValue, asRecord } from '../../../ai-vault/parsing/session-record-fields'
import { timestampMs } from '../../../ai-vault/parsing/session-record-time'
import { extractContentText } from '../../../ai-vault/parsing/session-scanner-text-normalization'
import type {
  NativeChatBlock,
  NativeChatMessage,
  NativeChatRole
} from '../../../../shared/native-chat/native-chat-types'
import { extractString } from '../../../../shared/text/trimmed-string'
import type { JournalPayloadLimits } from '../item-lifecycle/journal-payload-bounds'
import {
  assertAdoptedSourceIdentity,
  type AdoptedTranscriptSource
} from './adopted-transcript-source'
import { createNewestItemWindow } from './journal-newest-item-window'
import { replacementItem } from './journal-replacement-items'
import type { RecordIdImportResult } from './journal-record-id-import'

/** A Jcode snapshot is one JSON document, so a whole-file cap protects the importer. */
const MAX_JCODE_SNAPSHOT_BYTES = 64 * 1024 * 1024

/** Internal display roles and scheduled runs must not seed chat history. */
function isInjectedContextMessage(message: Record<string, unknown>): boolean {
  if (message.display_role === 'system' || message.display_role === 'background_task') {
    return true
  }
  if (message.role === 'system') {
    return true
  }
  const text = extractContentText(message.content) ?? ''
  return text.startsWith('[Scheduled task]') || text.startsWith('<system-reminder>')
}

type ImportedBlock = {
  role: NativeChatRole
  block: NativeChatBlock
  /** Appended to the message id, so split blocks keep stable, distinct record ids. */
  suffix: string
}

/** A Jcode image block carries base64; only reasonably sized images become inline refs. */
function imageBlock(block: Record<string, unknown>): NativeChatBlock | null {
  const data = extractString(block.data)
  const mediaType = extractString(block.media_type) ?? 'image/png'
  if (!data || data.length > 2 * 1024 * 1024) {
    return null
  }
  return { type: 'image-ref', url: `data:${mediaType};base64,${data}`, alt: 'image' }
}

function toolResultOutput(value: unknown): string {
  if (typeof value === 'string') {
    return value
  }
  const text = extractContentText(value)
  if (text !== null) {
    return text
  }
  try {
    return JSON.stringify(value)
  } catch {
    return String(value)
  }
}

function contentBlocks(
  content: unknown,
  messageRole: 'user' | 'assistant' | 'tool'
): ImportedBlock[] {
  const blocks =
    typeof content === 'string' ? [{ type: 'text', text: content }] : arrayValue(content)
  const imported: ImportedBlock[] = []
  for (const [index, raw] of blocks.entries()) {
    const block = asRecord(raw)
    if (!block) {
      continue
    }
    const suffix = `:${index}`
    const type = extractString(block.type)
    if (type === 'text') {
      const text = extractString(block.text)
      if (text) {
        imported.push({ role: messageRole, block: { type: 'text', text }, suffix })
      }
    } else if (type === 'reasoning') {
      const text = extractString(block.text)
      if (text) {
        imported.push({ role: 'reasoning', block: { type: 'text', text }, suffix })
      }
    } else if (type === 'tool_use') {
      imported.push({
        role: 'assistant',
        block: {
          type: 'tool-call',
          name: extractString(block.name) ?? 'tool',
          input: block.input ?? {},
          ...(extractString(block.id) ? { callId: extractString(block.id)! } : {})
        },
        suffix
      })
    } else if (type === 'tool_result') {
      imported.push({
        role: 'tool',
        block: {
          type: 'tool-result',
          output: toolResultOutput(block.content),
          ...(block.is_error === true ? { isError: true } : {}),
          ...(extractString(block.tool_use_id) ? { callId: extractString(block.tool_use_id)! } : {})
        },
        suffix
      })
    } else if (type === 'image') {
      const image = imageBlock(block)
      if (image) {
        imported.push({ role: messageRole, block: image, suffix })
      }
    }
    // tool_reference is display metadata for the following tool call.
  }
  return imported
}

/** Jcode sessions store messages as a JSON array of content blocks; message ids are stable, so
 *  they become legacy record ids. Split blocks get an index suffix to keep identities unique. */
export async function prepareJcodeImport(
  sessionId: string,
  options: { filePath?: string; source?: AdoptedTranscriptSource; signal?: AbortSignal },
  limits: JournalPayloadLimits,
  retainedBytes: number
): Promise<RecordIdImportResult> {
  const { filePath, source, signal } = options
  if (!filePath) {
    return { ok: false, error: `No transcript found for jcode session ${sessionId}` }
  }
  try {
    const info = await stat(filePath)
    if (!info.isFile()) {
      return { ok: false, error: `No transcript found for jcode session ${sessionId}` }
    }
    if (info.size > MAX_JCODE_SNAPSHOT_BYTES) {
      return { ok: false, error: 'The saved conversation is too large to import.' }
    }
    const record = asRecord(JSON.parse(await readFile(filePath, 'utf8')))
    if (!record) {
      return { ok: false, error: 'The saved conversation could not be read.' }
    }
    const storedId = extractString(record.id) ?? extractString(record.session_id)
    const fileId = sessionIdFromFileName(filePath)
    if (storedId && storedId !== sessionId && fileId !== sessionId) {
      return {
        ok: false,
        error: 'The saved conversation does not match the requested provider identity.'
      }
    }
    if (!storedId && fileId !== sessionId) {
      return {
        ok: false,
        error: 'The saved conversation does not match the requested provider identity.'
      }
    }
    signal?.throwIfAborted()
    if (source) {
      const cwd = extractString(record.working_dir) ?? extractString(record.working_directory)
      await assertAdoptedSourceIdentity(
        source,
        { sessionId: storedId ?? fileId, cwd },
        Boolean(cwd),
        signal
      )
    }

    const newest = createNewestItemWindow(retainedBytes)
    let imported = 0
    const rawMessages = arrayValue(record.messages)
    for (const [messageIndex, rawMessage] of rawMessages.entries()) {
      signal?.throwIfAborted()
      const message = asRecord(rawMessage)
      if (!message || isInjectedContextMessage(message)) {
        continue
      }
      const role = extractString(message.role)
      if (role !== 'user' && role !== 'assistant' && role !== 'tool') {
        continue
      }
      const timestamp = timestampMs(message.timestamp)
      const messageId = extractString(message.id) ?? `message-${messageIndex}`
      for (const part of contentBlocks(message.content, role)) {
        const chat: NativeChatMessage = {
          id: `${messageId}${part.suffix}`,
          role: part.role,
          blocks: [part.block],
          timestamp: Number.isFinite(timestamp) ? timestamp : null,
          source: 'transcript'
        }
        newest.push(
          replacementItem(
            chat,
            {
              provider: 'legacy',
              agent: 'jcode',
              sessionId,
              recordId: chat.id
            },
            limits
          )
        )
        imported++
      }
    }
    return { ok: true, items: newest.items(), sourceEmpty: imported === 0 }
  } catch (error) {
    return {
      ok: false,
      error: error instanceof Error ? error.message : String(error),
      cause: error
    }
  }
}
