import { describe, expect, it } from 'vitest'
import { cliChatResumeSourceIsBusy } from './cli-chat-resume-activity'

describe('cli chat resume source', () => {
  it('marks a working agent busy so switching cannot drop its reasoning', () => {
    const statuses = new Map([['tab:leaf', { state: 'working' }]])

    expect(cliChatResumeSourceIsBusy(statuses, 'tab:leaf')).toBe(true)
  })

  it('lets a finished agent switch, and an unknown pane is not busy', () => {
    const statuses = new Map([
      ['done', { state: 'done' }],
      ['blocked', { state: 'blocked' }]
    ])

    expect(cliChatResumeSourceIsBusy(statuses, 'done')).toBe(false)
    expect(cliChatResumeSourceIsBusy(statuses, 'blocked')).toBe(false)
    expect(cliChatResumeSourceIsBusy(statuses, 'missing')).toBe(false)
  })
})
