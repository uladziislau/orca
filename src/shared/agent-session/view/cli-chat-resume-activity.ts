/** A working agent has reasoning that has not reached the transcript yet. */
export function cliChatResumeSourceIsBusy(
  statuses: ReadonlyMap<string, { state: string }>,
  paneKey: string
): boolean {
  return statuses.get(paneKey)?.state === 'working'
}
