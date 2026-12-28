// Keyboard handling for the map tour (ISSUE-8), kept pure so tests import it.
// Escape closes the tour like the other map dialogs; the arrow keys page
// through the steps, matching the Back and Next buttons.

export type TourKeyAction = 'close' | 'next' | 'back' | null

export function tourKeyAction(key: string, step: number, total: number): TourKeyAction {
  if (key === 'Escape' || key === 'Esc') return 'close'
  if (key === 'ArrowRight' && step < total - 1) return 'next'
  if (key === 'ArrowLeft' && step > 0) return 'back'
  return null
}
