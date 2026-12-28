// When the map key starts collapsed. Pure, so tests import it directly.

/** Below this width the key starts collapsed, since open it covers much of a phone's map. */
export const KEY_PHONE_WIDTH = 640

/**
 * Whether the map key starts collapsed: the user's last choice when there is
 * one ('1' or '0' in storage), otherwise collapsed on a phone-width screen.
 */
export function initialKeyCollapsed(stored: string | null, width: number): boolean {
  if (stored === '1') return true
  if (stored === '0') return false
  return Number.isFinite(width) && width > 0 && width < KEY_PHONE_WIDTH
}
