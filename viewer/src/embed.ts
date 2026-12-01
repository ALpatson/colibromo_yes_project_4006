/**
 * Messages to the page embedding the viewer (PRD R4.6, docs/viewer.md): the
 * mobile app's WebView (window.ReactNativeWebView) or a parent iframe.
 * Outside those, nothing is sent.
 */
export type ViewerEvent =
  | { type: "progress"; stage: "download" | "decode"; loaded: number; total: number }
  | { type: "loaded" }
  | { type: "error"; message: string };

declare global {
  interface Window {
    ReactNativeWebView?: { postMessage(message: string): void };
    /** Set by main.ts once a room with a renovated version is loaded. */
    roomViewer?: { setVersion(version: "before" | "after"): void };
  }
}

export function notifyHost(event: ViewerEvent): void {
  const message = JSON.stringify({ source: "room-viewer", ...event });
  if (window.ReactNativeWebView) window.ReactNativeWebView.postMessage(message);
  else if (window.parent !== window) window.parent.postMessage(message, "*");
}
