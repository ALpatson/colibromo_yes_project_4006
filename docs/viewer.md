# Viewer embedding (PRD R4.6)

The viewer (`viewer/`) tells the page or app embedding it how loading goes. Inside the mobile app's WebView it calls `window.ReactNativeWebView.postMessage`; inside an iframe, `window.parent.postMessage`. Opened directly in a browser, it sends nothing. The code is in `viewer/src/embed.ts`.

Each message is a JSON string with `"source": "room-viewer"`:

| `type` | Fields | When |
|---|---|---|
| `progress` | `stage` (`download` or `decode`), `loaded`, `total` (bytes; `total` 0 if unknown) | while the splat loads, at most once per percent |
| `loaded` | | the room is shown |
| `error` | `message` | the splat or the snapshot failed to load |

## Before and after

Opened with `?run=runs/<room>&after=runs/<room>/<version>`, the viewer loads the room and a renovated version of it (same coordinates) into the same levelled group and draws one at a time; walk area, hotspots and eye height come from the room. In a browser it shows its own Before / After buttons (and the **B** key). Inside the mobile app those are hidden: the app shows its own switch and calls

```js
window.roomViewer.setVersion("before" | "after");
```

(with `webView.injectJavaScript`), which keeps the camera where it is. `window.roomViewer` exists once a room with an after is loaded; the viewer opens on "after".

Not done yet: other commands from the app to the viewer (`load(src)`, `resetView`).
