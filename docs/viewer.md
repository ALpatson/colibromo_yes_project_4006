# Viewer embedding (PRD R4.6)

The viewer (`viewer/`) tells the page or app embedding it how loading goes. Inside the mobile app's WebView it calls `window.ReactNativeWebView.postMessage`; inside an iframe, `window.parent.postMessage`. Opened directly in a browser, it sends nothing. The code is in `viewer/src/embed.ts`.

Each message is a JSON string with `"source": "room-viewer"`:

| `type` | Fields | When |
|---|---|---|
| `progress` | `stage` (`download` or `decode`), `loaded`, `total` (bytes; `total` 0 if unknown) | while the splat loads, at most once per percent |
| `loaded` | | the room is shown |
| `error` | `message` | the splat or the snapshot failed to load |

Not done yet: commands from the app to the viewer (`load(src)`, `resetView`).
