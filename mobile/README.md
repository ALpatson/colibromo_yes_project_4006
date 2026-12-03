# mobile/: Expo React Native app (Step 6)

Expo SDK 58 + TypeScript + Expo Router, run in **Expo Go** (no native build needed, iOS and Android). For now it talks to the laptop's `cpipe ui --phone` instead of the Step 5 backend (D-025, [docs/api.md](../docs/api.md)).

| Screen | File | PRD R6.2 |
|---|---|---|
| Rooms: the laptop's rooms with a picture of each (or its three heights before it has frames) and their status | `src/app/index.tsx` | 1 |
| New room: its name | `src/app/new.tsx` | 2 |
| Room. While filming or processing: filming tips, the three videos (film or choose), upload with progress, processing. Once ready: the room's picture with *Walk through*, **✦ Renovate**, the renovation's progress, its renovations as cards (one view half before, half after) with *Compare in 3D*, the videos folded into one line. *Delete room* | `src/app/scene/[id].tsx` | 3, 5, 6 |
| Renovate: style cards (Scandinavian, Japandi, Modern minimalist, with a sample picture each in `assets/images/styles/`), optional text, *Preview* (one view half before, half after), then *Renovate the room* after a confirmation (D-032, [docs/renovation.md](../docs/renovation.md)) | `src/app/renovate/[id].tsx` | |
| Filming one height (`expo-camera`), with a "Too fast: turn slower" warning from the gyroscope (`expo-sensors`, above 1 rad/s) | `src/app/capture.tsx` | 4 |
| Laptop connection: address + pairing code | `src/app/settings.tsx` | R6.3 |
| 3D room: the web viewer full screen (WebView); from *Compare*, a Before / After switch that flips between the room and a renovated version where you stand | `src/app/viewer/[id].tsx` | 7 |

A room's renovated versions ("afters") are found on the laptop next to its run: `runs/<room>/after/` (`cpipe renovate`, D-031) and `runs/<room>/edits/<name>/` (`cpipe edit`, D-030). Both are splats in the same coordinates as the room, so the viewer loads both and only switches which one is drawn.

Look: colours of a renovation site (plaster, graphite, chalk-line blue, oak; `src/constants/theme.ts`, always light, also in dark mode), short forms as sheets from the bottom (`src/components/sheet.tsx`), and the three filming heights drawn as a measuring rule: on the room screen, the filming screen, and as three marks per room in the rooms list (`src/components/mini-heights.tsx`).

Everything uses modules included in Expo Go (D-026). The upload runs outside the screens (`uploadRoom` in `src/upload.ts`): leaving the room's screen does not stop it, and the processing starts on the laptop when it ends. Not done yet: resuming an upload after the app was closed (tapping the button again sends only the videos the laptop does not have), exposure/focus lock while filming.

## Run it

On the laptop (phone and laptop on the same Wi-Fi):

```bash
cpipe ui --phone          # prints the address and pairing code for the app
cd viewer && npm run dev  # the viewer the app opens rooms in
cd mobile && npm install && npx expo start --lan
```

On the phone: install **Expo Go** (App Store / Play Store) and scan the QR code that `expo start` prints (iPhone: with the Camera app). In the app, tap **Laptop** and enter the address and code.

The first time, Windows asks whether Python and Node.js may accept connections: allow them on **private** networks. If the phone cannot reach the laptop (some school or office Wi-Fi keeps devices apart), connect the laptop to the phone's hotspot instead.

```bash
npx tsc --noEmit   # type check
npx expo-doctor    # dependency check
```
