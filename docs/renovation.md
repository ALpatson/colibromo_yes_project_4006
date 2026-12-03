# Renovation (experiment)

Turn a trained room into a renovated one from a style and/or a short text, then walk through both in the viewer. This is an **early experiment**: the PRD plans renovation for a later stage (PRD §2.2 note, decisions D-031 and D-032). It can be started from the phone app, the laptop page or the command line.

> **Privacy.** Every frame of the room is sent to Google (Gemini) to be edited. Use it on your own test rooms, and on a client's home only with the client's agreement.

## How it works

1. **Preview.** One frame of the room is renovated and shown next to the original (about 15 s). You choose a **style** (Japandi, Scandinavian, Modern minimalist: each piece of furniture is restyled where it stands) and/or describe the changes (*blue table, oak floor*); your words win over the style.
2. **Approve.** If it looks right, every training frame is renovated the same way, with the preview as a reference image so colours and new objects stay consistent between views.
3. **Locked rules.** Every request tells the model not to add or remove objects, not to touch walls, doors, windows or the camera, and to keep walls flat (no panelling).
4. **Checks.** Frames where the model moved, straightened or zoomed the camera are dropped (edge comparison with the original, threshold 0.6), and so are frames recoloured unlike their neighbours (colour check, threshold 12).
5. **Training.** The renovated frames are trained on the **same camera poses** as the original room, so both scenes line up and the viewer can switch between them.
6. **Fog cleanup.** Almost transparent splats and lonely floating ones are removed from the renovated scene (the trained file is kept as `after/scene_raw.ply`).

Both the preview and the frames use Gemini **Flash** (`gemini-3.1-flash-image`, about 10-15 s an image): on our tests it kept the camera view much better than Pro (D-032). Time for a room of 150 frames: about 10-20 min of Gemini calls, then about an hour of Brush training on the laptop.

## Setup

Add the Google AI Studio key to the `.env` file at the repository root:

```
GEMINI_API_KEY=...
```

(An environment variable `GEMINI_API_KEY` also works, and so does the older name `OPENROUTER_API_KEY`.) The key is never printed or logged.

## From the phone app

On a ready room, tap **✦ Renovate**: choose a style card and/or type your ideas, tap **Preview**, check the picture (left half today, right half renovated), then **Renovate the room** (the app asks to confirm). The room's screen shows the progress (views, then the 3D room); you can close the app meanwhile. When it is done the renovation appears under *Renovations* with **Compare in 3D**.

## From the page (`cpipe ui`)

Train the room as usual. Card **4. Renovate** then appears under the result:

1. Choose a **Style** and/or describe the renovation, e.g. *white walls, light oak floor, clear the table and paint it blue, glass door with a white frame*.
2. Choose the **view for the preview**: one that shows what you want to change.
3. **Preview**, check before / after. Change the text and preview again until it is right.
4. **Looks good: renovate the whole room.** Progress is shown (frames, then training). If it stops (quota, network), **Resume renovation** continues where it stopped.
5. **Open before / after in viewer**: the viewer opens on the renovated room; the **Before / After** buttons (or the **B** key) switch.

## From the command line

```powershell
cpipe renovate --output data\runs\Room4 --text "white walls, light oak floor"   # preview
cpipe renovate --output data\runs\Room4 --style japandi --text "blue table"       # style + extras
cpipe renovate --output data\runs\Room4 --all --set train.trainer=brush ...     # whole room + training + fog cleanup
```

`--frame middle_00013.jpg` picks the preview frame. `--all` takes the same settings as `cpipe run` (`--preset`, `--set`).

## Files

Everything is inside the room's run folder:

| Path | What |
|---|---|
| `after/renovation.json` | style, text, model, preview frame, view and colour score of every frame, state, error, fog removed |
| `after/preview.png` | the approved preview (reference for every frame) |
| `after/colmap/images/` | renovated frames that kept their view |
| `after/rejected/` | renovated frames that were dropped |
| `after/scene.ply`, `after/cameras.json` | the renovated scene (after training and fog cleanup) |
| `after/scene_raw.ply` | the renovated scene as trained, before the fog cleanup |

A new preview starts a new renovation: the previous `after/` folder is deleted.

## What to expect

Tried on Room4 (Oct 2026):

- **Works well:** repainting walls, a new floor, recolouring furniture, clearing a table.
- **Harder:** new objects (a chair) are not always placed at exactly the same spot in every view, so they can look blurred or doubled in 3D. Glass is hard for Gaussian Splatting. The model sometimes changes things the text did not ask for (it removed a stool once): check the preview and say what to keep.
- **Low, tilted frames** are the ones the model most often reframes; they are dropped by the view check, so parts seen only from low down can be weaker in the renovated scene.
- **Narrow rooms filmed close up** (room Fgg, a corridor) keep fewer frames than open rooms: small framing changes move the outlines a lot.
- **Styles** restyle every piece of furniture, so they change more than a short text: expect fewer frames kept than for a simple repaint.
