# Renovation (experiment)

Turn a trained room into a renovated one from a short text, then walk through both in the viewer. This is an **early experiment**: the PRD plans renovation for a later stage (PRD §2.2 note, decision D-031).

> **Privacy.** Every frame of the room is sent to Google (Gemini) to be edited. Use it on your own test rooms, and on a client's home only with the client's agreement.

## How it works

1. **Preview.** One frame of the room is renovated from your text and shown next to the original (about 20 s, a few cents).
2. **Approve.** If it looks right, every training frame is renovated the same way, with the preview as a reference image so colours and new objects stay consistent between views.
3. **View check.** Frames where the model moved, straightened or zoomed the camera are dropped (edge comparison with the original, threshold 0.6).
4. **Training.** The renovated frames are trained on the **same camera poses** as the original room, so both scenes line up and the viewer can switch between them.

Cost and time for a room of 300 frames: roughly $40 of Gemini calls and 20-25 min, then about an hour of Brush training on the laptop.

## Setup

Add the Google AI Studio key to the `.env` file at the repository root:

```
GEMINI_API_KEY=...
```

(An environment variable `GEMINI_API_KEY` also works.) The key is never printed or logged.

## From the page (`cpipe ui`)

Train the room as usual. Card **4. Renovate** then appears under the result:

1. Describe the renovation, e.g. *white walls, light oak floor, clear the table and paint it blue, glass door with a white frame*.
2. Choose the **view for the preview**: one that shows what you want to change.
3. **Preview**, check before / after. Change the text and preview again until it is right.
4. **Looks good: renovate the whole room.** Progress is shown (frames, then training). If it stops (quota, network), **Resume renovation** continues where it stopped.
5. **Open before / after in viewer**: the viewer opens on the renovated room; the **Before / After** buttons (or the **B** key) switch.

## From the command line

```powershell
cpipe renovate --output data\runs\Room4 --text "white walls, light oak floor"   # preview
cpipe renovate --output data\runs\Room4 --all --set train.trainer=brush ...     # whole room + training
```

`--frame middle_00013.jpg` picks the preview frame. `--all` takes the same settings as `cpipe run` (`--preset`, `--set`).

## Files

Everything is inside the room's run folder:

| Path | What |
|---|---|
| `after/renovation.json` | text, model, preview frame, score of every frame, state, error |
| `after/preview.png` | the approved preview (reference for every frame) |
| `after/colmap/images/` | renovated frames that kept their view |
| `after/rejected/` | renovated frames that were dropped |
| `after/scene.ply`, `after/cameras.json` | the renovated scene (after training) |

A new preview starts a new renovation: the previous `after/` folder is deleted.

## What to expect

Tried on Room4 (Oct 2026):

- **Works well:** repainting walls, a new floor, recolouring furniture, clearing a table.
- **Harder:** new objects (a chair) are not always placed at exactly the same spot in every view, so they can look blurred or doubled in 3D. Glass is hard for Gaussian Splatting. The model sometimes changes things the text did not ask for (it removed a stool once): check the preview and say what to keep.
- **Low, tilted frames** are the ones the model most often reframes; they are dropped by the view check, so parts seen only from low down can be weaker in the renovated scene.
