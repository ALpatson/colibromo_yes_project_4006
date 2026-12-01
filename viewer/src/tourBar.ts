export type Mode = "walk" | "tour";
export type Version = "before" | "after";

interface TourBarCallbacks {
  onMode: (mode: Mode) => void;
  onPrev: () => void;
  onNext: () => void;
  onVersion?: (version: Version) => void;
}

/**
 * Bottom-right bar: Walk / Tour switch, and ◀ name ▶ to step through the hotspots.
 * Walk: free walking, hotspots can be tapped. Tour: no walking, only hotspots
 * (like a hotel / campus 360 tour), drag to look around.
 * With a renovated scene, a Before / After switch too (hidden otherwise).
 */
export function createTourBar({ onMode, onPrev, onNext, onVersion }: TourBarCallbacks) {
  const bar = document.createElement("div");
  bar.className = "tourbar";
  bar.innerHTML = `
    <div class="tour-nav">
      <button class="tour-prev" aria-label="Previous viewpoint">◀</button>
      <span class="tour-label"></span>
      <button class="tour-next" aria-label="Next viewpoint">▶</button>
    </div>
    <div class="tour-mode tour-version hidden" role="group" aria-label="Version">
      <button data-version="before">Before</button>
      <button data-version="after">After</button>
    </div>
    <div class="tour-mode" role="group" aria-label="Mode">
      <button data-mode="walk">Walk</button>
      <button data-mode="tour">Tour</button>
    </div>`;
  document.body.appendChild(bar);

  const label = bar.querySelector<HTMLSpanElement>(".tour-label")!;
  const nav = bar.querySelector<HTMLDivElement>(".tour-nav")!;
  const modeButtons = [...bar.querySelectorAll<HTMLButtonElement>("[data-mode]")];
  const versionGroup = bar.querySelector<HTMLDivElement>(".tour-version")!;
  const versionButtons = [...bar.querySelectorAll<HTMLButtonElement>("[data-version]")];

  // Keep taps on the bar from also starting a look-drag on the canvas.
  bar.addEventListener("pointerdown", (e) => e.stopPropagation());
  bar.querySelector(".tour-prev")!.addEventListener("click", onPrev);
  bar.querySelector(".tour-next")!.addEventListener("click", onNext);
  for (const b of modeButtons) b.addEventListener("click", () => onMode(b.dataset.mode as Mode));
  for (const b of versionButtons)
    b.addEventListener("click", () => onVersion?.(b.dataset.version as Version));

  return {
    setMode(mode: Mode) {
      for (const b of modeButtons) b.classList.toggle("active", b.dataset.mode === mode);
    },
    /** Highlight the shown version and show the switch. */
    setVersion(version: Version) {
      versionGroup.classList.remove("hidden");
      for (const b of versionButtons) b.classList.toggle("active", b.dataset.version === version);
    },
    /** "2 / 5 · Kitchen", or empty when not at a hotspot. */
    setLabel(text: string) {
      label.textContent = text || "Viewpoints";
    },
    setHasHotspots(has: boolean) {
      nav.classList.toggle("hidden", !has);
    },
  };
}
