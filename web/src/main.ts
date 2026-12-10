import "./style.css";
import { CoreClient } from "./core/client";
import { AppState, type Tab } from "./state";
import { decodeTab } from "./ui/decodeTab";
import { clear, errorText, h } from "./ui/dom";
import { encodeTab } from "./ui/encodeTab";
import { liveTab } from "./ui/liveTab";
import { mangleTab } from "./ui/mangleTab";
import { signalFormatPanel } from "./ui/signalFormat";

const TABS: { id: Tab; step: string; label: string; hint: string }[] = [
  { id: "encode", step: "1", label: "Encode", hint: "video → audio" },
  { id: "mangle", step: "2", label: "Mangle", hint: "tape simulator" },
  { id: "decode", step: "3", label: "Decode", hint: "audio → video" },
  { id: "live", step: "●", label: "Live", hint: "webcam ⇄ audio" },
];

async function main() {
  const root = document.getElementById("app")!;
  const missing = [
    typeof WebAssembly === "undefined" && "WebAssembly",
    !document.createElement("canvas").getContext("webgl2") && "WebGL2",
    typeof AudioContext === "undefined" && "Web Audio",
  ].filter(Boolean);
  if (missing.length) {
    root.replaceChildren(h("p", { class: "boot error" }, `This browser is missing ${missing.join(", ")}. Try a current Chrome, Edge, Firefox or Safari.`));
    return;
  }
  const state = new AppState(new CoreClient());
  await state.init();

  const panels: Record<Tab, HTMLElement> = {
    encode: encodeTab(state),
    mangle: mangleTab(state),
    decode: decodeTab(state),
    live: liveTab(state),
  };
  const nav = h("nav", { class: "tabs", role: "tablist", "aria-label": "Steps" });
  const buttons = TABS.map((t) =>
    h(
      "button",
      { type: "button", role: "tab", id: `tab-${t.id}`, "aria-controls": `panel-${t.id}`, class: `tab ${t.id}`, onclick: () => state.go(t.id) },
      h("span", { class: "step" }, t.step),
      h("span", { class: "tab-text" }, h("strong", null, t.label), h("small", null, t.hint)),
    ),
  );
  nav.append(...buttons);
  const main = h("main", { class: "content" });
  for (const t of TABS) {
    panels[t.id].id = `panel-${t.id}`;
    panels[t.id].setAttribute("role", "tabpanel");
    panels[t.id].setAttribute("aria-labelledby", `tab-${t.id}`);
    main.append(panels[t.id]);
  }
  const render = () => {
    for (const [i, t] of TABS.entries()) {
      const on = state.tab === t.id;
      buttons[i].setAttribute("aria-selected", String(on));
      buttons[i].tabIndex = on ? 0 : -1;
      panels[t.id].hidden = !on;
    }
    if (location.hash.slice(1) !== state.tab) history.replaceState(null, "", `#${state.tab}`);
  };
  nav.addEventListener("keydown", (e) => {
    const i = TABS.findIndex((t) => t.id === state.tab);
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    const next = TABS[(i + d + TABS.length) % TABS.length].id;
    state.go(next);
    document.getElementById(`tab-${next}`)?.focus();
  });
  state.addEventListener("tab", render);
  const fromHash = location.hash.slice(1) as Tab;
  if (TABS.some((t) => t.id === fromHash)) state.tab = fromHash;

  clear(root);
  root.append(
    h(
      "header",
      { class: "top" },
      h("div", { class: "brand" }, h("h1", null, "video-melt"), h("p", null, "Turn video into sound, abuse the sound, turn it back into video.")),
      nav,
    ),
    h("div", { class: "layout" }, h("aside", { class: "side" }, signalFormatPanel(state)), main),
    h(
      "footer",
      { class: "foot muted small" },
      "Everything runs locally in your browser (WebAssembly + WebGL). Nothing is uploaded. ",
      h("a", { href: "https://github.com/swhite21/video-melt" }, "Source & CLI on GitHub"),
    ),
  );
  render();
}

main().catch((err) => {
  const root = document.getElementById("app")!;
  root.replaceChildren(h("p", { class: "boot error" }, `video-melt failed to start: ${errorText(err)}`));
  console.error(err);
});
