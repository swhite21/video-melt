// Tiny DOM helpers (no framework).

type Child = Node | string | number | null | undefined | false;
type Attrs = Record<string, unknown>;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs | null = null,
  ...children: (Child | Child[])[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") {
        el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
      } else if (k === "class") {
        el.className = String(v);
      } else if (k === "style" && typeof v === "object") {
        Object.assign(el.style, v);
      } else if (k in el && typeof v !== "string") {
        (el as any)[k] = v;
      } else {
        el.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  append(el, children);
  return el;
}

export function append(el: Element, children: (Child | Child[])[]) {
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
}

export function clear(el: Element) {
  while (el.firstChild) el.removeChild(el.firstChild);
}

export function field(label: string, control: HTMLElement, hint?: string): HTMLLabelElement {
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label), control, hint ? h("small", null, hint) : null);
}

export function select<T extends string>(
  options: { value: T; label: string }[],
  value: T,
  onChange?: (v: T) => void,
): HTMLSelectElement {
  const s = h("select", null, ...options.map((o) => h("option", { value: o.value }, o.label)));
  s.value = value;
  if (onChange) s.addEventListener("change", () => onChange(s.value as T));
  return s;
}

export function checkbox(label: string, checked: boolean, onChange?: (v: boolean) => void): HTMLLabelElement {
  const input = h("input", { type: "checkbox" });
  input.checked = checked;
  if (onChange) input.addEventListener("change", () => onChange(input.checked));
  return h("label", { class: "check" }, input, h("span", null, label));
}

export interface SliderOpts {
  min: number;
  max: number;
  step: number;
  value: number;
  format?: (v: number) => string;
  onInput?: (v: number) => void;
  onChange?: (v: number) => void;
}

export function slider(label: string, o: SliderOpts): HTMLLabelElement & { input: HTMLInputElement; set: (v: number) => void } {
  const out = h("output", null);
  const input = h("input", { type: "range", min: o.min, max: o.max, step: o.step });
  const fmt = o.format ?? ((v: number) => String(v));
  const set = (v: number) => {
    input.value = String(v);
    out.textContent = fmt(Number(input.value));
  };
  set(o.value);
  input.addEventListener("input", () => {
    out.textContent = fmt(Number(input.value));
    o.onInput?.(Number(input.value));
  });
  input.addEventListener("change", () => o.onChange?.(Number(input.value)));
  const el = h("label", { class: "field slider" }, h("span", { class: "field-label" }, label, out), input) as any;
  el.input = input;
  el.set = set;
  return el;
}

export function numberInput(value: number | null, attrs: Attrs = {}): HTMLInputElement {
  const i = h("input", { type: "number", ...attrs });
  if (value !== null) i.value = String(value);
  return i;
}

export function readNumber(i: HTMLInputElement): number | null {
  if (i.value.trim() === "") return null;
  const v = Number(i.value);
  return Number.isFinite(v) ? v : null;
}

export function button(label: string | Node, onClick: (ev: MouseEvent) => void, cls = ""): HTMLButtonElement {
  return h("button", { type: "button", class: cls, onclick: onClick }, label);
}

let toastHost: HTMLElement | null = null;
export function toast(message: string, kind: "info" | "error" | "ok" = "info", ms = 5000) {
  if (!toastHost) {
    toastHost = h("div", { class: "toasts", role: "status", "aria-live": "polite" });
    document.body.append(toastHost);
  }
  const t = h("div", { class: `toast ${kind}` }, message);
  toastHost.append(t);
  setTimeout(() => t.remove(), kind === "error" ? ms * 2 : ms);
}

export function errorText(err: unknown): string {
  if (err instanceof DOMException && err.name === "NotAllowedError") return "Permission denied by the browser.";
  return err instanceof Error ? err.message : String(err);
}

export function download(data: Blob, filename: string) {
  const a = h("a", { href: URL.createObjectURL(data), download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 30_000);
}

export function fmtTime(s: number): string {
  if (!Number.isFinite(s)) return "–";
  const m = Math.floor(s / 60);
  const sec = s - m * 60;
  return `${m}:${sec.toFixed(1).padStart(4, "0")}`;
}

/** File drop zone + picker. */
export function dropZone(label: string, accept: string, onFile: (f: File) => void): HTMLElement {
  const input = h("input", { type: "file", accept, hidden: true });
  input.addEventListener("change", () => {
    if (input.files?.[0]) onFile(input.files[0]);
    input.value = "";
  });
  const zone = h(
    "div",
    { class: "drop", tabindex: 0, role: "button", onclick: () => input.click() },
    h("strong", null, label),
    h("span", null, "drop a file here or click to choose"),
    input,
  );
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") input.click();
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    const f = e.dataTransfer?.files?.[0];
    if (f) onFile(f);
  });
  return zone;
}
