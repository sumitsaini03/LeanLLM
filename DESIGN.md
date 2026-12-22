---
name: LeanLLM-6GB
description: Minimalist optical-calibration bento dashboard for local LLM memory budgeting and reproducible benchmarking on 4-8 GB GPUs.
colors:
  canvas-light: "#f4f4f1"
  canvas-dark: "#111315"
  surface-light: "#ffffff"
  surface-dark: "#181b1f"
  subtle-light: "#eceee9"
  subtle-dark: "#22262c"
  border-light: "#d6dad3"
  border-dark: "#2d333b"
  border-strong-light: "#767e77"
  border-strong-dark: "#6f7884"
  ink-light: "#14171a"
  ink-dark: "#eceee9"
  ink-muted-light: "#4e565e"
  ink-muted-dark: "#a6afb8"
  mineral-teal: "#0b6b5c"
  mineral-teal-dark: "#47c2ad"
  mineral-teal-soft: "#e4f1ee"
  mineral-teal-soft-dark: "#152b28"
  strata-slate: "#4f5964"
  strata-slate-dark: "#aeb7c2"
  weights-steel: "#1b4f72"
  weights-steel-dark: "#6ba8d4"
  compute-ochre: "#9a5a14"
  compute-ochre-dark: "#e0a153"
  reserve-graphite: "#7c848d"
  reserve-graphite-dark: "#69727c"
  amber-margin: "#9c4a00"
  amber-margin-dark: "#f2a950"
  vermilion-oom: "#b02033"
  vermilion-oom-dark: "#f27c8c"
typography:
  hero-figure:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "clamp(2.5rem, 1.85rem + 2.3vw, 4rem)"
    fontWeight: 600
    lineHeight: 1
    letterSpacing: "-0.035em"
    fontFeature: "lining-nums proportional-nums"
  heading:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "clamp(1.25rem, 1.05rem + 0.6vw, 1.5rem)"
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: "-0.025em"
  title:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  body:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.45
  data-mono:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.55
    fontFeature: "tabular-nums"
  caption:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.35
  body-lg:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 500
    lineHeight: 1.45
  input-mobile:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 500
    lineHeight: 1.35
  dialog-title:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  unit:
    fontFamily: "Schibsted Grotesk, system-ui, sans-serif"
    fontSize: "clamp(1rem, 0.9rem + 0.3vw, 1.1875rem)"
    fontWeight: 500
    lineHeight: 1.2
  metric:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "clamp(1.25rem, 1.05rem + 0.6vw, 1.625rem)"
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: "-0.025em"
rounded:
  swatch: "2px"
  checkbox: "4px"
  compact: "6px"
  btn-sm: "7px"
  bar: "8px"
  control: "10px"
  card: "16px"
  pill: "999px"
spacing:
  grid-gap: "16px"
  card-pad-sm: "20px"
  card-pad-lg: "24px"
  section-pad: "16px"
components:
  button-primary:
    backgroundColor: "{colors.mineral-teal}"
    textColor: "{colors.surface-light}"
    rounded: "{rounded.control}"
    padding: "0.45rem 0.875rem"
  bento-card:
    backgroundColor: "{colors.surface-light}"
    textColor: "{colors.ink-light}"
    rounded: "{rounded.card}"
    padding: "24px"
  status-pill-safe:
    backgroundColor: "{colors.mineral-teal-soft}"
    textColor: "{colors.mineral-teal}"
    rounded: "{rounded.pill}"
    padding: "0.35rem 0.7rem"
---

# Design System: LeanLLM-6GB

## Overview

**Creative North Star: "The Optical Calibration Sheet"**

LeanLLM-6GB rejects dark neon telemetry tropes in favor of calm, flat precision. Built for local LLM users working inside tight 4–8 GB VRAM budgets, every surface separates captured hardware evidence from modeled estimates using plain labels, structural hairlines, and generous breathing room.

Both light mode (alabaster stone canvas with white bento plates) and low-glare graphite dark mode run natively through CSS `color-scheme: light dark` and `light-dark()` with zero runtime flicker. All fonts are self-hosted variable WOFF2 files so the dashboard loads offline with no external dependencies.

**Key Characteristics:**
- Flat 12-column bento grid with `1px` structural borders and zero nested cards.
- One committed mineral-teal accent for safe headroom and active controls; amber and vermilion are reserved strictly for tight-margin, warning, and OOM states.
- Clear typographic division: `Schibsted Grotesk` for headings, labels, and the hero figure; `JetBrains Mono` strictly for quant/KV identifiers, CLI commands, and tabular measurements.
- Native HTML/CSS platform primitives (`<dialog closedby="any">`, `popover="manual"`, `hidden="until-found"`, invoker `command="--copy"`/`--sort`, container-query stacked tables) with feature-detected fallbacks.

## Colors

Calm architectural neutrals anchor both schemes, letting state and memory-allocation hues carry functional meaning without decoration.

### Primary
- **Mineral Teal** (`#0b6b5c` light / `#47c2ad` dark): Primary actions, active selections, safe headroom pills, active tab underlines, and `llama.cpp CUDA` series bars.
- **Mineral Teal Soft** (`#e4f1ee` light / `#152b28` dark): Selected quantization tile tint and safe status pill fill.

### Secondary (Data Roles)
- **Weights Steel** (`#1b4f72` light / `#6ba8d4` dark): GPU weights and engine overhead segment in the VRAM memory track.
- **Compute Ochre** (`#9a5a14` light / `#e0a153` dark): Compute buffer segment in the VRAM memory track.
- **Reserve Graphite** (`#7c848d` light / `#69727c` dark): Captured OS/display reserve segment in the VRAM memory track.
- **Strata Slate** (`#4f5964` light / `#aeb7c2` dark): `Strata CUDA + PLE` bar series in Engine Comparison (kept distinct from Weights Steel so adjacent tiles never collide in meaning).

### Semantic State
- **Amber Margin** (`#9c4a00` light / `#f2a950` dark): Tight VRAM headroom and low host RAM warnings.
- **Vermilion OOM** (`#b02033` light / `#f27c8c` dark): Over-cap memory overflow, OOM alerts, validation errors, and destructive actions.

### Neutral
- **Alabaster / Graphite Canvas** (`#f4f4f1` / `#111315`): Page ground.
- **Pure Plate / Charcoal Surface** (`#ffffff` / `#181b1f`): Bento card ground.
- **Subtle Track** (`#eceee9` / `#22262c`): Segmented control tracks, bar tracks, and hover rows.
- **Hairline Border** (`#d6dad3` / `#2d333b`) and **Control Border Strong** (`#767e77` / `#6f7884`): Separators vs ≥3:1 interactive component boundaries.
- **Carbon / Bone Ink** (`#14171a` / `#eceee9`) and **Slate Muted** (`#4e565e` / `#a6afb8`): Primary and secondary text (all pairs clear ≥5.5:1 light and ≥6.4:1 dark).

**The No-Collision Series Rule.** Memory bar segments and Engine Comparison series never share an ambiguous teal-plus-blue pair; Engine Comparison pairs Mineral Teal against neutral Strata Slate.

## Typography

**UI & Display Font:** `Schibsted Grotesk` (variable 400–700, self-hosted WOFF2).
**Data & Command Font:** `JetBrains Mono` (variable 400–600, self-hosted WOFF2).

### Hierarchy
- **Hero Figure** (600, `clamp(2.5rem, 1.85rem + 2.3vw, 4rem)`, line-height `1`, `-0.035em`, `lining-nums proportional-nums`): Free/over-cap MiB readout without wide tabular comma gaps.
- **Hero Heading** (700, `clamp(1.25rem, 1.05rem + 0.6vw, 1.5rem)`, line-height `1.15`, `-0.025em`): `VRAM Budget` title.
- **Card Title** (600, `1.0625rem`, line-height `1.2`, `-0.02em`): Bento section headings.
- **Body / Controls** (400–600, `0.875rem` / `1rem` on mobile inputs to prevent iOS zoom): Labels, buttons, descriptions.
- **Data Mono** (400–600, `0.8125rem` / `0.75rem`, `tabular-nums`): Measurements, table columns, shell commands, quant/KV codes.

**The Purposeful Mono Rule.** Use `JetBrains Mono` for code, IDs, units, and aligned figures—never as an aesthetic costume on headings or prose.

## Layout

Centered fluid shell (`max-inline-size: 1380px`) with a 12-column CSS Grid at `>=1080px` (`gap: 16px`), collapsing cleanly to single-column full-width plates below `1080px`.

- Row 1: `VRAM Budget` (8 cols) + `Configuration` (4 cols)
- Row 2: `Engine Comparison` (5 cols) + `Launch Command` (7 cols)
- Row 3: `Benchmark Runs` (8 cols) + `Hardware Baseline` (4 cols)

Header is `position: static` below `768px` (never pinning multi-row controls over phone reading space) and `position: sticky` on desktop/tablet (`>=768px`) paired with `scroll-padding-top: 5.5rem`.

## Elevation & Depth

Cards are **flat**—depth comes from tonal contrast between canvas and plate plus crisp `1px` borders, never wide diffuse shadows or glowing halos.

**Shadow Vocabulary:**
- `--shadow-sm`: `0 1px 2px rgba(20, 23, 26, 0.08)` (light) / `rgba(0, 0, 0, 0.35)` (dark) on active segmented pills and range thumbs.
- `--shadow-md`: `0 8px 24px rgba(20, 23, 26, 0.14)` (light) / `rgba(0, 0, 0, 0.45)` (dark) on `<dialog>` modals and top-layer toasts only.

**The Flat Plate Rule.** Resting bento cards never carry box shadows; elevation is reserved exclusively for active interactive thumbs and floating top-layer overlays.

## Shapes

- Bento plates: `16px` radius, `1px` `--border`.
- Controls, alerts, code surfaces, stacked mobile run cards: `10px` radius, `1px` `--border-strong` on interactive fields.
- Status badges, source tags, range tracks: `999px` pill radius.
- Segmented VRAM bar: `8px` outer radius, `2px` inter-segment gap, square internal ends for accurate proportional reading.

## Components

- **Segmented Memory Track (Signature):** Full-width `2.25rem` bar scaling contiguous `weights`, `kv`, `compute`, and `os` segments via CSS custom properties (`--pct-*`), dashed `92%` safe marker, solid `--danger` overflow overlay and vertical Cap line when over budget, and proportional dynamically calibrated axis labels.
- **Buttons:** Explicit `type="button"` / `type="submit"`, `>=38px` desktop height (`>=44px` on coarse pointers), variants `.btn-primary`, `.btn-quiet`, `.btn-danger-quiet`, `.btn-danger-solid`, `.btn-small`, `.btn-icon`.
- **Segmented Controls & Choice Tiles:** Native `<input type="radio">` inside `<label>` styled with `:has(:checked)` and `:has(:focus-visible)`.
- **Range Sliders:** Native `<input type="range">` with separate WebKit/Firefox pseudo-element blocks and live CSS variable fill (`--control-value`).
- **Launch Command Surface:** Non-overlapping `.code-bar` header (`PowerShell` | `Bash` toggle + `Copy` button with `command="--copy"`, `role="status"` tip) above horizontally scrollable `<pre><code>`.
- **Sortable Responsive Table:** Semantic `<table>` inside a focusable `role="region"` container query wrapper (`@container (width < 580px)` stacks into compact 2-column cards with top-right remove button), invoker `command="--sort"`, `aria-sort` on active `<th>` only, nulls sorted last.
- **Dialogs & Toasts:** Native `<dialog closedby="any">` modals with submit-safe `Enter` handling and light-dismiss fallback; `popover="manual"` persistent toast stack with `Undo` actions and `ariaNotify()`/live-region fallback.

## Do's and Don'ts

### Do:
- **Do** keep every modeled figure labeled `Est.` or `Sample`, and mark incomplete imports `Partial` with omitted values displayed as `—`.
- **Do** default Windows `.exe` launch commands to `PowerShell` syntax and match `--vram-reserve-mb` to the captured OS/display baseline (`1032 MiB`).
- **Do** provide dynamic recovery actions on OOM/tight banners and `Undo` toasts for destructive deletes.
- **Do** maintain `>=44px` hit areas on `@media (pointer: coarse)` and `16px` input font sizes below `768px`.

### Don't:
- **Don't** nest bordered cards inside bento plates; use whitespace and `1px` hairline dividers instead.
- **Don't** add eyebrow kickers above headings, section numbers (`01`/`02`), gradient text, glowing borders, or decorative grid backgrounds.
- **Don't** silently fabricate missing telemetry fields as `Measured` or substitute `0` for omitted latency/VRAM.
- **Don't** place floating copy buttons on top of scrolling `<pre>` code text.
