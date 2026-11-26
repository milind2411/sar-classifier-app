# Design: SAR Vision

The locked system. Every Hallmark run reads this first and pages share it. Change it on purpose; the file is the rule.

## System
- Genre: modern-minimal
- Shape of the first page: Feature Stack (draw 291eaa; Settled hero, sticky diptych, ruled comparison table, statement disclosure)
- Theme: Console (colourway: graphite, adapted with self-hosted @fontsource typography per Privacy Policy)
- Axes: dark/grotesk-sans/chromatic-amber · posture: restrained

## Tokens
`frontend/src/tokens.css` is the source of truth. The roles:
```css
:root {
  color-scheme: dark;
  --color-paper: oklch(17% 0.008 250);
  --color-paper-2: oklch(21% 0.009 250);
  --color-paper-3: oklch(13.5% 0.007 250);
  --color-ink: oklch(95% 0.005 250);
  --color-ink-2: oklch(83% 0.008 250);
  --color-muted: oklch(71% 0.01 250);
  --color-rule: oklch(31% 0.01 250);
  --color-rule-2: oklch(42% 0.012 250);
  --color-accent: oklch(82% 0.15 80);
  --color-accent-ink: oklch(18% 0.04 75);
  --color-accent-soft: oklch(29% 0.05 80);
  --color-focus: oklch(82% 0.15 80);
  --color-cool: oklch(77% 0.12 245);
  --color-cool-soft: oklch(29% 0.05 245);
  --color-ok: oklch(76% 0.15 150);
  --color-ok-soft: oklch(24.5% 0.03 150);
  --color-bad: oklch(70% 0.17 25);
  --color-bad-soft: oklch(24.5% 0.035 25);
  --font-display: "Space Grotesk", ui-sans-serif, system-ui, sans-serif;
  --font-body: var(--font-display);
  --font-outlier: "JetBrains Mono", ui-monospace, monospace;
  --radius-card: 10px;
  --radius-pill: 6px;
  --rule-hair: 1px;
  --shadow-card: none;
  --tracking-display: -0.03em;
  --display-weight: 500;
}
```
Semantics: Amber marks a person (human review threshold `0.825`, iceberg hazard alerts, primary operator actions); cool blue marks an instrument (Sentinel-1 readings, `v1`/`v2` telemetry, vessel targets); `ok`/`bad` mark diffs and threshold status only. Fonts remain 100% self-hosted via `@fontsource` with zero outbound CDN requests.

## Controls
- Primary: Amber fill (`--color-accent`) under `--color-accent-ink` · `6px` radius · `44px` (`36px` in app screens)
- Secondary: `1px` `--color-rule-2` outline on `--color-paper-2` · `6px` radius · same height

## Motion
- Character: brisk (`--dur-micro: 120ms`, `--dur-short: 220ms`, `--dur-long: 420ms`, exponential `--ease-out`); zero hover lift, zero ambient pulse loops; instant end-state under `prefers-reduced-motion: reduce`.

## Variants
- Marketing / content pages (`/`, `/about`, `/privacy`, `*`): Editorial Console hierarchy (`--text-display` `h1`, `--text-section >= 40px` `h2`), hairline-divided compositions.
- Workstation app screens (`/app`, `/batch`, `/scene`, `/analytics` inside `.app-screen`): Fixed `1.2` instrument scale (`h1` `24px`, compact `32px–40px` controls with `44px` touch targets, hairline panel seams).

## Exports
`frontend/src/tokens.css`, `frontend/src/base.css`, and `frontend/tailwind.config.js` utilities (`bg-paper`, `bg-paper-2`, `bg-paper-3`, `text-ink`, `text-ink-2`, `text-muted`, `border-rule`, `border-rule-2`, `text-accent`, `bg-accent`, `text-cool`, `bg-cool-soft`, `bg-accent-soft`, `text-ok`, `text-bad`).
