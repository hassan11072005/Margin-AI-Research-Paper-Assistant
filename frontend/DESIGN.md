# Margin — design notes

Margin is a hand-annotated research notebook for arXiv papers. The library, reader, insights, import, and classification screens keep their task-focused workflows, now drawn on warm paper with ink borders, marker highlights, washi tape, and pastel sticky notes.

## Palette

- Warm cream paper `#f7f0e2` with a faint two-size dot grid and soft light leaks; deeper paper `#efe5d0` for the footer and inactive tabs.
- Paper-white surfaces `#fffcf5`; deep ink `#1f2d36` for text, borders, and hard offset shadows; soft ink `#3f4e57` for secondary copy (AA contrast on paper and sticky-note tones).
- Marker orange `#b83f19` for primary actions and highlights (`#a63a17` for accent text on paper). White text on primary buttons clears AA.
- Highlighter yellow `#ffd966`, soft yellow `#fff3c4`, mint `#bfe2cf` / `#e4f2e9`, sky `#c5ddf1` / `#e6f1fa`, coral `#f3b6a2` / `#fce7df`, and lavender `#eeeaf9` for sticky-note cards and tape.
- Subject colors (dots, category tags, chart bars) always appear with text labels.

## Typography

All fonts are self-hosted in `public/fonts` with their OFL licenses alongside:

- **Kalam** (400/700) for page titles, section headings, paper titles, and numeric KPI values.
- **Patrick Hand** (400) for handwritten labels, uppercase kickers, meta chips, and the mobile tab bar.
- **Caveat** (700) for margin scribbles such as hints, match stamps, and footer notes.
- **Nunito** (variable 400–900) for body copy, abstracts, and form controls.
- System monospace for arXiv IDs, counts, and model names.

## Shape & texture

- 2px ink borders with slightly asymmetric rounded corners (`border-radius` with independent horizontal and vertical values) keep cards hand-drawn without hurting readability.
- Hard offset shadows (no blur) make notes and cards feel stacked on a desk. Hovering a card lifts it 2px and deepens the shadow; buttons press into their shadow on click.
- Tape strips (`tape`, `tape-small`) pin search, reader, ask, note, and KPI cards. `aria-hidden` decorative elements never carry information.
- The hero illustration is an inline SVG (a paper sheet with sticky notes and a magnifying glass highlighting a citation). The icon set is hand-drawn SVG strokes (`app/components/icons.tsx`).

## Layout

- 1180px outer container with 24px desktop gutters; import and classify pages use a 1040px container. Mobile gutters are 16px.
- Library keeps its list layout (not a card grid) with a numbered sticky note, category tag, title, authors, clamped abstract, and an explicit "Read paper" action.
- Reader is a two-column desk on desktop: structured summary sticky notes and related papers on the left, a dot-grid Ask panel sticky on the right. Below 1060px it stacks.
- Insights opens with four taped KPI notes, followed by subject/year bars, a hand-drawn topic map, and a keyword cloud of tilted sticky tags.
- Navigation collapses into a fixed five-item bottom bar at 900px and below; page content reserves bottom padding so nothing hides behind it. On short pages the footer stays at the bottom of the viewport.

## Motion & accessibility

- Motion is limited to entrance fades/rises, a gentle bob on the hero illustration, loading spinners, and action feedback. `prefers-reduced-motion` removes animations and transitions.
- Every interactive element is keyboard reachable with a 3px blue focus ring; labels are explicit, map points are focusable buttons with instructions, and source citations jump to focusable passages.
- Answer cards show whether the answer came from OpenRouter's free model or from the offline extractive fallback, plus any setup hint in a dashed warning note.
- Visual checks: desktop 1440px, phone 375px, and tablet/mobile widths.
