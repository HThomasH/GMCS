# 3D match viewer (prototype)

Turns one recorded match into a single HTML file that plays offline in a browser with WebGL 2.
It is separate from the `gmcs` package, whose 2D viewer stays the reference.

The site is at <https://gmcs-plum.vercel.app>.

## Automatic camera

The director knows the whole match, so it plans the edit before the first picture:

- It scores every shot by damage, units left nearly destroyed, losses and changes of leader, then
  picks the sequence of scenes that shows the most. It arrives before a loss and never cuts on it.
- It keeps blue on the left and red on the right, and opens a distant fight with an aerial shot.
- Fights are close and short; calm moments are wide and slow.
- From time to time it looks through a drone of the match (“On board”) or flies over the units
  (“Camera drone”). That second drone does not take part in the match.

When two fights far apart peak together, it shows the more important one.

## Free camera

Drag to look around and scroll to zoom. Moving with the keyboard also leaves the automatic camera.

| Move | AZERTY | QWERTY |
| --- | --- | --- |
| Forward, left, back, right | Z, Q, S, D | W, A, S, D |
| Turn left, right | A, E | Q, E |
| Up, down | R, F | R, F |
| Faster | Shift | Shift |

The keys are read by their place on the keyboard, so no setting is needed. Health bars always have the color of their team.

## What is real and what is decoration

- Positions, health, shots, damage, fields of view and AI choices come from the recorded match.
- The rules advance in half-second steps. Within a step, shots are spread out and movement is
  smoothed so that the match plays as continuous action. Order between steps never changes.
- Mountains and water follow the map's cells. Relief, shaped by simulated erosion, trees, rocks, sky, camera and drone altitude
  are decoration. A tree never blocks a shot or a view.
- Vehicle models are a visual choice. Both sides have identical statistics, and the real drone
  used as a model is unarmed.

## Build a page

Run from the repository root, with the project installed:

```bash
npm --prefix prototypes/viewer3d ci
npm --prefix prototypes/viewer3d run build
python prototypes/viewer3d/record.py CONFIG CHECKPOINT match.json --seed SEED --names "Trained AI" "Base" --title "Title" --intro "One sentence."
python prototypes/viewer3d/render.py match.json match.html
```

`record.py` plays the match again with the Python engine. `--seed` is a trial seed from an
evaluation file, and `--score` makes the command fail if the result differs from it.

## Publish the web site

The same viewer runs as a public static site on Vercel, without sign-in. The first match opens by
default, and `?match=NAME` opens another one.

```bash
python prototypes/viewer3d/website.py prototypes/viewer3d/site first.json second.json --preview preview.jpg --url https://gmcs-plum.vercel.app
```

The built site is kept in `site/`, an exception to the rule on generated data. Vercel is connected to
the GitHub repository and serves this folder without a build, as set in [`vercel.json`](../../vercel.json)
at the repository root. That file also sets the security headers and lets browsers keep the files of
`static/`, whose names change with their content. To update the site, run the command above, commit
`site/` and push to the production branch.

## Assets

`assets/` is not in the repository. The published files are in `site/static/`: copy the `.glb` files to
`assets/models/` and the `.webp` files to `assets/images/`, without the hash in their names. To rebuild them instead, download the sources listed in
[CREDITS.md](CREDITS.md), name each model `FIRST_8_CHARACTERS_OF_ITS_ID.glb`, then run in this folder:

```bash
node prepare.mjs MODEL_DIR assets/models
node images.mjs SKY_JPEG TEXTURE_DIR AERIAL_DIR assets/images
```

## Source

| File | Role |
| --- | --- |
| `record.py`, `render.py` | Record a match, then join it with the viewer and assets |
| `website.py`, `site/` | Build the web site, and the published result |
| `src/match.js` | Continuous motion, aiming and shot times from the recorded steps |
| `src/world.js`, `src/units.js`, `src/effects.js` | Terrain, vehicles, shots and explosions |
| `src/director.js` | Automatic camera |
| `src/main.js`, `src/words.js`, `shell.html` | Rendering loop, controls, texts (English and French) |
