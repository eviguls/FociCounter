---
name: demo
description: Run a 10-minute FociCounter practice analysis on built-in synthetic images with known answers (two groups, six images), so a new user sees every step including the counting window. Use when the user wants a demo, a tutorial, a practice run, or to try FociCounter before using their own images.
---

# FociCounter demo (practice run with known answers)

Follow the tone, paths and step wording of `${CLAUDE_PLUGIN_ROOT}/skills/start/SKILL.md` (read
**How to talk**, **Paths**, **Part 4** and **Rules**). `FC` is the program path given there. This
demo is the same workflow on made-up images, kept short, with the true answers revealed at the
end. If FociCounter isn't installed, do **Part 1-2** of the start guide first.

## 1. Introduce (one message)
> "This is a practice run on a made-up experiment: two groups, Control and Irradiated, three
> images each, with nuclei (DAPI) and 53BP1 foci. Because I made the images, I know exactly how
> many foci every nucleus has, so at the end we can see how close FociCounter gets. It takes
> about 10 minutes, and 3-5 of those are you counting dots in 6 nuclei. Ready?"

## 2. Make the images and the analysis (about 1 minute)
Use a `FociCounter/demo` folder in their Documents (if it already exists, use `demo-2`, `demo-3`, ...).
1. `FC demo "<Documents>/FociCounter/demo/images"`
2. `FC init "<Documents>/FociCounter/demo/images" --name demo --root "<Documents>/FociCounter/demo" --nuclear DAPI --foci 53BP1 --set sampling.n_nuclei=6 --set sampling.min_fields=3 --instructions "Practice run on synthetic demo images"`
   ANALYSIS is then `<Documents>/FociCounter/demo/demo`.

## 3. Walk through the steps (Part 4 of the start guide, shortened)
- **Find nuclei:** `FC segment "<ANALYSIS>"` (about 1 minute for 6 small images). Show one picture
  from `qc/segmentation/` and say what the blue outlines are.
- **Check outlines:** offer `FC review "<ANALYSIS>"` briefly ("click a nucleus to leave it out;
  here they should all be fine, so just look and press Finished"). Optional.
- **Pick nuclei:** `FC sample "<ANALYSIS>"` (6 nuclei, blind to the group).
- **Hand count:** ask first: "Would you like to try the counting window yourself (3-5 minutes,
  recommended: it's the part you'll do with real images), or shall I fill in the true counts so we
  go straight to the results?"
  - Try it: `FC annotate "<ANALYSIS>"` in the background, with the counting-window explanation
    from 4.5. Wait for `COUNTING WINDOW CLOSED`.
  - Skip: `FC demo-fill "<ANALYSIS>"`. It fills the known true counts (it refuses anything that is
    not a demo analysis). Say: "Done: I used the true numbers in place of your clicks. With real
    images there are no true numbers, so this shortcut exists only in the demo."
  - Both: they can count a few nuclei, close the window, and you run `demo-fill` for the rest
    (it fills only the blank ones; their own counts stay).
- **Calibrate:** `FC calibrate "<ANALYSIS>"`, show `calibration/agreement.png` and explain it as
  in 4.6. With only 6 nuclei it may say *not reliable*: explain that this is expected for a
  practice run (real analyses use 12-30 nuclei), and that for the demo you'll continue anyway.
- **Count all:** `FC count "<ANALYSIS>"` (it uses the calibrated settings even when the
  calibration is marked not reliable; the Excel file records that). Open `results.xlsx` and point
  at **Group summary**.

## 4. Reveal the answers
Run `FC demo-check "<ANALYSIS>"`. It prints the agreement with the truth over every nucleus
(R² about y = x, average error per nucleus, bias) and, per group, the true and the FociCounter
mean. Show a three-row table: group, true mean, FociCounter mean, and say in one sentence how
close it got (e.g. "R² 0.98: on average FociCounter is off by less than one focus per nucleus"). Point out that the Irradiated group has many more foci
than Control in both, which is the result a real experiment would look for.

If the user's own hand counts differed a lot from the truth, say it kindly: in real data there is
no "truth", which is exactly why FociCounter learns from *their* counts.

## 5. Wrap up
> "That's the whole workflow. With your own images it's the same steps, with 12 or more nuclei to
> count so the tuning is reliable. Want to start with your images now? (`/focicounter:start`)"

The demo folder can be deleted any time; it holds nothing but practice files.
