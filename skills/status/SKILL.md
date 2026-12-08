---
name: status
description: Show the user's FociCounter analyses and where each one stands (found nuclei, hand counting, calibration, results), with the next step. Use when the user asks what analyses they have, how far an analysis is, or what to do next.
---

# FociCounter status

Speak plainly (see **How to talk** in `${CLAUDE_PLUGIN_ROOT}/skills/start/SKILL.md`; `FC` is the
program path from its **Paths** section).

1. Find the results folder: the one the user names, else `Documents/FociCounter` in their home
   folder. If FociCounter isn't installed (`FC --version` fails), say so and offer
   `/focicounter:setup`.
2. Run `FC list "<results folder>"`. If it finds nothing, say so and ask whether their results
   are somewhere else.
3. Show a short table, one row per analysis: **name**, **created**, **images**, **where it
   stands**, in plain words translated from its `NEXT STEP:` line, for example:

   | Analysis | Created | Images | Where it stands |
   |---|---|---|---|
   | 53bp1-veliparib | 4 Dec | 22 | Hand counting: 9 of 12 nuclei done |
   | demo | 8 Dec | 6 | Finished: results.xlsx is ready |

   For more detail on one analysis, run `FC status "<analysis folder>"`.
4. Offer the next step for the most recent unfinished one ("Shall we finish the counting now?")
   and, on a yes, continue with the matching step of Part 4 of the start guide.

Never change anything in an analysis from this command; it only reports.
