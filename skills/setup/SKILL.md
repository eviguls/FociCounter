---
name: setup
description: Install, check, repair, update or remove FociCounter's software on this computer (Python, image tools, Cellpose and Spotiflow models). Use when the user asks to install or set up FociCounter, check that it works, fix a broken installation, update after a plugin update, or uninstall.
---

# FociCounter setup and health check

The user is not a programmer. Speak plainly, one step at a time, never paste commands or error
dumps at them. The full wording, paths and install steps are in
`${CLAUDE_PLUGIN_ROOT}/skills/start/SKILL.md`: read its sections **How to talk**, **Paths**,
**Part 1**, **Part 2** and **Troubleshooting** and follow them. `FC` means the program path given
there.

What this command does, depending on what the user asked (if unclear: "check"):

1. **Check** - run `FC --version` and `FC doctor --workdir "<their results folder or Documents>"`.
   Translate the result:
   - `ALL CHECKS PASSED` -> "Everything is installed and working (FociCounter <version>)."
   - Program missing -> "FociCounter isn't installed yet. Shall I install it? (5-15 minutes)"
     and continue with **Install** on a yes.
   - Any `FAIL` -> name the failing part in plain words (e.g. "the counting window", "the AI
     model for nuclei") and offer **Repair**.
2. **Install / Repair / Update** - follow Part 2 of the start guide (explain, ask, then run the
   setup script in the background). Repair and update use the same script; it only re-does what
   is missing or changed, so say "This takes a minute or two" when Python is already there.
3. **Remove** - explain that uninstalling the plugin also deletes FociCounter's private install
   folder (`${CLAUDE_PLUGIN_DATA}`), and that their images and results folders are NOT touched.
   Then tell them to type `/plugin`, choose FociCounter and **Uninstall**. Do not delete any
   folder yourself.

End with one line on what they can do next: `/focicounter:demo` for a 10-minute practice run,
or `/focicounter:start` to analyse their own images.
