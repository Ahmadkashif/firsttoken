# Firsttoken

A GPT built from scratch and tuned for time to first token, the LLM inside every agent that follows.

P9 of the voice AI study track: **GPT From Scratch**. Private repo.

**Customer:** none. This is a fundamentals build; the vault had no matching customer problem.

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p09_gpt demo
./vl -m pytest p09_gpt -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p09.html`
- `CLAUDE.md`: the rules the building agent follows.
