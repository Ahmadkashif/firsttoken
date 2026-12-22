# Firsttoken

A GPT built from scratch and tuned for time to first token, the LLM inside every agent that follows.

P9 of a 20-build voice AI portfolio: **GPT From Scratch**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** none. This is a fundamentals build; the vault had no matching customer problem.

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p09_gpt demo
./vl -m pytest p09_gpt -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p09.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
