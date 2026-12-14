# Report (ACL format)

`main.tex` is the course report: eight pages of content, then Limitations, references and appendices.

| File | What |
| --- | --- |
| `main.tex`, `sections/*.tex` | The text. It contains no typed numbers: each one is a macro, `\N{llama.std.25.flip.rate}` |
| `generated/` | Written by `scripts/paper_numbers.py`: `numbers.tex` (the macros), `numbers.json`, the tables (`tab_*.tex`), the prompts and example conversations for the appendix, the figures and `summary.md` |
| `examples.json` | Which saved conversations the appendix prints |
| `references.bib` | Entries marked `% CHECK` still need a detail verified against the paper itself |

## Build

```bash
cd paper
curl -fLO https://raw.githubusercontent.com/acl-org/acl-style-files/master/acl.sty
curl -fLO https://raw.githubusercontent.com/acl-org/acl-style-files/master/acl_natbib.bst
latexmk -pdf main.tex
```

The two style files are the official ACL ones and are not kept in this repository; `-f` makes curl stop on a
missing file instead of saving the error page under its name. In Overleaf, start from the ACL
template and upload `main.tex`, `sections/`, `generated/` and `references.bib`.

## Rules

- **No number goes in by hand.** Change the data or the script, run `scripts/paper_numbers.py` again (the command
  is in the top-level README) and commit `generated/` with the text that uses it. A macro the script does not
  define prints in red as `[name?]`, so a missing number cannot go unnoticed.
- A claim in words ("rises", "below chance", "does not overlap") has to be checked against the regenerated tables
  whenever the data changes.
- `main.tex` uses `\usepackage[preprint]{acl}`, which shows the authors. Use `[review]` for an anonymous version.
