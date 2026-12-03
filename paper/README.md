# Paper draft (ACL format)

Owner: Nikhilesh (N9: introduction and method). Other sections: see `TASKS.md` paper-section owners.

The `.tex` files here are the source of truth for text we have agreed on; we write and comment in Overleaf.

1. In Overleaf, create a project from the official ACL template ("ACL Rolling Review" / `acl-org/acl-style-files`).
2. Replace its `.tex` and `.bib` with `main.tex`, `sections/*.tex` and `references.bib` from this folder.
3. Keep `\usepackage[review]{acl}` (anonymous) until the camera-ready version.

Rules:
- **No number goes in by hand.** Every result comes from `make tables`; until then it is a red `\result{...}` placeholder.
- Every citation has a `references.bib` entry; entries marked `% CHECK` still need their details verified.
