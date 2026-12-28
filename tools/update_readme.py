"""Rebuild the result section of README.md from docs/RESULTS.md and docs/ADDITIONAL_RESULTS.md.

The two pages under docs/ are the single source; this script copies their tables into the README
(main tables shown, the rest in collapsible groups) between the GENERATED markers:

    python tools/make_tables.py   # regenerate the tables (docs/RESULTS.md keeps its header)
    python tools/update_readme.py
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEGIN, END = "<!-- BEGIN GENERATED RESULTS -->", "<!-- END GENERATED RESULTS -->"

SHOWN = ["Real-IAD (mean over three runs", "Benchmarks (mean over three runs)"]
GROUPS = [
    ("Real-IAD: resolution, split and image score", [
        "Resolution trade-off on Real-IAD", "Resolution study on Real-IAD", "Split sweep on Real-IAD",
        "Real-IAD with κ = 0.1%", "Split chosen on 15 validation categories", "Split chosen by P-AP on one half"]),
    ("Real-IAD: ablations, decoder and attention controls", [
        "Ablations on Real-IAD", "Exploratory controls on Real-IAD", "Decoder controls on Real-IAD",
        "Attention-mechanism controls for LBR"]),
    ("Other datasets and methods: Real-IAD Variety, HiAD, ADNet subsets", [
        "Real-IAD Variety (mean over runs 1-2)", "Comparison with HiAD", "Comparison with HiAD on Real-IAD",
        "ADNet nested subsets, all categories", "ADNet nested subsets: mean over the 47"]),
]


def sections(text, level):
    """Split markdown into {heading: body} at the given heading level (body includes the heading)."""
    mark = "#" * level + " "
    out, cur = {}, None
    for line in text.split("\n"):
        if line.startswith(mark):
            cur = line[len(mark):].strip()
            out[cur] = [line]
        elif cur is not None:
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def pick(secs, prefix):
    if prefix in secs:
        return secs[prefix]
    hits = [k for k in secs if k.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return secs[hits[0]]


def demote(md, by):
    return re.sub(r"^(#+) ", lambda m: "#" * min(6, len(m.group(1)) + by) + " ", md, flags=re.M)


def from_docs(md):
    """Rewrite links of a docs/ page for use in the README at the repository root."""
    md = md.replace("[README](../README.md#terms)", "[Terms](#terms)").replace("](../README.md#", "](#").replace("](RESULTS.md#", "](#").replace("](RESULTS.md)", "](docs/RESULTS.md)")
    md = md.replace("](ADDITIONAL_RESULTS.md", "](docs/ADDITIONAL_RESULTS.md").replace("](../", "](")
    md = md.replace("This page provides additional results", "This section provides additional results")
    return md.replace('src="figures/', 'src="docs/figures/')


def details(summary, body):
    return f"<details>\n<summary><b>{summary}</b></summary>\n\n{body}\n\n</details>"


def build():
    res = sections(open(os.path.join(ROOT, "docs", "RESULTS.md")).read(), 3)
    sup_text = open(os.path.join(ROOT, "docs", "ADDITIONAL_RESULTS.md")).read()
    used = set()
    parts = ["All values are percentages; every result table is computed from the per-run files in "
             "[`results/`](results/). The main tables are followed by the additional results "
             "and by the remaining tables, grouped further down (the same content is in "
             "[`docs/ADDITIONAL_RESULTS.md`](docs/ADDITIONAL_RESULTS.md) and [`docs/RESULTS.md`](docs/RESULTS.md))."]
    for p in SHOWN:
        parts.append(from_docs(pick(res, p)))
        used.add(p)
    body = sup_text.split("\n", 1)[1].strip()
    parts.append("### Additional results\n\n" + demote(from_docs(body), 2))
    parts.append("### More result tables\n\nExpand a group to view its tables.")
    for title, prefixes in GROUPS:
        parts.append(details(title, "\n\n".join(demote(from_docs(pick(res, p)), 1) for p in prefixes)))
        used.update(prefixes)
    missing = [k for k in res if not any(k == p or k.startswith(p) for p in used)]
    assert not missing, f"tables not placed in the README: {missing}"
    return "\n\n".join(parts)


def main():
    p = os.path.join(ROOT, "README.md")
    s = open(p).read()
    a, b = s.index(BEGIN) + len(BEGIN), s.index(END)
    new = s[:a] + "\n" + build() + "\n" + s[b:]
    with open(p, "w") as f:
        f.write(new)


if __name__ == "__main__":
    main()
