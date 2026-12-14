"""Descriptive network-representation sensitivity; no withdrawn regression endpoints."""
import json

import config as C


def comparison(summaries):
    lines = ["# Alternative-network descriptive sensitivity", "",
             "Additional diagnostic; not a numbered table in the current manuscript.", "",
             "| representation | city set | cities | events | classified | state models |",
             "|---|---|---|---|---|---|"]
    for name in ("base", "skel"):
        for size, values in summaries[name].items():
            lines.append(f"| {name} | {size} | {values['n_cities']} | "
                         f"{values['events_total']} | {values['classified_events']} | "
                         f"{values['n_with_states']} |")
    lines.extend(["", "Class shares below pool classified events; they are not the city-equal",
                  "group averages described in Supplementary Note 8.", "",
                  "| representation | city set | " + " | ".join(C.CLASS_ORDER) + " |",
                  "|---|---|" + "---|" * len(C.CLASS_ORDER)])
    for name in ("base", "skel"):
        for size, values in summaries[name].items():
            lines.append(f"| {name} | {size} | " + " | ".join(
                f"{100 * values['class_share_pooled'][f'n_{label}']:.1f}"
                for label in C.CLASS_ORDER) + " |")
    return "\n".join(lines) + "\n"


def main():
    summaries = {name: json.loads((C.ROOT / folder / "summary_sets.json").read_text())
                 for name, folder in (("base", "out"), ("skel", "out_skel"))}
    text = comparison(summaries)
    (C.ROOT / "out" / "COMPARISON.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
