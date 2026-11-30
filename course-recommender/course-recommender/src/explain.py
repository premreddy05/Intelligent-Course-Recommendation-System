"""Recommendation explanation: turns score components into readable reasons."""
from __future__ import annotations


def grade_band(g: float) -> str:
    for cut, band in [(9, "A+"), (8, "A"), (7, "B"), (6, "C"), (5, "D")]:
        if g >= cut:
            return band
    return "P/F"


def build_explanation(info: dict) -> list[str]:
    r = []
    if info["satisfied"]:
        r.append("Eligible: prerequisites met via " + ", ".join(info["satisfied"]) + ".")
    else:
        r.append("Eligible: no prerequisites required.")
    if info["matched_interests"]:
        r.append("Matches your interest in " + ", ".join(info["matched_interests"]) + ".")
    if info["career"] and info["closes_gap"]:
        r.append(f"Closes {len(info['closes_gap'])} skill gap(s) for {info['career']}: " + ", ".join(info["closes_gap"]) + ".")
    g = info["pred_grade"]
    r.append(f"Predicted grade about {g:.1f}/10 ({grade_band(g)}), pass probability {info['pass_prob']:.0%}.")
    if info["peer_took_pct"] is not None:
        r.append(f"{info['peer_took_pct']:.0%} of similar students (cluster {info['cluster']}) took it; "
                 f"{info['peer_success_pct']:.0%} scored 7+.")
    if info["unlocks"]:
        r.append("Opens up: " + ", ".join(info["unlocks"]) + ".")
    if info["pass_prob"] < 0.75:
        r.append("Caution: challenging for your current profile; consider a lighter load alongside it.")
    return r
