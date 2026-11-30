"""Prerequisite knowledge graph (NetworkX) and eligibility logic.

Prerequisites are stored in CNF: a list of clauses (AND); each clause is a list of
alternatives (OR).  [["CS201"], ["MA201", "DS201"]] == CS201 AND (MA201 OR DS201).
OR-clauses with several options become auxiliary "OR" nodes in the DAG.
"""
from __future__ import annotations

import networkx as nx


class PrereqGraph:
    def __init__(self, courses, prereqs: dict):
        self.course_ids = list(courses.course_id)
        self.credits = dict(zip(courses.course_id, courses.credits))
        self.level = dict(zip(courses.course_id, courses.level))
        self.name = dict(zip(courses.course_id, courses.name))
        self.offered = dict(zip(courses.course_id, courses.offered))
        self.prereqs = {c: [list(cl) for cl in prereqs.get(c, [])] for c in self.course_ids}

        self.G = nx.DiGraph()
        for c in self.course_ids:
            self.G.add_node(c, kind="course")
        for c, cnf in self.prereqs.items():
            for i, clause in enumerate(cnf):
                if len(clause) == 1:
                    self.G.add_edge(clause[0], c, kind="and")
                else:
                    node = f"OR::{c}::{i}"
                    self.G.add_node(node, kind="or")
                    for opt in clause:
                        self.G.add_edge(opt, node, kind="or")
                    self.G.add_edge(node, c, kind="and")
        self._desc: dict[str, set] = {}
        self._depth: dict[str, int] = {}

    # ---------- validation ----------
    def validate(self) -> list[str]:
        problems, known = [], set(self.course_ids)
        for c, cnf in self.prereqs.items():
            for cl in cnf:
                if not cl:
                    problems.append(f"{c}: empty prerequisite clause")
                for o in cl:
                    if o not in known:
                        problems.append(f"{c}: unknown prerequisite {o}")
                    if o == c:
                        problems.append(f"{c}: course is its own prerequisite")
        if not nx.is_directed_acyclic_graph(self.G):
            cyc = nx.find_cycle(self.G)
            problems.append("cycle: " + " -> ".join(u for u, _ in cyc))
        return problems

    # ---------- structure ----------
    def _is_course(self, n) -> bool:
        return self.G.nodes[n].get("kind") == "course"

    def topological_courses(self) -> list[str]:
        return [n for n in nx.topological_sort(self.G) if self._is_course(n)]

    def prereq_ids(self) -> dict[str, list[str]]:
        return {c: sorted({o for cl in cnf for o in cl}) for c, cnf in self.prereqs.items()}

    def depth(self, c: str) -> int:
        """Minimum number of prerequisite layers below c (cheapest route through OR choices)."""
        if c in self._depth:
            return self._depth[c]
        d = 0
        for cl in self.prereqs[c]:
            d = max(d, 1 + min(self.depth(o) for o in cl))
        self._depth[c] = d
        return d

    def descendants(self, c: str) -> set:
        """All courses that c (directly or transitively) helps unlock."""
        if c not in self._desc:
            self._desc[c] = {n for n in nx.descendants(self.G, c) if self._is_course(n)}
        return self._desc[c]

    def direct_unlocks(self, c: str) -> list[str]:
        return [x for x in self.course_ids if any(c in cl for cl in self.prereqs[x])]

    # ---------- eligibility ----------
    def is_eligible(self, c: str, completed) -> bool:
        return all(any(o in completed for o in cl) for cl in self.prereqs[c])

    def missing(self, c: str, completed) -> list[list[str]]:
        return [cl for cl in self.prereqs[c] if not any(o in completed for o in cl)]

    def satisfied_by(self, c: str, completed) -> list[str]:
        out = []
        for cl in self.prereqs[c]:
            hit = [o for o in cl if o in completed]
            if hit:
                out.append(hit[0])
        return out

    def offered_in(self, c: str, term: str) -> bool:
        return self.offered[c] in ("Both", term)

    def eligible(self, completed, term: str | None = None) -> list[str]:
        return [c for c in self.course_ids
                if c not in completed and self.is_eligible(c, completed)
                and (term is None or self.offered_in(c, term))]

    # ---------- planning helper ----------
    def closure(self, target: str, have) -> frozenset:
        """Cheapest (by credits) set of courses, including target, still needed to take
        target given `have`; OR-clauses are resolved by choosing the cheapest option."""
        have, memo = set(have), {}

        def need(c):
            if c in have:
                return frozenset()
            if c in memo:
                return memo[c]
            total = {c}
            for clause in self.prereqs[c]:
                if any(o in have or o in total for o in clause):
                    continue
                best = min((need(o) for o in clause),
                           key=lambda s: (sum(self.credits[x] for x in s if x not in total), len(s)))
                total |= best
            memo[c] = frozenset(total)
            return memo[c]

        return need(target)

    # ---------- visualisation ----------
    def to_dot(self, completed=(), eligible=()) -> str:
        L = ["digraph G {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];']
        for c in self.course_ids:
            col = "#b7e4c7" if c in completed else "#a9d6ff" if c in eligible else "#e5e5e5"
            L.append(f'"{c}" [label="{c}\\n{self.name[c]}", fillcolor="{col}"];')
        for n, d in self.G.nodes(data=True):
            if d.get("kind") == "or":
                L.append(f'"{n}" [label="OR", shape=diamond, fillcolor="#ffe8a3", width=0.3, height=0.3];')
        for u, v in self.G.edges:
            L.append(f'"{u}" -> "{v}";')
        L.append("}")
        return "\n".join(L)
