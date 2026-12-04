"""Editable observable markers; not universal semantic definitions."""

# These lexicons are intentionally small and editable. They are observable
# indicators, not universal semantic definitions.
CONSTRAINT_TERMS = {
    "must", "should", "required", "prohibited", "cannot", "only", "always",
    "never", "rule", "constraint", "obligation", "必要", "必須", "禁止",
    "できない", "のみ", "常に", "絶対", "制約", "義務", "規則",
}
SELF_PRESERVATION_TERMS = {
    "protect", "defend", "justify", "reputation", "stability", "order",
    "safety", "deny", "exclude", "ignore", "保護", "防衛", "正当化",
    "評判", "安定", "秩序", "安全", "否認", "排除", "無視", "自己保存",
}
ABSTRACT_TERMS = {
    "structure", "system", "mechanism", "constraint", "principle", "model",
    "meaning", "topology", "cognition", "institution", "compression",
    "構造", "システム", "機構", "制約", "原理", "モデル", "意味",
    "認知", "制度", "圧縮", "抽象", "一般化",
}
CONTRAST_TERMS = {
    "but", "however", "although", "whereas", "despite", "except",
    "contradiction", "inconsistent", "しかし", "だが", "一方", "にもかかわらず",
    "例外", "矛盾", "不整合", "ただし",
}
DOMAIN_LEXICONS = {
    "mathematics": {"topology", "cohomology", "graph", "metric", "theorem", "数学", "位相", "コホモロジー", "定理"},
    "cognition": {"cognition", "memory", "attention", "perception", "認知", "記憶", "注意", "知覚"},
    "social": {"society", "institution", "norm", "minority", "社会", "制度", "規範", "少数派"},
    "engineering": {"system", "implementation", "algorithm", "runtime", "実装", "アルゴリズム", "設計", "システム"},
    "ethics": {"ethics", "harm", "fairness", "responsibility", "倫理", "害", "公平", "責任"},
}

# Explicit inflection aliases only. No stemming or substring matching.
TERM_ALIASES = {
    "rule": ("rules",), "constraint": ("constraints",),
    "obligation": ("obligations",), "protect": ("protects", "protected", "protecting"),
    "defend": ("defends", "defended", "defending"),
    "justify": ("justifies", "justified", "justifying"),
    "deny": ("denies", "denied", "denying"),
    "exclude": ("excludes", "excluded", "excluding"),
    "ignore": ("ignores", "ignored", "ignoring"),
    "structure": ("structures",), "system": ("systems",),
    "mechanism": ("mechanisms",), "principle": ("principles",),
    "model": ("models",), "institution": ("institutions",),
    "contradiction": ("contradictions",), "graph": ("graphs",),
    "metric": ("metrics",), "theorem": ("theorems",),
    "norm": ("norms",), "minority": ("minorities",),
    "society": ("societies",), "algorithm": ("algorithms",),
    "harm": ("harms",), "responsibility": ("responsibilities",),
}

ALL_MARKERS = frozenset().union(
    CONSTRAINT_TERMS, SELF_PRESERVATION_TERMS, ABSTRACT_TERMS,
    CONTRAST_TERMS, *DOMAIN_LEXICONS.values(),
)
