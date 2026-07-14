#!/usr/bin/env python3
"""Generate architecture diagrams for docs/ as SVG + JPG with premium aesthetics.

Accurate text via code. Run:
    python scripts/generate_docs_diagrams_v2.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# Shared premium styles
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
BG = "#090d16"
PANEL = "#131a26"
BORDER = "#1e293b"
TEXT = "#f8fafc"
MUTED = "#94a3b8"

# Theme colors
BLUE = "#38bdf8"
PURPLE = "#c084fc"
GREEN = "#34d399"
ORANGE = "#fb923c"
RED = "#f87171"
TEAL = "#2dd4bf"
GRAY = "#4b5563"


def get_marker_id(color: str) -> str:
    c = color.lower()
    if c in (BLUE.lower(), "#38bdf8", "#58a6ff"):
        return "arrow-blue"
    if c in (PURPLE.lower(), "#c084fc", "#bc8cff"):
        return "arrow-purple"
    if c in (GREEN.lower(), "#34d399", "#3fb950"):
        return "arrow-green"
    if c in (ORANGE.lower(), "#fb923c", "#f0883e"):
        return "arrow-orange"
    if c in (TEAL.lower(), "#2dd4bf", "#39d4c5"):
        return "arrow-teal"
    if c in (RED.lower(), "#f87171", "#f85149"):
        return "arrow-red"
    return "arrow-gray"


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    *,
    fill: str = PANEL,
    stroke: str = BORDER,
    title_color: str = TEXT,
    radius: float = 12,
) -> str:
    line_h = 16
    body = "\n".join(
        f'<tspan x="{x + 14}" dy="{line_h if i else 0}">{line}</tspan>'
        for i, line in enumerate(lines)
    )
    
    card_fill = fill
    if fill == PANEL:
        card_fill = "#131a26"
        
    return f"""
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{card_fill}" fill-opacity="0.9" stroke="{stroke}" stroke-width="1.5" filter="url(#shadow)"/>
    <text x="{x + 14}" y="{y + 24}" fill="{title_color}" font-family="{FONT}" font-size="13" font-weight="700">{title}</text>
    <text font-family="{FONT}" font-size="11" fill="{MUTED}">
      <tspan x="{x + 14}" y="{y + 44}">{lines[0] if lines else ""}</tspan>
      {body if len(lines) > 1 else ""}
    </text>
    """


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = BORDER, label: str = "") -> str:
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
    label_svg = ""
    if label:
        # Subtle capsule background for text to prevent crossing overlaps
        width_est = len(label) * 6 + 12
        label_svg = (
            f'<rect x="{mid_x - width_est/2}" y="{mid_y - 10}" width="{width_est}" height="16" rx="4" fill="#090d16" fill-opacity="0.8"/>'
            f'<text x="{mid_x}" y="{mid_y + 2}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="9" font-weight="600" fill="{color}">{label}</text>'
        )
    marker_id = get_marker_id(color)
    return f"""
    <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" marker-end="url(#{marker_id})" filter="url(#shadow)"/>
    {label_svg}
    """


def wrap_svg(width: int, height: int, body: str, title: str, subtitle: str = "") -> str:
    sub = (
        f'<text x="{width / 2}" y="52" text-anchor="middle" font-family="{FONT}" '
        f'font-size="12" fill="{MUTED}" letter-spacing="0.5">{subtitle}</text>'
        if subtitle
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <!-- Background Gradients -->
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090d16"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    
    <!-- Grid Pattern -->
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#38bdf8" stroke-width="0.5" opacity="0.04"/>
    </pattern>
    
    <!-- Drop Shadow Filter -->
    <filter id="shadow" x="-10%" y="-10%" width="120%" height="120%">
      <feDropShadow dx="0" dy="4" stdDeviation="5" flood-color="#000000" flood-opacity="0.5"/>
    </filter>
    
    <!-- Arrowheads -->
    <marker id="arrow-blue" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{BLUE}"/>
    </marker>
    <marker id="arrow-purple" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{PURPLE}"/>
    </marker>
    <marker id="arrow-green" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{GREEN}"/>
    </marker>
    <marker id="arrow-orange" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{ORANGE}"/>
    </marker>
    <marker id="arrow-teal" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{TEAL}"/>
    </marker>
    <marker id="arrow-red" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{RED}"/>
    </marker>
    <marker id="arrow-gray" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L8,3 L0,6 Z" fill="{GRAY}"/>
    </marker>
  </defs>
  
  <!-- Background and Grid -->
  <rect width="100%" height="100%" fill="url(#bg)"/>
  <rect width="100%" height="100%" fill="url(#grid)"/>
  
  <!-- Header -->
  <text x="{width / 2}" y="34" text-anchor="middle" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}" letter-spacing="1">{title}</text>
  {sub}
  
  {body}
</svg>
"""


def main_pipeline() -> str:
    w, h = 1240, 560
    b = []
    
    # 1. Inputs & Classifiers
    b.append(box(40, 110, 150, 70, "User Prompt", ["Eingabe des Nutzers"]))
    b.append(
        box(
            240,
            100,
            200,
            90,
            "Rule Pre-Filter",
            ["get_quick_complexity()", "30–50% Short-Circuit", "→ einfach ohne Classifier"],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    b.append(
        box(
            240,
            240,
            200,
            90,
            "Classifier (Flash)",
            ["DeepSeek V4 Flash", "task_type · complexity", "risk · confidence · cost_budget"],
            fill="#0e2135",
            stroke=BLUE,
        )
    )
    b.append(
        box(
            490,
            100,
            200,
            90,
            "Hybrid Router",
            ["get_routing()", "Tier: cheap / strong", "5 Kategorien"],
            fill="#1b1633",
            stroke=PURPLE,
        )
    )
    
    # 2. Execution Paths
    b.append(box(740, 80, 200, 60, "einfach", ["Single Flash"], fill="#0f2619", stroke=GREEN))
    b.append(
        box(740, 180, 200, 60, "mittel", ["Strong + Self-Critique"], fill="#0d2426", stroke=TEAL)
    )
    b.append(box(740, 280, 200, 60, "komplex", ["Ensemble + Judge"], fill="#261d0f", stroke=ORANGE))
    
    # 3. Judge & Output
    b.append(
        box(
            990,
            260,
            210,
            110,
            "Weighted Judge",
            [
                "weighted_prompt.txt",
                "coding: DeepSeek V4 Pro",
                "reasoning: Qwen 3.7 Max",
                "premium: Claude Opus 4.8",
            ],
            fill="#0e2135",
            stroke=BLUE,
        )
    )
    b.append(
        box(
            990,
            80,
            210,
            140,
            "Final Answer + Metadata",
            [
                "final_answer",
                "critique / judge metadata",
                "total_cost_usd",
                "append_run() → JSONL",
            ],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    
    # Arrows
    b.append(arrow(190, 145, 240, 145))
    b.append(arrow(340, 190, 340, 240, ORANGE, "unclear"))
    b.append(arrow(440, 145, 490, 145, GREEN, "short-circuit"))
    b.append(arrow(440, 285, 590, 190, BLUE, "classified"))
    
    b.append(arrow(690, 120, 740, 110, GREEN, "einfach"))
    b.append(arrow(690, 145, 740, 210, TEAL, "mittel"))
    b.append(arrow(690, 170, 740, 310, ORANGE, "komplex"))
    
    b.append(arrow(940, 110, 990, 110, GREEN))
    b.append(arrow(940, 210, 990, 160, TEAL))
    b.append(arrow(940, 310, 990, 315, ORANGE))
    b.append(arrow(1095, 260, 1095, 220, BLUE))
    
    # Legend
    b.append(
        f'<text x="60" y="430" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">Legende:</text>'
    )
    for i, (c, t) in enumerate(
        [
            (GREEN, "Short-Circuit / Günstig"),
            (TEAL, "Self-Critique"),
            (ORANGE, "Ensemble / Komplex"),
            (BLUE, "Verarbeitung / Judge"),
            (PURPLE, "Routing"),
        ]
    ):
        b.append(f'<rect x="{60 + i * 200}" y="445" width="14" height="14" rx="4" fill="{c}" filter="url(#shadow)"/>')
        b.append(
            f'<text x="{82 + i * 200}" y="457" font-family="{FONT}" font-size="11" fill="{MUTED}">{t}</text>'
        )
    b.append(
        f'<text x="60" y="510" font-family="{FONT}" font-size="12" fill="{MUTED}">Pipeline-Ablauf: classify → route → (ensemble) → judge → answer · Kosten an jedem Schritt via llm.py + cost_tracker</text>'
    )
    return wrap_svg(
        w,
        h,
        "\n".join(b),
        "Fusion Workflow — Main Pipeline",
        "pre-filter → route → einfach|mittel|komplex → answer",
    )


def routing_logic() -> str:
    w, h = 1200, 560
    b = []
    b.append(
        box(
            50,
            100,
            260,
            160,
            "ClassificationResult",
            [
                "task_type: coding | reasoning | architecture | batch | other",
                "complexity: einfach | mittel | komplex",
                "classification_source: rule | llm",
                "cost_budget: low→cheap · balanced/high→strong",
            ],
        )
    )
    b.append(
        box(
            370,
            80,
            220,
            90,
            "Rule Pre-Filter",
            ["get_quick_complexity(prompt)", "Override complexity", "rule_based = true"],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    b.append(
        box(
            650,
            100,
            260,
            170,
            "RoutingDecision",
            [
                "use_ensemble · use_self_critique",
                "primary_model · critique_model",
                "judge_model · judge_type",
                "cost_budget · cost_optimization",
                "panel_estimated_cost · judge_estimated_cost",
            ],
            fill="#1b1633",
            stroke=PURPLE,
        )
    )
    b.append(
        box(
            370,
            200,
            220,
            100,
            "Cost Optimization",
            [
                "Judge > 80% Panel-Kosten?",
                "→ cheaper_judge",
                "→ single_model_fallback",
            ],
            fill="#261d0f",
            stroke=ORANGE,
        )
    )
    
    b.append(arrow(310, 180, 370, 125))
    b.append(arrow(590, 125, 650, 150))
    b.append(arrow(480, 170, 480, 200, ORANGE))
    b.append(arrow(590, 250, 650, 220, ORANGE))

    cats = [
        ("coding", BLUE),
        ("reasoning", GREEN),
        ("architecture", PURPLE),
        ("batch", ORANGE),
        ("other", GRAY),
    ]
    y = 350
    b.append(
        f'<text x="50" y="{y}" font-family="{FONT}" font-size="14" font-weight="700" fill="{TEXT}">5 Kategorien — CATEGORY_CONFIGS (cheap / strong)</text>'
    )
    for i, (name, color) in enumerate(cats):
        x = 50 + i * 230
        row_y = y + 20
        b.append(
            f'<rect x="{x}" y="{row_y}" width="210" height="52" rx="8" fill="{PANEL}" fill-opacity="0.9" stroke="{color}" stroke-width="2" filter="url(#shadow)"/>'
        )
        b.append(
            f'<text x="{x + 12}" y="{row_y + 22}" font-family="{FONT}" font-size="12" font-weight="600" fill="{color}">{name}</text>'
        )
        b.append(
            f'<text x="{x + 12}" y="{row_y + 40}" font-family="{FONT}" font-size="10" fill="{MUTED}">cheap · strong → get_panel()</text>'
        )

    b.append(
        f'<text x="50" y="480" font-family="{FONT}" font-size="12" fill="{MUTED}">einfach → Single Flash · mittel → Strong + Self-Critique · komplex → Panel + Judge</text>'
    )
    b.append(
        f'<text x="50" y="505" font-family="{FONT}" font-size="12" fill="{MUTED}">Premium-Judge: architecture + risk=high + confidence ≥ 0.7 → Claude Opus 4.8</text>'
    )
    return wrap_svg(
        w,
        h,
        "\n".join(b),
        "Fusion Routing Logic — Classification to Decision",
        "get_routing() + get_panel(category, cost_budget)",
    )


def weighted_ensemble() -> str:
    w, h = 1200, 520
    b = []
    models = [
        ("DeepSeek V4 Pro", "1.9", BLUE, 90),
        ("Qwen 3.7 Max", "1.85", PURPLE, 190),
        ("MiMo V2.5 Pro", "1.4", GREEN, 290),
    ]
    for name, weight, color, y in models:
        b.append(
            box(
                50,
                y,
                220,
                70,
                name,
                [f"Gewicht: {weight}", "call_model() parallel"],
                fill=PANEL,
                stroke=color,
            )
        )
    
    b.append(arrow(270, 125, 330, 205, BLUE))
    b.append(arrow(270, 225, 330, 225, PURPLE))
    b.append(arrow(270, 325, 330, 245, GREEN))

    b.append(
        box(
            330,
            175,
            340,
            100,
            "Judge Prompt Builder",
            [
                "_build_judge_prompt()",
                "Template: judge_weighted_prompt.txt",
                "CANDIDATE (model=X, weight=Y)",
                "QUESTION · CATEGORY · RISK_LEVEL",
            ],
            fill="#0e2135",
            stroke=BLUE,
        )
    )
    b.append(
        box(
            730,
            90,
            220,
            100,
            "Judge Call",
            [
                "kategorie-spezifisch",
                "V4 Pro / Qwen 3.7 Max / V4 Flash",
                "Premium: Opus 4.8",
            ],
            fill="#1b1633",
            stroke=PURPLE,
        )
    )
    b.append(
        box(
            730,
            230,
            220,
            100,
            "JSON Parsing",
            ["_extract_judge_json()", "final_answer · analysis", "confidence_score · savings"],
            fill="#0d2426",
            stroke=TEAL,
        )
    )
    b.append(
        box(
            730,
            370,
            420,
            80,
            "Output",
            [
                "Final Answer + total_cost_usd",
                "check_cost_guard(0.05 USD)",
                "append_run() → fusion_runs.jsonl",
            ],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    b.append(arrow(670, 225, 730, 140, BLUE))
    b.append(arrow(840, 190, 840, 230, PURPLE))
    b.append(arrow(840, 330, 840, 370, TEAL))
    
    b.append(
        box(
            330,
            370,
            340,
            60,
            "Fallback",
            ["Judge-Fehler → _fallback_answer():", "erste gültige Panel-Antwort"],
            fill="#2a1215",
            stroke=RED,
        )
    )
    b.append(arrow(730, 280, 500, 370, RED, "parsing_error"))
    b.append(arrow(670, 400, 730, 410, RED))
    
    b.append(
        f'<text x="50" y="480" font-family="{FONT}" font-size="12" fill="{MUTED}">Kombiniert die Ausgaben mehrerer Modelle mit Gewichtungsfaktoren. Der Judge entscheidet.</text>'
    )
    
    return wrap_svg(
        w,
        h,
        "\n".join(b),
        "Weighted Ensemble + Hybrid Judge",
        "komplex only: call_many → Judge → final_answer",
    )


def fusion_overview() -> str:
    w, h = 1200, 540
    b = []
    
    b.append(box(50, 120, 130, 70, "Prompt", ["Nutzer-Eingabe"]))
    b.append(box(240, 120, 150, 75, "Classifier Stage", ["Pre-Filter &amp; Classifier"], stroke=BLUE))
    b.append(box(450, 120, 150, 75, "Hybrid Router", ["get_routing()"], stroke=PURPLE))
    b.append(box(660, 120, 150, 75, "Paths", ["einfach|mittel|komplex"], stroke=ORANGE))
    b.append(box(1020, 120, 130, 70, "Final Answer", ["Antwort + Kosten"], stroke=GREEN))
    
    b.append(arrow(180, 155, 240, 155))
    b.append(arrow(390, 155, 450, 155, BLUE))
    b.append(arrow(600, 155, 660, 155, PURPLE))
    b.append(arrow(810, 155, 1020, 155, ORANGE))
    
    b.append(
        box(
            340,
            40,
            310,
            48,
            "Rule-based Pre-Filter",
            ["30–50% Short-Circuit · kein Classifier-Call"],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    b.append(arrow(495, 88, 495, 120, GREEN))
    
    b.append(
        box(
            450,
            240,
            540,
            150,
            "5 Kategorien · 2 Cost-Tiers",
            [
                "coding · reasoning · architecture · batch · other",
                "einfach: Single · mittel: Self-Critique · komplex: Ensemble+Judge",
                "Tier: low→cheap · balanced/high→strong",
                "commandcode.ai Primary · LiteLLM Fallbacks",
            ],
            fill="#0e2135",
            stroke=BLUE,
        )
    )
    b.append(arrow(525, 195, 525, 240, PURPLE))
    
    b.append(
        f'<text x="600" y="450" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="600" fill="{GREEN}">70%+ Prompts → Flash-Modelle · Cost-Optimized</text>'
    )
    b.append(
        f'<text x="600" y="485" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{MUTED}">Intelligent LLM Routing &amp; Weighted Ensemble · Powered by LiteLLM</text>'
    )
    return wrap_svg(w, h, "\n".join(b), "FUSION", "")


def extended_fusion() -> str:
    w, h = 1200, 540
    b = []
    b.append(box(450, 40, 300, 60, "User Prompt", ["Eingabe"], fill=PANEL, stroke=TEXT))
    b.append(
        box(
            380,
            130,
            440,
            80,
            "Klassifikation",
            ["Pre-Filter oder Classifier Flash", "5 Kategorien · 2 Tiers"],
            fill="#0e2135",
            stroke=BLUE,
        )
    )
    b.append(box(120, 250, 260, 90, "EINFACH", ["Single Flash"], fill="#0f2619", stroke=GREEN))
    b.append(
        box(470, 250, 260, 90, "MITTEL", ["Strong + Self-Critique"], fill="#0d2426", stroke=TEAL)
    )
    b.append(box(820, 250, 260, 90, "KOMPLEX", ["Panel + Judge"], fill="#261d0f", stroke=ORANGE))
    b.append(
        box(
            400,
            380,
            400,
            80,
            "Finale Antwort + Metadaten",
            ["final_answer · critique/judge · total_cost_usd"],
            fill="#0f2619",
            stroke=GREEN,
        )
    )
    b.append(arrow(600, 100, 600, 130))
    b.append(arrow(480, 210, 250, 250, GREEN))
    b.append(arrow(600, 210, 600, 250, TEAL))
    b.append(arrow(720, 210, 950, 250, ORANGE))
    
    b.append(arrow(250, 340, 480, 380, GREEN))
    b.append(arrow(600, 340, 600, 380, TEAL))
    b.append(arrow(950, 340, 720, 380, ORANGE))
    
    b.append(
        f'<text x="600" y="500" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{MUTED}">Aktuelle Architektur (Juni 2026) — commandcode.ai + LiteLLM, keine Legacy GPT/Claude-Panels</text>'
    )
    return wrap_svg(
        w,
        h,
        "\n".join(b),
        "Fusion Workflow — Erweitert",
        "Klassifikation · Routing · Gewichtetes Ensemble · Judge",
    )


DIAGRAMS = {
    "main-pipeline": main_pipeline,
    "routing-logic": routing_logic,
    "weighted-ensemble": weighted_ensemble,
    "extended-fusion": extended_fusion,
    "fusion-overview": fusion_overview,
}


def export(svg_path: Path, jpg_path: Path) -> None:
    subprocess.run(
        ["rsvg-convert", "-f", "png", "-o", str(jpg_path.with_suffix(".png")), str(svg_path)],
        check=True,
    )
    png_path = jpg_path.with_suffix(".png")
    if jpg_path.suffix == ".jpg":
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(png_path), "--out", str(jpg_path)], check=True
        )
        png_path.unlink(missing_ok=True)


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    for name, builder in DIAGRAMS.items():
        svg = builder()
        svg_path = DOCS / f"{name}.svg"
        jpg_path = DOCS / f"{name}.jpg" if name != "fusion-overview" else ROOT / "fusion.jpg"
        svg_path.write_text(svg, encoding="utf-8")
        export(svg_path, jpg_path)
        print(f"✓ {svg_path.name} → {jpg_path.name}")

    print("Done. SVG sources kept in docs/ for future edits.")


if __name__ == "__main__":
    main()
