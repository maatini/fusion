# DeepSeek V4 Pro — Best Practices im Fusion-System

> **Modell-ID:** `commandcode/deepseek/deepseek-v4-pro`  
> **Rolle:** Primäres Arbeitsmodell für `coding`, `reasoning`, `other` im Strong-Tier. Standard-Judge für `coding`, `other`, `batch`.  
> **Gewicht:** 1.9 (höchste unter den aktiven commandcode-Modellen)  
> **Preise:** $0.0006/1K Input, $0.0018/1K Output, günstiger Disk-Cache

## Wo wird DeepSeek V4 Pro eingesetzt?

| Komponente | Rolle | Temperatur |
|------------|-------|------------|
| Fusion `komplex` Panel | Stärkster Worker in `coding`, `reasoning`, `other`, `architecture` cheap | 0.7 |
| Fusion `mittel` Primary | Einziges Antwortmodell + Flash Self-Critique | 0.7 |
| Judge (`coding`, `other`, `batch`) | Weighted-Judge-Synthese | 0.2 |
| Prompt Optimizer | Self-Improvement via `prompt-analyze` / `prompt-optimize` | 0.7 |
| Self-Refinement | `devbox run self-refine` Analyse eigener Runs | 0.7 |

## Temperature-Strategie

| Use Case | Temperature | Grund |
|----------|-------------|-------|
| **Answer Generation** | 0.7 | Balance zwischen Kreativität und Konsistenz |
| **Judge / Self-Critique** | 0.2 | Deterministische Qualitätsbewertung |
| **Prompt-Analyse** | 0.7 | Teil des Optimierungs-Loops (braucht Variabilität) |
| **Classifier** | N/A | Classifier nutzt DeepSeek V4 **Flash** (billiger) |

## Caching-Verhalten

DeepSeek V4 Pro hat einen ausgezeichneten **Disk-Cache** (Prompt-Caching), den commandcode.ai transparent nutzt. Fusion profitiert davon automatisch:

- **Judge-Prompts** (gleicher Template-Block): Hohe Cache-Hit-Rate, da `judge_weighted_prompt.txt` statisch ist
- **Self-Critique-Prompts** (`self_critique_prompt.txt`): Ebenfalls hohe Cache-Rate
- **Classifier-Prompts**: Classifier nutzt Flash (billiger, aber Pro würde ähnlich cachen)
- **Wiederholte Panel-Calls**: Dieselben Prompts in `call_many()` → erste Antwort füllt Cache für Folgende

**Empfehlung:** System-Prompt-Templates so konstant wie möglich halten, um Cache-Hits zu maximieren.

## Routing-Präferenzen

```
DSv4P bevorzugt in:
├── coding (als Worker + Judge)
├── reasoning (als Worker; Judge = Qwen 3.7 Max)
├── architecture cheap-Tier (als Worker; strong-Tier = Qwen 3.7 Max)
├── other (als Worker + Judge)
├── batch strong-Tier (als Flash-Worker)
└── Alle mittel-Prompts (Primary + Flash Self-Critique)
```

**Nicht in:**
- `architecture` strong-Tier (Qwen 3.7 Max dominiert)
- `batch` cheap-Tier (Step/Free reichen)
- Premium-Judge (Claude Opus 4.8 für kritische architecture-Entscheidungen)

## Prompt-Style-Empfehlungen

Basierend auf Beobachtungen aus dem Prompt-Optimierungs-Loop:

1. **Strukturierte Outputs fordern** — DSv4P folgt Format-Anweisungen zuverlässig
2. **Code-Blocks mit Sprache** — ` ```python ` statt ` ``` ` verbessert Qualität
3. **Few-Shot im System-Prompt** — 3–5 Beispiele statt langer Erklärungen
4. **Kein übermäßiges Chain-of-Thought** — DSv4P hat gutes implizites Reasoning; CoT nur bei `reasoning`-Kategorie
5. **System-Prompt max 4000 Tokens** — Cache-Effizienz sinkt bei langen System-Prompts

## Performance-Charakteristiken

| Metrik | Wert |
|--------|------|
| Typische Latenz (einfach) | 2–5 s |
| Typische Latenz (komplex Panel) | 3–8 s |
| Typische Kosten (800 Token Output) | ~$0.0015 |
| Bestes Einsatzgebiet | Coding, Reasoning, Synthese |
| Schwäche | Langhorizont-Agentic (Qwen 3.7 Max/Nemotron besser) |

## Fallback-Hierarchie

Wenn DSv4P nicht verfügbar oder zu teuer:
1. Qwen 3.7 Max (stärker aber teurer) — für coding/architecture
2. MiniMax M3 (bilingual, ähnliche Kosten) — für general/reasoning
3. GLM-5.1 (bilingual, niedrige Halluzination) — für architecture

## Konfiguration im Code

```python
# config.py
settings.default_strong_model = "commandcode/deepseek/deepseek-v4-pro"
settings.default_cheap_model = "commandcode/deepseek/deepseek-v4-flash"

DEFAULT_WEIGHTS["commandcode/deepseek/deepseek-v4-pro"] = ModelWeight(
    weight=1.9,
    cost_per_1k_in=0.0006,
    cost_per_1k_out=0.0018,
)
```

---

*Erstellt: Juni 2026 — Teil von Slice 17 (DeepSeek V4 Pro Optimierungen).*
