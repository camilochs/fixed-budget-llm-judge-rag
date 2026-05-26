# Spot-check 50 pares — instrucciones para el director

**Objetivo**: validar el judging de Opus 4.7 con un agreement check (Gwet's AC1). Defensa anti-defeater "single judge" en EMNLP review.

## Cómo hacerlo

### Opción 1 — Editar JSON directamente (más rápido)

1. Abrir `docs/human_eval/data_50pairs.json`. Cada entry tiene: `key`, `area`, `question`, `answer_a`, `answer_b`.
2. Copiar `docs/human_eval/director_verdicts_50pairs_TEMPLATE.json` → `director_verdicts_50pairs.json`.
3. Para cada par (50 totales, ya mezclados CSML+MatSci aleatoriamente):
   - Leer la pregunta
   - Leer answer_a y answer_b (BLINDED — no sabes cuál es GA, cuál Greedy, cuál tie en LLM)
   - Decidir: ¿cuál responde MEJOR la pregunta? Considera factual correctness, completeness, evidence support, clarity (las 4 dimensiones del judge prompt).
   - Marcar: `"verdict": "a"` si answer_a mejor, `"b"` si answer_b mejor, `"tie"` si comparables.
   - Opcional: `"notes": "..."` con tu razonamiento (útil para el paper si quieres reportar disagreement patterns).

### Opción 2 — Vercel app (interfaz visual)

Si prefieres una interfaz visual, la app en https://humaneval-umber.vercel.app necesita actualizarse con los 50 pares. Si quieres esa opción, dime y la actualizo (toma ~30 min).

## Tiempo estimado

~2-3h (2-4 min por par). Puedes hacerlo en sesiones spread over 24-48h.

## Importante

- **NO mirar `ground_truth_50pairs.json`** antes de terminar — contiene los verdicts de Opus 4.7 y el mapping a/b → ga/greedy. Si ves eso primero, contamina tu juicio.
- Mark "tie" cuando los dos answers son comparables, no como salida fácil. Tie rate del judge fue 1.5%; el tuyo podría ser similar o más alto si encuentras casos genuinamente empate.
- No hay tiempo límite por par — toma el tiempo que necesites para juzgar bien.

## Output esperado

`docs/human_eval/director_verdicts_50pairs.json` con todos los 50 entries llenados:

```json
{
  "csml_42": {"verdict": "a", "notes": "answer_a covers both sub-aspects; b misses second"},
  "matsci_117": {"verdict": "tie", "notes": "both adequate, neither stands out"},
  ...
}
```

## Después

Una vez completos los 50: avísame y corro `scripts/compute_ac1.py` para obtener Gwet's AC1 + breakdown.
