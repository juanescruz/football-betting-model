# 🧠 Sistema Multiagente de Apuestas Deportivas

Sistema de machine learning para identificar apuestas con valor esperado positivo (+EV)
en la Premier League. Construido con arquitectura multiagente donde cada agente
especializa en un mercado diferente y un orquestador gestiona el portafolio completo.

---

## 🎯 El problema

Los mercados de apuestas deportivas son eficientes pero no perfectos.
Las casas de apuestas agregan información de lesiones, motivación, táctica
y cientos de variables en tiempo real. Sin embargo, en ciertos mercados y
bajo ciertas condiciones, sus probabilidades implícitas presentan sesgos
sistemáticos que un modelo bien calibrado puede explotar.

El objetivo no es predecir quién gana. Es encontrar cuándo nuestra
estimación de probabilidad diverge del mercado de forma suficientemente
grande como para que apostar tenga valor esperado positivo.

```
Edge = P(resultado)_modelo  -  P(resultado)_mercado

Edge > umbral  →  apostar
Edge ≤ umbral  →  no apostar
```

---

## 🏗️ Arquitectura del sistema

```
┌──────────────────────────────────────────────────────┐
│                    ORQUESTADOR                       │
│   Kelly Criterion · Sharpe · Riesgo de ruina        │
│   Algoritmo genético de ponderación de agentes      │
└──────────┬───────────────┬──────────────┬───────────┘
           │               │              │
  ┌────────▼──────┐ ┌──────▼──────┐ ┌────▼──────────┐
  │  Agente OU    │ │ Agente 1X2  │ │  Agente BTTS  │
  │ Over/Under2.5 │ │  H / D / A  │ │  Ambos marcan │
  └───────────────┘ └─────────────┘ └───────────────┘
```

Cada agente es entrenado, validado y exportado de forma independiente.
El orquestador combina sus señales y gestiona la asignación de capital
usando Kelly fraccional sobre el portafolio combinado.

---

## 📐 Principios de diseño

**Anti-leakage temporal estricto**
Toda la feature engineering usa `shift(1)` antes de cualquier agregación.
El modelo nunca ve información del partido que está prediciendo.

**Walk-forward validation**
Nunca train/test split aleatorio. El modelo entrena sobre N temporadas
pasadas y valida sobre la siguiente, respetando el orden temporal.
Simula exactamente cómo operaría el sistema en producción.

**El mercado como señal**
La probabilidad implícita de las cuotas entra al modelo como feature
y como referencia para calcular el edge. El mercado agrega
información que los features estadísticos no capturan.

**Protocolo de Revisión Estructural**
Tres dimensiones monitoreadas en cada temporada:
calibración (Log Loss), señal estadística (Sharpe), rendimiento esperado (Z-score).
Si dos o más dimensiones fallan simultáneamente → revisión obligatoria.

---

## 📊 Datos

| Fuente | Cobertura | Uso |
|---|---|---|
| Football-Data.co.uk | 2000/01 → 2024/25 | Resultados, stats, cuotas históricas |
| Kaggle — mexwell | 2002/03 → 2024/25 | Cuotas extendidas (Avg, BbAv, B365) |
| Understat via soccerdata | 2014/15 → 2024/25 | Expected Goals (xG) |

**25 temporadas · 8,634 partidos · Premier League**

---

## 🤖 Agente 01 — Over/Under 2.5 ✅

### Features finales (v6)
- Promedios de goles anotados/recibidos (temporada completa + últimos 6)
- Tiros a puerta y corners como proxy de intensidad ofensiva
- **Expected Goals (xG)** — calidad de las ocasiones, no solo si entraron
- Tendencia de xG (últimos 3 vs últimos 6 partidos)
- Diferenciales de matchup directo (ataque local vs defensa visitante)

### Resultados (Walk-Forward · 10 ventanas · 2015/16 → 2024/25)

| Métrica | Valor |
|---|---|
| ROI promedio | **+0.76%** |
| Win Rate | **55.3%** |
| Sharpe Ratio | 0.097 |
| Max Drawdown | -16.1% |
| Total apuestas | 1,050 |
| Temporadas positivas | 5 / 10 |

### Log experimental

| Versión | Cambio | ROI | Conclusión |
|---|---|---|---|
| v1 | Baseline goles | -6.17% | Overconfidence estructural |
| v2 | + Intensidad + umbral dinámico | -3.61% | Mejor sin xG |
| v3 | Ventana 2 temporadas | -4.28% | Más reactivo, peor calibración |
| v4 | Calibración isotónica | inestable | Sobreajusta con 1 temporada |
| v5 | + Tendencia y matchup | -4.17% | Sin mejora sobre v2 |
| v6 | + Expected Goals (xG) | **+0.76%** | ✅ Primer ROI positivo |
| XGBoost v6 | Mismo features, otro algoritmo | -5.69% | LR supera a XGB con ~1000 muestras |

### Hallazgo clave
El xG fue el feature decisivo. Sin él, el modelo predice resultados.
Con él, predice calidad del juego. La diferencia entre un equipo
que genera 2.1 xG y uno que anotó 2 goles es información
que los features de goles reales no capturan.

### Archivos exportados
```
models/agent_ou_model_v6.pkl       ← modelo entrenado
models/agent_ou_scaler_v6.pkl      ← scaler de normalización
models/agent_ou_metadata_v6.json   ← metadatos y métricas
```

---

## 🔄 Agente 02 — Resultado 1X2 🚧

**En desarrollo.**

Predice la probabilidad de victoria local, empate o victoria visitante.
A diferencia de Over/Under, este mercado requiere capturar la
**diferencia de calidad** entre equipos, no solo la capacidad ofensiva total.

### Features adicionales planificados
- Puntos acumulados en la temporada
- Forma reciente (puntos últimos 5 partidos)
- Tasa de victorias y empates en los últimos 6
- Diferenciales de calidad entre equipos

### Distribución histórica del target
```
Local gana (H):     46.1%  ← dominante
Visitante gana (A): 29.4%
Empate (D):         24.5%  ← menor frecuencia, mayor edge potencial
```

---

## 📅 Roadmap

- [x] Agente 01 — Over/Under 2.5
- [ ] Agente 02 — Resultado 1X2
- [ ] Agente 03 — Both Teams To Score (BTTS)
- [ ] Orquestador — Kelly fraccional sobre portafolio
- [ ] Algoritmo genético — optimización de pesos por agente
- [ ] MLOps — pipeline de reentrenamiento semanal automatizado

---

## 🛠️ Stack

```
Python 3.11 · Miniconda
pandas / numpy        procesamiento de datos
scikit-learn          modelado y validación
xgboost               experimentos con gradient boosting
soccerdata            scraping de xG desde Understat
kagglehub             acceso a datasets de Kaggle
matplotlib            visualización
joblib                serialización de modelos
```

---

## ⚠️ Disclaimer

Proyecto construido con fines de investigación y aprendizaje.
El rendimiento histórico del backtesting no garantiza resultados futuros.
Las apuestas deportivas conllevan riesgo financiero real.