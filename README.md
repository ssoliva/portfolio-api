# portfolio-api

API REST que estima un portafolio óptimo a partir de retornos diarios.

**URL pública:** https://portfolio-api-627775589472.us-central1.run.app

```bash
curl -X POST https://portfolio-api-627775589472.us-central1.run.app/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@tests/fixtures/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

La documentación interactiva (OpenAPI) queda en [https://portfolio-api-627775589472.us-central1.run.app/docs](https://portfolio-api-627775589472.us-central1.run.app/docs). La primera llamada después de un rato sin tráfico puede tardar unos segundos más, mientras Cloud Run levanta una instancia.

## Contrato

**Entrada** (`multipart/form-data`):

| Campo | Significado |
|---|---|
| `file` | CSV con fechas en las filas y tickers en las columnas. La primera columna son las fechas; el encabezado de cada columna es el ticker. |
| `risk_level` | Volatilidad anualizada máxima, en decimal: `0.15` es 15 %. Finito y mayor o igual a 0. |
| `max_weight` | Peso máximo por activo, en decimal, en el intervalo `(0, 1]`. |

Los retornos se leen como fracciones decimales (`0.01` es 1 %). Las filas sin ningún retorno se omiten, como la primera fecha del archivo de ejemplo. Un cero es un retorno válido.

**Salida** (`200`): `{"optimal_portfolio": {"<ticker>": <peso>, ...}}`, con todos los tickers del CSV en su orden original, incluidos los que quedan en 0. Los pesos se redondean a 5 decimales, porque los dígitos siguientes son ruido del solver; por eso la suma puede diferir de 1 en la quinta cifra decimal.

**Errores:**

| Código | Cuándo |
|---|---|
| `400` | Archivo o parámetros con formato inválido: filas con algunos retornos vacíos, valores no numéricos, tickers o fechas repetidas, menos de dos fechas, parámetros fuera de rango. |
| `413` | Archivo de más de 2 MiB o con más de 250 activos. |
| `422` | Los datos son válidos, pero ninguna cartera cumple las restricciones. El cuerpo dice la causa y el valor que la resolvería. |
| `500` | El solver no llegó a una respuesta que pase la verificación. |

Un `422` tiene solo dos causas posibles:

```json
{"detail": "With these assets, max_weight must be at least 0.5.", "reason": "budget", "min_max_weight": 0.5}
{"detail": "The lowest achievable risk_level is 0.0948795.", "reason": "risk", "min_risk_level": 0.0948795}
```

## Método

Media-varianza (Markowitz), con este criterio: **entre las carteras cuya volatilidad anualizada no supera `risk_level`, elegir la de mayor retorno medio histórico.**

- **Retorno esperado:** media aritmética de los retornos diarios.
- **Riesgo:** desviación estándar muestral de los retornos diarios de la cartera, anualizada con √252.
- **Restricciones:** se invierte el 100 % del capital, sin posiciones cortas, y ningún activo supera `max_weight`.

### Por qué este método

- **Le da a `risk_level` un significado directo.** Es un tope de volatilidad anual que el cliente puede leer como porcentaje, y el retorno decide entre las carteras que lo cumplen.
- **Funciona con cualquier archivo válido sin pedir más datos.**
  - Maximizar el Sharpe necesitaría una tasa libre de riesgo que el formulario no trae.
  - Penalizar la varianza necesitaría un coeficiente de aversión al riesgo.
  - Black-Litterman necesitaría expectativas de mercado.
  - El CVaR depende de cuántas observaciones caen en la cola, y con pocas fechas casi no hay.
- **Es un problema convexo:** el solver encuentra el óptimo global y un revisor puede verificarlo a mano en casos chicos.

### Cómo se resuelve

El problema se resuelve en etapas con [`cvxpy`](https://www.cvxpy.org/) y el solver Clarabel ([`optimizer.py`](src/portfolio_api/optimizer.py)):

1. **Presupuesto.** Si `n × max_weight < 1`, no se alcanza a invertir el 100 % y se responde `422` sin resolver nada.
2. **Riesgo mínimo.** Se calcula la menor volatilidad alcanzable. Si supera `risk_level`, se responde `422` con ese mínimo.
3. **Máximo retorno** con el tope de riesgo.
4. **Desempate:** entre las carteras con ese retorno, la de menor riesgo y, si aun así empatan, la de pesos más parejos. Así la respuesta no depende del orden de las columnas.

Al final, el servicio verifica la cartera por su cuenta (suma, cotas y riesgo) antes de responder.

**Tolerancia numérica.** El solver trabaja con precisión finita, así que la volatilidad de la cartera puede superar `risk_level` en unas pocas millonésimas del mayor retorno diario del archivo, en valor absoluto. Con retornos diarios normales, eso es del orden de 10⁻⁷ en volatilidad anual. Por la misma razón, un `max_weight` a menos de 10⁻⁶ de 1/n se trata como 1/n.

Para que funcione con cualquier archivo que cumpla el formato, el riesgo se calcula directamente desde los retornos centrados, sin factorizar la matriz de covarianza. Así funciona también con menos fechas que activos, con activos constantes o con columnas idénticas, casos en que la factorización de Cholesky falla. Además, los datos se reescalan antes de resolver, para que la precisión del solver no dependa de la magnitud de los retornos.

### Limitaciones

- **Las medias históricas tienen mucho ruido.** Maximizar el retorno tiende a llevar a `max_weight` los activos con mayor media estimada, y esa selección puede cambiar si cambia el período.
- **Con un tope de riesgo holgado, la covarianza no cambia la respuesta.** Con los parámetros del ejemplo (`risk_level=1.0`), el tope no está activo y la cartera llena hasta 15 % los activos de mayor media. Con un tope más bajo, como `0.15`, la covarianza sí determina la cartera.
- **Los retornos se usan tal como llegan.** Si no incluyen dividendos, los activos de renta fija aparecen con un retorno menor al real.
- **No es una validación del modelo financiero.** Las pruebas comprueban que el servicio resuelve bien el problema planteado, no que la cartera habría tenido buen rendimiento.

## Cómo se validó

```bash
uv run pytest
```

| Prueba | Qué comprueba |
|---|---|
| [`test_optimizer_examples.py`](tests/test_optimizer_examples.py) | Casos resueltos a mano (domina el peso máximo, domina el riesgo, presupuesto imposible, el borde del riesgo mínimo) y casos límite: activo constante, columnas idénticas, más activos que fechas, un solo activo, retornos en cero, magnitudes diminutas. |
| [`test_optimizer_properties.py`](tests/test_optimizer_properties.py) | Con datos generados por Hypothesis: la cartera siempre es válida, cada rechazo está justificado, el orden de las columnas y la escala no cambian los pesos, y relajar un tope nunca baja el retorno. |
| [`test_optimizer_grid.py`](tests/test_optimizer_grid.py) | Con 2 y 3 activos, ninguna combinación de una malla al 1 % que cumpla el tope supera al optimizador. |
| [`test_returns_csv.py`](tests/test_returns_csv.py) | Reglas de lectura del CSV. |
| [`test_api.py`](tests/test_api.py) | El contrato HTTP, incluido el curl del enunciado. |

Tiempos de respuesta medidos contra el servicio desplegado (1 vCPU y 512 MiB en Cloud Run), incluida la red:

| Caso | Tiempo |
|---|---|
| Archivo de ejemplo (12 activos, 500 fechas), con el curl de arriba | ~0,7 s |
| 150 activos y ~1.850 fechas, sin tope de riesgo activo | ~5,4 s |
| 250 activos y ~1.100 fechas, sin tope de riesgo activo | ~8,7 s |
| 150 activos y ~1.850 fechas, con el tope de riesgo activo | ~20 s |
| 250 activos y ~1.100 fechas, con el tope de riesgo activo (peor caso permitido) | ~26 s |

Los cuatro casos grandes son archivos sintéticos de casi 2 MiB, el máximo permitido. El tiempo crece sobre todo con el número de activos y con que el tope de riesgo esté activo, porque agrega una etapa (el riesgo mínimo) y la restricción de volatilidad hace más pesada cada resolución. El servicio acepta solicitudes de hasta 120 s.

## Correr localmente

```bash
uv sync
uv run uvicorn portfolio_api.main:app --port 8080
```

Con Docker:

```bash
docker build -t portfolio-api .
docker run --rm -p 8080:8080 portfolio-api
```
