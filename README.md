# rag-eval

Herramienta de línea de comandos para evaluar sistemas RAG (preguntas sobre documentos con un LLM):
- métricas de recuperación: ¿encontró el fragmento correcto?;
- métricas de generación con un juez LLM **calibrado con etiquetas humanas**: ¿la respuesta es correcta, está respaldada por los fragmentos y se abstiene cuando debe?;
- comparación entre ejecuciones con intervalos de confianza, para saber si un cambio mejora de verdad o es ruido.

La especificación está en [docs/SPEC.md](docs/SPEC.md) y el registro de cada paso, con los errores y las decisiones, en [docs/bitacora.md](docs/bitacora.md).

## Resultados: evaluación de chatbot-rag

Se evaluó [chatbot-rag](https://github.com/JoseAndresLopezMu/chatbot-rag) en producción, con búsqueda híbrida y 5 fragmentos por pregunta, sobre un pliego técnico de la Fundación Madri+d (expediente S_2026_003) y tres documentos de oferta. El dataset tiene 30 preguntas: 27 con respuesta en los documentos y 3 sin ella. Cada respuesta de referencia lleva su cita literal, y la CI comprueba que las 32 citas aparecen tal cual en los documentos.

| Métrica | Qué mide | Resultado (IC 95 %) | n |
|---|---|---|---|
| hit@5 | La evidencia está entre los 5 fragmentos recuperados | 0,78 (0,59 a 0,89) | 27 |
| MRR@5 | Lo arriba que aparece la evidencia | 0,67 (0,51 a 0,83) | 27 |
| Corrección | La respuesta contiene lo esencial de la referencia | 0,74 (0,55 a 0,87) | 27 |
| Fidelidad | Todo lo que afirma está en los fragmentos | 0,96 (0,79 a 0,99) | 23 |
| Abstención | Dice "no lo sé" cuando la respuesta no está en los documentos | 3 de 3 | 3 |

Los intervalos son de Wilson para las métricas de sí o no y bootstrap para el resto. Con 27 preguntas son anchos, y la herramienta los muestra siempre para no sacar conclusiones de diferencias pequeñas.

### ¿Se puede fiar del juez?

Las notas de corrección del juez (`openai/gpt-oss-120b`, prompt v3) se compararon con 20 etiquetas humanas, puestas sin ver antes las notas del juez y elegidas al azar (`rag-eval calibrate`):

| | Exactitud (IC 95 %) | Kappa de Cohen | Desacuerdos |
|---|---|---|---|
| Corrección | 0,90 (0,70 a 0,97) | 0,76 | 2 de 20 |

- Los dos desacuerdos son respuestas **incompletas** que la persona dio por buenas y el juez suspendió. El juez es más estricto, nunca más generoso, así que la corrección medida es, como mucho, algo pesimista.
- En todas las respuestas equivocadas o sin información, el juez y la persona coinciden.
- La fidelidad no se calibró con etiquetas humanas (ver Limitaciones).

### Dónde falla el chatbot

| Caso | Preguntas |
|---|---|
| Encuentra la evidencia y responde bien | 20 |
| Encuentra la evidencia, pero la respuesta queda incompleta | 1 |
| **No encuentra la evidencia** y dice que no tiene la información | 4 |
| **No encuentra la evidencia** y responde con lo que tiene: incompleta o equivocada | 2 |

- **Seis de los siete fallos son de búsqueda, no de redacción.** Cuando la evidencia llega al generador, acierta 20 de 21.
- La mejora con más impacto sería la recuperación: más fragmentos, otro troceado o reordenar los resultados. La forma de comprobarlo es `rag-eval compare` antes y después.
- **Fiel pero incorrecta.** Ante "¿qué oferta es la más barata?", el chatbot contesta una oferta que no es la más barata. La respuesta es **fiel** (es lo que dicen los fragmentos que recibió) pero **incorrecta**, porque la búsqueda no trajo la oferta más barata. Sin las dos métricas, este fallo pasaría por un acierto o por una alucinación, y no es ninguna de las dos cosas.
- La única respuesta no fiel corrige en silencio una errata del pliego: el pliego dice "tiempo máximo de respuesta" donde quiere decir resolución. Se mantiene en el dataset como caso real de documento con erratas.

## Uso

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/). El juez usa la API de Groq: pon `GROQ_API_KEY` en un fichero `.env`, que no se versiona.

```bash
uv sync
uv run rag-eval check-quotes --dataset data/dataset.jsonl --sources-dir data/sources   # citas literales
uv run rag-eval collect  --dataset data/dataset.jsonl --url https://<chatbot>/api --out runs/run.jsonl
uv run rag-eval evaluate --dataset data/dataset.jsonl --run runs/run.jsonl --out reports/run.json --judge
uv run rag-eval compare  reports/antes.json reports/despues.json                   # diferencia pareada con IC
uv run rag-eval calibrate --labels data/labels.jsonl --report reports/run.json     # acuerdo juez-humano
```

- Las respuestas del juez se guardan en una caché en disco: repetir una evaluación no vuelve a llamar a la API.
- Sin juez, el informe es idéntico byte a byte. Con juez desde la caché, solo cambia el commit de git.
- Para evaluar otro sistema RAG basta con un adaptador que produzca el mismo formato de ejecución (SPEC, sección 7).

## Cómo lo construí

**Especificación antes que código.** Primero escribí la [especificación](docs/SPEC.md): métricas, formatos, cómo se decide que un fragmento contiene la evidencia, cómo se calibra el juez, y qué queda fuera. Cada desviación se discute y queda como decisión en la sección 12.

**Probar las reglas contra el documento real.** La primera regla para decidir si un fragmento contiene la cita contaba palabras sueltas. Con el pliego real troceado en 50 fragmentos daba hasta 33 falsos positivos por cita, porque comparten palabras frecuentes. Exigir un tramo seguido los bajó a 0 o 1. Probar la especificación antes de programarla evitó una métrica inflada.

**Medir la herramienta que mide.** Antes de la evaluación final hice una auditoría por capas:
- cobertura de tests del 99 %;
- unos 10.000 casos de pruebas de propiedades (métricas entre 0 y 1, aumentar k no empeora, comparación antisimétrica);
- recálculo independiente de las métricas con otro algoritmo: coincidencia exacta;
- 60 llamadas repetidas al juez para medir su consistencia.

Una simulación mostró que los intervalos bootstrap de las métricas de sí o no fallaban cerca del 100 %: cubrían el valor real el 78 % de las veces en lugar del 95 %. Se cambiaron por intervalos de Wilson (93,5 %).

**No culpar al LLM sin comprobarlo.** Una respuesta parecía un error del juez: marcaba como no respaldado un dato que estaba literal en el texto. En realidad, rag-eval no le pasaba al juez el nombre del archivo de cada fragmento, y sin él no podía saber a qué empresa se refería. Ahora el juez recibe la misma información que el generador.

**Errores reproducidos antes de corregirlos.** Cada error de código se reprodujo primero con un test. Por ejemplo, una clave de API copiada con un carácter no ASCII rompía la herramienta con un traceback ilegible; ahora se valida al crear el juez y el mensaje nunca muestra la clave.

**Ingeniería.** Python 3.12 con uv, pydantic, typer y httpx, sin SDKs de LLM ni numpy. Tipado estricto con mypy, ruff y 197 tests sin red: el juez se sustituye por uno falso y las APIs, por transportes simulados. Todo en CI.

## Limitaciones

- **30 preguntas sobre un solo conjunto de documentos.** Los intervalos son anchos, y los resultados no se pueden extrapolar a otros dominios sin un dataset propio.
- **La fidelidad no está calibrada con etiquetas humanas**, solo la corrección. Etiquetar la fidelidad exige leer los cinco fragmentos de cada respuesta.
- **Las respuestas de referencia no se revisaron una a una por una persona**: se aplicaron las recomendaciones de una hoja de revisión (bitácora, 30/11). Sí se comprobó que todas las citas son literales.
- El juez depende de un modelo de un proveedor externo. Si el modelo cambia, hay que repetir la calibración. El informe guarda el modelo y la versión del prompt para detectarlo.
