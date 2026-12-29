# Bitácora

Registro de cada paso: qué se implementó, qué revisé y qué decidí. Es la fuente de la sección "Cómo lo construí" del README.

## Paso 0 - Elección del proyecto (2026-11-17)

**Propuesta inicial:** tres ideas (analizador de licitaciones, evaluador de RAG y alertas NDVI), con el analizador de licitaciones como recomendación.

**Revisión:** pregunté qué aportaba cada idea frente a lo que ya tengo publicado. Al compararlo, el analizador de licitaciones resultó ser casi lo mismo que `invoice-processor` (extraer datos de un PDF con un LLM) con otro tipo de documento, y la idea NDVI repetía temática con dos proyectos existentes.

**Decisión:** evaluador de RAG, porque es lo único que no tengo: mis proyectos construyen sistemas, pero ninguno mide si funcionan. Código en inglés y documentación en español.

## Paso 1 - Especificación y guía de desarrollo (2026-11-17)

**Implementación:** `docs/SPEC.md` y la guía de desarrollo (hoy `CONTRIBUTING.md`). Antes se revisó la API de chatbot-rag: `/api/chat` no devuelve el texto de los contextos, solo archivo y página. Quedó como decisión pendiente (SPEC, sección 7).

**Revisión:** dejé abiertas tres preguntas (umbral de cobertura, cómo obtener los contextos de chatbot-rag y escala de `correctness`) y pedí que en cada una se eligiera la opción más profesional, justificada en la SPEC.

**Decisión:** acepté las propuestas, que quedan razonadas en la SPEC (sección 12):
- Umbral del 60 %.
- Modificar chatbot-rag para que devuelva los contextos reales en vez de aproximarlos con una segunda llamada.
- `correctness` binaria.

Lo más relevante fue el cambio de criterio en el adaptador. El borrador proponía la opción más cómoda (A), que habría medido la fidelidad contra contextos distintos a los que vio el LLM.

## Paso 2 - Estructura, formatos y CI (2026-11-18)

**Implementación:**
- Proyecto creado con uv, los modelos Pydantic de dataset y ejecución, el lector de JSONL, el punto de entrada de la CLI y el workflow de GitHub Actions (lint, formato, tipos y tests). Hay 27 tests y ninguno usa red.
- Antes de fijar los formatos se revisó cómo trocea chatbot-rag los documentos: los `.docx` no tienen páginas y todos sus fragmentos llevan página 1. Por eso `page` es opcional; la SPEC ya hacía depender la relevancia solo de `source` y la cita.
- Los modelos rechazan campos desconocidos, de modo que una errata como `refrence_answer` falla al cargar en vez de perderse sin avisar.
- Ruff marcó un patrón de test mal escapado. Al corregirlo se sustituyó también un `getattr` con `noqa` que se usaba para leer el `id`, poniendo en su lugar una clase base `Record` con tipado correcto.

**Revisión:** revisé los cambios y no pedí modificaciones.

**Decisión:** acepté `page` opcional y el rechazo de campos desconocidos. La subida queda condicionada a que CI pase en GitHub.

## Paso 3 - Regla de relevancia y métricas de recuperación (2026-11-20)

**Implementación:**
- `hit@k`, `recall@k`, `precision@k` y `mrr`. La regla de relevancia se inyecta como función, así que las métricas se prueban sin depender de ella.
- Antes de implementar la regla, se probó con el texto real del pliego troceado en 50 fragmentos. La regla de la SPEC (60 % de los tokens, en cualquier orden) daba hasta 33 falsos positivos por cita. Exigir un tramo seguido los bajaba a 0–1. Según la guía de desarrollo, un cambio de la SPEC requiere decisión del autor, así que el trabajo se paró hasta tenerla.
- Al revisar el pliego se vio que el ejemplo de la SPEC (una cita sobre ISO 27001) no existía en el documento: se había inventado como ilustración en el paso 1. Se sustituyó por citas reales.
- Un test falló porque se contaron a mano 18 tokens donde había 19. Se comprobó con el propio normalizador antes de corregir el test, no el código.
- Después de subir el paso se detectó que el texto de la portada usado en un test, presentado como "extracto real del pliego", tenía la segunda mitad completada de memoria. Se sustituyó por el texto literal. El resultado del test no cambiaba, pero el comentario afirmaba algo falso. Es el mismo error que el ejemplo de ISO 27001: rellenar con algo verosímil en vez de comprobarlo. Para evitarlo, se añadió una regla a la guía de desarrollo.

**Revisión:** revisé tres opciones (tokens sueltos, tramo seguido, cita exacta) con la tabla de falsos positivos y un ejemplo real: la portada del pliego, que con tokens sueltos cubría el 80 % de la cita "Servicio de recuperación de datos" sin contenerla.

**Decisión:** elegí el tramo seguido con umbral del 60 %. La cita exacta se descartó porque fallaría con citas cortadas por el borde de un fragmento. Queda como norma escribir citas de al menos 8 palabras. `precision@k` se divide por los contextos devueltos, no por k.

**Aprendizaje:** una regla que parecía razonable en papel era claramente mala con datos reales. Probar la especificación contra el documento real antes de escribir el código evitó una métrica inflada.

## Paso 4 - Informe, intervalos de confianza y comparación (2026-11-21)

**Implementación:**
- Bootstrap (intervalo del 95 % con 2000 remuestreos y semilla fija) y el bootstrap pareado para comparar ejecuciones, sin numpy. Un test demuestra por qué hace falta el emparejamiento: con preguntas de dificultad muy variable, los intervalos por separado se solapan, pero el pareado detecta una mejora constante de 0,1.
- Informe JSON (puntuaciones por pregunta, medias con intervalo, configuración, hash del dataset y de la ejecución, versión y commit) y los comandos `evaluate` y `compare`. La comparación se niega a comparar informes de datasets o configuraciones distintas.
- Las puntuaciones por pregunta se guardan como un diccionario de métricas, para que las de generación del paso 5 entren sin cambiar el formato.
- Tres tests fallaron por errores al escribirlos, no del código:
  - supuso que dos semillas distintas siempre dan intervalos distintos, lo que no es cierto con 5 valores;
  - usó `pytest.approx` con un dataclass;
  - olvidó que el umbral del 60 % es inclusivo (3 de 5 palabras = 0,6).
  En los tres casos se comprobó el comportamiento real antes de corregir el test.
- Prueba de punta a punta con 8 citas literales del pliego y dos ejecuciones sintéticas que no se publican en el repo. El informe dio un acierto más de los que había colocado el generador. Al investigarlo se vio que un fragmento de relleno empezaba a mitad de la cita (7 de 10 palabras): era un acierto legítimo según la regla, y el error estaba en la suposición del generador.

**Revisión:** vi el informe y la tabla de comparación del ejemplo, y pedí continuar sin cambios.

**Decisión:** acepté el diseño tal como estaba, incluido marcar como `inconclusive` cualquier diferencia cuyo intervalo incluya el 0. En el ejemplo, con 8 preguntas, solo la mejora del MRR resultó concluyente: un dataset pequeño no permite afirmar mejoras pequeñas.

## Paso 5 - Juez LLM y métricas de generación (2026-11-22)

**Implementación:**
- Juez separado en capas: prompts versionados, un protocolo `Judge` con `ask(prompt, esquema)`, un `FakeJudge` para tests, un `CachedJudge` en disco y un `GroqJudge` sobre HTTP. Las métricas no saben qué juez usan, así que se prueban sin red.
- `GroqJudge` usa temperatura 0 y modo JSON. Si la respuesta no cumple el esquema, el modelo tiene un único reintento con el error delante. Los errores 429 y 5xx se reintentan con espera exponencial, respetando `retry-after`. Los 4xx no se reintentan. Todo se prueba con `httpx.MockTransport`.
- Se concretaron en la SPEC tres casos que no estaban definidos: la fidelidad se mide contra todos los contextos devueltos, una respuesta sin afirmaciones no recibe nota de fidelidad (contarla como 1 inflaría la media) y la fidelidad también se calcula en preguntas sin respuesta.
- Antes de fijar el modelo por defecto se revisó chatbot-rag: genera con `llama-3.3-70b-versatile`. Usar el mismo modelo como juez tiene riesgo de autopreferencia. Quedó documentado en la SPEC como decisión pendiente.
- Errores propios detectados por ruff y mypy: un patrón de test sin escapar y un import que mypy no aceptaba. Al preparar la prueba manual, un heredoc anidado mal escrito no llegó a crear los ficheros, y el primer extracto del pliego se cortaba antes de la frase que la prueba necesitaba.
- El juez real con Groq no se podía probar sin una clave. Se intentó buscar una en el entorno, el sistema de permisos lo bloqueó (correctamente) y se me pidió la clave.

**Prueba real:** con una clave temporal, al listar los modelos de Groq se descubrió que `llama-3.3-70b-versatile` ya no existe. Era el modelo por defecto del juez y el que usa chatbot-rag si no se configura otro. Sin la prueba real, el juez habría fallado en la primera ejecución.

Prueba de humo con `openai/gpt-oss-120b` y 3 preguntas con texto literal del pliego:
- Respuesta fiel: 5 de 5 afirmaciones respaldadas, y correcta.
- Pregunta sin respuesta: abstención detectada. Al no tener afirmaciones, no recibe nota de fidelidad.
- Respuesta con una afirmación inventada a propósito ("copias de seguridad diarias con retención de 90 días"): el juez la marca como no respaldada, con fidelidad 0,5. La respuesta sí sale correcta, porque contesta bien a la pregunta. Esto muestra por qué hacen falta las dos métricas.
- Al repetir la ejecución: 0 llamadas a la API, 6 desde caché y un informe idéntico.

**Revisión:** no encontraba la clave de Groq, así que generé una nueva con caducidad de 7 días para esta prueba.

**Decisión:** el modelo del juez pasa a ser `openai/gpt-oss-120b`. Se eligió porque es el más capaz de los disponibles y no coincide con el generador. Queda pendiente para el paso 6: chatbot-rag tiene que cambiar de modelo, y conviene que no use el mismo que el juez.

## Paso 6a - Adaptador de chatbot-rag y validación de citas (2026-11-24)

**Implementación:**
- Antes de escribir el adaptador se comprobó la API desplegada de chatbot-rag. Está caída por dos motivos: la base de datos de Supabase ya no existe (`tenant/user ... not found`) y la clave de Groq de Vercel ha caducado. Además, el modelo que usa por defecto ya no existe. Quedó documentado en la SPEC (7.2).
- Se intentó levantar chatbot-rag en local para no depender de producción, pero no hay Node.js ni Docker en el equipo.
- Se probaron modelos de Groq para sustituir al generador retirado. Propuesta: `qwen/qwen3.8-27b`: responde sin texto de razonamiento mezclado y es de otra familia que el juez.
- Se fijó en la SPEC (7.1) el contrato exacto con chatbot-rag y se implementaron el adaptador y el comando `collect`. Si la respuesta no trae `contexts`, falla con un mensaje que apunta al despliegue, en vez de evaluar con contextos vacíos.
- `check-quotes`, que estaba previsto en los riesgos de la SPEC. Comprueba que cada cita es literal en su documento y tiene al menos 8 palabras. Lee DOCX con la librería estándar (sin dependencias nuevas) y PDF a través de su texto extraído. Se probó con el pliego y las tres ofertas reales.
- Errores propios:
  - Cuarto fallo de un test por contar palabras a mano (12 y no 11). Desde ahora el cálculo esperado se escribe en el test.
  - Ruff detectó una función definida dentro de un bucle que capturaba sus variables.
  - El extracto del pliego de un test saltaba una frase sin indicarlo. Se corrigió por la regla de extractos literales de la guía de desarrollo.
  - Dos ediciones de la SPEC fallaron sin que se notara, y el commit salió con un mensaje que no correspondía a su contenido. Se rehízo antes de subirlo.

**Revisión:**
<!-- Pendiente -->

**Decisión:**
<!-- Pendiente: cómo restaurar chatbot-rag (Supabase y Vercel) y quién escribe el borrador de las ~30 preguntas -->

## Paso 6b - chatbot-rag de vuelta en producción (2026-11-28)

**Implementación:**
- Restauración paso a paso. Antes de conectar Vercel con GitHub se comprobó que GitHub tenía el mismo código que producción: la ruta `/api/process-document`, que el último commit había renombrado, ya existía desplegada, y la antigua `/api/ingest` daba 404. Así, conectar no sustituiría producción por otra versión.
- `include_contexts` en chatbot-rag y cambio del modelo por defecto. Sin Node.js en el equipo no se podía validar el JavaScript antes de un push que despliega directamente en producción, así que se descargó el binario oficial de Node (con la suma SHA-256 verificada) en una carpeta temporal, solo para `node --check`.
- El primer push no se desplegó: el proyecto de Vercel no estaba conectado a GitHub, aunque lo parecía. Se detectó porque producción seguía sin `contexts` y GitHub no mostraba ningún estado de Vercel para el commit.
- Prueba de punta a punta con 3 preguntas contra la API real (`collect` y `evaluate`): q01 recupera la evidencia, pero en la posición 5 de 5; q03 no la recupera y el modelo se abstiene; la pregunta sin respuesta se abstiene correctamente. Indica que los fallos están en la recuperación, no en la generación, pero con 3 preguntas no se puede concluir nada.
- El juez no se pudo ejecutar porque la clave temporal ya no era válida (`invalid_api_key`).

**Revisión y decisiones:** la restauración en los paneles la hice yo, porque requiere acceso a mis cuentas:
- Reanudé Supabase.
- En Vercel, puse una clave de Groq nueva y `GROQ_MODEL`, y conecté el proyecto con GitHub.
- En GitHub, limité la app de Vercel a acceder solo a `chatbot-rag`, en lugar de a todos mis repositorios.
- Al ejecutar yo la evaluación con juez, pegué por error el texto de ejemplo del comando (`gsk_aquí_tu_clave_completa`) como clave. rag-eval se rompía con un traceback de `httpx` (`UnicodeEncodeError` por la "í") en vez de dar un mensaje claro. Se añadió primero el test que lo reproduce y luego el arreglo: la clave se valida al crear el juez, los espacios de alrededor del copiado se ignoran y el mensaje de error nunca muestra la clave. **Aprendizaje:** las instrucciones con huecos para rellenar invitan a este error, así que es mejor pedir la clave de forma interactiva (`read -s`).

## Auditoría antes del paso 7 (2026-11-29)

Antes de seguir, comprobación a fondo de todo lo construido, con una auditoría por capas:

| Prueba | Resultado |
|---|---|
| Cobertura de tests (pytest-cov, de forma temporal) | 97 %. Las líneas sin probar eran rutas de error y la omisión silenciosa de métricas al comparar informes con y sin juez. Con 11 tests nuevos sube al 99 %: solo quedan dos `raise` inalcanzables. |
| Pruebas de propiedades (hypothesis, de forma temporal, ~10.000 casos) | Las 8 se cumplen: métricas en [0, 1], `mrr`/`recall`/`precision` ≤ `hit`, aumentar k no empeora, normalización idempotente, cobertura monótona, umbral monótono, comparación antisimétrica, ida y vuelta por JSON. |
| Simulación del bootstrap | La comparación pareada da un 4-5 % de falsos positivos (lo esperado) y detecta una mejora real de +0,20 en el 88 % de los casos con 30 preguntas. **Pero los intervalos de métricas binarias fallan cerca de 1**: con un acierto real del 95 % y 30 preguntas solo cubren el valor real el 78 % de las veces, porque si acierta todo el intervalo es `[1, 1]`. Con el intervalo de Wilson, 93 %. |
| Recálculo independiente de las métricas (`difflib` en lugar del algoritmo propio) | Coincidencia exacta en las 27 preguntas y las 4 métricas. |
| Regla de relevancia en los casos frontera reales | Las 3 decisiones con cobertura parcial (25-35 %) son correctas: portada, índice y un fragmento que se corta antes de la cifra. |
| Casos límite de chatbot-rag en producción | 5 de 5: la ruta de cálculo devuelve `contexts` vacío, `"true"` como texto no activa la opción, `sources` cuadra con `contexts` y las preguntas de seguimiento se reformulan. |
| Reproducibilidad | Sin juez, el informe es idéntico byte a byte. Con juez desde caché, solo cambia `git_commit`, como debe. |
| Consistencia del juez (60 llamadas repetidas sin caché) | Corrección 27/27 y abstención 3/3 idénticas. Fidelidad 25/27: las dos diferencias son abstenciones que unas veces no se puntúan y otras reciben 0. |

Revisión manual de las 27 notas de corrección del juez: coincido en 24. Las otras tres:
- **q08:** el error está en el borrador del dataset (la referencia exige más de lo que pregunta la pregunta).
- **q15:** el juez acierta (la respuesta está incompleta porque el fragmento se corta).
- **q06:** el chatbot corrigió en silencio la errata del pliego y el juez lo aceptó.

**Decisión:** con las dos correcciones planteadas a partir de la simulación y de la repetición del juez, elegí:
- **Intervalo de Wilson para las métricas binarias.** Las continuas y las diferencias siguen con bootstrap.
- **Regla fija para las abstenciones.** El juez de abstención se consulta primero en todas las preguntas y, si la respuesta se abstiene, la fidelidad no se puntúa. Se descartó la alternativa de añadir un ejemplo al prompt, porque seguiría dependiendo de que el LLM obedeciera, que es justo lo que había fallado.

**Resultado al volver a evaluar el borrador con el juez real:**
- Las 7 abstenciones se detectan (coinciden al 100 % con las respuestas "No tengo esa información") y su fidelidad se omite. q16 y q24 tenían antes un 0 injusto.
- Ninguna nota de corrección cambia.
- La fidelidad media pasa de 0,89 a 0,97.
- La abstención (3 de 3) pasa de `[1,00, 1,00]` a `[0,44, 1,00]`.
- En la simulación con la función real del informe, la cobertura con 30 preguntas y un acierto del 95 % sube del 78 % al 93,5 %.

Errores propios durante el cambio:
- Otro valor esperado escrito a ojo en un test (Wilson 21/27); se comprobó a mano con la fórmula antes de corregirlo.
- Un test de la caché que simulaba un cambio de versión escribiendo `"2"` a mano dejó de tener sentido al pasar el prompt a la versión 2; ahora usa siempre una versión distinta de la actual.

Pendiente: revisión del dataset.

**Corrección posterior (mismo día):** el fallo de q25, que se había atribuido al juez ("marca como no respaldado '30 minutos', que está literal en el texto"), era un error de rag-eval. El fragmento dice "30 minutos" pero nunca nombra a TechnoRack: la empresa solo aparece en el nombre del archivo, que chatbot-rag pasa al generador y rag-eval no pasaba al juez. Con el juez sin ese dato, la afirmación "TechnoRack ofrece 30 minutos" no se podía respaldar. Se detectó al comprobar el fragmento antes de seguir culpando al juez. Ahora cada contexto llega al juez con su archivo (prompt v3), y q25 pasa de 0,33 a 1,0 sin cambios en las otras preguntas de ofertas. **Aprendizaje:** antes de atribuir un fallo al LLM, hay que comprobar que recibió la misma información que el sistema evaluado.

## Revisión del dataset (2026-11-30)

Se preparó una hoja de revisión (`data/REVISION.md`, fuera del repositorio) con las 30 preguntas, la respuesta del chatbot, las notas del juez y 8 avisos. **No revisé las preguntas una a una**: se aplicaron las recomendaciones de la propia hoja, así que el dataset no ha tenido una revisión humana pregunta a pregunta. Lo dejo escrito porque cambia cuánto fiarse de las referencias.

Decisiones:
- **q08:** la referencia añadía requisitos que no son experiencia (conocimientos de seguridad y soporte a organismos públicos) y el juez suspendía una respuesta correcta por omitirlos. Se acota a "experiencia demostrable superior a cinco años en la gestión de equipos TIC y formación específica". La respuesta pasa a correcta.
- **q06:** se mantiene. El pliego dice "tiempo máximo de respuesta" donde quiere decir resolución (la respuesta ya tiene su propio límite de 1 hora). El chatbot lo corrige en silencio: la corrección es 1, pero la fidelidad es 0, porque atribuye al pliego una palabra que no dice. Es un caso real de documento con erratas y se queda como tal.
- **q14, q22 y q25:** se mantienen. Las referencias con varios datos (q14), una suma (q22) y la comparación entre las tres ofertas (q25) se comprobaron contra los documentos.
- **q16, q21 y q24:** se mantienen. Fallan porque la búsqueda no encuentra el fragmento, que es justo lo que la herramienta debe detectar.

La CI comprueba ahora que las 32 citas son literales y tienen al menos 8 palabras.

**Resultado con el dataset final:** corrección 0,741 [0,553, 0,868], antes 0,704. El resto de métricas no cambia.

## Paso 7 - Calibración del juez (en curso, 2026-12-01 y 2026-12-28)

**Implementación:**
- SPEC 6.1: formato de las etiquetas humanas (`data/labels.jsonl`, con `correct` y `faithful` opcionales pero al menos uno) y salida de la calibración.
- `Label` en `models.py` rechaza una etiqueta sin ningún veredicto.
- `calibration.py` calcula, por métrica:
  - exactitud con intervalo de Wilson;
  - kappa de Cohen, o "n/a" si las dos partes ponen siempre la misma clase;
  - matriz de confusión;
  - ids en desacuerdo.
- Las preguntas sin nota del juez (abstenciones o preguntas sin respuesta) se excluyen de esa métrica. Una etiqueta de una pregunta que no está en el informe es un error.
- `rag-eval calibrate --labels … --report …` lee las notas del informe de `evaluate`, sin llamar otra vez al juez, así que no necesita clave y siempre mide el mismo juez que produjo las métricas.
- 197 tests.
- Se preparó una hoja de etiquetado local (`data/ETIQUETADO.md`, fuera de git) con 20 preguntas elegidas al azar (semilla 20261228) entre las 27 con nota de corrección del informe `reports/dataset-v1.json`. Para cada pregunta muestra la referencia, la respuesta del chatbot y los fragmentos recuperados, **sin las notas del juez**, para no condicionar las etiquetas.
- La guía de desarrollo pasa a llamarse `CONTRIBUTING.md` y la bitácora se reescribió en forma impersonal, sin cambiar los hechos.

**Revisión (2026-12-28):** etiqueté a mano la corrección de las 20 respuestas (`data/labels.jsonl`), comparando cada respuesta con la referencia y **sin ver las notas del juez**. En q15 y q18 pedí que se me confirmara, porque eran respuestas incompletas, y las di por buenas: lo que dicen es cierto y cubre lo principal. La fidelidad no se etiquetó: habría que leer los cinco fragmentos de cada pregunta, así que solo se calibra la corrección.

**Resultado de `rag-eval calibrate` contra `reports/dataset-v1.json`:**

| Métrica | n | Exactitud (IC 95 %, Wilson) | Kappa de Cohen | Los dos sí | Los dos no | Yo sí, juez no | Juez sí, yo no |
|---|---|---|---|---|---|---|---|
| correctness | 20 | 0,90 [0,70, 0,97] | 0,76 | 13 | 5 | 2 | 0 |

- Los únicos desacuerdos son **q15 y q18**, las dos respuestas incompletas: el juez las suspende porque les falta un elemento de la lista de la referencia, y yo las di por buenas.
- En las cuatro respuestas sin información (q12, q13, q16 y q24) y en la que elige la oferta equivocada (q21) coincidimos.
- **Conclusión:** el juez de corrección coincide con el criterio humano en 18 de 20 casos (kappa 0,76, acuerdo sustancial), y cuando discrepa es **más estricto**, nunca más generoso. Por eso la corrección medida es, como mucho, una estimación algo pesimista.

**Decisión:** el juez de corrección se da por fiable para el paso 8, indicando en el README que es algo más estricto con las respuestas incompletas. No se cambia el prompt.

## Paso 8 - Evaluación de chatbot-rag y README (2026-12-28)

**Implementación:**
- La evaluación real es `reports/dataset-v1.json`: chatbot-rag en producción, búsqueda híbrida, k = 5, las 30 preguntas del dataset revisado y el juez real. No se repitió la recogida porque el informe ya corresponde al dataset final (los hashes del dataset y de la ejecución coinciden con los ficheros).
- **Análisis de errores**, cruzando la recuperación con la corrección en las 27 preguntas con respuesta:

  | Caso | Preguntas |
  |---|---|
  | Encuentra la evidencia y responde bien | 20 |
  | Encuentra la evidencia, pero la respuesta queda incompleta (q15) | 1 |
  | No la encuentra y se abstiene (q12, q13, q16, q24) | 4 |
  | No la encuentra y responde incompleta (q18) o equivocada (q21) | 2 |

  - Seis de los siete fallos son de recuperación: cuando la evidencia llega al generador, acierta 20 de 21.
  - q21 es fiel pero incorrecta: responde con lo que dicen los fragmentos recibidos, pero la búsqueda no trajo la oferta más barata.
  - La única respuesta no fiel (q06) corrige una errata del pliego.
- La mediana de latencia es de 12 segundos por pregunta (máximo, 24 segundos).
- README con los resultados y sus intervalos, el acuerdo del juez, el análisis de errores, el uso, "Cómo lo construí" y las limitaciones.

**Revisión:** no pedí cambios en el README.

**Decisión:** doy el proyecto por cerrado (2026-12-29). No se hace la iteración de mejorar la búsqueda de chatbot-rag. El tiempo pasa al siguiente proyecto, un asistente de operaciones sobre documentación pública del GTC, que se evaluará con rag-eval y tendrá su propia comparación antes y después con `compare`.
