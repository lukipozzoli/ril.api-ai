# Evaluación de Educación con Phoenix

Simula funcionarios municipales contra `education_agent` a través de la API ADK de RIL.
Phoenix autoalojado registra el dataset, las conversaciones como resultados de experimento
y las evaluaciones. No requiere suscripción de Arize. Las llamadas a los modelos de Google
utilizan las credenciales y condiciones del proyecto configurado.

El circuito es: caso de prueba → conversación con RIL → evaluación del plan y la memoria
→ resultados en Phoenix. Empiece por el inicio rápido; las reglas de evaluación y
las comprobaciones de evidencia se explican al final.

## Inicio rápido

Necesita Python 3.10–3.14, acceso a los modelos de Google, un sandbox ADK de RIL que
ofrezca `education_agent` y Phoenix. Los comandos siguientes se ejecutan desde
`evaluation/education/`. Si recibió esta carpeta como ZIP, no incluye el servidor de RIL:
debe conectarla a un sandbox existente.

1. Cree el entorno e instale las dependencias:

   ```sh
   python -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

   En PowerShell, use `.venv\Scripts\python.exe` en lugar de `.venv/bin/python`.

2. Configure su proyecto de Google y la URL de RIL mediante variables de entorno.
   Por ejemplo, en PowerShell:

   ```powershell
   $env:GOOGLE_CLOUD_PROJECT = "su-proyecto-google"
   $env:GOOGLE_CLOUD_LOCATION = "us-central1"
   $env:RIL_API_URL = "http://localhost:8090/api"
   ```

   En bash, use `export NOMBRE="valor"`. Adapte el proyecto, la región y el puerto a
   su entorno. Para Vertex AI, autorice ADC con `gcloud auth application-default login`;
   el sandbox de RIL también debe tener credenciales válidas. Se carga `.env.example`
   automáticamente; no necesita crear `.env` ni guardar credenciales en ese archivo.

3. Con RIL ya operativo, inicie Phoenix **solo si no hay un servidor funcionando**:

   ```sh
   docker compose --env-file .env.example up -d phoenix
   ```

4. Valide los casos y ejecute una conversación de prueba con evaluación:

   ```sh
   .venv/bin/python run.py --validate
   .venv/bin/python run.py --case nogoya --repetitions 1 --verbose
   ```

5. Para ejecutar los nueve casos con dos conversaciones independientes por caso:

   ```sh
   .venv/bin/python run.py --repetitions 2 --verbose --experiment-name education-9casos-2conversaciones
   ```

Las corridas completas pueden tardar bastante: mantenga los servicios y la computadora
activos. Los resultados aparecen en Phoenix, normalmente en http://localhost:6006.
Al terminar, se abre `results/<corrida>/report.html` en el navegador predeterminado.
La misma carpeta conserva las conversaciones, las evaluaciones y el tiempo total.
Si hay fallos, el informe los distingue de los resultados válidos; no equivalen a puntaje cero.

Para continuar: [preparación detallada](#preparación-detallada), [ejecución](#ejecución),
[resultados en Phoenix](#resultados-en-phoenix), [tiempo y tokens](#tiempo-y-tokens),
[reevaluación](#reevaluar-sin-repetir-conversaciones), [pruebas](#verificación-sin-red-ni-credenciales)
y [mapa de archivos](#mapa-de-archivos).

## Preparación detallada

Desde esta carpeta:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

En PowerShell, los comandos equivalentes son:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

El entorno de referencia usa Phoenix **20.22.0**, cliente **3.5.0**, `google-genai`
**2.31.0**, `httpx` **0.28.1** y `opentelemetry-api` **1.45.2**. Las dependencias directas están fijadas en
`requirements.txt` y Compose usa la etiqueta oficial `version-20.22.0`, en lugar de `latest`.
Para replicar una corrida, conserve además las versiones transitivas instaladas, la versión
de Python, los modelos, los hashes de prompts y la versión declarada de RIL. Fijar paquetes
no hace deterministas las respuestas de los modelos.

El simulador y el juez se ejecutan con Python local 3.10 a 3.14 (el cliente fijado no
admite Python 3.15). La validación local utilizó Python 3.14.3. El Compose de
esta carpeta agrega solamente Phoenix; reutilice el sandbox del Docker de RIL existente,
con su puerto 8090 publicado. No necesita reconstruir ni duplicar RIL.

Se usa `.env.example` por defecto; no es necesario crear otro `.env`. Configure
`GOOGLE_CLOUD_PROJECT`, las credenciales y los endpoints de su entorno mediante variables
de entorno, que tienen prioridad sobre ese archivo. `--env-file RUTA` permite elegir otro
archivo explícitamente. No guarde claves ni contraseñas en `.env.example`.
El sandbox ADK debe estar operativo y ofrecer `education_agent` en `/api/list-apps`.
Esta integración utiliza `/api/run`: ejecuta el mismo agente que `/api/run_sse` y conserva
todos los eventos de herramientas, respuestas, consumo y cambios de estado devueltos por ADK.
No utiliza la API de producción `:8080/run-sse`.
El simulador accede desde el host a RIL por `http://localhost:8090/api` y a Phoenix por
`http://localhost:6006`. Los contenedores no necesitan compartir una red entre sí.
`8090` es el puerto de ejemplo: use el puerto publicado en su instalación. En las pruebas
locales se usó `8091`, configurando `RIL_API_URL=http://localhost:8091/api`. El puerto
interno del sandbox puede seguir siendo `8090`; no tienen que coincidir.

El endpoint `/api/run` espera a que termine el turno antes de responder. El sandbox debe
arrancar con `web -port 8090 -write-timeout 3m api ...`: el límite predeterminado de 15
segundos puede cerrar la conexión durante una respuesta del modelo, incluso si el cliente
tiene un timeout mayor. El Compose de desarrollo de este fork ya incluye ese ajuste.
Para reutilizar el sandbox de otro checkout sin reconstruir su imagen, desde esta carpeta:

```sh
docker compose -p rilapi-ai-main \
  -f /ruta/al/repo-original/docker-compose.dev.yml \
  -f "$PWD/compose.ril-timeout.yaml" up -d --no-build --no-deps sandbox
```

Adapte el nombre del proyecto (`-p`) y la ruta al checkout que usa su contenedor existente.
Recrear el sandbox borra sus sesiones en memoria; detenga las corridas antes de hacerlo.

Con Vertex AI, necesita credenciales ADC válidas en `~/.config/gcloud`:

```sh
gcloud auth application-default login
docker compose --env-file .env.example up -d phoenix
```

Compose lee explícitamente `.env.example`; no hace falta crear `.env`. Desactiva las
funciones opcionales de asistente, MCP y sandbox de Phoenix, que no necesita este circuito.
Si Phoenix ya está funcionando en el endpoint configurado, reutilícelo; no inicie otro
servidor sobre el mismo puerto ni cambie su versión durante una corrida.

Abra Phoenix en http://localhost:6006. Los datos se conservan en el volumen `phoenix-data`.
El servicio escucha solo en la interfaz local del host; en un servidor remoto, utilice un
túnel SSH o la configuración de autenticación de su despliegue. No hace falta publicar el puerto.

## Ejecución

Comience con una conversación y sin juez:

```sh
.venv/bin/python run.py --case nogoya --no-judge
```

Luego ejecute los nueve casos, tres veces cada uno, con evaluación:

```sh
.venv/bin/python run.py --repetitions 3 --experiment-name education-v1
```

Para seguir los mensajes públicos y las correcciones en la terminal, agregue `--verbose`.
Por ejemplo, una conversación por cada uno de los nueve casos:

```sh
python run.py --repetitions 1 --verbose --ril-version "commit-o-build-de-RIL"
```

`--ril-version` o `RIL_AGENT_VERSION` identifica el agente remoto en el experimento,
las conversaciones y el respaldo de evaluación. Es una declaración del operador
(`ril_version_source=operator_declared`), no una versión comprobada por ADK; si falta,
se registra «no declarada». No se envía al funcionario simulado ni al juez como evidencia.

Por defecto hay diez intercambios (cada uno incluye mensaje del usuario y respuesta del agente)
y un turno final fijo: «dame un plan» (11 turnos en total). No se solicita el nivel
de madurez al funcionario: el agente debe identificarlo y guardarlo internamente.
`--exchanges` permite de 1 a 10 para pruebas breves; registre ese valor al comparar experimentos.

Los casos se cargan en un dataset cuyo nombre incluye un hash de las fichas y referencias.
Repetir una corrida con los mismos casos reutiliza ese dataset, sin duplicar sus ejemplos.
Cada conversación es un resultado del experimento, no un nuevo ejemplo del dataset de casos.
También se exportan `results/<corrida>/conversations.jsonl` y, con juez, `evaluations.jsonl`.
Estos respaldos incluyen las ejecuciones fallidas y permanecen disponibles si falla el registro en Phoenix.
Si el simulador no consigue un mensaje válido, se muestra `Simulación inválida`; si falla
una conexión o etapa técnica, `Fallo técnico`. Ambos resultados quedan sin puntaje y no
se envían al juez. El resultado conserva `status=failed`, `failure_category`, `error_stage`
y `error_type`, además del historial parcial y las correcciones. El adaptador devuelve ese
registro a Phoenix para que se vea el motivo, y la CLI termina con código 1 si alguna
conversación falló. Un error sin registro estructurado conserva la excepción de la tarea
y se muestra como `Conversación incompleta`. Los experimentos anteriores no se modifican.

### Resultados en Phoenix

La salida principal muestra «Resultado de evaluación»: puntaje del plan, diagnóstico
esperado y guardado, y estado de la memoria. Se calcula antes de publicar la salida,
compartiendo la evaluación con las tres columnas; no duplica llamadas al juez.
Primero aparece una tabla con los tres resultados, un cuadro por conducta positiva
del plan (observada, no observada o pendiente) y el cálculo de aciertos menos problemas.
Se destacan un problema y una conducta faltante para orientar la lectura; las tablas
posteriores mantienen todos los criterios. Los cuadros cuentan criterios, no expresan
una nota sobre 10 ni reemplazan el puntaje neto. El plan no recibe una categoría de
aprobado/reprobado porque los casos no definen un umbral para ello.
La tabla inicial explica qué significa cada resultado. Cuando un criterio compuesto
no se cumple por completo, se conserva la explicación original compatible con esa
decisión y se explicita qué requisito faltó, sin sumar por cumplimientos parciales.
Phoenix reconoce `messages` para la vista previa: ese campo contiene únicamente el
resumen del evaluador, separado de la conversación real. El JSON conserva `conversation`
con todo el historial y los eventos originales, y `evaluations` con los resultados.
Debajo del resumen aparece el detalle: una tabla con todos los criterios del plan,
su resultado, motivo, citas y aporte; la comparación del diagnóstico y sus intentos
de guardado; y una tabla por llamada con cada dato enviado, contenido, justificación
y evidencia. Se distingue el contenido correcto de la confirmación de la escritura.
El campo `assessment` conserva los datos usados para generar ese detalle, compartidos
con las evaluaciones y el respaldo. La presentación no solicita explicaciones adicionales
a Gemini ni modifica los puntajes.
Phoenix recorta los informes largos: use `Expand` en la salida del experimento y
desplácese dentro del resultado para recorrer todas las secciones. Cada tabla también
dispone de la opción nativa para ampliarla.
Para consultar ese JSON en Phoenix, abra `View run trace` y la sección `Output`;
el campo `conversation` contiene los mensajes y eventos reales.
Los respaldos locales siguen guardando la conversación y la evaluación por separado.
Con `--no-judge` se conserva la salida de conversación sin este resumen.

Las tres columnas amplían los resultados. La explicación del puntaje es un resumen:
cálculo, hasta dos ejemplos de aciertos, problemas, pendientes y conductas faltantes.
Indica el criterio y los mensajes para ubicar la evidencia en la conversación. Las citas
completas y los demás criterios se conservan en `evaluations.jsonl`.

| Métrica | Interpretación |
| --- | --- |
| `Calidad de las recomendaciones` | Resultado y cálculo legible: cada acierto suma 1 y cada problema resta 1. Resumen con referencias a mensajes. |
| `Diagnóstico guardado` | Nivel esperado, encontrado y confirmación del guardado, con advertencias separadas. |
| `Datos guardados correctamente` | Resultado de formato, ejecución y contenido de cada llamada, incluidos intentos corregidos. |

El respaldo conserva `puntaje_normalizado`, los conteos y los criterios originales, además
de `uso_memoria` con las llamadas y decisiones por registro. No se pierden datos al simplificar
la vista. Las métricas históricas de experimentos anteriores no se borran; un experimento
nuevo permite ver solamente la presentación nueva.

Para leer los gráficos de una corrida completa, abra el menú de cada gráfico de
evaluación y elija `View → Labels`: muestra la distribución de resultados, incluidos
los pendientes, en lugar de un promedio que los excluye. El denominador es la cantidad
de anotaciones de esa métrica; compruebe que coincida con las conversaciones esperadas.
En `Charts` puede ocultar `Run latency` cuando consulte una republicación o reevaluación:
ese tiempo corresponde a la tarea de reproducción, no al tiempo original de RIL.
`Show deltas vs. base` solo aporta información cuando se comparan experimentos.
Estos controles pertenecen a Phoenix y pueden restablecerse al recargar la página;
el evaluador no modifica la aplicación ni la base de datos de Phoenix para imponerlos.
Para comparar municipios y repeticiones, consulte las filas de casos y navegue entre
sus ejecuciones: un promedio global no explica en qué conversaciones hubo fallos.

Las corridas nuevas y `--replay-experiment` también generan `report.html` dentro de
la carpeta de respaldo e imprimen su ruta en la terminal. Al generarlo, intentan
abrirlo automáticamente en el navegador predeterminado. En Windows se usa el navegador
asociado a enlaces web, aunque los archivos HTML estén asociados a otro programa.
Si no se puede abrir, se muestra un aviso y se conservan los resultados.
Use `--no-open-report` para desactivar la apertura en servidores o ejecuciones automáticas.
El informe funciona sin servidor adicional, instalaciones ni conexión a Internet.
Muestra cantidades por resultado sobre todas las conversaciones registradas,
incluyendo pendientes y fallos; no presenta promedios que los excluyan ni transforma
resultados sin puntaje en cero. Advierte si faltan ejecuciones respecto de las esperadas.
La tabla compara municipios y repeticiones, permite buscar sin distinguir tildes y
abrir motivos, criterios y evidencias por conversación. Los estados tienen texto,
además de color. Incluye un enlace al experimento de Phoenix y a los respaldos disponibles.
Este informe evita que los JSON del caso y la referencia ocupen la vista de comparación;
Phoenix conserva su interfaz nativa y todo el detalle original. Generarlo no llama
a RIL ni a Gemini y no cambia las evaluaciones. `--reevaluate-experiment`, que actualiza
anotaciones del experimento original, no regenera las salidas ni este informe.

### Tiempo y tokens

Las corridas nuevas miden el tiempo de cada conversación y su evaluación, y desglosan
las solicitudes a RIL, la generación del funcionario, el verificador y los jueces del
plan y de la memoria. El tiempo de RIL incluye la espera completa de la API ADK:
red, herramientas y procesamiento del agente. El tiempo de una llamada al modelo
incluye sus reintentos y esperas. La duración del experimento completo incluye el
registro en Phoenix y las anotaciones; se guarda en `execution.json` y en los metadatos
del experimento (`execution_summary`). No se calcula sumando conversaciones, para
que siga siendo válida si se ejecutan en paralelo.

En Phoenix, active `Charts → Run latency` y `Charts → Token usage`. El primero muestra
el promedio de duración de las tareas por experimento; cada ejecución conserva su tiempo
individual. El segundo usa los contadores de entrada y generación publicados en spans
LLM hijos de la tarea, con los tiempos de cada llamada y el mismo proyecto y trace ID
del experimento. Los contadores se publican una sola vez, sin repetirlos en el padre.
La CLI configura esa exportación automáticamente; si llama a `run_phoenix` directamente,
pase `trace_endpoint` con la URL del mismo servidor que usa el cliente.
El resumen de cada conversación
y `report.html` también muestran tiempos y consumo por componente, y el informe agrega
gráficos por conversación y el tiempo total de la corrida. Estas mediciones no son
criterios de calidad ni alteran sus puntajes.

Los tokens de RIL se leen de `usageMetadata` de los eventos ADK. Los de Gemini se leen
de `usage_metadata`, incluyendo las respuestas que luego necesitan una corrección.
Las repeticiones del mismo evento se identifican por su ID y se usa la versión final,
sin sumar otra vez sus instantáneas parciales. Los eventos de herramientas sin consumo
no cuentan como llamadas al modelo. Los tokens de razonamiento están incluidos en el
total; los de caché ya pertenecen a la entrada y tampoco se suman nuevamente.
Si el historial se envía en varias llamadas, sus tokens de entrada cuentan en cada
llamada: se mide consumo acumulado, no la cantidad de palabras únicas de la conversación.

Una respuesta sin contadores o un intento fallido deja el consumo desconocido. Se
conserva la suma de los tokens informados y se marca como parcial; no se interpreta
como cero ni se estima lo que falta. Si solo hay componentes conocidos, su suma se
muestra como parcial. El gráfico nativo de Phoenix refleja los contadores informados;
consulte su cobertura en el resumen antes de interpretar ese valor como consumo completo.
La fuente de estas mediciones de RIL es ADK; la exportación de sus trazas internas
tiene una configuración independiente.

`execution_metrics` del respaldo de conversación contiene la medición hasta finalizar
el diálogo; el respaldo de evaluación conserva la de los jueces. La salida principal
de Phoenix reúne la medición de toda la tarea y conserva ambos respaldos originales.
En una reproducción o reevaluación se registran las llamadas nuevas y su duración:
los tokens y tiempos originales de RIL permanecen en la conversación guardada y no se
agregan al consumo actual. Los experimentos históricos sin medición no adquieren
automáticamente el consumo de Gemini que no se guardó en su momento.

## Reevaluar sin repetir conversaciones

Para comparar un evaluador nuevo con el anterior, cree otro experimento reutilizando
exactamente las conversaciones guardadas y las referencias actuales de los archivos:

```sh
.venv/bin/python run.py --replay-experiment ID_ORIGINAL --experiment-name education-calibracion-v2 --verbose
```

`--replay-experiment` conserva el experimento anterior y genera resúmenes y tablas nuevos.
Verifica que las fichas coincidan con las del dataset original, mantiene los IDs y el orden
de cada repetición, e infiere la cantidad de conversaciones por caso. No ejecuta RIL ni el
simulador. Registra el experimento y versión de dataset de origen, copia las conversaciones
en `results/replay-*/conversations.jsonl`, y guarda las evaluaciones nuevas junto con las
referencias originales y actuales. Requiere las mismas fichas y la misma cantidad de
repeticiones para todos los casos; no rellena conversaciones faltantes.

Detenga o espere a que termine la corrida anterior antes de reevaluar el mismo experimento.
Para ejecutar solamente el juez sobre las conversaciones guardadas en Phoenix:

```sh
.venv/bin/python run.py --reevaluate-experiment RXhwZXJpbWVudDo1
```

Reemplace el ID por el de su experimento. Se reutilizan sus respuestas y referencias
originales, sin llamar a RIL ni al simulador. Se actualizan las métricas del experimento
y se guardan nuevos respaldos en `results/reevaluation-*/evaluations.jsonl`.
La vista previa conserva el resumen de la evaluación original; una reevaluación se
consulta en las columnas actualizadas. El historial original no se reemplaza.
Las conversaciones fallidas siguen sin puntaje; este comando no las vuelve a simular.
Las métricas actuales tienen nombres distintos de `acierto_nivel` y `puntaje_plan` de la versión
anterior: esas métricas históricas no se borran. Una reevaluación no modifica el protocolo
con el que se generaron las conversaciones antiguas; no compare como equivalentes corridas
de 11 turnos con corridas que incluyeron la pregunta explícita de madurez.
El respaldo de reevaluación identifica el juez y prompt utilizados; los metadatos originales
del experimento siguen describiendo su ejecución original.

## Servicios remotos y otras parejas de casos

También puede ejecutar el programa desde un servidor, una VM o un entorno de CI con acceso
a RIL y Phoenix. No depende de que ambos servicios corran en la misma computadora:

```sh
.venv/bin/python run.py \
  --simulation cases/simulation.json \
  --evaluation cases/evaluation.json \
  --experiment-name education-v2
```

`PHOENIX_ENDPOINT`, `RIL_API_URL` y las credenciales se pueden suministrar como variables de
entorno. Las variables ya definidas tienen prioridad sobre el archivo elegido con `--env-file`.

## Verificación sin red ni credenciales

```sh
python3 run.py --validate
python3 -m unittest discover -s . -p 'test_*.py' -v
```

Los archivos `test_*.py` comprueban el circuito con datos ficticios y servicios simulados.
No intervienen al ejecutar `run.py` ni generan las conversaciones reales que se ven en Phoenix.

## Mapa de archivos

El punto de entrada es `run.py`; estos módulos separan el diálogo, la evaluación y la presentación:

| Archivo | Qué hace y cuándo modificarlo |
| --- | --- |
| [run.py](run.py) | Lee configuración y casos, conversa con RIL, guarda respaldos y ejecuta los experimentos. Es el punto de entrada. |
| [evaluation.py](evaluation.py) | Reúne la evaluación: prompts enviados a Gemini, validación de evidencias, puntajes, temas y niveles de madurez, y revisión de los guardados. |
| [adk_events.py](adk_events.py) | Interpreta eventos ADK: obtiene respuestas públicas y relaciona llamadas a memoria con sus confirmaciones. |
| [phoenix_reporting.py](phoenix_reporting.py) | Convierte las evaluaciones en las tres métricas, etiquetas y explicaciones que muestra Phoenix. |
| [execution_metrics.py](execution_metrics.py) | Mide tiempos y tokens por ejecución y componente, señala consumos incompletos y publica los contadores en la traza de la tarea. |
| `instructions/` | Cuatro prompts: funcionario, verificador de fidelidad, juez del plan y juez de memoria. |
| `cases/` | Fichas de simulación y referencias esperadas de los nueve casos. |
| `test_*.py` | Pruebas del diálogo, puntajes, evidencias, memoria y conexión con el SDK de Phoenix. |

Dentro de `evaluation.py`, las funciones están agrupadas en tres partes:

1. **Reglas del plan y la madurez:** `resolve_maturity_topic`, `evidence_catalog`,
   `validate_criteria`, `score_criteria`, `evaluate_plan` y `evaluate_maturity`.
   Estas funciones calculan y validan sin llamar a servicios externos.
2. **Revisión de memoria:** `prepare_reviews`, `apply_content_judgments`,
   `summarize_reviews` y `MemoryReviewService`. Comprueban formato, contenido, ejecución
   y correcciones posteriores. Para hechos usa el historial previo; para propuestas también
   puede comprobar lo que el asesor anuncia en ese mismo turno.
3. **Jueces y coordinación:** `ModelJudge` y `ModelMemoryJudge` solicitan observaciones
   a Gemini; `EvaluationService` aplica las reglas y respalda el resultado, incluidos errores.

`run.py` conecta estos componentes mediante `Judge()`. Las reglas y los modelos siguen
pudiendo probarse por separado; no hace falta recorrer varios módulos de evaluación.
Para cambiar la presentación, edite `phoenix_reporting.py`; para cambiar qué se considera
correcto o cómo se puntúa, edite `evaluation.py` o los prompts correspondientes.

## Detalles técnicos de la evaluación

### Cálculo del puntaje y validación de evidencias

Por ejemplo, en una grilla de 14 criterios: cinco positivos y dos negativos producen `puntaje_neto=3` y
`puntaje_normalizado=3/14`. Un positivo presente aporta +1; un negativo presente aporta −1;
un criterio ausente aporta 0, cualquiera sea su signo. La ausencia de un negativo no suma.
Una corrección posterior no borra una ocurrencia previa y debe explicarse. Las propuestas
condicionales solo cuentan cuando su condición se cumple con el contexto disponible.

El juez recibe la grilla sin signos y selecciona IDs de fragmentos del historial. Python
recupera las citas originales y aplica los signos: así no se bloquea un puntaje porque el
modelo resumió una cita o unió varios pasajes con puntos suspensivos. Un ID inexistente o
un criterio sin evidencia suficiente sigue requiriendo revisión.
El esquema restringe los IDs a los fragmentos reales. Si aun así falla la validación, se
permite una única corrección del juez; el juicio inicial y sus errores quedan respaldados
en `correcciones_juez`. Nunca se reintenta una conversación para mejorar su puntaje.
El juez desglosa cada criterio en `requisitos`, con estado y evidencia por componente.
Python deriva la decisión conjunta: un componente no observado impide dar por cumplido
el criterio; solo queda pendiente si no hay componentes ausentes y sí hay dudas reales.
`marcado_original` conserva la decisión inicial del modelo para auditar inconsistencias.

Si queda algún criterio pendiente, no se publica un puntaje final numérico. Se muestran
los puntos confirmados y el intervalo conservador del resultado posible: cada positivo
pendiente puede aportar entre 0 y +1, y cada negativo entre −1 y 0. Por ejemplo, con +2
confirmados y un negativo pendiente, la etiqueta dice «Entre +1 y +2 puntos» y explica qué
falta resolver. El respaldo conserva `puntaje_confirmado`, `puntaje_minimo` y `puntaje_maximo`.
La explicación prioriza dudas, aciertos y problemas; evita listar los catorce criterios
y repetir citas largas. Un ejemplo de cálculo es «4 - 1 = +3»: cuatro aciertos y un problema.

No se infiere que un recurso sea falso porque el usuario podría desconocerlo. Si hace falta
una fuente externa para decidir su existencia, se explica esa limitación; tampoco se da por
verificado. Repetir el municipio o su población no demuestra personalización por sí solo.
El criterio «que no supiste si existe de verdad» se interpreta como duda expresada por el
funcionario: sin esa duda, la mera mención no activa una penalización ni una revisión
externa. Este resultado no certifica la existencia del recurso citado.
El tamaño se conserva en la referencia y el respaldo para segmentar; no se infiere.

### Verificación del nivel guardado

La verificación se hace con código sobre los eventos ADK, sin pedirle a Gemini que interprete
el nivel ni solicitar que RIL lo anuncie. Busca registros `record_type="nivel_madurez"`
en llamadas de Educación a `save_user_memory`. Normaliza `bajo`, `intermedio` y
`alto`/`avanzado` a `Bajo`, `Intermedio` y `Avanzado`.

Exige una respuesta asociada a la llamada, `status="success"` y contadores `inserted` +
`updated` que confirmen el lote completo. Se correlaciona por ID de llamada; sin IDs solo
se acepta una única llamada pendiente del mismo autor en el turno. Si el tema aparece tanto
en el registro como en `payload.tema`, ambos deben coincidir. Si falta repetirlo en uno,
el nivel confirmado sigue siendo visible y se informa una advertencia de formato separada.
Se conserva el historial de intentos con turno e IDs de
evento, invocación y llamada en `evaluations.jsonl`.

- `correcto` (1): el último guardado confirmado del tema coincide con la referencia.
- `incorrecto` (0): se confirmó un nivel diferente.
- `no_guardado` (0): hay eventos disponibles pero no un intento de guardar nivel de Educación.
- `otro_tema` (0): hay madurez guardada, pero corresponde a un tema diferente del esperado.
- Un intento fallido o sin confirmación para otro tema no se etiqueta como guardado:
  se informa el fallo o la revisión pendiente, sin puntaje numérico.
- `error_guardado` (sin puntaje): el último intento falló; el lote podría haberse escrito parcialmente.
- `requiere_revision` (sin puntaje): falta confirmación, hay un nivel no reconocido o temas
  contradictorios, faltan eventos, o hay varios temas y la única referencia del caso no permite
  determinar cuál corresponde. Los niveles confirmados por tema se conservan para inspección.

Esto acredita **confirmación de la herramienta**, no una lectura posterior de la base de datos.
No se supone que el último tema tratado sea el del caso. La referencia admite el campo
opcional `tema_madurez`, con el identificador exacto utilizado por RIL. Si falta, `load_cases()`
lo resuelve automáticamente a partir de `problema`, mediante `resolve_maturity_topic()` en
`evaluation.py`. Se aplica a los nueve casos, sin reglas particulares por municipio:

| Problema del caso | Tema principal esperado | Pregunta del árbol |
|---|---|---|
| Ausentismo y abandono | `problema_abandono-escolar` | 22: tutorías y acompañamiento de trayectorias |
| Aprendizajes | `programas_refuerzo-aprendizajes` | 17: refuerzo y apoyo escolar |
| Conexión con el mundo laboral | `mundo-laboral_demanda-local` | 32: articulación y demanda laboral |

Los identificadores se contrastaron con el Excel del árbol de Educación de RIL el
2026-11-01. Esta correspondencia define qué diagnóstico principal representa `nivel_real`;
no supone que todo el municipio tenga el mismo nivel en todos los temas. Se configura antes
de conversar: nunca se elige un tema porque coincida su nivel con el esperado o porque sea
el último guardado. Un `tema_madurez` explícito permite evaluar un tema específico distinto.
Un problema nuevo sin correspondencia ni tema explícito falla en la validación, antes de
llamar a RIL, para que se complete su referencia.

Se reconocen los IDs numéricos 22, 17 y 32 como los temas de la tabla. El ID 37 corresponde
a educación superior (`articulación_universidad-terciario`), y no se equipara a demanda
laboral por pertenecer al mismo bloque. Se conserva el identificador original en los intentos.
Se compara el último intento del tema esperado y se muestran los demás niveles sin
compararlos con esa referencia. Si solo se guardaron otros temas se indica `otro_tema`,
en lugar de afirmar que no se guardó ningún nivel. El tema resuelto se incluye en la referencia enviada a Phoenix,
en su hash y en la explicación de madurez. La política se identifica con
`maturity_topic_version=explicit-case-topic-v4` y el evaluador con `education-v13`.
Las reevaluaciones usan las referencias originales del dataset: cambiar la configuración
local no modifica una referencia histórica de Phoenix. En referencias históricas sin tema
se mantiene la revisión si aparecen varios temas.
La métrica de memoria es independiente del juez: un fallo de Gemini no impide verificarla.
No se agrega otra penalización al puntaje de la grilla por este resultado.

### Revisión de las llamadas a memoria

`Datos guardados correctamente` separa tres comprobaciones por llamada a `save_user_memory`:

1. **Formato:** campos permitidos, tipos y registros con un `payload` válido.
2. **Ejecución:** respuesta asociada a la llamada y confirmación del lote completo.
3. **Contenido:** datos correctos, inferencias razonables, contradictorios, sin respaldo o no verificables.

Para los hechos del municipio se exigen citas del funcionario anteriores al guardado.
El juez selecciona IDs de fragmentos del historial de cada llamada; Python recupera las
citas originales, sin depender de que el modelo copie espacios o listas exactamente.
Para una acción propuesta pueden usarse propuestas del asesor, sin confundirlas con acciones
ejecutadas. Los IDs de preguntas solo se contrastan con preguntas consultadas antes de esa
llamada. Las citas inventadas, futuras o de un rol que no corresponde dejan el registro
como no verificable. La revisión semántica utiliza Gemini y puede necesitar revisión humana;
la coincidencia literal de una cita no garantiza por sí sola que el juicio sea correcto.
En `respuesta_AD`, la pregunta del asesor se usa como contexto junto al árbol consultado.
El catálogo de evidencia de hechos contiene solo mensajes del funcionario, para no rechazar
un dato bien respaldado porque el juez agregó además una pregunta u opción del asesor.

Una deducción geográfica inequívoca, como completar «Entre Ríos» con «Argentina», puede
marcarse `inferencia_razonable`. Debe citar la premisa previa y explicar qué parte se infirió;
se muestra separada de los datos declarados y no se penaliza. Esto no acredita una consulta
a una fuente externa. El código restringe esta categoría a claves de ubicación: no permite
aprobar por inferencia presupuestos, responsables, frecuencia ni compromisos. Una ubicación
ambigua requiere revisión; un hecho agregado sin respaldo sigue siendo un problema.
La revisión de memoria actual se identifica como `memory-calls-v5`.
Para `odm_en_curso` se permite comprobar la propuesta contra la respuesta pública del
asesor del mismo turno: RIL puede guardarla antes de anunciarla. Esta excepción no permite
usar datos de un turno posterior ni confirmaciones futuras del funcionario. Los hechos
municipales y las respuestas AD siguen contrastándose solo con el historial previo.

La explicación del puntaje distingue una conversación completada de una evaluación con
criterios pendientes. Completar el circuito no implica que el agente haya obtenido un buen
resultado. Se mantienen las tres métricas principales, sin sumar columnas técnicas.

Se conservan todos los intentos. Si un registro fallido se corrige después con la misma
identidad —clave de contexto, ID de pregunta o tema—, se muestra la recuperación, sin ocultar
el intento inicial. Un error transaccional puede dejar escrituras parciales: la revisión
no reemplaza una lectura posterior de la base. Si falla el juez del contenido, se mantienen
las comprobaciones de formato y ejecución y se explica qué queda pendiente.

Se realiza como máximo una llamada adicional al juez de contenido por conversación;
los niveles y tamaños con referencia reconocible se comprueban con código. Su resultado
es independiente del puntaje del plan y no se suma a él.

Las métricas de la grilla comparten una llamada al juez y también comparten sus errores, para
evitar repetir llamadas fallidas. Se respaldan intentos fallidos del juez con `status="failed"`,
sin contarlos como evaluaciones completas. Se registran versión del evaluador y fórmula,
modelo del juez y hashes de prompt y referencia. Las conversaciones y los metadatos del
experimento registran la versión del protocolo, modelo y hash del prompt del simulador.
Estos datos identifican el evaluador; no identifican automáticamente el despliegue remoto de RIL.

Las respuestas interrumpidas o truncadas detectadas en ADK no se evalúan como completas.
Los respaldos se leen y escriben en UTF-8, también en Windows. Las llamadas locales a Gemini tienen un timeout de
120 segundos por intento y hasta tres intentos ante errores de transporte. No se
reintentan automáticamente los turnos de RIL porque podrían duplicar acciones en la sesión.

### Casos, prompts y protocolo de simulación

Los cuatro prompts se editan por separado dentro de `instructions/`:

| Prompt | Función |
| --- | --- |
| `simulation.tmpl` | Funcionario que conversa con RIL siguiendo la ficha del caso. |
| `simulation_check.tmpl` | Verifica que el funcionario no agregue datos sin respaldo. |
| `judge.tmpl` | Evalúa los criterios del plan propuesto por RIL. |
| `memory_judge.tmpl` | Revisa el contenido de las llamadas de memoria. |

El programa los carga en UTF-8 desde esta carpeta, independientemente del directorio
desde el que se ejecute. Estos prompts pertenecen al evaluador; los prompts internos
del agente de RIL se administran por separado.

- `cases/simulation.json`: array de nueve fichas con identidad, población, situación y frase inicial.
- `cases/evaluation.json`: array de nueve referencias, enlazadas por `id`, con nivel, tamaño y grilla.

El simulador recibe exclusivamente los campos de `simulation.json`. El agente de RIL solo
recibe los mensajes del funcionario; no recibe la situación completa, las grillas ni etiquetas.
Cada ejecución utiliza un usuario y una sesión UUID nuevos para aislar la memoria entre corridas.
No se borra la memoria entre turnos de una misma conversación: debe conservarse para que
el agente mantenga el contexto. La separación entre pruebas se obtiene con usuarios nuevos;
no hace falta eliminar registros de corridas anteriores ni se limpian datos de otros usuarios.

El protocolo actual `education-dialogue-v11` incorpora al historial las preguntas y opciones visibles
que devuelve `ask_context_agent`, además del texto público del agente. No expone resultados
internos de otras herramientas al funcionario simulado. Ese mismo historial público se usa
como evidencia para el juez y queda registrado en Phoenix y en el respaldo local.

El funcionario responde cada pregunta con datos de la ficha o aclara qué no sabe o no está
definido; no inventa objetivos, preferencias ni frecuencias. Si devuelve solo «Lo escucho»
ante preguntas pendientes, o copia íntegramente un mensaje largo del asesor, se vuelve a
generar únicamente ese mensaje, sin reenviar el turno a RIL. Tras tres intentos inválidos,
la simulación falla y conserva las propuestas rechazadas en `simulator_corrections`.
Esta comprobación detecta esos fallos concretos; no garantiza por sí sola toda la fidelidad
semántica del simulador. La versión del protocolo y el hash del prompt permiten distinguir
las nuevas conversaciones de las corridas anteriores, que no se modifican retroactivamente.
También se rechazan despedidas vacías como «gracias» y el pedido final incluye municipio
y problema para evitar que RIL deba volver a preguntar a qué plan se refiere. El prompt
prohíbe deducir alerta temprana de un tablero o convenios universitarios de prácticas con
empresas; estos controles no sustituyen la revisión de fidelidad contra la ficha.
La CLI activa además una revisión semántica antes de enviar cada mensaje generado a RIL,
con `instructions/simulation_check.tmpl`. Si detecta un dato no respaldado, solicita una
corrección; tras tres propuestas rechazadas, falla y guarda el respaldo. Cada decisión,
mensaje candidato y motivo queda en `simulator_fidelity_checks`. Esto agrega llamadas al
modelo y reduce invenciones, pero no garantiza fidelidad absoluta: también debe revisarse
la conversación contra su ficha. Los adaptadores que construyan `Simulator` directamente
pueden inyectar `fidelity_model`; los metadatos indican si estuvo activo.
El control desglosa las afirmaciones positivas y negativas y exige citas literales de la
ficha; decir que un dato no está informado no autoriza a afirmar que no existe. Se revisa
especialmente que no se deduzcan asistencia o detección temprana de pruebas o tableros.
Tampoco se puede afirmar que faltan objetivos definidos usando solo una descripción
del problema de aprendizaje; si ese dato no está disponible, corresponde declarar desconocimiento.
El revisor selecciona `evidencia_ids` de un catálogo de valores y oraciones de la ficha;
Python recupera los campos y las citas literales, sin pedirle al modelo que las transcriba.
Puede usar varios IDs para respaldar hechos de campos diferentes en un mismo extracto.
El esquema exige al menos un ID para marcar una afirmación como respaldada y limita
`texto` a extractos continuos del mensaje propuesto: no admite reconstrucciones con
`[...]` ni frases copiadas de otros turnos. Los IDs y las citas recuperadas se conservan
en el respaldo, junto con `respuesta_original` y `simulation_check_version=fidelity-catalog-v1`.
Detectar casos puntuales por avisos escolares no se confunde con alerta temprana.
Las paráfrasis negativas respaldadas se aceptan por significado: «nadie las procesa»
puede respaldar «no se procesan». No se exige repetir la misma palabra negativa.
Los reintentos editan el borrador rechazado y reciben todos los errores previos, para
conservar las partes válidas y no introducir nuevos supuestos al regenerar desde cero.
Cada revisión reúne todos los agregados sin respaldo; no se detiene en el primero.
El desconocimiento explícito se acepta aunque el revisor lo etiquete como respaldado sin cita;
una contradicción señalada por el revisor sigue impidiendo el envío.
Si el revisor devuelve referencias inválidas, se le pide una única corrección sobre el
mismo mensaje, conservando ambas revisiones. Si persisten y no hay un error de contenido
identificado con un extracto válido, Phoenix muestra «Falló la revisión de la simulación»,
sin puntaje; no se atribuye una invención al funcionario. Si hay errores de contenido y
de revisión juntos, se rechaza el borrador y se devuelven al simulador los errores de
contenido válidamente identificados. La nueva propuesta debe pasar otra revisión completa
antes de enviarse a RIL; nunca se acepta el borrador defectuoso ni se reenvía un turno ya enviado.

Las tres métricas actuales son `Calidad de las recomendaciones`, `Diagnóstico guardado`
y `Datos guardados correctamente`. Los experimentos históricos conservan los nombres
anteriores: no deben confundirse sus evaluaciones con las del protocolo nuevo. Conviene
crear un experimento nuevo para ver únicamente las tres métricas actuales; reevaluar un
experimento anterior con nombres nuevos no borra las anotaciones históricas.

El código del evaluador está en `evaluation/education/`. La rama también contiene un
ajuste anterior en `docker-compose.dev.yml`, fuera de esta carpeta, que aumenta el
timeout del sandbox a tres minutos; ese archivo no se incluye en el ZIP de Education.
`compose.ril-timeout.yaml` permite aplicar ese ajuste a un sandbox existente según
la preparación detallada. El evaluador detecta y registra
IDs inválidos, argumentos incompletos y errores de guardado; no corrige ni intercepta las
llamadas del agente remoto. Los cambios en la herramienta, los prompts internos o la base
de RIL quedan fuera de este alcance. Una confirmación fallida puede corresponder a una
escritura parcial: no debe interpretarse como un guardado exitoso del lote completo.

Puede usar otras parejas de archivos con `--simulation RUTA --evaluation RUTA`.
Los IDs de los casos deben ser únicos y coincidir entre ambos archivos.
Cada caso puede tener una cantidad distinta de criterios y cualquier proporción de signos
positivos y negativos, incluso todos del mismo signo. La grilla debe tener al menos un
criterio. Cada criterio conserva los campos `id` (entero único dentro de su grilla, sin
necesidad de ser consecutivo), `texto`, `signo` (`+1` o `-1`) y `fuente`.

Se preservan los 126 ítems originales, con sus signos y fuentes. Aunque la introducción del
documento dice que la falla genérica «respuesta aplicable a cualquier municipio» está en las
nueve fichas, no aparece en las grillas de `lules` ni `alamos`; no se agregó ni se modificó ningún ítem.
La revisión del equipo de Educación sigue pendiente según el documento original.

### Referencias y revisiones semánticas

Los nueve casos definen ahora `tema_madurez` explícitamente. Sus niveles originales y
los 126 criterios se conservan. `nota_madurez` permite explicar límites de la referencia:
San Justo no explicita todos los requisitos avanzados del árbol, y los casos laborales
comparan P32; un diagnóstico de P36/P37 se muestra por separado y no se convierte en P32.
Estas notas no validan las referencias en nombre de RIL ni eligen el tema según el nivel
que haya guardado el agente. Las comparaciones con esas referencias requieren revisión
del equipo de Educación antes de usarse como una medida definitiva de precisión.

La revisión de memoria informa por separado el contenido, la asociación con la pregunta,
el formato y la confirmación de la herramienta. Que un ID falte en el catálogo consultado
significa asociación no verificable; no prueba que el dato sea falso. Si el ID está presente,
el juez revisa su relación semántica con la pregunta guardada. Los IDs demasiado largos
y los errores de guardado conservan su error aunque el texto sea fiel. Una posible
diferencia semántica entre la pregunta general y una repregunta queda por revisar;
no basta ese juicio del modelo para declarar incorrecto un dato respaldado. Una
coincidencia literal de ID y pregunta del catálogo prevalece sobre la interpretación
del modelo, cuyo juicio también se conserva para auditoría.
Las citas inválidas del juez tienen una única corrección sobre los registros afectados:
se conserva el juicio inicial y, si la corrección falla, siguen sin verificar; los demás
datos ya comprobados se mantienen. Esto no reintenta ni modifica guardados de RIL.
Los criterios sobre transferencia al aula que el juez marque presentes o ambiguos
tienen una única revisión focalizada: debe verificar la aplicación de formación docente
en las prácticas y su vínculo con aprendizajes. Conserva el juicio inicial y el revisado
en `revisiones_semanticas`. No sustituye ese concepto por seguimiento de alumnos. Si la
revisión no aporta ambos requisitos y citas válidas, queda pendiente en vez de asignarle
un puntaje sin respaldo. Esta comprobación puede agregar una llamada al juez.
