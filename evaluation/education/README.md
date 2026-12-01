# Evaluador del Agente de Educación de RIL — TD8

Este entregable implementa un pipeline para probar al Agente de Educación de RIL
mediante conversaciones simuladas, evaluar sus respuestas y conservar evidencias
de los resultados. Permite comparar el comportamiento del agente en distintos casos
y repeticiones, identificando aciertos, omisiones y errores de guardado.

**Esta carpeta contiene el evaluador, no el agente ni el servidor de RIL.**
Su código, casos, prompts y documentación pueden revisarse sin acceder a RIL.
Para generar conversaciones nuevas se necesita acceso al sandbox de RIL y a los
modelos de Google. Las instrucciones de ejecución están en [instrucciones.md](instrucciones.md).

## Cómo funciona

El circuito es: **caso de prueba → conversación → evaluación → resultados y evidencias**.

1. Se carga una ficha de un funcionario municipal y, por separado, los criterios
   esperados para ese caso. Hay nueve casos y 126 criterios en total.
2. Gemini simula al funcionario y conversa con el agente de RIL mediante su API ADK.
   Un verificador revisa que los mensajes simulados respeten los datos de la ficha.
3. Se conservan los mensajes, las llamadas a herramientas y sus respuestas.
4. Se evalúan las recomendaciones del agente, el nivel de madurez guardado y el
   contenido enviado a memoria. Gemini interpreta el contenido; Python valida
   las citas, aplica las reglas y calcula los puntajes.
5. Los resultados se publican en Arize Phoenix y se respaldan en archivos locales.
   También se genera un informe HTML para consultar sin Phoenix.

Cada conversación utiliza un usuario y una sesión nuevos. Se pueden ejecutar varias
conversaciones independientes del mismo caso. El protocolo habitual tiene diez
intercambios y un pedido final de plan; no se le pide al agente que anuncie su nivel
de madurez: se comprueba lo que envió a `save_user_memory`.

## Qué se evalúa

| Dimensión | Qué comprueba |
| --- | --- |
| Calidad de las recomendaciones | Qué conductas esperadas aparecen y qué problemas se observan. Cada criterio positivo cumplido suma 1 y cada negativo observado resta 1. Se exige evidencia de la conversación. |
| Diagnóstico guardado | Si el agente intentó guardar el nivel de madurez del tema esperado, si la herramienta confirmó el guardado y si coincide con la referencia del caso. |
| Datos guardados correctamente | Formato, confirmación y contenido de las llamadas a memoria, incluyendo errores e intentos corregidos. |

Los tiempos y tokens se registran por componente para analizar el consumo y la duración;
no forman parte del puntaje de calidad. Los fallos técnicos y las evidencias pendientes
se muestran separados: no se convierten en cero ni en resultados aprobados.

## Cómo revisar la entrega sin ejecutar RIL

- En [cases/simulation.json](cases/simulation.json) están las fichas que recibe el funcionario simulado.
- En [cases/evaluation.json](cases/evaluation.json) están los criterios y los niveles esperados.
- En [instructions/](instructions/) están los cuatro prompts editables: funcionario, verificador, juez del plan y juez de memoria.
- En [instrucciones.md](instrucciones.md#mapa-de-archivos) se explica la responsabilidad de cada archivo.
- Los archivos `test_*.py` comprueban las reglas con servicios simulados; no necesitan acceso a RIL ni credenciales de Google. Su ejecución se explica en [pruebas automáticas](instrucciones.md#verificación-sin-red-ni-credenciales).

Las corridas generan los siguientes archivos en `results/<corrida>/`:

| Archivo | Evidencia que permite consultar |
| --- | --- |
| `report.html` | Resumen visual, gráficos y explicaciones por conversación. Se abre en un navegador sin instalar ni iniciar Phoenix. |
| `conversations.jsonl` | Conversaciones, eventos de herramientas y datos de cada sesión. |
| `evaluations.jsonl` | Criterios evaluados, motivos, citas y revisión de los guardados. |
| `execution.json` | Duración total y datos generales de la ejecución. |

**Los resultados no se incluyen automáticamente en el ZIP del código ni se versionan.**
Para revisar una corrida concreta sin acceso a RIL, debe adjuntarse su `report.html`
y, para auditar las evidencias, sus respaldos JSONL. El HTML puede leerse por separado;
sus enlaces a Phoenix y a los respaldos requieren que esos recursos estén disponibles.

## Alcance y límites

La evaluación asistida por Gemini puede requerir revisión humana: una cita literal
válida no garantiza por sí sola que la interpretación sea correcta. Las referencias
de madurez también requieren validación del equipo de Educación de RIL.
La confirmación de `save_user_memory` acredita una respuesta exitosa de la herramienta,
no una lectura posterior de la base de datos.

El evaluador observa y registra el comportamiento de RIL; no completa guardados
omitidos ni corrige las herramientas del agente. El código de esta carpeta puede
entregarse por separado, pero no permite reproducir el circuito completo sin sus
servicios externos.

La configuración, los comandos, la lectura de Phoenix y las reglas técnicas completas
están en [instrucciones.md](instrucciones.md).
