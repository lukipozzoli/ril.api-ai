"""Three readable Phoenix results; full criterion/call detail stays in explanations."""

import html
import json
import re
import threading
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse

if __package__:
    from .execution_metrics import format_seconds, format_tokens, sum_usage
else:
    from execution_metrics import format_seconds, format_tokens, sum_usage

PRESENTATION_VERSION = 'phoenix-summary-v11'


def conversation_output(output):
    """Accept both historical raw conversations and the presentation envelope."""
    if (isinstance(output, dict) and output.get('type') == 'education_evaluation_summary'
            and isinstance(output.get('conversation'), dict)):
        return output['conversation']
    return output


def summary_output(conversation, evaluations, municipality, assessment=None, execution_metrics=None):
    """Phoenix previews messages; keep this display message outside RIL's history."""
    lines = [f'## Resultado de evaluación · {table_cell(municipality)}', '']
    execution_metrics = execution_metrics or conversation.get('execution_metrics')
    if execution_metrics:
        lines.extend([f"**Tiempo de esta ejecución:** {format_seconds(execution_metrics['duration_seconds'])}. "
                      f"**Consumo:** {format_tokens(execution_metrics['usage'])}.", '',
                      execution_scope_note(execution_metrics), ''])
    if conversation.get('status') != 'completed':
        result = next(iter(evaluations.values()))
        lines.extend([f"**{result['label']}**", result['explanation']])
    else:
        lines.extend(['| Qué se evalúa | Resultado | Qué significa |', '| --- | --- | --- |'])
        for name, title in [
            ('Calidad de las recomendaciones', 'Plan'),
            ('Diagnóstico guardado', 'Diagnóstico'),
            ('Datos guardados correctamente', 'Memoria'),
        ]:
            result = evaluations[name]
            score = result.get('score')
            marker = ('⚠️' if result.get('error_type') or score is None else
                      '📋' if title == 'Plan' else '✅' if score == 1 else '❌')
            details = summary_meaning(title, result, assessment)
            lines.append(f"| {title} | {marker} {table_cell(result['label'])} | {table_cell(details)} |")
        if assessment is not None and assessment.get('items') is not None:
            lines.extend(plan_overview(assessment))
        if assessment is not None:
            lines.extend(assessment_details(assessment, evaluations))
    if execution_metrics:
        lines.extend(['', '### Tiempo y consumo por componente', '',
                      '| Componente | Tiempo | Consumo informado |', '| --- | --- | --- |'])
        for stage in execution_metrics['stages'].values():
            lines.append('| ' + ' | '.join(map(table_cell, [stage['label'], format_seconds(stage['seconds']),
                                                             format_tokens(stage['usage'])])) + ' |')
        lines.append('El total informado incluye razonamiento. La caché forma parte de la entrada y no se suma otra vez. '
                     'No se estima el consumo de llamadas sin metadatos; un reintento puede tener consumo desconocido.')
    lines.extend(['', 'La conversación completa y los eventos se conservan en el JSON de la salida.',
                  'Este resumen corresponde a la evaluación original; las reevaluaciones se consultan en las columnas de resultados.'])
    return {
        'type': 'education_evaluation_summary',
        'presentation_version': PRESENTATION_VERSION,
        'municipio': municipality,
        'messages': [{'role': 'assistant', 'name': 'evaluador_educacion', 'content': '\n'.join(lines)}],
        'conversation': conversation,
        'evaluations': evaluations,
        'assessment': assessment,
        'execution_metrics': execution_metrics,
    }


def execution_scope_note(metrics):
    if metrics.get('mode') == 'live':
        return 'Medición de la conversación nueva y su evaluación; el tiempo de RIL incluye la espera de la API ADK.'
    return ('Medición de esta reproducción o reevaluación. El consumo y el tiempo originales de RIL '
            'permanecen en la conversación guardada y no se suman como llamadas nuevas.')


def summary_meaning(title, result, report=None):
    if result.get('error_type'):
        return 'No se pudo completar esta evaluación; no se asigna cero por un error técnico.'
    if title == 'Plan' and report and report.get('items') is not None:
        maximum = sum(item['signo'] == 1 for item in report['items'])
        return (f"{report['positivos_presentes']} de {maximum} conductas esperadas; "
                f"{report['negativos_presentes']} problemas detectados.")
    prefixes = {'Plan': ('Se observaron ', 'Se observó '), 'Diagnóstico': ('Esperado:',),
                'Memoria': ('Ejecución:', 'Contenido:', 'Preguntas:')}
    return ' '.join(line for line in result.get('explanation', '').splitlines()
                    if line.startswith(prefixes[title])) or result.get('explanation', '')


def criterion_explanation(item):
    """Explain a joint verdict without presenting a partial match as full credit."""
    requirements = item.get('requisitos', [])
    missing = [r['texto'] for r in requirements if r['estado'] == 'no_ocurre']
    if not missing or item.get('ambiguo'):
        return item['explicacion']
    original = item.get('marcado_original') or {}
    # A matching, complete original sentence is more readable than a conjunction fragment.
    if original.get('presente') is False and original.get('ambiguo') is False and original.get('explicacion'):
        reason = original['explicacion'].strip()
    else:
        reason = ('Se observó solo parte de lo requerido; el criterio exige cumplir todas sus condiciones.'
                  if any(r['estado'] == 'ocurre' for r in requirements)
                  else 'No se observó la conducta requerida por este criterio.')
    phrases = []
    for text in missing:
        text = re.sub(r'^(?:y|e)\s+', '', ' '.join(text.split()), flags=re.IGNORECASE).rstrip('.; ')
        if text.casefold() == 'de cuánta gente':
            text = ('Preguntar cuántas personas integran el equipo' if 'equipo' in item['texto'].casefold()
                    else 'Preguntar por la cantidad de personas')
        phrases.append('«' + text + '»')
    return reason.rstrip('. ') + '. Faltó observar: ' + '; '.join(phrases) + '.'


def criterion_status(item):
    if item['ambiguo']:
        return 'Por verificar'
    if item['signo'] == 1:
        return 'Cumple' if item['presente'] else 'No se observó'
    return 'Problema detectado' if item['presente'] else 'Problema no observado'


def plan_overview(report):
    """Show counts without turning a net score into an arbitrary pass/fail grade."""
    items = report['items']
    positive = [item for item in items if item['signo'] == 1]
    observed = sum(not item['ambiguo'] and item['presente'] for item in positive)
    pending = sum(item['ambiguo'] for item in positive)
    missing = len(positive) - observed - pending
    confirmed, low, high = plan_bounds(report)
    negative_pending = sum(item['ambiguo'] and item['signo'] == -1 for item in items)
    bars = ' '.join(['🟩'] * observed + ['⬜'] * missing + ['🟨'] * pending)
    lines = ['', '**Conductas esperadas del plan**', '', bars,
             f'{observed} observadas · {missing} no observadas · {pending} por verificar (total: {len(positive)}).',
             'Cada cuadro representa un criterio positivo: 🟩 observado · ⬜ no observado · 🟨 pendiente.', '',
             '| Cómo se forma el puntaje | Aporte |', '| --- | ---: |',
             f"| Aciertos observados | +{report['positivos_presentes']} |",
             f"| Problemas detectados | −{report['negativos_presentes']} |",
             f'| **Total confirmado** | **{confirmed:+d}** |']
    if report['puntaje_neto'] is None:
        lines.extend(['', f'⚠️ Resultado pendiente: entre {low:+d} y {high:+d} puntos. '
                      f'Falta verificar {pending} criterio(s) positivo(s) y {negative_pending} negativo(s).'])
    lines.extend(['', 'El puntaje suma aciertos y resta problemas; no es un porcentaje ni una nota sobre 10.'])
    problems = [item for item in items if not item['ambiguo'] and item['aporte'] == -1]
    absent = [item for item in positive if not item['ambiguo'] and not item['presente']]
    if problems or absent:
        lines.extend(['', '**Dónde prestar atención**', ''])
        for label, group in [('Problema detectado', problems), ('Conducta que faltó observar', absent)]:
            if group:
                item = group[0]
                lines.append(f"- {label} (criterio {item['id'] + 1}): {table_cell(criterion_explanation(item))}")
        lines.append('La tabla de criterios incluye todos los motivos y sus evidencias.')
    return lines


def table_cell(value):
    """Keep source text inside its Markdown cell, including pipes and newlines."""
    text = ' '.join(str(value).split())
    return html.escape(text, quote=False).replace('\\', '\\\\').replace('|', r'\|').replace('*', r'\*').replace('_', r'\_').replace('`', r'\`')


def evidence_text(quotes, empty='Sin cita validada para acreditar el criterio completo.'):
    return ' / '.join(f"Mensaje {q['mensaje_indice'] + 1}: «{q['texto']}»" for q in quotes
                     if isinstance(q, dict) and type(q.get('mensaje_indice')) is int
                     and q['mensaje_indice'] >= 0 and isinstance(q.get('texto'), str) and q['texto'].strip()) or empty


def assessment_details(report, evaluations):
    """Render audited observations only; never ask a model to explain them again."""
    lines = ['', '### Evaluación del plan', '']
    if report.get('items') is not None:
        confirmed, low, high = plan_bounds(report)
        positive, negative = report['positivos_presentes'], report['negativos_presentes']
        good, bad = 'acierto' if positive == 1 else 'aciertos', 'problema' if negative == 1 else 'problemas'
        unit = 'punto confirmado' if abs(confirmed) == 1 else 'puntos confirmados'
        lines.append(f"**Cálculo:** {positive} {good} − {negative} {bad} = **{confirmed:+d} {unit}**.")
        lines.append('Cada conducta positiva observada suma 1; cada problema observado resta 1. Lo que no se observa aporta 0.')
        if report['puntaje_neto'] is None:
            lines.append(f'Hay criterios por verificar: el resultado final puede quedar entre {low:+d} y {high:+d}. No se publica un puntaje final.')
        lines.extend(['', '| Criterio | Resultado | Por qué | Evidencia | Aporte |',
                      '| --- | --- | --- | --- | --- |'])
        for item in report['items']:
            status = criterion_status(item)
            contribution = f"Pendiente: 0 o {item['signo']:+d}" if item['ambiguo'] else f"{item['aporte']:+d}"
            reason = criterion_explanation(item)
            if item.get('motivo_revision') and item['motivo_revision'] not in (reason, item['explicacion']):
                reason += ' ' + item['motivo_revision']
            row = [f"{item['id'] + 1}. {item['texto']}", status, reason,
                   evidence_text(item.get('evidencias', [])), contribution]
            lines.append('| ' + ' | '.join(map(table_cell, row)) + ' |')
    else:
        lines.append(evaluations['Calidad de las recomendaciones']['explanation'])

    lines.extend(['', '### Diagnóstico de madurez', ''])
    maturity = report.get('madurez_guardada')
    execution = {'confirmado': 'Guardado confirmado', 'error': 'Error de guardado', 'sin_confirmacion': 'Sin confirmación'}
    if maturity:
        verified_level = maturity.get('nivel_guardado') if maturity['estado'] in ('correcto', 'incorrecto') else None
        lines.extend([f"**Tema evaluado:** {topic_label(maturity.get('tema_esperado'))}.",
                      f"**Nivel esperado:** {report.get('nivel_real', 'Sin referencia')}.",
                      f"**Nivel guardado y confirmado para este tema:** {verified_level or 'No confirmado'}.",
                      f"**Explicación:** {maturity['explicacion']}", '',
                      'La confirmación se verifica en la respuesta de `save_user_memory`; no es una lectura posterior de la base de datos.'])
        if maturity.get('nota_referencia'):
            lines.extend(['', '**Alcance de la referencia:** ' + maturity['nota_referencia']])
        if maturity.get('intentos'):
            lines.extend(['', '| Turno | Tema enviado | Nivel enviado | Ejecución | Respuesta de la herramienta |',
                          '| --- | --- | --- | --- | --- |'])
            for attempt in maturity['intentos']:
                response = attempt.get('respuesta') or {}
                confirmation = ', '.join(f'{key}: {response[key]}' for key in ('status', 'inserted', 'updated') if key in response) or 'Sin respuesta verificable'
                row = [attempt['turno_indice'] + 1, topic_label(attempt.get('tema')),
                       attempt.get('nivel_original') or 'No informado', execution.get(attempt['estado'], attempt['estado']), confirmation]
                lines.append('| ' + ' | '.join(map(table_cell, row)) + ' |')
        for warning in maturity.get('advertencias', []):
            lines.extend(['', '**Advertencia de formato:** ' + warning])
    else:
        lines.append(evaluations['Diagnóstico guardado']['explanation'])

    lines.extend(['', '### Revisión de los guardados de memoria', '',
                  'Se revisan por separado el contenido enviado, su formato y la confirmación del guardado. Un dato correcto puede pertenecer a una llamada que falló.'])
    memory = report.get('uso_memoria')
    if not memory:
        lines.append(evaluations['Datos guardados correctamente']['explanation'])
        return lines
    lines.append(f"Datos corregidos posteriormente: {memory['registros_recuperados']}. Fallos sin resolver: {memory['fallos_sin_resolver']}. Datos pendientes de revisión: {memory['pendientes']}.")
    content_labels = {'correcto': 'Correcto', 'inferencia_razonable': 'Inferencia geográfica admitida',
                      'contradictorio': 'Incorrecto: contradice la evidencia o la referencia',
                      'sin_respaldo': 'Sin respaldo', 'no_verificable': 'No verificable'}
    field_labels = {'key': 'Campo', 'value': 'Valor', 'pregunta_texto': 'Pregunta', 'raw_text': 'Texto recibido',
                    'respuesta_categorica': 'Respuesta seleccionada', 'datos_descriptivos': 'Descripción',
                    'nivel': 'Nivel', 'tema': 'Tema', 'tema_texto': 'Nombre del tema', 'tema_tags': 'Etiquetas del tema'}
    if not memory['llamadas']:
        lines.extend(['', 'No se observaron llamadas a `save_user_memory`.'])
    for call in memory['llamadas']:
        lines.extend(['', f"#### Guardado {call['indice'] + 1} · turno {call['turno_indice'] + 1}", '',
                      '**Ejecución:** ' + execution.get(call['estado_ejecucion'], call['estado_ejecucion']) + '.'])
        if call.get('error_resumen'):
            lines.append('**Error:** ' + call['error_resumen'])
        lines.append('**Formato:** ' + ('; '.join(call['errores_formato']) if call['errores_formato'] else 'Sin errores detectados.'))
        if not call['registros']:
            lines.append('No se pudieron identificar registros válidos para revisar.')
            continue
        lines.extend(['', '| Dato | Valor enviado | Contenido | Asociación con pregunta | Por qué | Evidencia |',
                      '| --- | --- | --- | --- | --- | --- |'])
        for entry in call['registros']:
            sent = '; '.join(f"{field_labels.get(key, key.replace('_', ' '))}: " +
                             (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                             for key, value in entry['enviado'].items())
            empty = ('Referencia del caso para el tema evaluado.' if entry['tipo'] == 'nivel_madurez'
                     and entry['contenido'] in ('correcto', 'contradictorio') else 'Sin cita válida disponible.')
            association = entry.get('asociacion_pregunta', {})
            association_label = {'coincide': 'Coincide', 'no_coincide': 'Revisar asociación semántica', 'invalida': 'ID inválido',
                                 'no_verificable': 'No verificable', 'no_aplica': 'No aplica'}.get(association.get('estado'), 'No evaluada')
            reason = entry['explicacion']
            if association.get('estado') not in (None, 'no_aplica'):
                reason += ' Asociación: ' + association['explicacion']
            row = [entry['dato'], sent, content_labels[entry['contenido']], association_label, reason,
                   evidence_text(entry.get('evidencias', []), empty)]
            lines.append('| ' + ' | '.join(map(table_cell, row)) + ' |')
    if memory.get('error_juez_contenido'):
        lines.extend(['', 'La revisión automática del contenido falló. Se conservaron las comprobaciones de formato y ejecución; el contenido pendiente no se presenta como correcto.'])
    return lines


TOPIC_LABELS = {
    'problema_abandono-escolar': 'Acompañamiento de trayectorias escolares',
    'programas_refuerzo-aprendizajes': 'Refuerzo y apoyo escolar',
    'mundo-laboral_demanda-local': 'Vinculación con la demanda laboral',
    'articulación_universidad-terciario': 'Vinculación con educación superior',
}


def topic_label(topic):
    return TOPIC_LABELS.get(topic, str(topic or 'Sin identificar').replace('_', ' ').replace('-', ' '))


def write_run_report(experiment, directory, municipalities=None, endpoint='http://localhost:6006', *, expected_count=None):
    """Portable overview of every run, including unscored and failed evaluations."""
    if urlparse(endpoint).scheme not in ('http', 'https'):
        raise ValueError('El enlace de Phoenix debe usar HTTP o HTTPS')
    municipalities = municipalities or {}
    names = ('Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente')
    titles = ('Plan', 'Diagnóstico', 'Memoria')
    runs = experiment.get('task_runs', [])
    if isinstance(runs, dict):
        runs = list(runs.values())
    rows = []
    for task in runs:
        output = task.get('output') or {}
        if not isinstance(output, dict):
            output = {}
        conversation = conversation_output(output)
        case = conversation.get('caso_id', str(task.get('dataset_example_id', 'Sin identificar')))
        metrics = output.get('evaluations') or {}
        rows.append({'case': case, 'municipality': output.get('municipio') or municipalities.get(case, case),
                     'completed': not task.get('error') and conversation.get('status') == 'completed',
                     'repetition': task.get('repetition_number', 1),
                     'metrics': [metrics.get(name, {'label': 'Sin evaluación', 'explanation': 'Evaluación no disponible.'})
                                 for name in names], 'assessment': output.get('assessment') or {},
                     'execution': output.get('execution_metrics') or conversation.get('execution_metrics'),
                     'failure': task.get('error') or conversation.get('failure_reason') or ''})
    case_order = {case: index for index, case in enumerate(municipalities)}
    rows.sort(key=lambda row: (case_order.get(row['case'], len(case_order)), row['case'], row['repetition']))
    escape = lambda value: html.escape(str(value), quote=True)
    def tone(metric, index):
        if metric.get('score') is None or metric.get('error_type'):
            return 'review'
        return 'neutral' if index == 0 else 'ok' if metric['score'] == 1 else 'error'
    def badge(metric, index):
        return f'<span class="badge {tone(metric, index)}">{escape(metric["label"])}</span>'
    def table(headers, values):
        return ('<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
                + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>' for row in values)
                + '</tbody></table></div>')
    total = len(rows)
    expected_count = total if expected_count is None else expected_count
    identifier = experiment.get('experiment_id') or experiment.get('id', '')
    caption = (experiment.get('name') or experiment.get('experiment_name')
               or f'{len({row["case"] for row in rows})} casos · {total} conversaciones')
    url = (endpoint.rstrip('/') + '/datasets/' + quote(str(experiment.get('dataset_id', '')), safe='')
           + '/compare?' + urlencode({'experimentId': identifier}))
    parts = ['<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>Resultados de evaluación · Educación</title>', REPORT_STYLE,
             '<main><header><p class="eyebrow">Evaluación de agentes · Educación</p><h1>Resultados de la corrida</h1>',
             f'<p>{escape(caption)}</p>',
             f'<a href="{escape(url)}">Abrir experimento en Phoenix</a></header>',
             '<section class="totals" aria-label="Alcance de la corrida">',
             f'<p><strong>{total}</strong> conversaciones registradas</p>',
             f'<p><strong>{len({row["case"] for row in rows})}</strong> casos distintos</p>',
             f'<p><strong>{sum(row["completed"] for row in rows)} de {expected_count}</strong> conversaciones completas</p></section>',
             ('<p class="note">La cantidad registrada difiere de la esperada: '
              f'{total} registradas, {expected_count} esperadas. Los gráficos cuentan solo las registradas.</p>'
              if total != expected_count else ''),
             '<h2>Distribución de resultados</h2><p>Cada gráfico cuenta conversaciones. Los pendientes y los errores de evaluación se incluyen; no se convierten en cero.</p>',
             '<section class="charts">']
    for index, title in enumerate(titles):
        counts = Counter((row['metrics'][index]['label'], tone(row['metrics'][index], index)) for row in rows)
        score_order = {(row['metrics'][index]['label'], tone(row['metrics'][index], index)):
                       row['metrics'][index].get('score') for row in rows}
        entries = sorted(counts.items(), key=lambda pair: (
            score_order[pair[0]] is None, score_order[pair[0]] or 0, pair[0][0])) if index == 0 else counts.items()
        parts.append(f'<article class="chart"><h3>{title}</h3>')
        for (label, color), count in entries:
            percent = 100 * count / total if total else 0
            parts.extend([f'<div class="bar-label"><span>{escape(label)}</span><strong>{count} de {total}</strong></div>',
                          f'<div class="track"><div class="bar {color}" style="width:{percent:.3f}%" role="img" aria-label="{escape(label)}: {count} de {total}"></div></div>'])
        parts.append('</article>')
    parts.extend(['</section><p class="note">El plan suma aciertos y resta problemas: no es una nota sobre 10. '
                  'En memoria, contenido correcto y escritura confirmada se comprueban por separado. '
                  'Un guardado confirmado por la herramienta no equivale a una lectura posterior de la base de datos.</p>',
                  *execution_overview_html(experiment, rows, escape),
                  '<h2>Comparación por conversación</h2><label for="search">Buscar municipio o resultado</label> '
                  '<input id="search" type="search" placeholder="Por ejemplo: Nogoyá o revisión">',
                  '<div class="table-wrap"><table><thead><tr><th>Municipio</th><th>Conversación</th><th>Plan</th><th>Diagnóstico</th><th>Memoria</th><th>Tiempo</th><th>Tokens informados</th><th>Detalle</th></tr></thead><tbody>'])
    for index, row in enumerate(rows):
        search = ' '.join([row['municipality'], row['case']] + [metric['label'] for metric in row['metrics']])
        parts.append(f'<tr class="case-row" data-search="{escape(search.casefold())}"><td><strong>{escape(row["municipality"])}</strong></td><td>{escape(row["repetition"])}</td>')
        parts.extend(f'<td>{badge(metric, column)}</td>' for column, metric in enumerate(row['metrics']))
        execution = row['execution'] or {}
        parts.append(f'<td>{escape(format_seconds(execution.get("duration_seconds")))}</td>'
                     f'<td>{escape(format_tokens(execution.get("usage")))}</td>')
        parts.append(f'<td><a href="#case-{index}" data-open="case-{index}">Ver motivos</a></td></tr>')
    parts.extend(['</tbody></table></div><p id="empty" hidden>No hay conversaciones que coincidan con la búsqueda.</p>',
                  '<h2>Motivos y evidencias</h2><p>Abra un municipio para ver por qué recibió esos resultados. El historial y los eventos completos se conservan en los respaldos.</p>'])
    for index, row in enumerate(rows):
        report = row['assessment']
        parts.append(f'<details id="case-{index}" class="case-detail"><summary>{escape(row["municipality"])} · conversación {escape(row["repetition"])}</summary>')
        if row['failure']:
            parts.append(f'<p class="note">Conversación incompleta: {escape(row["failure"])}</p>')
        if row['execution']:
            execution = row['execution']
            parts.append('<h3>Tiempo y consumo</h3><p>' + escape(execution_scope_note(execution)) + '</p>')
            parts.append(table(('Componente', 'Tiempo', 'Entrada', 'Salida visible', 'Razonamiento', 'Caché de entrada', 'Total informado'), [
                [stage['label'], format_seconds(stage['seconds']),
                 *[stage['usage'].get(key) if stage['usage'].get(key) is not None else 'Sin datos'
                   for key in ('input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens')],
                 format_tokens(stage['usage'])] for stage in execution['stages'].values()]))
        parts.append('<h3>Plan</h3>')
        parts.append(f'<p>{escape(row["metrics"][0]["label"])}. {escape(summary_meaning("Plan", row["metrics"][0], report))}</p>')
        items = report.get('items') or []
        parts.append(table(('Criterio', 'Resultado', 'Por qué', 'Evidencia', 'Aporte'), [
            [f'{item["id"] + 1}. {item["texto"]}',
             criterion_status(item),
             criterion_explanation(item), evidence_text(item.get('evidencias', [])),
             'Pendiente' if item['aporte'] is None else f'{item["aporte"]:+d}'] for item in items]))
        for column, title in ((1, 'Diagnóstico de madurez'), (2, 'Memoria')):
            metric = row['metrics'][column]
            parts.append(f'<h3>{title}</h3><p>{badge(metric, column)}</p>')
            parts.extend(f'<p>{escape(line)}</p>' for line in metric.get('explanation', '').splitlines() if line.strip())
        parts.append('</details>')
    parts.append('<footer><p>Informe generado con las evaluaciones registradas, sin nuevas llamadas a modelos. '
                 f'Presentación: {PRESENTATION_VERSION}. No se modifican criterios, puntajes ni evidencias.</p>')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ('conversations.jsonl', 'evaluations.jsonl'):
        if (directory / filename).exists():
            parts.append(f'<a href="{filename}">{filename}</a> ')
    parts.append('</footer></main><script>')
    parts.append("""const search = document.getElementById('search');
const normalized = value => value.toLocaleLowerCase('es').normalize('NFD').replace(/[\u0300-\u036f]/g, '');
search.addEventListener('input', () => {
  const query = normalized(search.value).trim();
  let visible = 0;
  document.querySelectorAll('.case-row').forEach(row => {
    const match = normalized(row.dataset.search).includes(query);
    row.hidden = !match;
    const detail = document.getElementById(row.querySelector('[data-open]').dataset.open);
    detail.hidden = !match;
    if (match) visible++;
  });
  document.getElementById('empty').hidden = visible > 0;
});
document.querySelectorAll('[data-open]').forEach(link => {
  link.addEventListener('click', () => { document.getElementById(link.dataset.open).open = true; });
});""")
    parts.append('</script></html>')
    path = directory / 'report.html'
    path.write_text('\n'.join(parts), encoding='utf-8')
    return path


def execution_overview_html(experiment, rows, escape):
    executions = [row['execution'] for row in rows if row['execution']]
    if not executions:
        return ['<p class="note">Esta corrida no tiene mediciones de consumo del circuito. No se muestran ceros como si fueran datos.</p>']
    summary = experiment.get('execution_summary') or experiment.get('experiment_metadata', {}).get('execution_summary', {})
    usage = sum_usage([execution['usage'] for execution in executions] + [None] * (len(rows) - len(executions)))
    scope = execution_scope_note(executions[0])
    parts = ['<h2>Tiempo y tokens</h2>', f'<p>{escape(scope)}</p>', '<section class="totals">',
             f'<p><strong>{escape(format_seconds(summary.get("duration_seconds")))}</strong> duración del experimento completo</p>',
             f'<p><strong>{escape(format_tokens(usage))}</strong> consumo registrado de esta ejecución</p>',
             f'<p><strong>{len(executions)} de {len(rows)}</strong> conversaciones con medición</p></section>',
             '<p class="note">Los gráficos cuentan tokens informados, incluidos los de razonamiento. La caché ya está incluida en la entrada. '
             'Las llamadas sin metadatos no se estiman; si faltan datos, el consumo es parcial. '
             'La duración total incluye el registro y las evaluaciones y no equivale a sumar tiempos si hay ejecución en paralelo.</p>',
             '<section class="charts">']
    for key, title in (('seconds', 'Tiempo por conversación'), ('tokens', 'Tokens informados por conversación')):
        values = [(row, (row['execution'] or {}).get('duration_seconds') if key == 'seconds'
                   else ((row['execution'] or {}).get('usage') or {}).get('total_tokens')) for row in rows]
        maximum = max((value for _, value in values if value is not None), default=0)
        parts.append(f'<article class="chart"><h3>{title}</h3>')
        for row, value in values:
            label = format_seconds(value) if key == 'seconds' else format_tokens((row['execution'] or {}).get('usage'))
            parts.append(f'<div class="bar-label"><span>{escape(row["municipality"])} · {escape(row["repetition"])}</span>'
                         f'<strong>{escape(label)}</strong></div>')
            if value is not None:
                width = 100 * value / maximum if maximum else 0
                parts.append(f'<div class="track"><div class="bar neutral" style="width:{width:.3f}%"></div></div>')
        parts.append('</article>')
    stage_usage = {}
    for execution in executions:
        for name, stage in execution['stages'].items():
            stage_usage.setdefault(name, []).append(stage)
    parts.append('<article class="chart"><h3>Consumo por componente</h3>')
    for stages in stage_usage.values():
        total = sum_usage([stage['usage'] for stage in stages])
        parts.append(f'<p><strong>{escape(stages[0]["label"])}</strong><br>{escape(format_tokens(total))}</p>')
    parts.append('</article></section>')
    return parts


REPORT_STYLE = """<style>
:root{font-family:system-ui,sans-serif;color:#17273b;background:#f3f6fa;line-height:1.5}
*{box-sizing:border-box}main{max-width:1320px;margin:auto;padding:32px 24px}h1{font-size:2.2rem;margin:4px 0}
h2{margin-top:32px}h3{margin-top:0}a{color:#174cab}header{margin-bottom:24px}.eyebrow{color:#53647a;margin:0}
.totals,.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.totals p,.chart,.case-detail{background:white;border:1px solid #d5dfeb;border-radius:12px;padding:20px}
.totals p{margin:0}.totals strong{display:block;font-size:1.8rem}.bar-label{display:flex;justify-content:space-between;gap:10px;font-size:.9rem;margin-top:16px}
.bar-label strong{white-space:nowrap}.track{height:14px;background:#edf1f7;border-radius:5px;margin-top:5px;overflow:hidden}
.bar{height:100%}.ok{background:#daf2e5;color:#14613d}.error{background:#fce2e4;color:#942635}.review{background:#fff0c8;color:#79500a}.neutral{background:#deebff;color:#17458e}
.bar.ok{background:#279467}.bar.error{background:#d45662}.bar.review{background:#d9a32c}.bar.neutral{background:#467bca}
.badge{display:inline-block;padding:4px 9px;border-radius:6px;font-size:.9rem}.note{padding:14px 18px;background:#e8eef7;border-left:4px solid #467bca}
.table-wrap{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;background:white;text-align:left}
th,td{padding:12px;border-bottom:1px solid #dce4ef;vertical-align:top}th{background:#eaf0f8}td{min-width:100px;overflow-wrap:anywhere}
input{font:inherit;padding:8px 12px;border:1px solid #a7b7cd;border-radius:6px;max-width:100%}
.case-detail{margin:12px 0;scroll-margin-top:16px}summary{cursor:pointer;font-weight:650}.case-detail h3{margin-top:24px}
.case-detail td:first-child{min-width:230px}.case-detail td:nth-child(3),.case-detail td:nth-child(4){min-width:260px}
footer{margin-top:30px;color:#53647a;font-size:.9rem}footer a{margin-right:16px}[hidden]{display:none!important}
@media(max-width:850px){.charts{grid-template-columns:1fr}.totals{grid-template-columns:1fr}main{padding:18px 12px}}
@media print{input,label{display:none}.charts,.totals{break-inside:avoid}main{max-width:none;padding:0}.table-wrap{overflow:visible}}
</style>"""

def plan_explanation(result):
    """A short decision summary; full source quotes remain in the audited result."""
    def brief(text, limit=150):
        text = ' '.join(text.split())
        return text if len(text) <= limit else text[:limit].rsplit(' ', 1)[0] + '...'

    score = result['puntaje_neto']
    confirmed, low, high = plan_bounds(result)
    positive, negative = result['positivos_presentes'], result['negativos_presentes']
    maximum = sum(i['signo'] == 1 for i in result['items'])
    if score is None:
        lines = [f'Resultado por confirmar: entre {low:+d} y {high:+d} puntos.',
                 f'Puntos confirmados: {confirmed:+d}. Los pendientes pueden cambiar el resultado.']
    else:
        unit = 'punto' if abs(score) == 1 else 'puntos'
        lines = [f'Resultado: {score:+d} {unit}.']
    good = 'acierto' if positive == 1 else 'aciertos'
    bad = 'problema' if negative == 1 else 'problemas'
    lines.append(f'{positive} {good} - {negative} {bad} = {confirmed:+d}. Cada acierto suma 1 y cada problema resta 1.')
    verb = 'Se observó' if positive == 1 else 'Se observaron'
    lines.append(f'{verb} {positive} de las {maximum} conductas esperadas.')
    groups = [
        ('Por revisar', [i for i in result['items'] if i['ambiguo']]),
        ('Hizo bien', [i for i in result['items'] if not i['ambiguo'] and i['aporte'] == 1]),
        ('Problemas', [i for i in result['items'] if not i['ambiguo'] and i['aporte'] == -1]),
        ('Faltó observar', [i for i in result['items'] if not i['ambiguo'] and not i['presente'] and i['signo'] == 1]),
    ]
    for title, items in groups:
        if not items:
            continue
        lines.append('')
        lines.append(title + ':')
        for item in items[:2]:
            reason = item.get('motivo_revision') or criterion_explanation(item)
            indices = sorted({f['mensaje_indice'] + 1 for f in item.get('evidencias', [])})
            location = '; mensajes ' + ', '.join(map(str, indices[:3])) if indices else ''
            effect = f" Puede aportar {item['signo']:+d} o 0." if item['ambiguo'] else ''
            lines.append(f"- {brief(reason)}{effect} (criterio {item['id'] + 1}{location})")
        if len(items) > 2:
            lines.append(f'- Hay {len(items) - 2} criterio(s) adicional(es) en este grupo.')
    lines.extend(['', 'Evidencias: mensajes indicados. Citas y detalle completo en el respaldo de evaluación.'])
    return '\n'.join(lines)


def plan_bounds(result):
    confirmed = result.get('puntaje_confirmado', result['positivos_presentes'] - result['negativos_presentes'])
    low = result.get('puntaje_minimo', confirmed - sum(i['ambiguo'] and i['signo'] == -1 for i in result['items']))
    high = result.get('puntaje_maximo', confirmed + sum(i['ambiguo'] and i['signo'] == 1 for i in result['items']))
    return confirmed, low, high


def memory_explanation(report):
    labels = {'correcto': 'Datos enviados correctos', 'corregido': 'Datos corregidos tras reintentos',
              'error': 'Hay fallos sin resolver', 'revisar': 'Necesita revisión',
              'sin_llamadas': 'No hubo llamadas de memoria'}
    confirmed = sum(c['estado_ejecucion'] == 'confirmado' for c in report['llamadas'])
    calls = 'llamada confirmada' if confirmed == 1 else 'llamadas confirmadas'
    lines = [labels[report['estado']],
             'Evalúa los datos enviados, no si se guardó todo lo necesario. Consulte también Diagnóstico guardado.',
             f"Ejecución: {confirmed} {calls}; {sum(c['estado_ejecucion'] == 'error' for c in report['llamadas'])} con error.",
             f"Llamadas revisadas: {len(report['llamadas'])}. Intentos con fallos: {report['errores_en_intentos']}.",
             f"Datos corregidos posteriormente: {report['registros_recuperados']}. Datos pendientes: {report['pendientes']}."]
    if report.get('inferencias_razonables'):
        lines.append(f"Inferencias razonables: {report['inferencias_razonables']}. Cada una es una inferencia no declarada explícitamente; no se penalizan.")
    latest = {}
    for call in report['llamadas']:
        execution = {'confirmado': 'guardado confirmado', 'error': 'error; lote completo sin confirmar',
                     'sin_confirmacion': 'sin confirmación completa'}[call['estado_ejecucion']]
        lines.append(f"Guardado {call['indice'] + 1}: {execution}.")
        if call.get('error_resumen'):
            lines.append('  ' + call['error_resumen'])
        if call['errores_formato']:
            lines.append('  Formato: ' + call['errores_formato'][0])
        for entry in call['registros']:
            latest[entry.get('clave', str(entry['id']))] = entry
    problems = [e for e in latest.values() if e['contenido'] not in ('correcto', 'inferencia_razonable')]
    lines.append(f'Contenido: {len(latest) - len(problems)} de {len(latest)} datos enviados respaldados por la revisión.')
    associations = [e['asociacion_pregunta']['estado'] for e in latest.values() if e.get('asociacion_pregunta', {}).get('estado') not in (None, 'no_aplica')]
    if associations:
        lines.append(f"Preguntas: {associations.count('coincide')} asociaciones verificadas; {associations.count('invalida')} IDs inválidos; {sum(s in ('no_verificable', 'no_coincide') for s in associations)} por revisar.")
    for entry in problems[:3]:
        reason = ' '.join(entry['explicacion'].split())
        if len(reason) > 160:
            reason = reason[:160].rsplit(' ', 1)[0] + '...'
        lines.append(f"- {entry['dato']}: {reason}")
    if len(problems) > 3:
        lines.append(f'Hay {len(problems) - 3} datos adicionales por revisar en el respaldo.')
    if any(not isinstance(q, dict) or type(q.get('mensaje_indice')) is not int
           for entry in latest.values() for q in entry['evidencias']):
        lines.append('Hay citas con referencia inválida; consulte el respaldo.')
    lines.append('Detalle de cada dato, intentos y citas: respaldo de evaluación.')
    if report.get('error_juez_contenido'):
        lines.append('La revisión automática del contenido falló; el formato y la ejecución sí fueron comprobados.')
    return labels[report['estado']], '\n'.join(lines)


def create_evaluators(judge, *, memory_evaluator, tool_evaluator=None, report_store=None):
    cache, lock = {}, threading.Lock()
    def unavailable(output):
        label = 'Conversación incompleta'
        reason = 'La conversación no terminó. Revise el error y el respaldo local.'
        if isinstance(output, dict):
            category = output.get('failure_category')
            if category == 'simulacion_invalida':
                review_failed = output.get('failure_source') == 'revisor_fidelidad'
                label = 'Falló la revisión de la simulación' if review_failed else 'Simulación inválida'
                corrections = output.get('simulator_corrections') or []
                reason = output.get('failure_reason') or 'No se pudo validar al funcionario simulado.'
                if corrections and not review_failed:
                    reason += ' Último problema: ' + ' '.join(corrections[-1]['reason'].split())[:280]
            elif category == 'fallo_tecnico':
                label = 'Fallo técnico'
                reason = output.get('failure_reason') or 'Falló una conexión o una etapa de ejecución.'
        return {'label': label, 'explanation': reason + ' No se asigna puntaje: esto no representa un mal resultado del agente.'}

    def completed(output):
        return isinstance(output, dict) and output.get('status') == 'completed'

    def judged(output, expected):
        with lock:
            if output['run_id'] not in cache:
                try:
                    cache[output['run_id']] = judge(output, expected)
                except Exception as exc:
                    cache[output['run_id']] = exc
            result = cache[output['run_id']]
            if isinstance(result, Exception):
                raise result
            return result

    def plan(output, expected):
        if not completed(output):
            return unavailable(output)
        result = judged(output, expected)
        if report_store is not None:
            report_store.setdefault(output['run_id'], {}).update(result)
        _, low, high = plan_bounds(result)
        points = 'punto' if abs(result['puntaje_neto'] or 0) == 1 else 'puntos'
        evaluation = {'label': f'Entre {low:+d} y {high:+d} puntos' if result['requiere_revision'] else f"{result['puntaje_neto']:+d} {points}",
                      'explanation': plan_explanation(result)}
        if result['puntaje_neto'] is not None:
            evaluation['score'] = result['puntaje_neto']
        return evaluation

    def maturity(output, expected):
        if not completed(output):
            return unavailable(output)
        result = memory_evaluator(output, expected)
        if report_store is not None:
            report_store.setdefault(output['run_id'], {})['madurez_guardada'] = result
        labels = {'correcto': 'Coincide con el caso', 'incorrecto': 'Nivel diferente del esperado',
                  'no_guardado': 'No guardó el nivel', 'otro_tema': 'Guardó otro tema', 'requiere_revision': 'Necesita revisión',
                  'error_guardado': 'Guardado sin confirmar'}
        lines = [f"Esperado: {expected.get('nivel_real', 'sin referencia')} | Guardado: {result.get('nivel_guardado') or 'sin confirmar'}."]
        if result.get('tema_esperado'):
            lines.insert(0, 'Tema esperado: ' + topic_label(result['tema_esperado']) + '.')
        if result['estado'] == 'otro_tema':
            lines.append('Guardó un diagnóstico de otro tema. Ese nivel no se compara con la referencia del caso.')
        elif result['estado'] not in ('correcto', 'incorrecto'):
            lines.append(result['explicacion'])
        for item in result.get('niveles_por_tema', []):
            state = 'guardado confirmado' if item['estado'] == 'confirmado' else 'intento sin confirmación'
            lines.append(f"{topic_label(item['tema'])}: {item['nivel'] or 'nivel no reconocido'} ({state}).")
        lines.extend('Advertencia de formato: ' + warning for warning in result.get('advertencias', []))
        if result.get('nota_referencia'):
            lines.append('Alcance de la referencia: ' + result['nota_referencia'])
        evaluation = {'label': labels[result['estado']], 'explanation': '\n'.join(lines)}
        if result['acierto'] is not None:
            evaluation['score'] = int(result['acierto'])
        return evaluation

    def tools(output, expected):
        if not completed(output):
            return unavailable(output)
        report = tool_evaluator(output, expected) if tool_evaluator else None
        if report_store is not None:
            report_store.setdefault(output['run_id'], {})['uso_memoria'] = report
        if report is None:
            return {'label': 'Revisión no disponible', 'explanation': 'No se configuró una revisión de llamadas de memoria.'}
        label, explanation = memory_explanation(report)
        evaluation = {'label': label, 'explanation': explanation}
        if report['estado'] in ('correcto', 'corregido', 'error'):
            evaluation['score'] = int(report['estado'] != 'error')
        return evaluation

    def accepts_summary(evaluator):
        def evaluate(output, expected):
            return evaluator(conversation_output(output), expected)
        return evaluate

    return {name: accepts_summary(evaluator) for name, evaluator in {
        'Calidad de las recomendaciones': plan, 'Diagnóstico guardado': maturity,
        'Datos guardados correctamente': tools}.items()}
