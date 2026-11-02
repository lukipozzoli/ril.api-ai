"""Three readable Phoenix results; full criterion/call detail stays in explanations."""

import html
import json
import threading

PRESENTATION_VERSION = 'phoenix-summary-v6'


def conversation_output(output):
    """Accept both historical raw conversations and the presentation envelope."""
    if (isinstance(output, dict) and output.get('type') == 'education_evaluation_summary'
            and isinstance(output.get('conversation'), dict)):
        return output['conversation']
    return output


def summary_output(conversation, evaluations, municipality, assessment=None):
    """Phoenix previews messages; keep this display message outside RIL's history."""
    lines = [f'**Resultado de evaluación · {municipality}**', '']
    if conversation.get('status') != 'completed':
        result = next(iter(evaluations.values()))
        lines.extend([f"**{result['label']}**", result['explanation']])
    else:
        for name, title, prefixes in [
            ('Calidad de las recomendaciones', 'Plan', ('Se observaron ', 'Se observó ')),
            ('Diagnóstico guardado', 'Diagnóstico', ('Esperado:',)),
            ('Datos guardados correctamente', 'Memoria', ('Ejecución:', 'Contenido:')),
        ]:
            result = evaluations[name]
            lines.append(f"**{title}:** {result['label']}.")
            details = result['explanation'].splitlines()
            lines.extend(line for line in details if line.startswith(prefixes))
            if result.get('error_type'):
                lines.append('No se pudo completar esta evaluación; consulte su columna de resultados.')
            lines.append('')
        if assessment is not None:
            lines.extend(assessment_details(assessment, evaluations))
    lines.extend(['', 'La conversación completa y los eventos se conservan en el JSON de la salida.',
                  'Este resumen corresponde a la evaluación original; las reevaluaciones se consultan en las columnas de resultados.'])
    return {
        'type': 'education_evaluation_summary',
        'presentation_version': PRESENTATION_VERSION,
        'messages': [{'role': 'assistant', 'name': 'evaluador_educacion', 'content': '\n'.join(lines)}],
        'conversation': conversation,
        'evaluations': evaluations,
        'assessment': assessment,
    }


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
            status = ('Por verificar' if item['ambiguo'] else
                      ('Cumple' if item['presente'] else 'No se observó') if item['signo'] == 1 else
                      ('Problema detectado' if item['presente'] else 'Problema no observado'))
            contribution = f"Pendiente: 0 o {item['signo']:+d}" if item['ambiguo'] else f"{item['aporte']:+d}"
            reason = item['explicacion']
            if item.get('motivo_revision') and item['motivo_revision'] != reason:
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
        lines.extend(['', '| Dato | Valor enviado | Contenido | Por qué | Evidencia |',
                      '| --- | --- | --- | --- | --- |'])
        for entry in call['registros']:
            sent = '; '.join(f"{field_labels.get(key, key.replace('_', ' '))}: " +
                             (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
                             for key, value in entry['enviado'].items())
            empty = ('Referencia del caso para el tema evaluado.' if entry['tipo'] == 'nivel_madurez'
                     and entry['contenido'] in ('correcto', 'contradictorio') else 'Sin cita válida disponible.')
            row = [entry['dato'], sent, content_labels[entry['contenido']], entry['explicacion'],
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
            reason = item.get('motivo_revision') or item['explicacion']
            if title == 'Faltó observar':
                reason = item['texto']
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
