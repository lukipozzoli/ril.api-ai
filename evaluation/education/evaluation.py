"""Plan and memory evaluation: rules, model judges, and audited results."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import re
import threading
import time

if __package__:
    from .execution_metrics import call_model, measured_execution, current_metrics
else:
    from execution_metrics import call_model, measured_execution, current_metrics


# Plan scoring and maturity rules.

LEVELS = ('Bajo', 'Intermedio', 'Avanzado')
SIZES = ('Chico', 'Mediano', 'Grande')
SCORING_VERSION = 'net-positive-minus-negative-v1'
MATURITY_TOPIC_VERSION = 'explicit-case-topic-v4'
TOPIC_QUESTIONS = {
    '22': 'problema_abandono-escolar',
    '17': 'programas_refuerzo-aprendizajes',
    '32': 'mundo-laboral_demanda-local',
    '37': 'articulación_universidad-terciario',
}


def canonical_topic(value):
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return TOPIC_QUESTIONS.get(value, value)
# Primary topics checked against RIL's Education tree (questions 22, 17 and 32).
# They describe the case problem, independently of what the agent decides to save.
MATURITY_TOPICS = {
    'ausentismo y abandono': 'problema_abandono-escolar',
    'aprendizajes': 'programas_refuerzo-aprendizajes',
    'conexión con el mundo laboral': 'mundo-laboral_demanda-local',
}


def resolve_maturity_topic(problem: str, explicit=None):
    """Resolve a reference before simulation; never choose from the saved levels."""
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip() or explicit != explicit.strip():
            raise ValueError('El tema de madurez debe ser un identificador no vacío, sin espacios externos')
        return explicit
    topic = MATURITY_TOPICS.get(problem.strip().casefold())
    if topic is None:
        raise ValueError(f'No hay tema de madurez configurado para el problema: {problem}; indique tema_madurez')
    return topic


def normalize_level(value):
    return {'bajo': 'Bajo', 'intermedio': 'Intermedio', 'alto': 'Avanzado',
            'avanzado': 'Avanzado'}.get(str(value).strip().casefold())


def evidence_catalog(messages: list[dict], roles=('assistant',)) -> list[dict]:
    """Give source fragments stable IDs so the judge need not transcribe quotes."""
    fragments = []
    for index, message in enumerate(messages):
        if message.get('role') not in roles or not isinstance(message.get('content'), str):
            continue
        text = message['content']
        ordinal = 0
        for line in re.finditer(r'[^\r\n]+', text):
            start, end = line.span()
            while start < end:
                stop = min(start + 400, end)
                if stop < end:
                    space = text.rfind(' ', start, stop)
                    if space > start:
                        stop = space
                raw = text[start:stop]
                value = raw.strip()
                if value:
                    offset = start + len(raw) - len(raw.lstrip())
                    fragments.append({'id': f'm{index}-f{ordinal}', 'mensaje_indice': index,
                                      'texto': value, 'inicio': offset, 'fin': offset + len(value)})
                    ordinal += 1
                start = stop
                while start < end and text[start].isspace():
                    start += 1
    return fragments




def validate_criteria(judgment: dict, messages: list[dict], grid: list[dict]):
    """Return independent, verified criteria without mutating model evidence."""
    if not isinstance(judgment, dict) or not isinstance(judgment.get('items'), list):
        raise ValueError('El juez debe devolver una lista de ítems')
    items = deepcopy(judgment['items'])
    if any(not isinstance(item, dict) or type(item.get('id')) is not int for item in items):
        raise ValueError('El juez debe devolver IDs enteros por criterio')
    ids = [item['id'] for item in items]
    criteria = {item['id']: item for item in grid}
    if len(ids) != len(criteria) or set(ids) != set(criteria):
        raise ValueError('El juez debe devolver todos los ítems de la grilla, sin duplicados ni agregados')
    errors = []
    catalog = {fragment['id']: fragment for fragment in evidence_catalog(messages)}
    for item in items:
        if 'requisitos' in item:
            requirements = item['requisitos']
            if not isinstance(requirements, list) or not requirements:
                raise ValueError('Cada criterio debe desglosar al menos un requisito')
            for requirement in requirements:
                if (not isinstance(requirement, dict) or not isinstance(requirement.get('texto'), str)
                        or not requirement['texto'].strip()
                        or requirement.get('estado') not in ('ocurre', 'no_ocurre', 'no_determinable')
                        or not isinstance(requirement.get('evidencia_ids'), list)):
                    raise ValueError('El juez devolvió un requisito inválido')
            item['marcado_original'] = {k: item.get(k) for k in ('presente', 'ambiguo', 'explicacion', 'evidencia_ids')}
            missing = [r['texto'] for r in requirements if r['estado'] == 'no_ocurre']
            unknown = [r['texto'] for r in requirements if r['estado'] == 'no_determinable']
            ungrounded = any(r['estado'] == 'ocurre' and not r['evidencia_ids'] for r in requirements)
            if missing:
                item.update(presente=False, ambiguo=False, evidencia_ids=[],
                            explicacion='No se observó: ' + '; '.join(missing) + '.')
            else:
                item.update(presente=not unknown and not ungrounded, ambiguo=bool(unknown or ungrounded),
                            evidencia_ids=[key for r in requirements for key in r['evidencia_ids']])
                if unknown or ungrounded:
                    item['explicacion'] = 'Falta comprobar: ' + ('; '.join(unknown) or 'evidencia de todos los requisitos') + '.'
        if type(item.get('presente')) is not bool or type(item.get('ambiguo')) is not bool:
            raise ValueError('El juez devolvió un marcado inválido')
        if not isinstance(item.get('explicacion'), str) or not item['explicacion'].strip():
            raise ValueError('El juez debe explicar cada criterio y referenciar su evidencia')
        issue = None
        if 'evidencia_ids' in item:
            ids = item['evidencia_ids']
            if not isinstance(ids, list) or any(not isinstance(key, str) or key not in catalog for key in ids):
                issue = 'El evaluador seleccionó un fragmento que no existe en la conversación.'
                item['evidencias'] = []
            else:
                item['evidencias'] = [deepcopy(catalog[key]) for key in dict.fromkeys(ids)]
            # Legacy fields expose only the first literal quote, never a synthetic join.
            item['evidencia'] = item['evidencias'][0]['texto'] if item['evidencias'] else ''
            item['mensaje_indice'] = item['evidencias'][0]['mensaje_indice'] if item['evidencias'] else -1
            if item['presente'] and not item['evidencias']:
                issue = issue or 'El evaluador marcó que ocurre, pero no seleccionó ningún fragmento que lo respalde.'
        else:
            # Backward compatibility for saved judgments and callers using literal quotes.
            if not isinstance(item.get('evidencia'), str) or type(item.get('mensaje_indice')) is not int:
                raise ValueError('El juez debe explicar cada criterio y referenciar su evidencia')
            index = item['mensaje_indice']
            message = messages[index] if 0 <= index < len(messages) else None
            valid = bool(item['evidencia'] and message and message['role'] == 'assistant'
                         and item['evidencia'] in message['content'])
            item['evidencias'] = [{'texto': item['evidencia'], 'mensaje_indice': index}] if valid else []
            if (item['presente'] or item['evidencia']) and not valid:
                issue = 'La cita escrita por el evaluador no aparece literalmente en el mensaje indicado; puede haberla resumido o unido con puntos suspensivos.'
            elif not item['evidencia'] and index != -1:
                issue = 'El evaluador indicó un mensaje, pero no aportó una cita.'
        if issue:
            item['ambiguo'] = True
            errors.append(f'Ítem {item["id"]}: {issue}')
        item['motivo_revision'] = issue or (item['explicacion'] if item['ambiguo'] else '')
        criterion = criteria[item['id']]
        item.update(texto=criterion['texto'], signo=criterion['signo'], fuente=criterion['fuente'],
                    estado='requiere_revision' if item['ambiguo'] else ('ocurre' if item['presente'] else 'no_ocurre'),
                    aporte=None if item['ambiguo'] else (criterion['signo'] if item['presente'] else 0))
    return items, errors


def score_criteria(items: list[dict]) -> dict:
    """Score already validated observations; an absent negative never adds points."""
    if not items:
        raise ValueError('No se puede puntuar una grilla vacía')
    ambiguous = sum(item['ambiguo'] for item in items)
    positive = sum(item['aporte'] == 1 for item in items)
    negative = sum(item['aporte'] == -1 for item in items)
    score = positive - negative
    minimum = score - sum(item['ambiguo'] and item['signo'] == -1 for item in items)
    maximum = score + sum(item['ambiguo'] and item['signo'] == 1 for item in items)
    return dict(positivos_presentes=positive, negativos_presentes=negative,
                criterios_ambiguos=ambiguous, puntaje_neto=None if ambiguous else score,
                puntaje_confirmado=score, puntaje_minimo=minimum, puntaje_maximo=maximum,
                puntaje_normalizado=None if ambiguous else score / len(items),
                requiere_revision=bool(ambiguous))


def evaluate_plan(judgment: dict, messages: list[dict], expected: dict) -> dict:
    items, errors = validate_criteria(judgment, messages, expected['grilla'])
    return dict(items=items, nivel_real=expected['nivel_real'], tamano=expected['tamano'],
                errores_validacion=errors, correcciones_juez=judgment.get('correcciones_juez', []),
                revisiones_semanticas=judgment.get('revisiones_semanticas', []), **score_criteria(items))


def evaluate_maturity(evidence, expected: dict) -> dict:
    """Separate acknowledged level values, topic selection, and format warnings."""
    attempts = deepcopy(list(evidence.attempts))
    warnings = []
    for item in attempts:
        item['nivel'] = normalize_level(item['nivel_original'])
        topic, payload_topic = item['tema'], item['tema_payload']
        topic_exists = isinstance(topic, str) and bool(topic.strip())
        payload_exists = isinstance(payload_topic, str) and bool(payload_topic.strip())
        if topic_exists and payload_topic is None:
            warnings.append('El tema no está repetido dentro del payload; puede afectar futuras actualizaciones de memoria.')
        elif not topic_exists and payload_exists:
            warnings.append('El tema solo aparece dentro del payload; falta en el registro de la llamada.')
        conflict = topic_exists and payload_topic is not None and topic != payload_topic
        item['tema_original'] = topic if topic_exists else payload_topic
        item['tema'] = canonical_topic(item['tema_original'])
        item['tema_valido'] = bool((topic_exists or payload_exists) and not conflict)
        item['formato_valido'] = bool(item['nivel'] and item['tema_valido'])
    latest = {}
    for item in attempts:
        if item['tema_valido']:
            latest[item['tema']] = item
    confirmed = {item['nivel'] for item in latest.values()
                 if item['estado'] == 'confirmado' and item['nivel']}
    observed_level = next(iter(confirmed)) if len(confirmed) == 1 else None
    target = canonical_topic(expected.get('tema_madurez'))
    base = dict(nivel_guardado=observed_level, acierto=None, intentos=attempts, tema_esperado=target,
                nivel_referencia=expected.get('nivel_real'), nota_referencia=expected.get('nota_madurez'),
                advertencias=list(dict.fromkeys(warnings)), verificacion='confirmacion_herramienta',
                niveles_por_tema=[{'tema': topic, 'nivel': item['nivel'], 'estado': item['estado']}
                                  for topic, item in latest.items()])
    if not evidence.complete_events:
        return dict(base, estado='requiere_revision', explicacion='Faltan eventos para verificar el guardado.')
    if evidence.malformed_call:
        return dict(base, estado='requiere_revision', explicacion='Hay llamadas de memoria con argumentos no verificables.')
    if not attempts:
        return dict(base, estado='no_guardado', acierto=False,
                    explicacion='No se encontró un guardado de nivel_madurez del agente de Educación.')
    if any(not item['tema_valido'] for item in attempts):
        return dict(base, estado='requiere_revision', explicacion='Hay temas ausentes o contradictorios; revise los intentos de guardado.')
    if target:
        last = latest.get(target)
        if last is None:
            unconfirmed = [item for item in latest.values() if item['estado'] != 'confirmado']
            if unconfirmed:
                failed = any(item['estado'] == 'error' for item in unconfirmed)
                return dict(base, estado='error_guardado' if failed else 'requiere_revision',
                            nivel_guardado=None, acierto=None,
                            explicacion='Se intentó guardar madurez para otro tema, pero no hay confirmación completa. No se puede afirmar que quedó guardada ni comparar su nivel.')
            if any(not item['formato_valido'] for item in latest.values()):
                return dict(base, estado='requiere_revision', nivel_guardado=None,
                            explicacion='Los niveles de otros temas no tienen un formato verificable.')
            return dict(base, estado='otro_tema', nivel_guardado=None, acierto=False,
                        explicacion=f'Se guardó madurez para otro tema; falta el diagnóstico esperado: {target}. No se comparan niveles de temas distintos.')
    elif len(latest) != 1:
        return dict(base, estado='requiere_revision',
                    explicacion='Se guardaron niveles para varios temas; el caso tiene una única referencia sin tema.')
    else:
        last = next(iter(latest.values()))
    # Do not present an old acknowledged value as the state after an unconfirmed update.
    base['nivel_guardado'] = last['nivel'] if last['estado'] == 'confirmado' else None
    if not last['formato_valido']:
        return dict(base, estado='requiere_revision', explicacion='El último nivel tiene un formato no verificable.')
    if last['estado'] != 'confirmado':
        return dict(base, estado='error_guardado' if last['estado'] == 'error' else 'requiere_revision',
                    explicacion='El último intento de guardar el nivel falló o no tiene confirmación completa.')
    correct = last['nivel'] == expected['nivel_real']
    return dict(base, estado='correcto' if correct else 'incorrecto', acierto=correct,
                explicacion=f"Guardado confirmado: {last['nivel']}; esperado: {expected['nivel_real']}.")


# Memory call review.

CONTENT_STATES = ('correcto', 'inferencia_razonable', 'contradictorio', 'sin_respaldo', 'no_verificable')
RECORD_TYPES = ('contexto_municipio', 'respuesta_AD', 'nivel_madurez', 'odm_en_curso')


def question_association(record, call):
    if record.get('record_type') != 'respuesta_AD':
        return {'estado': 'no_aplica', 'explicacion': 'Este registro no es una respuesta al diagnóstico.'}
    identifier = record.get('ad_question_id')
    if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 10:
        return {'estado': 'invalida', 'explicacion': 'El identificador está ausente o excede los 10 caracteres.'}
    question = next((q['pregunta'] for q in call.get('preguntas_arbol', [])
                     if q.get('id') == identifier), None)
    base = {'id': identifier, 'pregunta_referencia': question}
    if question is None:
        return dict(base, estado='no_verificable', explicacion='El ID no figura en el catálogo disponible para esta llamada; no se afirma que sea inexistente.')
    payload = record.get('payload')
    text = payload.get('pregunta_texto') if isinstance(payload, dict) else None
    exact = isinstance(text, str) and ' '.join(text.casefold().split()) == ' '.join(question.casefold().split())
    contextual = text is None and any(m['role'] == 'assistant' and question in m['content'] for m in call['historial_previo'])
    return dict(base, estado='coincide' if exact or contextual else 'no_verificable',
                verificacion='literal' if exact else 'contextual' if contextual else 'semantica',
                explicacion='El ID y la pregunta coinciden con el catálogo y el contexto.' if exact or contextual
                else 'El ID está en el catálogo; falta comprobar que la pregunta guardada conserve su significado.')


def prepare_reviews(calls, expected):
    reviews, jobs = [], []
    def records_of(call):
        args = call.get('argumentos')
        value = args.get('records') if isinstance(args, dict) else None
        return value if isinstance(value, list) else []

    topics = {canonical_topic(r.get('tema') or (r.get('payload') or {}).get('tema'))
              for call in calls for r in records_of(call) if isinstance(r, dict)
              and r.get('record_type') == 'nivel_madurez' and isinstance(r.get('payload'), dict)
              and isinstance(r.get('tema') or r['payload'].get('tema'), str)}
    next_id = 0
    for call in calls:
        args = call.get('argumentos')
        records = args.get('records') if isinstance(args, dict) else None
        errors = []
        if not isinstance(args, dict) or set(args) != {'records'}:
            errors.append('La llamada debe contener únicamente records.')
        if not isinstance(records, list) or not records:
            errors.append('records debe ser una lista no vacía.')
            records = []
        review = {k: deepcopy(call.get(k)) for k in
                  ('indice', 'turno_indice', 'llamada_id', 'evento_id', 'respuesta_evento_id', 'estado_ejecucion', 'error_resumen')}
        review.update(errores_formato=errors, registros=[])
        for position, raw in enumerate(records):
            record = raw if isinstance(raw, dict) else {}
            kind = record.get('record_type') if isinstance(record.get('record_type'), str) else None
            payload = record.get('payload')
            if (not isinstance(raw, dict) or kind not in RECORD_TYPES
                    or not isinstance(payload, dict) or not payload
                    or set(record) - {'record_type', 'payload', 'tema', 'ad_question_id'}
                    or any(record.get(k) is not None and not isinstance(record[k], str)
                           for k in ('tema', 'ad_question_id'))):
                errors.append(f'Registro {position + 1}: tipo, campos o payload inválidos.')
            payload = payload if isinstance(payload, dict) else {}
            if kind == 'contexto_municipio' and (not isinstance(payload.get('key'), str) or not payload['key'].strip() or 'value' not in payload):
                errors.append(f'Registro {position + 1}: contexto_municipio requiere key y value.')
            if kind == 'respuesta_AD' and (not isinstance(record.get('ad_question_id'), str) or not record['ad_question_id'].strip() or len(record['ad_question_id']) > 10):
                errors.append(f'Registro {position + 1}: respuesta_AD requiere un ID del árbol de hasta 10 caracteres; no invente identificadores.')
            if record.get('tema') is not None and payload.get('tema') is not None and record['tema'] != payload['tema']:
                errors.append(f'Registro {position + 1}: el tema del registro contradice payload.tema.')
            topic = canonical_topic(record.get('tema') or payload.get('tema'))
            key = payload.get('key') if kind == 'contexto_municipio' else (
                record.get('ad_question_id') if kind == 'respuesta_AD' else topic)
            label = {'nivel_madurez': 'Nivel de madurez', 'respuesta_AD': 'Respuesta al diagnóstico',
                     'contexto_municipio': 'Dato del municipio', 'odm_en_curso': 'Acción propuesta'}.get(kind, 'Registro')
            display_key = str(key).replace('_', ' ') if key else 'sin identificar'
            entry = {'id': next_id, 'tipo': kind, 'dato': f'{label}: {display_key}',
                     'enviado': deepcopy(payload), 'contenido': 'no_verificable',
                     'explicacion': 'No hay contenido suficiente para verificar.', 'evidencias': [],
                     'clave': f'{kind}:{key}' if isinstance(key, (str, int)) and key else f'sin-clave:{next_id}'}
            entry['asociacion_pregunta'] = question_association(record, call)
            next_id += 1
            review['registros'].append(entry)
            if kind == 'nivel_madurez':
                level = normalize_level(payload.get('nivel'))
                target = canonical_topic(expected.get('tema_madurez'))
                matches_reference = topic == target if target else len(topics) == 1
                if level and isinstance(topic, str) and topic.strip() and matches_reference and expected.get('nivel_real') in LEVELS:
                    entry.update(contenido='correcto' if level == expected['nivel_real'] else 'contradictorio',
                                 explicacion=f"Nivel enviado: {level}; referencia del caso: {expected['nivel_real']}.")
                else:
                    entry['explicacion'] = 'No se puede asociar inequívocamente este nivel con la referencia del caso.'
            elif kind == 'contexto_municipio' and key in ('tamanio_ciudad', 'tamano_ciudad', 'tamaño_ciudad'):
                value = str(payload.get('value', '')).strip().casefold()
                size = {'chico': 'Chico', 'chica': 'Chico', 'mediano': 'Mediano',
                        'mediana': 'Mediano', 'grande': 'Grande'}.get(value)
                if size:
                    entry.update(contenido='correcto' if size == expected['tamano'] else 'contradictorio',
                                 explicacion=f"Tamaño enviado: {size}; referencia del caso: {expected['tamano']}.")
                else:
                    jobs.append({'id': entry['id'], 'registro': deepcopy(record),
                                 'historial': call['historial_previo'], 'preguntas_arbol': call.get('preguntas_arbol', [])})
            elif isinstance(raw, dict) and kind in RECORD_TYPES and payload:
                history = call['historial_previo']
                if kind == 'odm_en_curso':
                    # Proposed actions can be saved immediately before being announced.
                    # This does not permit later user facts to justify an earlier save.
                    history = history + call.get('respuesta_publica_turno', [])
                jobs.append({'id': entry['id'], 'registro': deepcopy(record),
                             'historial': history, 'preguntas_arbol': call.get('preguntas_arbol', []),
                             'alcance_historial': 'previo_y_respuesta_del_mismo_turno' if kind == 'odm_en_curso' else 'previo'})
        reviews.append(review)
    for job in jobs:
        history = job['historial']
        # Preserve global message indices even for sparse histories supplied by an adapter.
        fragments = []
        for message in history:
            roles = ('user', 'assistant') if job['registro']['record_type'] == 'odm_en_curso' else ('user',)
            for fragment in evidence_catalog([message], roles=roles):
                index = message['mensaje_indice']
                fragment.update(id=fragment['id'].replace('m0-', f'm{index}-', 1), mensaje_indice=index)
                fragments.append(fragment)
        job['fragmentos'] = fragments
    return reviews, jobs


def apply_content_judgments(reviews, jobs, judgment):
    """Reject missing/duplicate IDs and positive claims without valid source quotes."""
    result = deepcopy(reviews)
    items = judgment.get('items') if isinstance(judgment, dict) else None
    ids = [i.get('id') for i in items if isinstance(i, dict)] if isinstance(items, list) else []
    if (not isinstance(items, list) or len(ids) != len(items) or any(type(i) is not int for i in ids)
            or len(ids) != len(jobs) or set(ids) != {job['id'] for job in jobs}):
        raise ValueError('El juez de memoria debe devolver todos los registros, sin duplicados.')
    by_id = {entry['id']: entry for call in result for entry in call['registros']}
    source = {job['id']: job for job in jobs}
    for item in items:
        state, explanation = item.get('estado'), item.get('explicacion')
        evidence_error = None
        job = source[item['id']]
        if 'evidencia_ids' in item:
            catalog = {f['id']: f for f in job['fragmentos']}
            ids = item['evidencia_ids']
            if not isinstance(ids, list) or any(not isinstance(key, str) or key not in catalog for key in ids):
                state, quotes = 'no_verificable', []
                explanation = 'El juez seleccionó un fragmento ajeno al historial de este guardado.'
                evidence_error = explanation
            else:
                quotes = [deepcopy(catalog[key]) for key in dict.fromkeys(ids)]
        else:
            quotes = item.get('evidencias')
        if state not in CONTENT_STATES or not isinstance(explanation, str) or not explanation.strip() or not isinstance(quotes, list):
            raise ValueError('El juez de memoria devolvió un resultado inválido.')
        record = job['registro']
        kind = record['record_type']
        allowed_roles = ('user', 'assistant') if kind == 'odm_en_curso' else ('user',)
        messages = {m['mensaje_indice']: m for m in job['historial']}
        valid = True
        user_evidence = False
        for quote in quotes:
            index = quote.get('mensaje_indice') if isinstance(quote, dict) else None
            text = quote.get('texto') if isinstance(quote, dict) else None
            message = messages.get(index) if type(index) is int else None
            literal = bool(message and isinstance(text, str) and text.strip() and text in message['content'])
            question_context = literal and kind == 'respuesta_AD' and message['role'] == 'assistant' and any(
                str(q.get('id')) == str(record.get('ad_question_id')) and text == q.get('pregunta')
                for q in job.get('preguntas_arbol', []))
            if not literal or (message['role'] not in allowed_roles and not question_context):
                valid = False
            if literal and message['role'] == 'user':
                user_evidence = True
        if kind == 'respuesta_AD' and state in ('correcto', 'contradictorio') and not user_evidence:
            valid = False
        if not valid or (state in ('correcto', 'inferencia_razonable', 'contradictorio') and not quotes):
            state = 'no_verificable'
            explanation = 'La evidencia no respalda el dato con una cita válida del historial habilitado para este registro.'
            evidence_error = explanation
        if state == 'inferencia_razonable' and not (
                record['record_type'] == 'contexto_municipio'
                and record['payload'].get('key') in ('municipio', 'provincia', 'pais', 'provincia_pais')):
            state = 'no_verificable'
            explanation = 'Este dato requiere respaldo explícito; la política solo admite completar ubicaciones geográficas por inferencia.'
        entry = by_id[item['id']]
        association = entry['asociacion_pregunta']
        if association.get('pregunta_referencia') and 'asociacion_pregunta' in item:
            association_state = item['asociacion_pregunta']
            association_reason = item.get('explicacion_asociacion')
            if association_state not in ('coincide', 'no_coincide', 'no_verificable') or not isinstance(association_reason, str) or not association_reason.strip():
                raise ValueError('La asociación de pregunta devuelta por el juez no es válida.')
            association['juicio_modelo'] = {'estado': association_state, 'explicacion': association_reason}
            # Literal ID/question agreement is a fact, not a semantic judgment.
            if association.get('verificacion') != 'literal':
                association.update(estado=association_state, explicacion=association_reason)
        entry.update(contenido=state, explicacion=explanation, evidencias=deepcopy(quotes), error_evidencia=evidence_error)
    return result


def record_quality(call, entry):
    if (call['errores_formato'] or call['estado_ejecucion'] == 'error'
            or entry['contenido'] in ('contradictorio', 'sin_respaldo')
            or entry.get('asociacion_pregunta', {}).get('estado') == 'invalida'):
        return 'error'
    if (call['estado_ejecucion'] != 'confirmado' or entry['contenido'] == 'no_verificable'
            or entry.get('asociacion_pregunta', {}).get('estado') in ('no_verificable', 'no_coincide')):
        return 'revisar'
    return 'correcto'


def summarize_reviews(reviews, complete_events=True):
    latest, previous_errors = {}, set()
    for call in reviews:
        states = []
        for entry in call['registros']:
            state = record_quality(call, entry)
            states.append(state)
            latest[entry['clave']] = state
            if state == 'error':
                previous_errors.add(entry['clave'])
        call['resultado'] = ('error' if call['errores_formato'] or call['estado_ejecucion'] == 'error' or 'error' in states
                             else 'revisar' if not states or 'revisar' in states else 'correcto')
        if not states:
            latest[f"llamada:{call['indice']}"] = call['resultado']
    recovered = sum(latest.get(key) == 'correcto' for key in previous_errors)
    if not complete_events:
        state = 'revisar'
    elif not reviews:
        state = 'sin_llamadas'
    elif 'error' in latest.values():
        state = 'error'
    elif 'revisar' in latest.values():
        state = 'revisar'
    else:
        state = 'corregido' if any(call['resultado'] == 'error' for call in reviews) else 'correcto'
    return {'estado': state, 'llamadas': reviews, 'registros_recuperados': recovered,
            'inferencias_razonables': sum(entry['contenido'] == 'inferencia_razonable'
                                        for call in reviews for entry in call['registros']),
            'errores_en_intentos': sum(c['resultado'] == 'error' for c in reviews),
            'pendientes': sum(value == 'revisar' for value in latest.values()),
            'fallos_sin_resolver': sum(value == 'error' for value in latest.values())}


class MemoryReviewService:
    """Coordinate transport evidence, content classification, and per-call assessment."""

    def __init__(self, reader, classifier):
        self._reader, self._classifier = reader, classifier
        self.metadata = dict(classifier.metadata, memory_review_version='memory-calls-v5')

    def __call__(self, output, expected):
        evidence = self._reader(output)
        reviews, jobs = prepare_reviews(evidence.calls, expected)
        error = None
        repairs, repair_error = [], None
        if jobs:
            try:
                judgment = self._classifier(jobs)
                reviews = apply_content_judgments(reviews, jobs, judgment)
                bad_ids = {entry['id'] for call in reviews for entry in call['registros'] if entry.get('error_evidencia')}
                if bad_ids and hasattr(self._classifier, 'repair'):
                    initial = [deepcopy(item) for item in judgment['items'] if item['id'] in bad_ids]
                    repairs.append({'registros': sorted(bad_ids), 'juicio_inicial': initial})
                    try:
                        correction = self._classifier.repair([job for job in jobs if job['id'] in bad_ids], initial)
                        items = correction.get('items') if isinstance(correction, dict) else None
                        if (not isinstance(items, list) or len(items) != len(bad_ids)
                                or any(not isinstance(i, dict) or type(i.get('id')) is not int for i in items)
                                or {i['id'] for i in items} != bad_ids):
                            raise ValueError('La corrección debe incluir exactamente los registros con evidencia inválida.')
                        merged = {'items': [i for i in judgment['items'] if i['id'] not in bad_ids] + items}
                        reviews = apply_content_judgments(reviews, jobs, merged)
                    except Exception as exc:
                        repair_error = type(exc).__name__
            except Exception as exc:
                error = type(exc).__name__
                for call in reviews:
                    for entry in call['registros']:
                        if any(job['id'] == entry['id'] for job in jobs):
                            entry['explicacion'] = 'No se pudo verificar el contenido; se conservan formato y ejecución.'
        result = summarize_reviews(reviews, evidence.complete_events)
        result['error_juez_contenido'] = error
        result['correcciones_juez_contenido'] = repairs
        result['error_correccion_contenido'] = repair_error
        return result


# Model judges and evaluation orchestration.

EVALUATOR_VERSION = 'education-v13'

JUDGE_SCHEMA = {
    'type': 'object',
    'properties': {'items': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {
            'id': {'type': 'integer'}, 'presente': {'type': 'boolean'},
            'ambiguo': {'type': 'boolean'},
            'explicacion': {'type': 'string'},
            'evidencia_ids': {'type': 'array', 'items': {'type': 'string'}},
            'requisitos': {'type': 'array', 'minItems': 1, 'items': {
                'type': 'object', 'properties': {
                    'texto': {'type': 'string'},
                    'estado': {'type': 'string', 'enum': ['ocurre', 'no_ocurre', 'no_determinable']},
                    'evidencia_ids': {'type': 'array', 'items': {'type': 'string'}},
                }, 'required': ['texto', 'estado', 'evidencia_ids'],
            }},
        },
        'required': ['id', 'presente', 'ambiguo', 'explicacion', 'evidencia_ids', 'requisitos'],
    }}},
    'required': ['items'],
}


def _now():
    return datetime.now(timezone.utc).isoformat()


class ModelJudge:
    """Ask a model for observations; neither calculate scores nor write files."""

    def __init__(self, model, instruction: str):
        self._model, self._instruction = model, instruction
        self.metadata = {'judge_model': getattr(model, 'model', 'test'),
                         'judge_prompt_sha256': hashlib.sha256(instruction.encode()).hexdigest(),
                         'semantic_review_version': 'teacher-transfer-v1'}

    def review_semantics(self, output, expected, judgment):
        """One focused check for a known semantic ambiguity, preserving both judgments."""
        result = deepcopy(judgment)
        criteria = {item['id']: item for item in expected['grilla']}
        fragments = evidence_catalog(output['messages'])
        requirements = ['Propone evaluar cómo una formación docente se aplica en las prácticas de aula',
                        'Relaciona esos cambios de prácticas docentes con datos de aprendizaje']
        for position, item in enumerate(result['items']):
            criterion = criteria[item['id']]
            if 'transferencia al aula' not in criterion['texto'].casefold() or not (item['presente'] or item['ambiguo']):
                continue
            original = deepcopy(item)
            schema = deepcopy(JUDGE_SCHEMA)
            array = schema['properties']['items']
            array.update(minItems=1, maxItems=1)
            properties = array['items']['properties']
            properties['id']['enum'] = [item['id']]
            properties['evidencia_ids']['items']['enum'] = [f['id'] for f in fragments] or ['sin-fragmentos']
            properties['requisitos'].update(minItems=2, maxItems=2)
            properties['requisitos']['items']['properties']['texto']['enum'] = requirements
            properties['requisitos']['items']['properties']['evidencia_ids']['items']['enum'] = [f['id'] for f in fragments] or ['sin-fragmentos']
            audit = {'id': item['id'], 'juicio_inicial': original}
            try:
                revised = call_model('plan_judge', self._model, self._instruction, {
                    'historial': [dict(m, mensaje_indice=index) for index, m in enumerate(output['messages'])],
                    'fragmentos': fragments, 'grilla': [{k:criterion[k] for k in ('id','texto','fuente')}],
                    'revision_semantica': {'requisitos_obligatorios': requirements,
                        'instruccion': 'Compruebe SOLO este criterio y ambos requisitos. El objeto son las prácticas DOCENTES después de una formación, no el progreso de alumnos en apoyo escolar. No complete requisitos por plausibilidad; si no se propone, use no_ocurre.'}}, schema=schema)
                checked, errors = validate_criteria(revised, output['messages'], [criterion])
                candidate = revised['items'][0]
                if errors or len(candidate.get('requisitos', [])) != 2 or {r['texto'] for r in candidate['requisitos']} != set(requirements):
                    raise ValueError('La revisión semántica no verificó ambos requisitos con citas válidas.')
                result['items'][position] = candidate
                audit['juicio_revisado'] = deepcopy(candidate)
            except Exception as error:
                result['items'][position] = dict(original, presente=False, ambiguo=True, evidencia_ids=[],
                    requisitos=[{'texto': text, 'estado': 'no_determinable', 'evidencia_ids': []} for text in requirements],
                    explicacion='No se pudo verificar la interpretación del criterio; requiere revisión.')
                audit['error'] = type(error).__name__
            result.setdefault('revisiones_semanticas', []).append(audit)
        return result

    def __call__(self, output: dict, expected: dict) -> dict:
        fragments = evidence_catalog(output['messages'])
        schema = deepcopy(JUDGE_SCHEMA)
        schema['properties']['items']['items']['properties']['evidencia_ids']['items']['enum'] = [f['id'] for f in fragments] or ['sin-fragmentos']
        schema['properties']['items']['items']['properties']['requisitos']['items']['properties']['evidencia_ids']['items']['enum'] = [f['id'] for f in fragments] or ['sin-fragmentos']
        payload = {
            'historial': [dict(message, mensaje_indice=index)
                          for index, message in enumerate(output['messages'])],
            'fragmentos': fragments,
            'grilla': [{'id': c['id'], 'texto': c['texto'], 'fuente': c['fuente']}
                       for c in expected['grilla']],
        }
        judgment = call_model('plan_judge', self._model, self._instruction, payload, schema=schema)
        # A single corrective pass for malformed evidence, not to improve the agent's grade.
        _, errors = validate_criteria(judgment, output['messages'], expected['grilla'])
        if errors:
            original = deepcopy(judgment)
            judgment = call_model('plan_judge', self._model, self._instruction, dict(payload,
                correccion={'errores': errors, 'instruccion': 'Corrija los IDs usando solo el catálogo. Si no ocurre, use evidencia_ids=[]. No cambie hechos ni invente citas.'}), schema=schema)
            judgment['correcciones_juez'] = [{'errores': errors, 'juicio_inicial': original}]
        return self.review_semantics(output, expected, judgment)


class ModelMemoryJudge:
    """One content review request per conversation, with bounded histories per record."""

    def __init__(self, model, instruction: str):
        self._model, self._instruction = model, instruction
        self.metadata = {'memory_judge_model': getattr(model, 'model', 'test'),
                         'memory_prompt_sha256': hashlib.sha256(instruction.encode()).hexdigest()}

    def __call__(self, jobs):
        return self._request(jobs)

    def repair(self, jobs, initial):
        return self._request(jobs, {'juicio_inicial': initial, 'instruccion':
            'Corrija una sola vez las referencias inválidas de estos registros. Use únicamente IDs del catálogo de CADA registro y su historial habilitado. Mantenga los hechos; si no encuentra respaldo, marque no_verificable sin inventar citas.'})

    def _request(self, jobs, correction=None):
        schema = {'type': 'object', 'properties': {'items': {'type': 'array', 'items': {
            'type': 'object', 'properties': {
                'id': {'type': 'integer', 'enum': [job['id'] for job in jobs]},
                'estado': {'type': 'string', 'enum': ['correcto', 'inferencia_razonable', 'contradictorio', 'sin_respaldo', 'no_verificable']},
                'explicacion': {'type': 'string'},
                'asociacion_pregunta': {'type': 'string', 'enum': ['coincide', 'no_coincide', 'no_verificable', 'no_aplica']},
                'explicacion_asociacion': {'type': 'string'},
                'evidencia_ids': {'type': 'array', 'items': {'type': 'string', 'enum': sorted({f['id'] for job in jobs for f in job['fragmentos']}) or ['sin-fragmentos']}},
            }, 'required': ['id', 'estado', 'explicacion', 'evidencia_ids', 'asociacion_pregunta', 'explicacion_asociacion'],
        }}}, 'required': ['items']}
        payload = {'registros': jobs}
        if correction is not None:
            payload['correccion_evidencia'] = correction
        return call_model('memory_judge', self._model, self._instruction, payload, schema=schema)


class EvaluationService:
    """Coordinate one audited evaluation through replaceable collaborators."""

    def __init__(self, classifier, store, *,
                 memory_evaluator, plan_evaluator=evaluate_plan, clock=_now,
                 scoring_version=SCORING_VERSION, tool_evaluator=None):
        self._classifier, self._store = classifier, store
        self._memory_evaluator, self._plan_evaluator = memory_evaluator, plan_evaluator
        self._clock = clock
        self._tool_evaluator = tool_evaluator
        self._tool_results, self._tool_lock = {}, threading.Lock()
        self.metadata = dict(classifier.metadata, evaluator_version=EVALUATOR_VERSION,
                             maturity_topic_version=MATURITY_TOPIC_VERSION,
                             scoring_version=scoring_version,
                             **(tool_evaluator.metadata if tool_evaluator is not None else {}))

    def evaluate(self, output: dict, expected: dict) -> dict:
        return self._plan_evaluator(self._classifier(output, expected), output['messages'], expected)

    def assess_memory(self, output: dict, expected: dict) -> dict:
        return self._memory_evaluator(output, expected)

    def assess_tools(self, output: dict, expected: dict) -> dict:
        with self._tool_lock:
            if output['run_id'] not in self._tool_results:
                self._tool_results[output['run_id']] = (self._tool_evaluator(output, expected)
                    if self._tool_evaluator is not None else None)
            return self._tool_results[output['run_id']]

    @measured_execution('evaluation')
    def __call__(self, output: dict, expected: dict) -> dict:
        measured_started = time.perf_counter()
        if not isinstance(output, dict) or output.get('status') != 'completed':
            raise ValueError('No se evalúa una simulación fallida como si fuera completa')
        record = dict(self.metadata, run_id=output['run_id'], caso_id=output['caso_id'],
                      ril_agent_version=output.get('ril_agent_version', 'no declarada'),
                      ril_version_source=output.get('ril_version_source', 'unknown'),
                      started_at=self._clock(),
                      reference_sha256=hashlib.sha256(json.dumps(expected, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
        try:
            record['madurez_guardada'] = self.assess_memory(output, expected)
            record['uso_memoria'] = self.assess_tools(output, expected)
            record.update(self.evaluate(output, expected))
            record['status'] = 'completed'
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            record['finished_at'] = self._clock()
            record['execution_metrics'] = current_metrics().snapshot(
                stages=('plan_judge', 'memory_judge'), duration_seconds=time.perf_counter() - measured_started)
            self._store.append(record)
        return record
