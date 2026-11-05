"""Translate ADK JSON into public dialogue and transport evidence, without grading."""

from dataclasses import dataclass
from copy import deepcopy


@dataclass(frozen=True)
class MemoryEvidence:
    attempts: tuple[dict, ...] = ()
    complete_events: bool = True
    malformed_call: bool = False
    calls: tuple[dict, ...] = ()


def usage_events(events):
    """One usage record per ADK model event, replacing repeated partial snapshots by ID."""
    selected = {}
    for position, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        usage = event.get('usageMetadata')
        content = event.get('content') if isinstance(event.get('content'), dict) else {}
        parts = content.get('parts') if isinstance(content.get('parts'), list) else []
        model_event = usage is not None or (content.get('role') not in ('user', 'tool') and
            any(isinstance(part, dict) and (part.get('text') or part.get('functionCall')) for part in parts))
        if not model_event:
            continue
        identifier = event.get('id')
        key = ('id', identifier) if isinstance(identifier, str) and identifier else ('position', position)
        previous = selected.get(key)
        if previous is not None and not previous['partial'] and event.get('partial'):
            continue
        selected[key] = {'event_id': identifier, 'usage': usage, 'partial': bool(event.get('partial')),
                         'identified': isinstance(identifier, str) and bool(identifier), 'model': event.get('modelVersion')}
    return list(selected.values())


def public_reply(events):
    if not isinstance(events, list):
        raise ValueError('RIL no devolvió una lista de eventos')
    texts = []
    questions = []
    for event in events:
        if event.get('errorCode') or event.get('errorMessage'):
            raise RuntimeError('RIL informó un error durante el turno')
        if event.get('interrupted') or event.get('finishReason') in ('MAX_TOKENS', 'SAFETY', 'RECITATION'):
            raise RuntimeError('RIL devolvió un turno interrumpido o incompleto')
        content = event.get('content') or {}
        if event.get('partial'):
            continue
        for part in content.get('parts') or []:
            # This tool renders a user-facing form. Expose only its visible
            # questions/options, never arbitrary tool results or answer keys.
            response = part.get('functionResponse') or {}
            if response.get('name') == 'ask_context_agent':
                body = response.get('response') or {}
                if isinstance(body, dict) and not body.get('error'):
                    blocks = body.get('question_blocks')
                    for block in blocks if isinstance(blocks, list) else []:
                        if not isinstance(block, dict):
                            continue
                        question = block.get('question')
                        if not isinstance(question, str) or not question.strip():
                            continue
                        answers = block.get('answers')
                        options = [a for a in answers if isinstance(a, str)] if isinstance(answers, list) else []
                        rendered = question.strip()
                        if options:
                            rendered += '\n' + '\n'.join(f'- {option}' for option in options)
                        if rendered not in questions:
                            questions.append(rendered)
            if (content.get('role') not in ('user', 'tool')
                    and part.get('text') and not part.get('thought')):
                texts.append(part['text'])
    for question in questions:
        if not all(line.removeprefix('- ') in '\n'.join(texts) for line in question.splitlines()):
            texts.append(question)
    if not texts:
        raise ValueError('El turno de RIL terminó sin respuesta pública')
    return '\n'.join(texts)


def read_memory_evidence(output: dict) -> MemoryEvidence:
    attempts = []
    calls = []
    known_questions = []
    malformed_call = False
    if (not isinstance(output.get('turns'), list)
            or any(not isinstance(turn, dict) or not isinstance(turn.get('events'), list)
                   for turn in output['turns'])):
        return MemoryEvidence(complete_events=False)
    for position, turn in enumerate(output['turns']):
        pending = []
        for event in turn.get('events', []):
            for part in (event.get('content') or {}).get('parts') or []:
                tree_response = part.get('functionResponse') or {}
                if tree_response.get('name') == 'lookup_tree_questions':
                    tree_body = tree_response.get('response') or {}
                    tree_questions = tree_body.get('questions') if isinstance(tree_body, dict) else None
                    if isinstance(tree_questions, list) and not tree_body.get('error'):
                        for question in tree_questions:
                            if isinstance(question, dict) and isinstance(question.get('id'), str) and isinstance(question.get('pregunta'), str):
                                known_questions.append({'id': question['id'], 'pregunta': question['pregunta']})
                call = part.get('functionCall')
                if call and call.get('name') == 'save_user_memory':
                    entry = {'call': call, 'event': event, 'attempts': []}
                    pending.append(entry)
                    if event.get('author') != output.get('app_name', 'education_agent'):
                        continue
                    call_record = {'indice': len(calls), 'turno_indice': turn['index'],
                                   'evento_id': event.get('id'), 'llamada_id': call.get('id'),
                                   'invocation_id': event.get('invocationId'),
                                   'argumentos': deepcopy(call.get('args')),
                                   'preguntas_arbol': deepcopy(known_questions),
                                   'estado_ejecucion': 'sin_confirmacion',
                                   'historial_previo': [dict(m, mensaje_indice=i) for i, m in
                                       enumerate(output.get('messages', [])[:2 * position + 1])]}
                    reply_index = 2 * position + 1
                    messages = output.get('messages', [])
                    call_record['respuesta_publica_turno'] = (
                        [dict(messages[reply_index], mensaje_indice=reply_index)]
                        if reply_index < len(messages) and messages[reply_index].get('role') == 'assistant' else [])
                    calls.append(call_record)
                    entry['call_record'] = call_record
                    args = call.get('args') or {}
                    records = args.get('records') if isinstance(args, dict) else None
                    if not isinstance(records, list):
                        malformed_call = True
                        records = []
                    if any(not isinstance(record, dict) for record in records):
                        malformed_call = True
                    for record in records:
                        if not isinstance(record, dict) or record.get('record_type') != 'nivel_madurez':
                            continue
                        payload = record.get('payload') or {}
                        if not isinstance(payload, dict):
                            payload = {}
                        raw_level = payload.get('nivel')
                        attempt = {'tema': record.get('tema'), 'tema_payload': payload.get('tema'),
                                   'nivel_original': raw_level, 'estado': 'sin_confirmacion',
                                   'turno_indice': turn['index'], 'evento_id': event.get('id'),
                                   'invocation_id': event.get('invocationId'), 'llamada_id': call.get('id')}
                        attempts.append(attempt)
                        entry['attempts'].append(attempt)
                    entry['record_count'] = len(records)
                response = part.get('functionResponse')
                if not response or response.get('name') != 'save_user_memory':
                    continue
                candidates = [p for p in pending if p['event'].get('author') == event.get('author')
                              and (not response.get('id') or p['call'].get('id') == response['id'])]
                if len(candidates) != 1:
                    continue
                entry = candidates[0]
                pending.remove(entry)
                body = response.get('response') or {}
                if not isinstance(body, dict):
                    body = {}
                inserted, updated = body.get('inserted'), body.get('updated')
                confirmed = (body.get('status') == 'success' and not body.get('error')
                             and not event.get('errorCode') and not event.get('errorMessage')
                             and type(inserted) is int and type(updated) is int
                             and inserted >= 0 and updated >= 0
                             and inserted + updated == entry.get('record_count'))
                failed = (bool(body.get('error')) or bool(event.get('errorCode'))
                          or bool(event.get('errorMessage')) or body.get('status') in ('error', 'failed'))
                for attempt in entry['attempts']:
                    attempt['estado'] = 'confirmado' if confirmed else ('error' if failed else 'sin_confirmacion')
                    attempt['respuesta_evento_id'] = event.get('id')
                    attempt['respuesta'] = {key: body[key] for key in ('status', 'inserted', 'updated') if key in body}
                if 'call_record' in entry:
                    raw_error = str(body.get('error') or event.get('errorMessage') or '')
                    summary = ('El servidor rechazó un valor por superar el límite de longitud.'
                               if '22001' in raw_error or 'value too long' in raw_error
                               else 'La herramienta informó un error; consulte el evento original.' if failed else None)
                    entry['call_record'].update(
                        estado_ejecucion='confirmado' if confirmed else ('error' if failed else 'sin_confirmacion'),
                        respuesta_evento_id=event.get('id'),
                        respuesta={key: body[key] for key in ('status', 'inserted', 'updated') if key in body},
                        error_herramienta=bool(body.get('error')), error_resumen=summary)
    return MemoryEvidence(tuple(attempts), malformed_call=malformed_call, calls=tuple(calls))
