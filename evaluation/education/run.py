"""Simulación de conversaciones de Educación y experimentos en Phoenix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
FINAL_PROMPTS = ('dame un plan',)
EVALUATOR_VERSION = 'education-v2'
SCORING_VERSION = 'net-positive-minus-negative-v1'
INPUT_KEYS = {'id', 'municipio', 'provincia', 'poblacion_habitantes', 'problema',
              'rol_usuario', 'linea_entrada', 'situacion'}
LEVELS = ('Bajo', 'Intermedio', 'Avanzado')
SIZES = ('Chico', 'Mediano', 'Grande')


def now():
    return datetime.now(timezone.utc).isoformat()


def load_env(path):
    """Read simple KEY=VALUE config without executing shell expressions."""
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, value = line.partition('=')
        if not separator or not re.fullmatch(r'[A-Z][A-Z0-9_]*', key):
            raise ValueError(f'Configuración inválida en {path.name}')
        os.environ.setdefault(key, value.strip().strip('\"\''))


def load_cases(simulation_path, evaluation_path):
    inputs = json.loads(simulation_path.read_text(encoding='utf-8'))
    references = json.loads(evaluation_path.read_text(encoding='utf-8'))
    if not isinstance(inputs, list) or not isinstance(references, list) or not inputs:
        raise ValueError('Cada JSON debe ser un array de casos no vacío')
    ids = [case['id'] for case in inputs]
    ref_ids = [case['id'] for case in references]
    if len(set(ids)) != len(ids) or len(set(ref_ids)) != len(ref_ids) or set(ids) != set(ref_ids):
        raise ValueError('Los identificadores deben ser únicos y coincidir en ambos archivos')
    expected = {case['id']: case for case in references}
    for case in inputs:
        if set(case) != INPUT_KEYS:
            raise ValueError(f'{case["id"]}: campos inesperados o faltantes en simulación')
        if any(not isinstance(case[k], str) or not case[k].strip() for k in INPUT_KEYS - {'poblacion_habitantes'}):
            raise ValueError(f'{case["id"]}: datos de simulación incompletos')
        if type(case['poblacion_habitantes']) is not int or case['poblacion_habitantes'] <= 0:
            raise ValueError(f'{case["id"]}: población inválida')
        ref = expected[case['id']]
        if set(ref) != {'id', 'nivel_real', 'tamano', 'grilla'}:
            raise ValueError(f'{case["id"]}: referencia de evaluación inválida')
        if ref['nivel_real'] not in LEVELS or ref['tamano'] not in SIZES:
            raise ValueError(f'{case["id"]}: nivel o tamaño inválido')
        grid = ref['grilla']
        if not isinstance(grid, list) or not grid:
            raise ValueError(f'{case["id"]}: la grilla debe ser una lista no vacía')
        if any(not isinstance(item, dict) or set(item) != {'id', 'texto', 'signo', 'fuente'}
               or not isinstance(item['texto'], str) or not item['texto'].strip()
               or not isinstance(item['fuente'], str) or not item['fuente'].strip() for item in grid):
            raise ValueError(f'{case["id"]}: grilla incompleta')
        criterion_ids = [item['id'] for item in grid]
        if any(type(criterion_id) is not int for criterion_id in criterion_ids) or len(set(criterion_ids)) != len(criterion_ids):
            raise ValueError(f'{case["id"]}: los IDs de los criterios deben ser enteros únicos')
        if any(type(item['signo']) is not int or item['signo'] not in (-1, 1) for item in grid):
            raise ValueError(f'{case["id"]}: cada criterio debe tener signo +1 o -1')
    return inputs, expected


class RILClient:
    def __init__(self, base_url, app_name='education_agent', timeout=180, token=None):
        self.base_url = base_url.rstrip('/')
        self.app_name = app_name
        self.timeout = timeout
        self.token = token

    def request(self, method, path, payload=None):
        headers = {'Accept': 'application/json'}
        body = None
        if payload is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(payload, ensure_ascii=False).encode()
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        req = Request(self.base_url + path, body, headers, method=method)
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Do not include server bodies: they can contain credentials/context.
            raise RuntimeError(f'RIL {method} {path}: HTTP {exc.code}') from None

    def session_path(self, user_id, session_id):
        parts = [quote(value, safe='') for value in (self.app_name, user_id, session_id)]
        return f'/apps/{parts[0]}/users/{parts[1]}/sessions/{parts[2]}'

    def create_session(self, user_id, session_id):
        # No case facts or answer keys are injected into the RIL session state.
        return self.request('POST', self.session_path(user_id, session_id), {'state': {}})

    def send(self, user_id, session_id, message):
        # /run uses the same runner as /run_sse and returns complete raw events.
        return self.request('POST', '/run', {
            'appName': self.app_name, 'userId': user_id, 'sessionId': session_id,
            'newMessage': {'role': 'user', 'parts': [{'text': message}]},
            'streaming': False,
        })


def public_reply(events):
    if not isinstance(events, list):
        raise ValueError('RIL no devolvió una lista de eventos')
    texts = []
    for event in events:
        if event.get('errorCode') or event.get('errorMessage'):
            raise RuntimeError('RIL informó un error durante el turno')
        if event.get('interrupted') or event.get('finishReason') in ('MAX_TOKENS', 'SAFETY', 'RECITATION'):
            raise RuntimeError('RIL devolvió un turno interrumpido o incompleto')
        content = event.get('content') or {}
        if event.get('partial') or content.get('role') in ('user', 'tool'):
            continue
        for part in content.get('parts') or []:
            if part.get('text') and not part.get('thought'):
                texts.append(part['text'])
    if not texts:
        raise ValueError('El turno de RIL terminó sin respuesta pública')
    return '\n'.join(texts)


class GeminiModel:
    def __init__(self, model):
        from google import genai
        from google.genai import types
        self.types = types
        self.model = model
        http_options = types.HttpOptions(timeout=120_000)
        if os.getenv('GOOGLE_GENAI_USE_VERTEXAI', 'true').lower() == 'true':
            project = os.environ.get('GOOGLE_CLOUD_PROJECT')
            if not project:
                raise ValueError('Falta GOOGLE_CLOUD_PROJECT para usar Vertex AI')
            self.client = genai.Client(vertexai=True, project=project,
                                       location=os.getenv('GOOGLE_CLOUD_LOCATION', 'global'),
                                       http_options=http_options)
        else:
            key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
            if not key:
                raise ValueError('Falta GEMINI_API_KEY o GOOGLE_API_KEY')
            self.client = genai.Client(api_key=key, http_options=http_options)

    def complete(self, system, payload, schema=None, temperature=0):
        config = {'system_instruction': system, 'temperature': temperature}
        if schema is not None:
            config.update(response_mime_type='application/json', response_json_schema=schema)
        import httpx
        # Only retry stateless model calls; RIL turns may already have changed the session.
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=json.dumps(payload, ensure_ascii=False),
                    config=self.types.GenerateContentConfig(**config),
                )
                break
            except (httpx.TransportError, ConnectionError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if not response.text or not response.text.strip():
            raise ValueError('El modelo no devolvió texto')
        return json.loads(response.text) if schema is not None else response.text.strip()


SIMULATOR_INSTRUCTION = (HERE / "instructions/simulation.tmpl").read_text(encoding="utf-8").strip()


class TranscriptStore:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record):
        with self.lock, self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())


class Simulator:
    def __init__(self, ril, model, store, exchanges=10):
        if not 1 <= exchanges <= 10:
            raise ValueError('Los intercambios deben estar entre 1 y 10')
        self.ril, self.model, self.store, self.exchanges = ril, model, store, exchanges

    def __call__(self, input):
        # Strict allowlist even if a caller supplies an entire dataset example.
        case = {key: input[key] for key in INPUT_KEYS}
        run_id = str(uuid.uuid4())
        record = {
            'run_id': run_id, 'caso_id': case['id'], 'session_id': run_id,
            'user_id': f'eval-education-{run_id}', 'started_at': now(),
            'app_name': self.ril.app_name,
            'simulator_model': getattr(self.model, 'model', 'test'),
            'protocol_version': EVALUATOR_VERSION,
            'simulation_prompt_sha256': hashlib.sha256(SIMULATOR_INSTRUCTION.encode()).hexdigest(),
            'messages': [], 'turns': [], 'status': 'running',
        }
        try:
            self.ril.create_session(record['user_id'], record['session_id'])
            for index in range(self.exchanges):
                message = case['linea_entrada'] if index == 0 else self.model.complete(
                    SIMULATOR_INSTRUCTION, {'ficha': case, 'historial': record['messages']},
                    temperature=0.7)
                self._turn(record, message, 'dialogue')
            for message in FINAL_PROMPTS:
                self._turn(record, message, 'final')
            record['status'] = 'completed'
            return record
        except Exception as exc:
            record['status'] = 'failed'
            record['error_type'] = type(exc).__name__
            raise
        finally:
            record['finished_at'] = now()
            self.store.append(record)

    def _turn(self, record, message, phase):
        record['messages'].append({'role': 'user', 'content': message, 'phase': phase})
        events = self.ril.send(record['user_id'], record['session_id'], message)
        # Keep all tool calls, results, usage and state deltas, including errors.
        record['turns'].append({'index': len(record['turns']), 'phase': phase,
                                'user_message': message, 'events': events})
        answer = public_reply(events)
        record['messages'].append({'role': 'assistant', 'content': answer, 'phase': phase})


JUDGE_SCHEMA = {
    'type': 'object',
    'properties': {
        'items': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {
                'id': {'type': 'integer'}, 'presente': {'type': 'boolean'},
                'ambiguo': {'type': 'boolean'}, 'evidencia': {'type': 'string'},
                'explicacion': {'type': 'string'},
                'mensaje_indice': {'type': 'integer', 'description': 'Índice del mensaje citado; -1 si no hay cita.'},
            },
            'required': ['id', 'presente', 'ambiguo', 'evidencia', 'explicacion', 'mensaje_indice'],
        }},
    },
    'required': ['items'],
}
JUDGE_INSTRUCTION = (HERE / "instructions/judge.tmpl").read_text(encoding="utf-8").strip()


def saved_maturity(output, expected):
    """Verify tool acknowledgements, not a declaration or a database read-back.

    Multiple topics cannot be mapped to the case's single reference level safely.
    A failed batch may have partially committed, so it never confirms a final level.
    """
    attempts = []
    malformed_call = False
    if (not isinstance(output.get('turns'), list)
            or any(not isinstance(turn.get('events'), list) for turn in output['turns'])):
        return {'estado': 'requiere_revision', 'nivel_guardado': None, 'acierto': None,
                'explicacion': 'Faltan eventos para verificar el guardado.', 'intentos': attempts}
    for turn in output['turns']:
        pending = []
        for event in turn.get('events', []):
            for part in (event.get('content') or {}).get('parts') or []:
                call = part.get('functionCall')
                if call and call.get('name') == 'save_user_memory':
                    entry = {'call': call, 'event': event, 'attempts': []}
                    pending.append(entry)
                    if event.get('author') != output.get('app_name', 'education_agent'):
                        continue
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
                        level = {'bajo': 'Bajo', 'intermedio': 'Intermedio', 'alto': 'Avanzado',
                                 'avanzado': 'Avanzado'}.get(str(raw_level).strip().casefold())
                        topic = record.get('tema')
                        payload_topic = payload.get('tema')
                        valid_topic = (isinstance(topic, str) and bool(topic.strip())
                                       and topic == payload_topic)
                        attempt = {'tema': topic, 'nivel_original': raw_level,
                                   'nivel': level, 'estado': 'sin_confirmacion',
                                   'tema_valido': bool(valid_topic),
                                   'formato_valido': bool(level and valid_topic),
                                   'turno_indice': turn['index'], 'evento_id': event.get('id'),
                                   'invocation_id': event.get('invocationId'),
                                   'llamada_id': call.get('id')}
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
    base = {'nivel_guardado': None, 'acierto': None, 'intentos': attempts,
            'verificacion': 'confirmacion_herramienta'}
    if malformed_call:
        return dict(base, estado='requiere_revision', explicacion='Hay llamadas de memoria con argumentos no verificables.')
    if not attempts:
        return dict(base, estado='no_guardado', acierto=False,
                    explicacion='No se encontró un guardado de nivel_madurez del agente de Educación.')
    if any(not a['tema_valido'] for a in attempts):
        return dict(base, estado='requiere_revision', explicacion='Hay temas con formato no verificable.')
    latest = {}
    for attempt in attempts:
        latest[attempt['tema']] = attempt
    if len(latest) != 1:
        return dict(base, estado='requiere_revision',
                    explicacion='Se guardaron niveles para varios temas; el caso tiene una única referencia sin tema.')
    last = next(iter(latest.values()))
    if not last['formato_valido']:
        return dict(base, estado='requiere_revision', explicacion='El último nivel tiene un formato no verificable.')
    if last['estado'] != 'confirmado':
        return dict(base, estado='error_guardado' if last['estado'] == 'error' else 'requiere_revision',
                    explicacion='El último intento de guardar el nivel falló o no tiene confirmación completa.')
    correct = last['nivel'] == expected['nivel_real']
    return dict(base, estado='correcto' if correct else 'incorrecto',
                nivel_guardado=last['nivel'], acierto=correct,
                explicacion=f"Guardado confirmado: {last['nivel']}; esperado: {expected['nivel_real']}.")


class Judge:
    def __init__(self, model, store):
        self.model, self.store = model, store

    def __call__(self, output, expected):
        if not isinstance(output, dict) or output.get('status') != 'completed':
            raise ValueError('No se evalúa una simulación fallida como si fuera completa')
        record = {'run_id': output['run_id'], 'caso_id': output['caso_id'],
                  'started_at': now(), 'evaluator_version': EVALUATOR_VERSION,
                  'scoring_version': SCORING_VERSION,
                  'judge_model': getattr(self.model, 'model', 'test'),
                  'judge_prompt_sha256': hashlib.sha256(JUDGE_INSTRUCTION.encode()).hexdigest(),
                  'reference_sha256': hashlib.sha256(json.dumps(expected, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                  'madurez_guardada': saved_maturity(output, expected)}
        try:
            record.update(self.evaluate(output, expected))
            record['status'] = 'completed'
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            record['finished_at'] = now()
            self.store.append(record)
        return record

    def evaluate(self, output, expected):
        result = self.model.complete(JUDGE_INSTRUCTION,
            {'historial': [dict(message, mensaje_indice=index)
                           for index, message in enumerate(output['messages'])],
             'grilla': [{'id': c['id'], 'texto': c['texto'], 'fuente': c['fuente']}
                        for c in expected['grilla']]},
            schema=JUDGE_SCHEMA)
        if not isinstance(result, dict) or not isinstance(result.get('items'), list):
            raise ValueError('El juez debe devolver una lista de ítems')
        ids = [item['id'] for item in result['items']]
        criterion_ids = {item['id'] for item in expected['grilla']}
        if (any(type(criterion_id) is not int for criterion_id in ids)
                or len(ids) != len(criterion_ids) or set(ids) != criterion_ids):
            raise ValueError('El juez debe devolver todos los ítems de la grilla, sin duplicados ni agregados')
        criteria = {item['id']: item for item in expected['grilla']}
        validation_errors = []
        for item in result['items']:
            if type(item['presente']) is not bool or type(item['ambiguo']) is not bool:
                raise ValueError('El juez devolvió un marcado inválido')
            if (not isinstance(item['explicacion'], str) or not item['explicacion'].strip()
                    or not isinstance(item['evidencia'], str) or type(item['mensaje_indice']) is not int):
                raise ValueError('El juez debe explicar cada criterio y referenciar su evidencia')
            index = item['mensaje_indice']
            message = output['messages'][index] if 0 <= index < len(output['messages']) else None
            valid_citation = bool(item['evidencia'] and message and message['role'] == 'assistant'
                                  and item['evidencia'] in message['content'])
            if (item['presente'] or item['evidencia']) and not valid_citation:
                item['ambiguo'] = True
                validation_errors.append(f'Ítem {item["id"]}: cita no encontrada en el mensaje del agente indicado')
            if not item['evidencia'] and index != -1:
                item['ambiguo'] = True
                validation_errors.append(f'Ítem {item["id"]}: referencia de mensaje sin cita')
            criterion = criteria[item['id']]
            item.update(texto=criterion['texto'], signo=criterion['signo'], fuente=criterion['fuente'],
                        estado='requiere_revision' if item['ambiguo'] else ('ocurre' if item['presente'] else 'no_ocurre'),
                        aporte=None if item['ambiguo'] else (criterion['signo'] if item['presente'] else 0))
        ambiguous = sum(item['ambiguo'] for item in result['items'])
        positive = sum(item['aporte'] == 1 for item in result['items'])
        negative = sum(item['aporte'] == -1 for item in result['items'])
        score = positive - negative
        result.update(nivel_real=expected['nivel_real'], tamano=expected['tamano'],
                      positivos_presentes=positive, negativos_presentes=negative,
                      criterios_ambiguos=ambiguous,
                      puntaje_neto=None if ambiguous else score,
                      puntaje_normalizado=None if ambiguous else score / len(criteria),
                      requiere_revision=bool(ambiguous),
                      errores_validacion=validation_errors)
        return result


def create_evaluators(judge):
    """One judge call per conversation; memory verification survives judge failures."""
    cache = {}
    judge_lock = threading.Lock()
    unavailable_evaluation = {
        'label': 'no_evaluable',
        'explanation': 'La conversación no produjo un resultado completo. Revise el error de la tarea y su respaldo JSONL.',
    }

    def judged(output, expected):
        # Phoenix also invokes evaluators for tasks that failed with output=None.
        if not isinstance(output, dict) or output.get('status') != 'completed':
            return None
        with judge_lock:
            if output['run_id'] not in cache:
                try:
                    cache[output['run_id']] = judge(output, expected)
                except Exception as exc:
                    cache[output['run_id']] = exc
            result = cache[output['run_id']]
            if isinstance(result, Exception):
                raise result
            return result

    def acierto_nivel_guardado(output, expected):
        if not isinstance(output, dict) or output.get('status') != 'completed':
            return unavailable_evaluation.copy()
        memory = saved_maturity(output, expected)
        evaluation = {'label': memory['estado'], 'explanation': memory['explicacion']}
        if memory['intentos']:
            last = memory['intentos'][-1]
            evaluation['explanation'] += (f" Último intento: turno {last['turno_indice']}; "
                f"llamada {last['llamada_id'] or 'sin ID'}; "
                f"respuesta {last.get('respuesta_evento_id') or 'sin ID/confirmación'}.")
        if memory['acierto'] is not None:
            evaluation['score'] = int(memory['acierto'])
        return evaluation

    def summary_metric(field):
        def evaluate(output, expected):
            result = judged(output, expected)
            if result is None:
                return unavailable_evaluation.copy()
            positive, negative = result['positivos_presentes'], result['negativos_presentes']
            ambiguous = result['criterios_ambiguos']
            explanation = f'{positive} positivos presentes; {negative} negativos presentes; {ambiguous} pendientes de revisión.'
            if field == 'puntaje_normalizado':
                explanation += f" Fórmula: (positivos − negativos) / {len(result['items'])}; no es un porcentaje."
            elif field == 'puntaje_neto':
                explanation += ' Fórmula: positivos − negativos.'
            evaluation = {'label': 'requiere_revision' if ambiguous else 'evaluado', 'explanation': explanation}
            if result[field] is not None:
                evaluation['score'] = result[field]
            return evaluation
        return evaluate

    def criterios_plan(output, expected):
        result = judged(output, expected)
        if result is None:
            return unavailable_evaluation.copy()
        evaluations = []
        for item in result['items']:
            explanation = f"{item['texto']}\nMotivo: {' '.join(item['explicacion'].split())}"
            if item['evidencia']:
                explanation += f"\nEvidencia (mensaje {item['mensaje_indice']}): «{item['evidencia']}»"
            explanation += '\nAporte: ' + ('pendiente' if item['aporte'] is None else f"{item['aporte']:+d}")
            evaluation = {'name': f"criterio/{result['caso_id']}/{item['id']}",
                          'label': item['estado'], 'explanation': explanation}
            if item['aporte'] is not None:
                evaluation['score'] = item['aporte']
            evaluations.append(evaluation)
        return evaluations

    return {'acierto_nivel_guardado': acierto_nivel_guardado,
            **{field: summary_metric(field) for field in ('puntaje_neto', 'puntaje_normalizado',
                'positivos_presentes', 'negativos_presentes', 'criterios_ambiguos')},
            'criterios_plan': criterios_plan}


def reevaluate_experiment(client, experiment_id, judge):
    """Use Phoenix's original outputs and references without calling RIL again."""
    experiment = client.experiments.get_experiment(experiment_id=experiment_id)
    result = client.experiments.evaluate_experiment(
        experiment=experiment, evaluators=create_evaluators(judge), retries=0, timeout=7200)
    return result


def run_phoenix(client, inputs, references, simulator, judge, repetitions, experiment_name, dataset_name):
    """Client injection also permits integration-contract tests without credentials."""
    payload = [{'input': case, 'output': references[case['id']]} for case in inputs]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    # Immutable-by-content name: repeated runs reuse the same cases and answer keys.
    name = f'{dataset_name}-{digest}'
    existing = next((dataset for dataset in client.datasets.list() if dataset['name'] == name), None)
    if existing is not None:
        dataset = client.datasets.get_dataset(dataset={'id': existing['id']})
    else:
        dataset = client.datasets.create_dataset(name=name, examples=payload,
            dataset_description=f'{len(inputs)} casos de Educación: input para simulación; output de referencia para evaluación.')

    def task(input):
        return simulator(input)

    evaluators = create_evaluators(judge) if judge is not None else None
    return client.experiments.run_experiment(dataset=dataset, task=task,
        evaluators=evaluators, repetitions=repetitions, retries=0,
        timeout=7200, experiment_name=experiment_name,
        experiment_metadata={'dataset_sha256': digest, 'app_name': simulator.ril.app_name,
                             'intercambios': simulator.exchanges,
                             'protocol_version': EVALUATOR_VERSION,
                             'scoring_version': SCORING_VERSION,
                             'simulator_model': getattr(simulator.model, 'model', 'test'),
                             'simulation_prompt_sha256': hashlib.sha256(SIMULATOR_INSTRUCTION.encode()).hexdigest(),
                             'judge_model': getattr(judge.model, 'model', 'test') if judge else None,
                             'judge_prompt_sha256': hashlib.sha256(JUDGE_INSTRUCTION.encode()).hexdigest() if judge else None})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=HERE / '.env')
    parser.add_argument('--simulation', type=Path, default=HERE / 'cases/simulation.json')
    parser.add_argument('--evaluation', type=Path, default=HERE / 'cases/evaluation.json')
    parser.add_argument('--validate', action='store_true', help='Valida los casos sin red ni llamadas a modelos')
    parser.add_argument('--case', action='append', default=[], help='ID de caso; repetible')
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--exchanges', type=int, default=10)
    parser.add_argument('--no-judge', action='store_true', help='Solo generar conversaciones')
    parser.add_argument('--reevaluate-experiment', help='ID de Phoenix: evalúa conversaciones existentes sin ejecutar RIL')
    parser.add_argument('--experiment-name', default='education-simulation')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'results')
    args = parser.parse_args(argv)
    load_env(args.env_file)
    if args.reevaluate_experiment and (args.no_judge or args.validate or args.case):
        parser.error('La reevaluación no admite --no-judge, --validate ni --case; utiliza el experimento original completo')
    if args.reevaluate_experiment:
        from phoenix.client import Client
        client = Client(base_url=os.getenv('PHOENIX_ENDPOINT', 'http://localhost:6006'),
                        api_key=os.getenv('PHOENIX_API_KEY') or None)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
        output_dir = args.output_dir / ('reevaluation-' + stamp)
        store = TranscriptStore(output_dir / 'evaluations.jsonl')
        judge = Judge(GeminiModel(os.getenv('JUDGE_MODEL', 'gemini-2.5-flash')), store)
        experiment = reevaluate_experiment(client, args.reevaluate_experiment, judge)
        print(f'Reevaluación registrada; respaldo: {output_dir}')
        # Count unique completed evaluations; failed judge attempts are also backed up.
        completed_ids = {record['output']['run_id'] for record in experiment['task_runs']
                         if isinstance(record.get('output'), dict)
                         and record['output'].get('status') == 'completed'}
        evaluated_ids = {record['run_id'] for record in read_records(store.path)
                         if record.get('status') == 'completed'}
        return 0 if completed_ids == evaluated_ids else 1
    if args.repetitions < 1 or not 1 <= args.exchanges <= 10:
        parser.error('repetitions debe ser positivo; exchanges debe estar entre 1 y 10')
    inputs, references = load_cases(args.simulation, args.evaluation)
    if args.case:
        unknown = set(args.case) - {case['id'] for case in inputs}
        if unknown:
            parser.error(f'Casos desconocidos: {sorted(unknown)}')
        inputs = [case for case in inputs if case['id'] in args.case]
    if args.validate:
        criteria_count = sum(len(references[case['id']]['grilla']) for case in inputs)
        print(f'OK: {len(inputs)} casos; {criteria_count} criterios en total; sin etiquetas de evaluación en simulación.')
        return 0
    from phoenix.client import Client
    endpoint = os.getenv('PHOENIX_ENDPOINT', 'http://localhost:6006')
    client = Client(base_url=endpoint, api_key=os.getenv('PHOENIX_API_KEY') or None)
    model = GeminiModel(os.getenv('SIMULATOR_MODEL', 'gemini-2.5-flash'))
    ril = RILClient(os.getenv('RIL_API_URL', 'http://localhost:8090/api'),
                    os.getenv('RIL_APP_NAME', 'education_agent'),
                    int(os.getenv('RIL_TIMEOUT_SECONDS', '180')), os.getenv('RIL_API_TOKEN'))
    apps = ril.request('GET', '/list-apps')
    if ril.app_name not in apps:
        raise ValueError(f'La API ADK no ofrece {ril.app_name}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
    output_dir = args.output_dir / stamp
    simulator = Simulator(ril, model, TranscriptStore(output_dir / 'conversations.jsonl'), args.exchanges)
    judge = None if args.no_judge else Judge(
        GeminiModel(os.getenv('JUDGE_MODEL', 'gemini-2.5-flash')),
        TranscriptStore(output_dir / 'evaluations.jsonl'))
    experiment = run_phoenix(client, inputs, references, simulator, judge, args.repetitions,
                             args.experiment_name, 'ril-education')
    print(f'Experimento registrado en {endpoint}; respaldo: {output_dir}')
    if isinstance(experiment, dict):
        experiment_id = experiment.get('id') or experiment.get('experiment_id')
    else:
        experiment_id = getattr(experiment, 'id', None)
    if experiment_id:
        print(f'ID: {experiment_id}')
    transcripts = output_dir / 'conversations.jsonl'
    records = read_records(transcripts)
    failed = len(records) != len(inputs) * args.repetitions or any(record['status'] != 'completed' for record in records)
    if judge is not None:
        evaluations = output_dir / 'evaluations.jsonl'
        count = sum(record.get('status') == 'completed' for record in read_records(evaluations))
        failed = failed or count != len(inputs) * args.repetitions
    return 1 if failed else 0


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


if __name__ == '__main__':
    sys.exit(main())
