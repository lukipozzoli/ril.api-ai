"""Simulación de conversaciones de Educación y experimentos en Phoenix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

if __package__:
    from .adk_events import public_reply, read_memory_evidence, usage_events
    from .execution_metrics import (measured_execution, current_metrics, call_model, record_model_attempt,
                                    ril_request, normalize_usage)
    from .evaluation import (
        LEVELS, SIZES, SCORING_VERSION, EVALUATOR_VERSION, JUDGE_SCHEMA,
        evaluate_plan, evaluate_maturity, resolve_maturity_topic,
        EvaluationService, ModelJudge, ModelMemoryJudge, MemoryReviewService,
    )
    from .phoenix_reporting import create_evaluators as build_phoenix_evaluators
    from .phoenix_reporting import PRESENTATION_VERSION, conversation_output, summary_output, write_run_report
else:
    from adk_events import public_reply, read_memory_evidence, usage_events
    from execution_metrics import (measured_execution, current_metrics, call_model, record_model_attempt,
                                   ril_request, normalize_usage)
    from evaluation import (
        LEVELS, SIZES, SCORING_VERSION, EVALUATOR_VERSION, JUDGE_SCHEMA,
        evaluate_plan, evaluate_maturity, resolve_maturity_topic,
        EvaluationService, ModelJudge, ModelMemoryJudge, MemoryReviewService,
    )
    from phoenix_reporting import create_evaluators as build_phoenix_evaluators
    from phoenix_reporting import PRESENTATION_VERSION, conversation_output, summary_output, write_run_report

HERE = Path(__file__).resolve().parent
FINAL_PROMPTS = ('dame un plan',)
PROTOCOL_VERSION = 'education-dialogue-v11'
FIDELITY_VERSION = 'fidelity-catalog-v1'
INPUT_KEYS = {'id', 'municipio', 'provincia', 'poblacion_habitantes', 'problema',
              'rol_usuario', 'linea_entrada', 'situacion'}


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
        required = {'id', 'nivel_real', 'tamano', 'grilla'}
        if not required <= set(ref) or set(ref) - required - {'tema_madurez', 'nota_madurez'}:
            raise ValueError(f'{case["id"]}: referencia de evaluación inválida')
        if 'tema_madurez' in ref and (not isinstance(ref['tema_madurez'], str) or not ref['tema_madurez'].strip()):
            raise ValueError(f'{case["id"]}: tema de madurez inválido')
        if 'nota_madurez' in ref and (not isinstance(ref['nota_madurez'], str) or not ref['nota_madurez'].strip()):
            raise ValueError(f'{case["id"]}: nota de madurez inválida')
        ref['tema_madurez'] = resolve_maturity_topic(case['problema'], ref.get('tema_madurez'))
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
    def __init__(self, base_url, app_name='education_agent', timeout=180, token=None, *, agent_version='no declarada'):
        self.base_url = base_url.rstrip('/')
        self.app_name = app_name
        self.timeout = timeout
        self.token = token
        self.agent_version = agent_version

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
            error = RuntimeError(f'RIL {method} {path}: HTTP {exc.code}')
            error.http_status = exc.code
            raise error from None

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
                record_model_attempt(getattr(response, 'usage_metadata', None))
                break
            except (httpx.TransportError, ConnectionError, TimeoutError) as exc:
                record_model_attempt(error_type=type(exc).__name__)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            except Exception as exc:
                record_model_attempt(error_type=type(exc).__name__)
                raise
        if not response.text or not response.text.strip():
            raise ValueError('El modelo no devolvió texto')
        return json.loads(response.text) if schema is not None else response.text.strip()


JUDGE_INSTRUCTION = (HERE / "instructions/judge.tmpl").read_text(encoding="utf-8").strip()
MEMORY_INSTRUCTION = (HERE / 'instructions/memory_judge.tmpl').read_text(encoding='utf-8').strip()
SIMULATOR_INSTRUCTION = (HERE / "instructions/simulation.tmpl").read_text(encoding="utf-8").strip()
SIMULATOR_CHECK_INSTRUCTION = (HERE / "instructions/simulation_check.tmpl").read_text(encoding="utf-8").strip()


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


class SimulationValidationError(ValueError):
    """The simulated user could not produce a valid message within the retry limit."""


def fidelity_catalog(case):
    """Stable IDs resolve to literal case text; the reviewer never rewrites a citation."""
    catalog = []
    for field in sorted(INPUT_KEYS.intersection(case)):
        value = str(case[field])
        fragments = [value] + [part.strip() for part in re.findall(r'[^.!?]+[.!?]?', value) if part.strip()]
        for text in dict.fromkeys(fragments):
            catalog.append({'id': f'c{len(catalog)}', 'campo_ficha': field, 'texto': text})
    return catalog


def fidelity_message_fragments(message):
    """Only offer continuous source excerpts, never an ellipsis or text from another turn."""
    return sorted({message.strip()} | {part.strip() for part in
                  re.findall(r'[^.!?;,\n]+[.!?;]?', message) if part.strip()})


def fidelity_schema(message, catalog):
    common = {'texto': {'type': 'string', 'enum': fidelity_message_fragments(message)}}
    supported = {'type': 'object', 'properties': {
        **common, 'estado': {'type': 'string', 'enum': ['respaldada']},
        'evidencia_ids': {'type': 'array', 'minItems': 1,
                          'items': {'type': 'string', 'enum': [entry['id'] for entry in catalog]}}},
        'required': ['texto', 'estado', 'evidencia_ids']}
    unsupported = {'type': 'object', 'properties': {
        **common, 'estado': {'type': 'string', 'enum': ['no_informada', 'contradice']},
        'evidencia_ids': {'type': 'array', 'items': {'type': 'string', 'enum': [entry['id'] for entry in catalog]}}},
        'required': ['texto', 'estado', 'evidencia_ids']}
    return {'type': 'object', 'properties': {
        'fiel': {'type': 'boolean'}, 'motivo': {'type': 'string'},
        'afirmaciones': {'type': 'array', 'items': {'anyOf': [supported, unsupported]}}},
        'required': ['fiel', 'motivo', 'afirmaciones']}


def validate_fidelity(check, message, case):
    """Require explicit case evidence for factual assertions, including negative facts."""
    if (not isinstance(check, dict) or type(check.get('fiel')) is not bool
            or not isinstance(check.get('motivo'), str) or not isinstance(check.get('afirmaciones'), list)):
        raise SimulationValidationError('La verificación de fidelidad no devolvió un resultado válido')
    result = dict(deepcopy(check), fiel_modelo=check['fiel'])
    problems = []
    catalog = {entry['id']: entry for entry in fidelity_catalog(case)}
    fragments = fidelity_message_fragments(message)
    for claim in result['afirmaciones']:
        if isinstance(claim, dict) and ('evidencia_ids' in claim or 'evidencia_id' in claim):
            identifiers = claim.get('evidencia_ids', [claim.get('evidencia_id')] if claim.get('evidencia_id') else [])
            if (not isinstance(identifiers, list) or any(not isinstance(key, str) or key not in catalog for key in identifiers)):
                problems.append({'tipo': 'revision', 'motivo': 'El revisor seleccionó un ID de evidencia que no existe en la ficha.'})
                continue
            if claim.get('texto') not in fragments:
                problems.append({'tipo': 'revision', 'motivo': 'El revisor no seleccionó un extracto permitido del mensaje propuesto.'})
                continue
            sources = [deepcopy(catalog[key]) for key in dict.fromkeys(identifiers)]
            source = sources[0] if sources else {}
            claim.update(campo_ficha=source.get('campo_ficha', ''), cita=source.get('texto', ''), evidencias_ficha=sources)
        # Literal legacy citations remain readable in historical backups and callers.
        if (not isinstance(claim, dict) or not isinstance(claim.get('texto'), str)
                or not claim['texto'].strip() or claim['texto'] not in message
                or claim.get('estado') not in ('respaldada', 'no_informada', 'contradice')):
            problems.append({'tipo': 'revision', 'motivo': 'La revisión no identificó un extracto exacto y válido del mensaje.'})
            continue
        quote, field = claim.get('cita'), claim.get('campo_ficha')
        # Reviewers sometimes list an explicit unknown as if it were a municipal fact.
        # Do not confuse "no tengo datos" with "no tenemos presupuesto/estrategias".
        if claim['estado'] != 'contradice' and re.match(
                r'(?i)^(?:(?:no|tampoco)\s+(?:tengo|tenemos|dispongo|disponemos|cuento|contamos)\s+(?:(?:de|con)\s+)?(?:datos|información|ese dato|el dato)\b|desconozco\b|(?:no|tampoco)\s+(?:sé|sabemos|me consta)\b)',
                claim['texto'].strip()):
            continue
        supported = (claim['estado'] == 'respaldada' and isinstance(field, str) and field in case
                     and isinstance(quote, str) and bool(quote.strip()) and quote in str(case[field]))
        evidence_valid = supported
        if supported:
            source_text = ('\n'.join(entry['texto'] for entry in claim['evidencias_ficha'])
                           if 'evidencia_ids' in claim or 'evidencia_id' in claim else quote)
            # Negation is semantic: "nadie las procesa" supports "no se procesan".
            # A fixed list of negative words wrongly rejects grounded paraphrases.
            # Do not infer these capabilities from a dashboard, enrolment or test results.
            for concept, source in [(r'asistencia|asisten\b', r'asistencia|asisten\b'),
                                    (r'detecci[oó]n\s+temprana|alerta temprana|(?:detectamos|identificamos)[^.!?]*riesgo', r'detec|alerta|riesgo'),
                                    (r'\bno\s+(?:tenemos|hay|contamos con)\s+(?:definidos\s+)?(?:objetivos|metas)\b', r'objetiv|\bmetas\b')]:
                if re.search(concept, claim['texto'], re.I) and not re.search(source, source_text, re.I):
                    supported = False
        if not supported:
            review_error = claim['estado'] == 'respaldada' and not evidence_valid
            reason = (f"El revisor marcó «{claim['texto']}» como respaldada, pero no citó un fragmento literal válido de la ficha."
                      if review_error else f"La ficha no respalda explícitamente «{claim['texto']}». Quite ese agregado o declare desconocimiento, sin afirmar que no existe.")
            problems.append({'tipo': 'revision' if review_error else 'contenido', 'texto': claim['texto'], 'motivo': reason})
    if not check['fiel'] and not problems:
        problems.append({'tipo': 'contenido', 'motivo': check['motivo']})
    result['problemas'] = problems
    result['origen'] = 'revisor' if any(p['tipo'] == 'revision' for p in problems) else 'simulador'
    if problems:
        result.update(fiel=False, motivo='\n'.join(p['motivo'] for p in problems))
    return result


class Simulator:
    def __init__(self, ril, model, store, exchanges=10, *, fidelity_model=None, verbose=False):
        if not 1 <= exchanges <= 10:
            raise ValueError('Los intercambios deben estar entre 1 y 10')
        self.ril, self.model, self.store, self.exchanges = ril, model, store, exchanges
        self.fidelity_model = fidelity_model
        self.verbose = verbose
        self.metadata = {'app_name': ril.app_name, 'intercambios': exchanges,
                         'ril_agent_version': getattr(ril, 'agent_version', 'no declarada'),
                         'ril_version_source': 'operator_declared',
                         'protocol_version': PROTOCOL_VERSION,
                         'simulator_model': getattr(model, 'model', 'test'),
                         'simulation_prompt_sha256': hashlib.sha256(SIMULATOR_INSTRUCTION.encode()).hexdigest(),
                         'simulator_fidelity_checked': fidelity_model is not None,
                         'simulation_check_version': FIDELITY_VERSION,
                         'simulation_check_prompt_sha256': hashlib.sha256(SIMULATOR_CHECK_INSTRUCTION.encode()).hexdigest()}

    @measured_execution('live')
    def __call__(self, input):
        # Strict allowlist even if a caller supplies an entire dataset example.
        case = {key: input[key] for key in INPUT_KEYS}
        run_id = str(uuid.uuid4())
        record = {
            'run_id': run_id, 'caso_id': case['id'], 'session_id': run_id,
            'user_id': f'eval-education-{run_id}', 'started_at': now(),
            'app_name': self.ril.app_name,
            'ril_agent_version': self.metadata['ril_agent_version'],
            'ril_version_source': self.metadata['ril_version_source'],
            'simulator_model': getattr(self.model, 'model', 'test'),
            'protocol_version': PROTOCOL_VERSION,
            'simulation_prompt_sha256': hashlib.sha256(SIMULATOR_INSTRUCTION.encode()).hexdigest(),
            'simulator_fidelity_checked': self.fidelity_model is not None,
            'simulation_check_version': FIDELITY_VERSION,
            'simulation_check_prompt_sha256': self.metadata['simulation_check_prompt_sha256'],
            'messages': [], 'turns': [], 'simulator_corrections': [], 'status': 'running',
            'simulator_fidelity_checks': [],
        }
        current_metrics().run_id, current_metrics().case_id = run_id, case['id']
        stage = 'conexion_ril'
        if self.verbose:
            print(f"\n[{case['id']}] Iniciando conversación independiente. RIL: {record['ril_agent_version']}", flush=True)
        try:
            self.ril.create_session(record['user_id'], record['session_id'])
            for index in range(self.exchanges):
                stage = 'simulador'
                message = case['linea_entrada'] if index == 0 else self._next_message(case, record)
                stage = 'respuesta_ril'
                self._turn(record, message, 'dialogue')
            for message in FINAL_PROMPTS:
                stage = 'respuesta_ril'
                self._turn(record, f"Para {case['municipio']}, sobre {case['problema']} y usando solo lo que conversamos: {message}. Indicá los próximos pasos y qué datos o decisiones siguen pendientes.", 'final')
            record['status'] = 'completed'
            if self.verbose:
                print(f"[{case['id']}] Conversación completada: {len(record['turns'])} turnos.\n", flush=True)
            return record
        except Exception as exc:
            record['status'] = 'failed'
            record['error_type'] = type(exc).__name__
            record['error_stage'] = stage
            record['failure_category'] = 'simulacion_invalida' if isinstance(exc, SimulationValidationError) else 'fallo_tecnico'
            record['failure_source'] = getattr(exc, 'failure_source', None)
            record['failure_reason'] = ('El funcionario simulado no produjo un mensaje válido tras las comprobaciones.'
                                        if record['failure_category'] == 'simulacion_invalida'
                                        else f'No se pudo completar la etapa {stage} ({type(exc).__name__}).')
            if record['failure_source'] == 'revisor_fidelidad':
                record['failure_reason'] = 'No se pudo verificar la respuesta: el revisor devolvió evidencias inválidas. No se concluye que el funcionario haya inventado datos.'
            if type(getattr(exc, 'http_status', None)) is int:
                record['http_status'] = exc.http_status
                record['failure_reason'] += f' HTTP {exc.http_status} devuelto por RIL.'
            exc.evaluation_record = record
            if self.verbose:
                print(f"[{case['id']}] PRUEBA SIN PUNTAJE: {record['failure_reason']} Revise el respaldo local.", flush=True)
            raise
        finally:
            record['finished_at'] = now()
            record['execution_metrics'] = current_metrics().snapshot()
            self.store.append(record)

    def _review_fidelity(self, case, record, message, last, attempt):
        catalog = fidelity_catalog(case)
        review_payload = {'ficha': case, 'mensaje_propuesto': message, 'ultimo_mensaje_del_asesor': last,
                          'evidencias_ficha': catalog, 'extractos_permitidos': fidelity_message_fragments(message)}
        schema = fidelity_schema(message, catalog)
        for review_attempt in range(2):
            response = call_model('verifier', self.fidelity_model, SIMULATOR_CHECK_INSTRUCTION, review_payload, schema=schema)
            try:
                check = validate_fidelity(response, message, case)
            except SimulationValidationError as exc:
                check = {'fiel': False, 'fiel_modelo': None, 'motivo': str(exc), 'afirmaciones': [],
                         'problemas': [{'tipo': 'revision', 'motivo': str(exc)}], 'origen': 'revisor'}
            record.setdefault('simulator_fidelity_checks', []).append({
                'turn_index': len(record['turns']), 'attempt': attempt + 1,
                'review_attempt': review_attempt + 1, 'message': message,
                'respuesta_original': deepcopy(response), **check})
            if check['fiel'] or check['origen'] != 'revisor':
                break
            review_payload = dict(review_payload, correccion_revision={
                'errores': check['problemas'],
                'instruccion': 'Revise el MISMO mensaje. Seleccione texto entre extractos_permitidos y evidencia_ids del catálogo evidencias_ficha. No transcriba citas, no use otros turnos ni agregue puntos suspensivos. Si no hay respaldo, use no_informada. Omita declaraciones de desconocimiento como hechos.'})
        return check

    def _next_message(self, case, record):
        last = record['messages'][-1]['content']
        payload = {'ficha': case, 'historial': record['messages'], 'ultimo_mensaje_del_asesor': last}
        correction_reasons = []
        for attempt in range(3):
            attempt_reasons = []
            message = call_model('simulator', self.model, SIMULATOR_INSTRUCTION, payload,
                                 temperature=0.7 if attempt == 0 else 0)
            normalized = ' '.join(re.sub(r'[^\w\s]', '', message.casefold()).split())
            listening_only = bool(re.fullmatch(r'(?:(?:sí|si)\s+)?(?:(?:lo|la|te)\s+)?(?:estoy\s+)?escuch(?:o|ando)', normalized))
            copied_adviser = len(message.strip()) > 40 and message.strip() == last.strip()
            closing_only = bool(re.fullmatch(r'(?:(?:dale|gracias|muchas gracias|de nada|perfecto|de acuerdo|te aviso|muchas gracias por la ayuda)[\s,]*)+', normalized))
            reason = ('Cerró el diálogo sin avanzar en la propuesta.' if closing_only else
                      'Repitió el mensaje del asesor en lugar de interpretar al funcionario.' if copied_adviser
                      else 'Respondió solo que escucha pese a tener preguntas pendientes.' if listening_only and '?' in last else None)
            if reason is None and self.fidelity_model is not None:
                check = self._review_fidelity(case, record, message, last, attempt)
                content_problems = [p for p in check['problemas'] if p['tipo'] == 'contenido']
                if not check['fiel'] and check['origen'] == 'revisor' and not content_problems:
                    error = SimulationValidationError('El revisor no aportó evidencias válidas tras corregir su revisión.')
                    error.failure_source = 'revisor_fidelidad'
                    raise error
                if not check['fiel']:
                    # Reject mixed reviews too, but repair their verified content errors first.
                    # The new candidate must pass an independent complete review before RIL.
                    attempt_reasons = [p['motivo'] for p in content_problems]
                    reason = 'Fidelidad a la ficha: ' + '\n'.join(attempt_reasons)
            if reason is None:
                return message
            record['simulator_corrections'].append({'turn_index': len(record['turns']),
                'attempt': attempt + 1, 'rejected_message': message, 'reason': reason})
            if self.verbose:
                print(f"[{case['id']}] Corrección del simulador {attempt + 1}/3: {reason}", flush=True)
            for problem in attempt_reasons or [reason]:
                if problem not in correction_reasons:
                    correction_reasons.append(problem)
            payload = dict(payload, mensaje_a_corregir=message, errores_a_corregir=list(correction_reasons), correccion_simulador=(
                'Respondé como funcionario a las preguntas del último mensaje del asesor. '
                'Editá el mensaje_a_corregir: conservá sus partes respaldadas por la ficha. '
                'Corregí todos los errores_a_corregir; no vuelvas a generar la respuesta desde cero. '
                'Usá los datos de la ficha; para cada dato o decisión ausente, aclará que no está disponible o definido. '
                'Decir "no tengo ese dato" es distinto de "no existe" o "todavía no lo definimos"; '
                'no afirmes ninguna de estas dos últimas cosas si la ficha no lo dice. '
                'No respondas solo que estás escuchando ni repitas las preguntas del asesor. '
                'Si no hay preguntas, pedí aclarar un paso de su propuesta, sin cerrar el diálogo ni inventar acuerdos.'))
            payload['correccion_simulador'] += ' Corrija este problema concreto: ' + reason
        raise SimulationValidationError('El simulador no logró responder a las preguntas tras tres intentos; revise simulator_corrections')

    def _turn(self, record, message, phase):
        record['messages'].append({'role': 'user', 'content': message, 'phase': phase})
        if self.verbose:
            print(f"\n[{record['caso_id']}] Turno {len(record['turns']) + 1} | Funcionario:\n{message}\n", flush=True)
        with ril_request() as measured:
            events = self.ril.send(record['user_id'], record['session_id'], message)
            reported = usage_events(events)
            models = {event['model'] for event in reported if isinstance(event.get('model'), str) and event['model']}
            measured['reported_models'] = sorted(models)
            measured['model'] = (next(iter(models)) if len(models) == 1 and all(
                isinstance(event.get('model'), str) and event['model'] in models for event in reported)
                                 else 'RIL / modelo no informado o mixto')
            for event in reported:
                usage = normalize_usage(event['usage'])
                if usage is not None and (event['partial'] or not event['identified']):
                    usage['complete'] = False
                measured['attempts'].append({'usage': usage, 'event_id': event['event_id'],
                                             'partial': event['partial'], 'model': event.get('model')})
        # Keep all tool calls, results, usage and state deltas, including errors.
        record['turns'].append({'index': len(record['turns']), 'phase': phase,
                                'user_message': message, 'events': events,
                                'duration_seconds': measured['seconds'], 'usage_records': deepcopy(measured['attempts'])})
        answer = public_reply(events)
        record['messages'].append({'role': 'assistant', 'content': answer, 'phase': phase})
        if self.verbose:
            print(f"[{record['caso_id']}] RIL:\n{answer}\n", flush=True)


def saved_maturity(output, expected):
    return evaluate_maturity(read_memory_evidence(output), expected)


def Judge(model, store, *, plan_evaluator=evaluate_plan,
          memory_evaluator=saved_maturity, scoring_version=SCORING_VERSION):
    """Compatibility factory: wire adapters and policies at the composition root."""
    return EvaluationService(ModelJudge(model, JUDGE_INSTRUCTION), store,
        memory_evaluator=memory_evaluator, plan_evaluator=plan_evaluator,
        scoring_version=scoring_version,
        tool_evaluator=MemoryReviewService(read_memory_evidence, ModelMemoryJudge(model, MEMORY_INSTRUCTION)))


def create_evaluators(judge, *, report_store=None):
    return build_phoenix_evaluators(judge,
        memory_evaluator=getattr(judge, 'assess_memory', saved_maturity),
        tool_evaluator=getattr(judge, 'assess_tools', None), report_store=report_store)


def reevaluate_experiment(client, experiment_id, judge):
    """Use Phoenix's original outputs and references without calling RIL again."""
    experiment = client.experiments.get_experiment(experiment_id=experiment_id)
    result = client.experiments.evaluate_experiment(
        experiment=experiment, evaluators=create_evaluators(judge), retries=0, timeout=7200)
    return result


class ReplaySimulator:
    """Reuse each original conversation exactly once, without contacting RIL."""

    def __init__(self, experiment, examples, inputs, store, *, verbose=False):
        self.store, self.verbose = store, verbose
        expected = {case['id']: case for case in inputs}
        self.inputs = deepcopy(expected)
        source_examples = {str(key): example for example in examples
                           for key in (example['id'], example.get('node_id')) if key is not None}
        grouped, seen = {}, set()
        for task in experiment['task_runs']:
            output = conversation_output(task.get('output'))
            if task.get('error') or not isinstance(output, dict) or output.get('status') not in ('completed', 'failed'):
                raise ValueError('El experimento contiene ejecuciones sin una conversación verificable.')
            case_id = output.get('caso_id')
            example = source_examples.get(str(task['dataset_example_id']))
            if case_id not in expected or example is None or example['input'] != expected[case_id]:
                raise ValueError('Las fichas actuales no coinciden con las originales; no se reinterpreta otra conversación como el mismo caso.')
            identifier = output.get('run_id')
            if not isinstance(identifier, str) or identifier in seen:
                raise ValueError('Las conversaciones originales deben tener identificadores únicos.')
            seen.add(identifier)
            grouped.setdefault(case_id, []).append((task['repetition_number'], deepcopy(output)))
        if set(grouped) != set(expected) or len({len(runs) for runs in grouped.values()}) != 1:
            raise ValueError('Se requiere la misma cantidad de conversaciones originales para todos los casos.')
        for runs in grouped.values():
            if len({number for number, _ in runs}) != len(runs):
                raise ValueError('Hay repeticiones duplicadas en el experimento original.')
        self.repetitions = len(next(iter(grouped.values())))
        self.outputs = {case: deque(output for _, output in sorted(runs, key=lambda item: item[0]))
                        for case, runs in grouped.items()}
        original = experiment.get('experiment_metadata') or {}
        keys = ('app_name', 'intercambios', 'ril_agent_version', 'ril_version_source', 'protocol_version',
                'simulator_model', 'simulation_prompt_sha256', 'simulator_fidelity_checked',
                'simulation_check_version', 'simulation_check_prompt_sha256')
        self.metadata = {key: original[key] for key in keys if key in original}
        self.metadata.update(conversation_source='phoenix_replay', source_experiment_id=experiment['experiment_id'],
                             source_dataset_version_id=experiment['dataset_version_id'])

    def __call__(self, input):
        if input != self.inputs.get(input.get('id')):
            raise ValueError('La ficha de replay cambió después de validar el experimento original.')
        queue = self.outputs.get(input['id'])
        if not queue:
            raise ValueError('No quedan conversaciones originales para este caso; no se repiten ni generan otras.')
        output = queue.popleft()
        if self.verbose:
            print(f"[{input['id']}] Reevaluando conversación guardada {output['run_id']}.", flush=True)
        self.store.append(output)
        return output


def run_phoenix(client, inputs, references, simulator, judge, repetitions, experiment_name, dataset_name, *, trace_endpoint=None):
    """Client injection also permits integration-contract tests without credentials."""
    execution_started, execution_started_at = time.perf_counter(), now()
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

    reports = {}
    evaluators = create_evaluators(judge, report_store=reports) if judge is not None else None
    mode = 'replay' if simulator.metadata.get('conversation_source') == 'phoenix_replay' else 'live'
    if (getattr(judge, 'metadata', {}).get('evaluation_source') or '').startswith('presentation_only'):
        mode = 'presentation_only'

    @measured_execution(mode)
    def task(input):
        current_metrics().case_id = input['id']
        if trace_endpoint is not None:
            headers = {'Authorization': 'Bearer ' + os.environ['PHOENIX_API_KEY']} if os.getenv('PHOENIX_API_KEY') else {}
            current_metrics().trace_export = (trace_endpoint, headers)
        try:
            output = simulator(input)
        except Exception as exc:
            failed = getattr(exc, 'evaluation_record', None)
            if isinstance(failed, dict) and failed.get('status') == 'failed':
                output = failed
            else:
                raise
        current_metrics().run_id = output.get('run_id')
        if evaluators is None:
            return output
        reports.setdefault(output['run_id'], {})['nivel_real'] = references[input['id']]['nivel_real']
        results = {}
        for name, evaluator in evaluators.items():
            try:
                results[name] = evaluator(output, references[input['id']])
            except Exception as exc:
                # The evaluator cache preserves the error for Phoenix's annotation stage.
                # Keep the conversation visible and never turn a judge failure into zero.
                results[name] = {'label': 'Evaluación no disponible',
                                 'explanation': 'No se pudo completar la evaluación.',
                                 'error_type': type(exc).__name__}
        return summary_output(output, results, input['municipio'], reports.get(output['run_id']),
                              execution_metrics=current_metrics().snapshot())

    result = client.experiments.run_experiment(dataset=dataset, task=task,
        evaluators=evaluators, repetitions=repetitions, retries=0,
        timeout=7200, experiment_name=experiment_name,
        experiment_metadata={'dataset_sha256': digest, **simulator.metadata,
                             **(judge.metadata if judge is not None else {}),
                             'presentation_version': PRESENTATION_VERSION})
    if isinstance(result, dict) and 'task_runs' in result:
        result['execution_summary'] = {'started_at': execution_started_at, 'finished_at': now(),
                                       'duration_seconds': time.perf_counter() - execution_started,
                                       'mode': mode, 'expected_conversations': len(inputs) * repetitions}
    return result


def publish_execution_summary(experiment, directory, endpoint):
    """Persist run wall time separately from Phoenix's average conversation latency."""
    summary = experiment.get('execution_summary') if isinstance(experiment, dict) else None
    if summary is None:
        return
    path = Path(directory) / 'execution.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    import httpx
    metadata = {**experiment.get('experiment_metadata', {}), 'execution_summary': summary}
    identifier = experiment.get('experiment_id') or experiment.get('id')
    headers = {'Authorization': 'Bearer ' + os.environ['PHOENIX_API_KEY']} if os.getenv('PHOENIX_API_KEY') else {}
    try:
        response = httpx.patch(endpoint.rstrip('/') + '/v1/experiments/' + quote(identifier, safe=''),
                               json={'metadata': metadata}, headers=headers, timeout=15)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        print(f'No se pudo registrar el tiempo total en Phoenix ({type(exc).__name__}); se conserva en {path}.', file=sys.stderr)


def open_report_browser(uri):
    if sys.platform != 'win32':
        return webbrowser.open(uri, new=2)
    # Windows associates HTML files independently from its default web browser.
    import ctypes
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r'Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice') as key:
        browser_id = winreg.QueryValueEx(key, 'ProgId')[0]
    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, browser_id + r'\shell\open\command') as key:
        command = winreg.QueryValueEx(key, '')[0]
    split_command = ctypes.windll.shell32.CommandLineToArgvW
    split_command.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    split_command.restype = ctypes.POINTER(ctypes.c_wchar_p)
    count = ctypes.c_int()
    argv = split_command(os.path.expandvars(command), ctypes.byref(count))
    if not argv:
        return False
    try:
        args = [argv[index] for index in range(count.value)]
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = [ctypes.c_void_p]
        free.restype = ctypes.c_void_p
        free(ctypes.cast(argv, ctypes.c_void_p))
    placeholders = ('%1', '%L', '%l', '%u', '%U')
    if not args or not any(marker in arg for arg in args[1:] for marker in placeholders):
        return False
    for marker in placeholders:
        args = [arg.replace(marker, uri) for arg in args]
    subprocess.Popen(args)  # Argument list only: never execute a shell command.
    return True


def show_report(report_path, *, open_browser=True):
    """Open HTML through the default browser, without relying on file associations."""
    report_path = Path(report_path).resolve()
    print(f'Informe visual: {report_path}', flush=True)
    if not open_browser:
        return
    try:
        opened = open_report_browser(report_path.as_uri())
    except Exception:
        opened = False
    if not opened:
        print('No se pudo abrir el navegador. Abra la ruta del informe manualmente en su navegador.',
              file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=HERE / '.env.example')
    parser.add_argument('--simulation', type=Path, default=HERE / 'cases/simulation.json')
    parser.add_argument('--evaluation', type=Path, default=HERE / 'cases/evaluation.json')
    parser.add_argument('--validate', action='store_true', help='Valida los casos sin red ni llamadas a modelos')
    parser.add_argument('--case', action='append', default=[], help='ID de caso; repetible')
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--exchanges', type=int, default=10)
    parser.add_argument('--no-judge', action='store_true', help='Solo generar conversaciones')
    parser.add_argument('--ril-version', help='Versión declarada del agente remoto; también RIL_AGENT_VERSION. No se verifica por ADK.')
    parser.add_argument('--verbose', action='store_true', help='Muestra cada mensaje público, respuesta y corrección en la terminal')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--reevaluate-experiment', help='Actualiza métricas del experimento original, con sus referencias originales')
    mode.add_argument('--replay-experiment', help='Nuevo experimento con las mismas conversaciones y las referencias actuales; no llama a RIL')
    parser.add_argument('--experiment-name', default='education-simulation')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'results')
    parser.add_argument('--no-open-report', action='store_true',
                        help='No abre el informe HTML en el navegador al terminar (servidores o ejecución automática)')
    args = parser.parse_args(argv)
    load_env(args.env_file)
    if (args.reevaluate_experiment or args.replay_experiment) and (args.no_judge or args.validate or args.case):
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
        completed_ids = {output['run_id'] for record in experiment['task_runs']
                         if isinstance(output := conversation_output(record.get('output')), dict)
                         and output.get('status') == 'completed'}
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
    if args.replay_experiment:
        from phoenix.client import Client
        endpoint = os.getenv('PHOENIX_ENDPOINT', 'http://localhost:6006')
        client = Client(base_url=endpoint, api_key=os.getenv('PHOENIX_API_KEY') or None)
        source = client.experiments.get_experiment(experiment_id=args.replay_experiment)
        dataset = client.datasets.get_dataset(dataset={'id': source['dataset_id']}, version_id=source['dataset_version_id'])
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
        output_dir = args.output_dir / ('replay-' + stamp)
        replay = ReplaySimulator(source, dataset.examples, inputs,
                                 TranscriptStore(output_dir / 'conversations.jsonl'), verbose=args.verbose)
        if args.repetitions not in (1, replay.repetitions):
            parser.error('Las repeticiones de replay se toman del experimento original.')
        judge_store = TranscriptStore(output_dir / 'evaluations.jsonl')
        judge = Judge(GeminiModel(os.getenv('JUDGE_MODEL', 'gemini-2.5-flash')), judge_store)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'source-experiment.json').write_text(json.dumps({
            **replay.metadata, 'original_references': {example['input']['id']: example['output'] for example in dataset.examples},
            'current_references': references}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Reevaluación comparativa: {len(inputs)} casos, {replay.repetitions} conversaciones originales por caso. Respaldo: {output_dir}', flush=True)
        result = run_phoenix(client, inputs, references, replay, judge, replay.repetitions, args.experiment_name, 'ril-education', trace_endpoint=endpoint)
        publish_execution_summary(result, output_dir, endpoint)
        report_path = write_run_report(result, output_dir, {case['id']: case['municipio'] for case in inputs},
                                       endpoint, expected_count=len(inputs) * replay.repetitions)
        show_report(report_path, open_browser=not args.no_open_report)
        print(f'Nuevo experimento: {result.get("experiment_id") or result.get("id")}. Respaldo: {output_dir}', flush=True)
        records = read_records(output_dir / 'conversations.jsonl')
        evaluations = read_records(judge_store.path)
        return 0 if (len(records) == len(inputs) * replay.repetitions
                     and all(r['status'] == 'completed' for r in records)
                     and {r['run_id'] for r in records} == {r['run_id'] for r in evaluations if r['status'] == 'completed'}) else 1
    from phoenix.client import Client
    endpoint = os.getenv('PHOENIX_ENDPOINT', 'http://localhost:6006')
    client = Client(base_url=endpoint, api_key=os.getenv('PHOENIX_API_KEY') or None)
    model = GeminiModel(os.getenv('SIMULATOR_MODEL', 'gemini-2.5-flash'))
    ril = RILClient(os.getenv('RIL_API_URL', 'http://localhost:8090/api'),
                    os.getenv('RIL_APP_NAME', 'education_agent'),
                    int(os.getenv('RIL_TIMEOUT_SECONDS', '180')), os.getenv('RIL_API_TOKEN'),
                    agent_version=args.ril_version or os.getenv('RIL_AGENT_VERSION') or 'no declarada')
    apps = ril.request('GET', '/list-apps')
    if ril.app_name not in apps:
        raise ValueError(f'La API ADK no ofrece {ril.app_name}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
    output_dir = args.output_dir / stamp
    simulator = Simulator(ril, model, TranscriptStore(output_dir / 'conversations.jsonl'), args.exchanges, fidelity_model=model, verbose=args.verbose)
    judge = None if args.no_judge else Judge(
        GeminiModel(os.getenv('JUDGE_MODEL', 'gemini-2.5-flash')),
        TranscriptStore(output_dir / 'evaluations.jsonl'))
    print(f'Casos: {len(inputs)}; conversaciones por caso: {args.repetitions}; intercambios: {args.exchanges}.', flush=True)
    print(f'RIL (versión declarada): {ril.agent_version}. Respaldo: {output_dir}', flush=True)
    experiment = run_phoenix(client, inputs, references, simulator, judge, args.repetitions,
                             args.experiment_name, 'ril-education', trace_endpoint=endpoint)
    publish_execution_summary(experiment, output_dir, endpoint)
    report_path = write_run_report(experiment, output_dir, {case['id']: case['municipio'] for case in inputs},
                                   endpoint, expected_count=len(inputs) * args.repetitions)
    show_report(report_path, open_browser=not args.no_open_report)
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
