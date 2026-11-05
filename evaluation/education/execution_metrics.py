"""Per-execution timing and reported token usage, independent of evaluation scores."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import time
import warnings

VERSION = 'execution-metrics-v1'
STAGES = {'ril': 'RIL', 'simulator': 'Simulador', 'verifier': 'Verificador de fidelidad',
          'plan_judge': 'Evaluación del plan', 'memory_judge': 'Evaluación de memoria'}
TOKEN_FIELDS = ('input_tokens', 'output_tokens', 'reasoning_tokens', 'cached_input_tokens',
                'completion_tokens', 'total_tokens')
_ACTIVE = ContextVar('education_execution_metrics', default=None)
_CALL = ContextVar('education_model_call', default=None)


def normalize_usage(usage):
    if usage is None:
        return None
    def count(snake, camel):
        value = usage.get(snake, usage.get(camel)) if isinstance(usage, dict) else getattr(usage, snake, None)
        return value if type(value) is int and value >= 0 else None
    result = {name: count(snake, camel) for name, snake, camel in [
        ('input_tokens', 'prompt_token_count', 'promptTokenCount'),
        ('output_tokens', 'candidates_token_count', 'candidatesTokenCount'),
        ('reasoning_tokens', 'thoughts_token_count', 'thoughtsTokenCount'),
        ('cached_input_tokens', 'cached_content_token_count', 'cachedContentTokenCount'),
        ('total_tokens', 'total_token_count', 'totalTokenCount')]}
    if not any(value is not None for value in result.values()):
        return None
    prompt, total = result['input_tokens'], result['total_tokens']
    # Provider total includes reasoning; cached input is already part of prompt tokens.
    completion = total - prompt if total is not None and prompt is not None and total >= prompt else None
    if total is not None and prompt is not None and (total < prompt or
            sum(value for value in (result['output_tokens'], result['reasoning_tokens']) if value is not None) > total - prompt):
        return None
    if prompt is not None and result['cached_input_tokens'] is not None and result['cached_input_tokens'] > prompt:
        return None
    result['completion_tokens'] = completion
    if completion == 0:
        result['output_tokens'] = result['reasoning_tokens'] = 0
    elif completion is not None and result['output_tokens'] == completion and result['reasoning_tokens'] is None:
        result['reasoning_tokens'] = 0
    result['complete'] = total is not None and prompt is not None and completion is not None
    if total is None:
        components = [result[field] for field in ('input_tokens', 'output_tokens', 'reasoning_tokens')]
        result['total_tokens'] = sum(value for value in components if value is not None) if any(value is not None for value in components) else None
        generated = [result['output_tokens'], result['reasoning_tokens']]
        result['completion_tokens'] = sum(value for value in generated if value is not None) if any(value is not None for value in generated) else None
    return result


def sum_usage(records):
    result = {field: sum(record[field] for record in records if record is not None and record.get(field) is not None)
              if any(record is not None and record.get(field) is not None for record in records) else None
              for field in TOKEN_FIELDS}
    result.update(records=len(records), missing_records=sum(record is None or not record.get('complete') for record in records),
                  complete=bool(records) and all(record is not None and record.get('complete') for record in records))
    return result


class ExecutionMetrics:
    def __init__(self, mode):
        self.mode, self.started = mode, time.perf_counter()
        self.calls = []
        self.run_id = self.case_id = None
        self.trace_export = None
        self.tracer = None

    def snapshot(self, stages=None, duration_seconds=None):
        calls = [call for call in self.calls if stages is None or call['stage'] in stages]
        groups = {}
        for stage in STAGES:
            selected = [call for call in calls if call['stage'] == stage]
            if selected:
                groups[stage] = {'label': STAGES[stage], 'seconds': sum(call['seconds'] for call in selected),
                                 'requests': len(selected), 'usage': sum_usage([
                                     attempt.get('usage') for call in selected for attempt in call['attempts']])}
        return {'version': VERSION, 'mode': self.mode,
                'duration_seconds': time.perf_counter() - self.started if duration_seconds is None else duration_seconds,
                'stages': groups,
                'usage': sum_usage([attempt.get('usage') for call in calls for attempt in call['attempts']]),
                'calls': deepcopy(calls)}

    def publish(self):
        from opentelemetry import trace
        span = trace.get_current_span()
        if not span.is_recording():
            return
        data = self.snapshot()
        attrs = {'education.execution.mode': self.mode, 'education.execution.seconds': data['duration_seconds'],
                 'education.usage.complete': data['usage']['complete'],
                 'education.usage.missing_records': data['usage']['missing_records']}
        for key, value in (('run_id', self.run_id), ('case_id', self.case_id)):
            if value:
                attrs['education.' + key] = value
        for stage, metrics in data['stages'].items():
            attrs[f'education.{stage}.seconds'] = metrics['seconds']
            if metrics['usage']['total_tokens'] is not None:
                attrs[f'education.{stage}.tokens'] = metrics['usage']['total_tokens']
        span.set_attributes(attrs)
        # Phoenix counts tokens on LLM spans, not on the client's CHAIN task span.
        # Export each measured call once, as a child of the active experiment task.
        if self.tracer is not None:
            self._publish_calls(self.tracer)
        elif self.trace_export is not None:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            endpoint, headers = self.trace_export
            resource = getattr(span, 'resource', Resource({}))
            provider = TracerProvider(resource=resource)
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
                endpoint=endpoint.rstrip('/') + '/v1/traces', headers=headers, timeout=5)))
            try:
                self._publish_calls(provider.get_tracer('education.execution'))
                if not provider.force_flush(timeout_millis=10000):
                    warnings.warn('Phoenix no confirmó la exportación de las mediciones; consulte el respaldo local.')
            finally:
                provider.shutdown()

    def _publish_calls(self, tracer):
        for call in self.calls:
            usage = sum_usage([attempt.get('usage') for attempt in call['attempts']])
            attrs = {'openinference.span.kind': 'LLM', 'education.component': call['stage'],
                     'education.execution.mode': self.mode, 'education.usage.complete': usage['complete'],
                     'education.usage.missing_records': usage['missing_records'],
                     'education.request.seconds': call['seconds']}
            attrs['llm.model_name'] = call.get('model') or 'RIL / modelo no informado o mixto'
            attrs.update(self._token_attributes(usage))
            child = tracer.start_span(STAGES[call['stage']], start_time=call['start_time_ns'], attributes=attrs)
            child.end(end_time=call['end_time_ns'])

    @staticmethod
    def _token_attributes(usage):
        attrs = {}
        for field, attribute in [('input_tokens', 'prompt'), ('completion_tokens', 'completion'),
                                 ('total_tokens', 'total'), ('reasoning_tokens', 'completion_details.reasoning'),
                                 ('cached_input_tokens', 'prompt_details.cache_read')]:
            if usage[field] is not None:
                attrs['llm.token_count.' + attribute] = usage[field]
        return attrs


def current_metrics():
    return _ACTIVE.get()


def measured_execution(mode):
    def decorate(function):
        @wraps(function)
        def execute(*args, **kwargs):
            if current_metrics() is not None:
                return function(*args, **kwargs)
            meter = ExecutionMetrics(mode)
            token = _ACTIVE.set(meter)
            try:
                return function(*args, **kwargs)
            finally:
                try:
                    meter.publish()
                except Exception as exc:
                    warnings.warn(f'No se pudieron publicar las mediciones en Phoenix ({type(exc).__name__}); consulte el respaldo local.')
                finally:
                    _ACTIVE.reset(token)
        return execute
    return decorate


def record_model_attempt(usage=None, error_type=None):
    call = _CALL.get()
    if call is not None:
        call['attempts'].append({'usage': normalize_usage(usage), 'error_type': error_type})


def call_model(stage, model, *args, **kwargs):
    meter = current_metrics()
    if meter is None:
        return model.complete(*args, **kwargs)
    call = {'stage': stage, 'model': getattr(model, 'model', 'unknown'), 'attempts': [], 'start_time_ns': time.time_ns()}
    started = time.perf_counter()
    token = _CALL.set(call)
    try:
        return model.complete(*args, **kwargs)
    finally:
        _CALL.reset(token)
        call['seconds'] = time.perf_counter() - started
        call['end_time_ns'] = time.time_ns()
        if not call['attempts']:
            call['attempts'].append({'usage': None, 'error_type': None})
        meter.calls.append(call)


@contextmanager
def ril_request():
    call = {'stage': 'ril', 'attempts': [], 'start_time_ns': time.time_ns()}
    started = time.perf_counter()
    try:
        yield call
    finally:
        call['seconds'] = time.perf_counter() - started
        call['end_time_ns'] = time.time_ns()
        if not call['attempts']:
            call['attempts'].append({'usage': None})
        if current_metrics() is not None:
            current_metrics().calls.append(call)


def format_seconds(value):
    if value is None:
        return 'Sin medición'
    minutes, seconds = divmod(round(value), 60)
    return f'{value:.1f} s' if value < 60 else f'{minutes} min {seconds} s'


def format_tokens(usage):
    value = (usage or {}).get('total_tokens')
    if value is None:
        return 'Sin datos de consumo'
    return f'{value:,}'.replace(',', '.') + (' tokens' if usage.get('complete') else ' tokens informados (parcial)')
