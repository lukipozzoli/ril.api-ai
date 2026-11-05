import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import run
from adk_events import usage_events
from execution_metrics import (ExecutionMetrics, call_model, current_metrics, format_seconds, format_tokens,
                               measured_execution, normalize_usage, record_model_attempt, ril_request)
from phoenix_reporting import summary_output, write_run_report


def reported(prompt=100, output=10, reasoning=20, cached=50):
    return {'promptTokenCount': prompt, 'candidatesTokenCount': output, 'thoughtsTokenCount': reasoning,
            'cachedContentTokenCount': cached, 'totalTokenCount': prompt + output + reasoning}


class MetricsTests(unittest.TestCase):
    def test_reasoning_and_cache_are_not_counted_twice(self):
        data = normalize_usage(reported())
        self.assertEqual(data['total_tokens'], 130)
        self.assertEqual(data['completion_tokens'], 30)
        self.assertEqual(data['cached_input_tokens'], 50)
        self.assertTrue(data['complete'])
        sdk = SimpleNamespace(prompt_token_count=100, candidates_token_count=10, thoughts_token_count=20,
                              cached_content_token_count=50, total_token_count=130)
        self.assertEqual(normalize_usage(sdk), data)

    def test_missing_usage_zero_and_partial_usage_remain_distinct(self):
        self.assertIsNone(normalize_usage(None))
        self.assertIsNone(normalize_usage({'totalTokenCount': True}))
        self.assertIsNone(normalize_usage({'promptTokenCount': 200, 'totalTokenCount': 100}))
        zero = normalize_usage({'promptTokenCount': 0, 'totalTokenCount': 0})
        self.assertEqual(zero['completion_tokens'], 0)
        self.assertTrue(zero['complete'])
        partial = normalize_usage({'promptTokenCount': 100, 'candidatesTokenCount': 10})
        self.assertEqual(partial['total_tokens'], 110)
        self.assertFalse(partial['complete'])
        self.assertIn('parcial', format_tokens(partial))
        self.assertIn('Sin datos', format_tokens(None))

    def test_partial_adk_snapshots_are_replaced_and_tool_results_are_not_model_calls(self):
        events = [
            {'id': 'model-1', 'partial': True, 'usageMetadata': reported(50)},
            {'id': 'model-1', 'partial': False, 'usageMetadata': reported(100)},
            {'id': 'model-1', 'partial': False, 'usageMetadata': reported(100)},
            {'id': 'tool-1', 'content': {'parts': [{'functionResponse': {'name': 'tool'}}]}},
            {'id': 'user-1', 'content': {'role': 'user', 'parts': [{'text': 'Pregunta del usuario.'}]}},
            {'id': 'model-2', 'content': {'parts': [{'text': 'Respuesta sin metadatos.'}]}}]
        records = usage_events(events)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]['usage']['totalTokenCount'], 130)
        self.assertIsNone(records[1]['usage'])
        self.assertEqual(len(usage_events([{'usageMetadata': reported()}, {'usageMetadata': reported()}])), 2)
        self.assertFalse(usage_events([{'id': True, 'usageMetadata': reported()}])[0]['identified'])

    def test_ril_model_name_is_taken_from_adk_for_native_phoenix_token_accounting(self):
        event = {'id': 'response-1', 'modelVersion': 'gemini-2.5-flash', 'usageMetadata': reported(),
                 'content': {'role': 'model', 'parts': [{'text': 'Respuesta del agente.'}]}}
        client = SimpleNamespace(app_name='education_agent', send=lambda *args: [event])
        @measured_execution('live')
        def execute():
            simulator = run.Simulator(client, None, None)
            record = {'user_id': 'test', 'session_id': 'test', 'messages': [], 'turns': []}
            simulator._turn(record, 'Pregunta.', 'dialogue')
            return current_metrics().snapshot()
        result = execute()
        self.assertEqual(result['calls'][0]['model'], 'gemini-2.5-flash')
        self.assertEqual(result['calls'][0]['reported_models'], ['gemini-2.5-flash'])
        self.assertEqual(result['usage']['total_tokens'], 130)

    def sdk_model(self, responses):
        model = run.GeminiModel.__new__(run.GeminiModel)
        model.model = 'test-model'
        model.types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        from unittest.mock import Mock
        model.client = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=responses)))
        return model

    def test_transport_retry_preserves_unknown_consumption_and_counts_the_success_once(self):
        response = SimpleNamespace(text='Respuesta.', usage_metadata=reported())
        model = self.sdk_model([httpx.ReadTimeout('test timeout'), response])
        @measured_execution('live')
        def execute():
            call_model('simulator', model, 'instrucciones', {})
            return current_metrics().snapshot()
        with patch.object(run.time, 'sleep'):
            result = execute()
        self.assertEqual(result['usage']['total_tokens'], 130)
        self.assertFalse(result['usage']['complete'])
        self.assertEqual(result['usage']['missing_records'], 1)
        self.assertEqual(len(result['calls'][0]['attempts']), 2)
        self.assertIsNone(current_metrics())

    def test_invalid_json_still_records_consumed_tokens(self):
        model = self.sdk_model([SimpleNamespace(text='invalid-json', usage_metadata=reported())])
        @measured_execution('evaluation')
        def execute():
            with self.assertRaises(json.JSONDecodeError):
                call_model('plan_judge', model, 'instrucciones', {}, schema={})
            return current_metrics().snapshot()
        self.assertEqual(execute()['usage']['total_tokens'], 130)

    def test_parallel_conversations_do_not_share_measurements(self):
        barrier = Barrier(2)
        class Model:
            def complete(self, prompt):
                barrier.wait(timeout=5)
                record_model_attempt(reported(prompt))
                return 'Respuesta.'
        @measured_execution('live')
        def execute(prompt):
            call_model('simulator', Model(), prompt)
            return current_metrics().snapshot()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(execute, [100, 200]))
        self.assertEqual([result['usage']['total_tokens'] for result in results], [130, 230])

    def test_tokens_are_exported_once_on_llm_children_linked_to_the_experiment_task(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        provider, exporter = TracerProvider(), InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        @measured_execution('replay')
        def execute():
            current_metrics().tracer = provider.get_tracer('test')
            with ril_request() as call:
                call['attempts'].append({'usage': normalize_usage(reported())})
            return current_metrics().snapshot()
        with provider.get_tracer('test').start_as_current_span('experiment task'):
            result = execute()
        spans = exporter.get_finished_spans()
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0].attributes['llm.token_count.total'], 130)
        self.assertEqual(spans[0].attributes['llm.token_count.completion'], 30)
        self.assertEqual(spans[0].attributes['education.execution.mode'], 'replay')
        self.assertEqual(spans[0].parent.span_id, spans[1].context.span_id)
        self.assertNotIn('llm.token_count.total', spans[1].attributes)
        self.assertEqual(spans[0].attributes['openinference.span.kind'], 'LLM')
        self.assertEqual(spans[0].attributes['llm.model_name'], 'RIL / modelo no informado o mixto')
        self.assertEqual(result['stages']['ril']['usage']['total_tokens'], 130)
        provider.shutdown()

    def test_replay_summary_does_not_import_original_consumption_into_fresh_metrics(self):
        class Model:
            def complete(self):
                record_model_attempt(reported())
        @measured_execution('replay')
        def execute():
            call_model('plan_judge', Model())
            current = current_metrics().snapshot()
            original = {'type': 'original', 'status': 'failed', 'execution_metrics': {
                'usage': {'total_tokens': 90000}, 'duration_seconds': 1000}}
            return summary_output(original, {'test': {'label': 'Incompleta', 'explanation': 'Motivo.'}},
                                  'Municipio', execution_metrics=current)
        result = execute()
        self.assertEqual(result['execution_metrics']['usage']['total_tokens'], 130)
        self.assertEqual(result['conversation']['execution_metrics']['usage']['total_tokens'], 90000)
        self.assertIn('reproducción', result['messages'][0]['content'])

    def test_run_wall_time_is_backed_up_and_published_without_losing_existing_metadata(self):
        experiment = {'experiment_id': 'test', 'experiment_metadata': {'protocol_version': 'test'},
                      'execution_summary': {'duration_seconds': 12.5, 'mode': 'live'}}
        with tempfile.TemporaryDirectory() as directory, patch('httpx.patch') as request:
            run.publish_execution_summary(experiment, directory, 'http://localhost:6006')
            payload = request.call_args.kwargs['json']['metadata']
            self.assertEqual(payload['protocol_version'], 'test')
            self.assertEqual(payload['execution_summary']['duration_seconds'], 12.5)
            from pathlib import Path
            self.assertEqual(json.loads((Path(directory) / 'execution.json').read_text())['mode'], 'live')

    def test_export_failure_does_not_replace_a_successful_task_result(self):
        @measured_execution('live')
        def execute():
            return {'status': 'completed'}
        with patch.object(ExecutionMetrics, 'publish', side_effect=RuntimeError('test exporter')):
            with self.assertWarns(UserWarning):
                self.assertEqual(execute(), {'status': 'completed'})
        self.assertIsNone(current_metrics())

    def test_visual_report_keeps_runtime_and_usage_separate_from_quality(self):
        class Model:
            def complete(self): record_model_attempt(reported())
        @measured_execution('live')
        def execute():
            call_model('simulator', Model())
            return current_metrics().snapshot()
        output = summary_output({'status': 'failed', 'caso_id': 'case'},
                                {'test': {'label': 'Incompleta', 'explanation': 'Motivo.'}},
                                'Municipio', execution_metrics=execute())
        with tempfile.TemporaryDirectory() as directory:
            document = write_run_report({'task_runs': [{'output': output}],
                                         'execution_summary': {'duration_seconds': 119.9}}, directory).read_text(encoding='utf-8')
        self.assertIn('2 min 0 s', document)
        self.assertIn('130 tokens', document)
        self.assertIn('Consumo por componente', document)
        self.assertEqual(format_seconds(119.9), '2 min 0 s')


if __name__ == '__main__':
    unittest.main()
