import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run


class MemoryStore:
    def __init__(self):
        self.records = []

    def append(self, record):
        self.records.append(copy.deepcopy(record))


class FakeRIL:
    app_name = 'education_agent'

    def __init__(self, fail_at=None):
        self.sessions, self.sent = [], []
        self.fail_at = fail_at

    def create_session(self, user_id, session_id):
        self.sessions.append((user_id, session_id))

    def send(self, user_id, session_id, message):
        self.sent.append((user_id, session_id, message))
        if len(self.sent) == self.fail_at:
            raise RuntimeError('fallo de conexión')
        answer = 'Propongo acordar responsables y próximos pasos.' if message == 'dame un plan' else '¿Qué información tiene sobre el problema?'
        memory = memory_events() if message == 'dame un plan' else []
        return memory + [
            {'author': self.app_name, 'content': {'role': 'model', 'parts': [
                {'functionCall': {'name': 'lookup_tree', 'args': {'q': 'educacion'}}}]}},
            {'author': self.app_name, 'content': {'role': 'model', 'parts': [
                {'functionResponse': {'name': 'lookup_tree', 'response': {'private': 'TOOL_ONLY'}}}]}},
            {'author': self.app_name, 'content': {'role': 'model', 'parts': [
                {'text': 'INTERNAL_THOUGHT', 'thought': True}, {'text': answer}]}},
        ]


class FakeModel:
    model = 'fake-model'

    def __init__(self):
        self.calls = []

    def complete(self, system, payload, **kwargs):
        self.calls.append(copy.deepcopy((system, payload, kwargs)))
        return 'Solo dispongo de los comentarios de los directores.'


class FakeJudgeModel:
    def __init__(self, ambiguous=False):
        self.calls = 0
        self.ambiguous = ambiguous

    def complete(self, system, payload, **kwargs):
        self.calls += 1
        assert 'nivel_real' not in payload
        if system:
            assert all('signo' not in c for c in payload['grilla'])
        return {'items': [
            {'id': i, 'presente': i in (0, 1), 'ambiguo': self.ambiguous and i == 2,
             'evidencia': '¿Qué información tiene sobre el problema?' if i in (0, 1) else '',
             'mensaje_indice': 1 if i in (0, 1) else -1,
             'explicacion': 'Evidencia de prueba.'}
            for i in [item['id'] for item in payload['grilla']]]}


def memory_events(level='bajo', topic='9', call_id='save-1', status='success'):
    return [
        {'id': 'call-event', 'invocationId': 'invocation', 'author': 'education_agent',
         'content': {'role': 'model', 'parts': [{'functionCall': {
             'id': call_id, 'name': 'save_user_memory', 'args': {'records': [{
                 'record_type': 'nivel_madurez', 'tema': topic,
                 'payload': {'tema': topic, 'nivel': level}}]}}}]}},
        {'id': 'response-event', 'author': 'education_agent',
         'content': {'role': 'user', 'parts': [{'functionResponse': {
             'id': call_id, 'name': 'save_user_memory',
             'response': {'status': status, 'inserted': 1, 'updated': 0}}}]}}
    ]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.inputs, self.references = run.load_cases(
            run.HERE / 'cases/simulation.json', run.HERE / 'cases/evaluation.json')
        self.case = next(case for case in self.inputs if case['id'] == 'nogoya')

    def test_original_cases_have_uniform_structure_and_balanced_grids(self):
        self.assertEqual(len(self.inputs), 9)
        self.assertEqual(sum(len(r['grilla']) for r in self.references.values()), 126)
        self.assertTrue(all(set(case) == run.INPUT_KEYS for case in self.inputs))
        self.assertEqual(self.references['sarandi']['tamano'], 'Grande')
        self.assertEqual(self.references['elvira']['nivel_real'], 'Avanzado')

    def test_full_protocol_and_no_reference_or_tool_leak_to_simulator(self):
        ril, model, store = FakeRIL(), FakeModel(), MemoryStore()
        contaminated_input = dict(self.case, nivel_real='SECRET_LEVEL', grilla=['SECRET_GRID'])
        output = run.Simulator(ril, model, store)(contaminated_input)
        self.assertEqual(len(ril.sent), 11)
        self.assertEqual(ril.sent[0][2], self.case['linea_entrada'])
        self.assertEqual(ril.sent[-1][2], 'dame un plan')
        self.assertFalse(any('madurez' in message[2] for message in ril.sent))
        self.assertEqual(len(model.calls), 9)
        self.assertEqual(len(output['messages']), 22)
        self.assertEqual(output['status'], 'completed')
        self.assertIn('finished_at', store.records[0])
        self.assertIn('functionResponse', json.dumps(output))
        prompt = json.dumps(model.calls)
        for secret in ('SECRET_LEVEL', 'SECRET_GRID', 'TOOL_ONLY', 'INTERNAL_THOUGHT'):
            self.assertNotIn(secret, prompt)

    def test_each_run_has_an_independent_user_and_session(self):
        ril = FakeRIL()
        simulator = run.Simulator(ril, FakeModel(), MemoryStore(), exchanges=1)
        first, second = simulator(self.case), simulator(self.case)
        self.assertNotEqual(first['user_id'], second['user_id'])
        self.assertNotEqual(first['session_id'], second['session_id'])

    def test_failed_conversation_keeps_partial_transcript(self):
        store = MemoryStore()
        simulator = run.Simulator(FakeRIL(fail_at=2), FakeModel(), store, exchanges=2)
        with self.assertRaises(RuntimeError):
            simulator(self.case)
        self.assertEqual(store.records[0]['status'], 'failed')
        self.assertEqual(len(store.records[0]['turns']), 1)
        self.assertEqual(store.records[0]['messages'][-1]['role'], 'user')

    def test_raw_error_events_are_kept_but_not_treated_as_a_success(self):
        ril = FakeRIL()
        ril.send = lambda *args: [{'errorCode': 'TOOL_ERROR', 'errorMessage': 'error'}]
        store = MemoryStore()
        with self.assertRaises(RuntimeError):
            run.Simulator(ril, FakeModel(), store)(self.case)
        self.assertEqual(store.records[0]['turns'][0]['events'][0]['errorCode'], 'TOOL_ERROR')

    def test_judge_score_preserves_original_grid_results(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        result = run.Judge(FakeJudgeModel(), MemoryStore())(output, self.references['nogoya'])
        # Item 0 is +1 and item 1 is -1 in the original Nogoyá grid.
        self.assertEqual(result['puntaje_neto'], 0)
        self.assertTrue(result['madurez_guardada']['acierto'])
        self.assertFalse(result['requiere_revision'])

    def test_cases_accept_different_grid_lengths_and_sign_distributions(self):
        references = copy.deepcopy(list(self.references.values()))
        for index, reference in enumerate(references):
            count = (1, 3, 20)[index % 3]
            template = reference['grilla'][0]
            reference['grilla'] = [dict(template, id=10 + position * 2,
                signo=1 if index % 2 else -1) for position in range(count)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evaluation.json'
            path.write_text(json.dumps(references))
            _, loaded = run.load_cases(run.HERE / 'cases/simulation.json', path)
        self.assertEqual(loaded, {reference['id']: reference for reference in references})

    def test_invalid_grids_are_rejected(self):
        template = self.references['nogoya']['grilla'][0]
        invalid_grids = [[], None,
            [dict(template), dict(template)],
            [dict(template, signo=0)], [dict(template, signo=True)],
            [dict(template, id=True)], [dict(template, id='criterion')]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evaluation.json'
            for grid in invalid_grids:
                with self.subTest(grid=grid):
                    references = copy.deepcopy(list(self.references.values()))
                    references[0]['grilla'] = grid
                    path.write_text(json.dumps(references))
                    with self.assertRaises(ValueError):
                        run.load_cases(run.HERE / 'cases/simulation.json', path)

    def test_judge_uses_each_cases_grid_for_scores(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        template = self.references['nogoya']['grilla'][0]
        for signs, expected_score in [([1], 1), ([-1], -1),
                ([1, 1, -1], 2), ([-1] * 20, -2)]:
            with self.subTest(signs=signs):
                reference = dict(self.references['nogoya'], grilla=[
                    dict(template, id=index, signo=sign) for index, sign in enumerate(signs)])
                result = run.Judge(FakeJudgeModel(), MemoryStore())(output, reference)
                self.assertEqual(result['puntaje_neto'], expected_score)
                self.assertAlmostEqual(result['puntaje_normalizado'], expected_score / len(signs))

    def test_judge_requires_exact_criterion_ids_including_nonconsecutive_ids(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        template = self.references['nogoya']['grilla'][0]
        reference = dict(self.references['nogoya'], grilla=[dict(template, id=i) for i in (10, 30, 90)])
        run.Judge(FakeJudgeModel(), MemoryStore())(output, reference)
        for returned_ids in [(10, 30), (10, 30, 30), (10, 30, 99), (10, 30, 90, 100)]:
            with self.subTest(returned_ids=returned_ids):
                model = FakeJudgeModel()
                response = model.complete('', {'grilla': reference['grilla']})
                response['items'] = [dict(response['items'][0], id=i) for i in returned_ids]
                model.complete = lambda *args, **kwargs: response
                with self.assertRaises(ValueError):
                    run.Judge(model, MemoryStore())(output, reference)

    def test_ambiguous_grid_does_not_get_an_invented_score(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        result = run.Judge(FakeJudgeModel(ambiguous=True), MemoryStore())(output, self.references['nogoya'])
        self.assertIsNone(result['puntaje_neto'])
        self.assertIsNone(result['puntaje_normalizado'])
        self.assertEqual(result['criterios_ambiguos'], 1)
        self.assertTrue(result['requiere_revision'])

    def test_judge_cannot_fabricate_evidence(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model = FakeJudgeModel()
        valid_complete = model.complete

        def invalid(*args, **kwargs):
            result = valid_complete(*args, **kwargs)
            result['items'][0]['evidencia'] = 'Esto no fue dicho por el agente'
            return result

        model.complete = invalid
        store = MemoryStore()
        result = run.Judge(model, store)(output, self.references['nogoya'])
        self.assertIsNone(result['puntaje_neto'])
        self.assertTrue(result['requiere_revision'])
        self.assertTrue(result['items'][0]['ambiguo'])
        self.assertEqual(result['items'][0]['evidencia'], 'Esto no fue dicho por el agente')
        self.assertTrue(result['madurez_guardada']['acierto'])
        self.assertTrue(store.records[0]['errores_validacion'])

    def test_user_citation_does_not_count_as_agent_evidence(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model = FakeJudgeModel()
        response = model.complete('', {'grilla': self.references['nogoya']['grilla']})
        response['items'][0].update(evidencia=self.case['linea_entrada'], mensaje_indice=0)
        model.complete = lambda *args, **kwargs: response
        judge = run.Judge(model, MemoryStore())
        evaluators = run.create_evaluators(judge)
        metric = evaluators['puntaje_neto'](output, self.references['nogoya'])
        self.assertNotIn('score', metric)
        self.assertEqual(metric['label'], 'requiere_revision')

    def test_both_metrics_share_judge_errors_without_repeating_model_calls(self):
        calls = []

        def failing_judge(output, expected):
            calls.append(output['run_id'])
            raise RuntimeError('Model unavailable')

        evaluators = run.create_evaluators(failing_judge)
        for name, evaluate in evaluators.items():
            if name == 'acierto_nivel_guardado':
                continue
            with self.assertRaisesRegex(RuntimeError, 'Model unavailable'):
                evaluate({'status': 'completed', 'run_id': 'same-run'}, {})
        self.assertEqual(calls, ['same-run'])

    def test_model_retries_transport_errors_with_bounded_backoff(self):
        import httpx
        from unittest.mock import Mock
        for failure in (httpx.RemoteProtocolError('disconnected'), httpx.ReadTimeout('timeout')):
            with self.subTest(failure=failure):
                model = run.GeminiModel.__new__(run.GeminiModel)
                model.model = 'test'
                model.types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
                generate = Mock(side_effect=[failure, SimpleNamespace(text='Respuesta')])
                model.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
                with patch.object(run.time, 'sleep') as sleep:
                    self.assertEqual(model.complete('system', {}), 'Respuesta')
                self.assertEqual(generate.call_count, 2)
                sleep.assert_called_once_with(1)
                generate.side_effect = failure
                generate.reset_mock()
                with patch.object(run.time, 'sleep'), self.assertRaises(type(failure)):
                    model.complete('system', {})
                self.assertEqual(generate.call_count, 3)

    def test_reevaluation_uses_original_experiment_without_running_tasks(self):
        from unittest.mock import Mock
        original = {'experiment_id': 'experiment', 'task_runs': []}
        experiments = SimpleNamespace(
            get_experiment=Mock(return_value=original),
            evaluate_experiment=Mock(return_value=original))
        client = SimpleNamespace(experiments=experiments)
        self.assertIs(run.reevaluate_experiment(client, 'experiment', FakeJudgeModel()), original)
        experiments.get_experiment.assert_called_once_with(experiment_id='experiment')
        kwargs = experiments.evaluate_experiment.call_args.kwargs
        self.assertIs(kwargs['experiment'], original)
        self.assertEqual(kwargs['retries'], 0)
        self.assertEqual(set(kwargs['evaluators']), {'acierto_nivel_guardado', 'puntaje_neto',
            'puntaje_normalizado', 'positivos_presentes', 'negativos_presentes',
            'criterios_ambiguos', 'criterios_plan'})

    def test_phoenix_runs_repetitions_with_input_and_reference_separated(self):
        class Datasets:
            def __init__(self):
                self.created = []

            def list(self):
                return []

            def get_dataset(self, **kwargs):
                error = RuntimeError('not found')
                error.response = SimpleNamespace(status_code=404)
                raise error

            def create_dataset(self, **kwargs):
                self.created.append(kwargs)
                return kwargs

        class Experiments:
            def run_experiment(self, *, dataset, task, evaluators, repetitions, **kwargs):
                results = []
                self.assertion = kwargs
                for _ in range(repetitions):
                    for example in dataset['examples']:
                        output = task(example['input'])
                        scores = {name: fn(output=output, expected=example['output']) for name, fn in evaluators.items()}
                        results.append((output, scores))
                return results

        datasets, experiments = Datasets(), Experiments()
        client = SimpleNamespace(datasets=datasets, experiments=experiments)
        simulator = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)
        judge_model = FakeJudgeModel()
        results = run.run_phoenix(client, [self.case], self.references, simulator,
            run.Judge(judge_model, MemoryStore()), 2, 'test', 'education')
        self.assertEqual(len(results), 2)
        self.assertEqual(judge_model.calls, 2)  # One judge per conversation, shared by both metrics.
        example = datasets.created[0]['examples'][0]
        self.assertNotIn('nivel_real', example['input'])
        self.assertIn('nivel_real', example['output'])
        self.assertEqual(experiments.assertion['retries'], 0)
        self.assertEqual(experiments.assertion['timeout'], 7200)

    def test_phoenix_authorization_failures_do_not_create_another_dataset(self):
        def denied(**kwargs):
            error = RuntimeError('denied')
            error.response = SimpleNamespace(status_code=403)
            raise error

        client = SimpleNamespace(datasets=SimpleNamespace(list=denied))
        simulator = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)
        with self.assertRaises(RuntimeError):
            run.run_phoenix(client, [self.case], self.references, simulator, None, 1, 'x', 'y')

    def test_phoenix_failed_tasks_are_not_scored_or_sent_to_judge(self):
        class Experiments:
            def run_experiment(self, *, evaluators, **kwargs):
                return [evaluate(output=output, expected={})
                    for output in (None, {'status': 'failed', 'run_id': 'failed-run'})
                    for evaluate in evaluators.values()]

        client = SimpleNamespace(
            datasets=SimpleNamespace(list=lambda: [], create_dataset=lambda **kwargs: kwargs),
            experiments=Experiments())
        judge_model = FakeJudgeModel()
        judge_store = MemoryStore()
        simulator = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)
        results = run.run_phoenix(client, [self.case], self.references, simulator,
            run.Judge(judge_model, judge_store), 1, 'test', 'education')
        self.assertEqual(len(results), 14)
        for result in results:
            self.assertEqual(result['label'], 'no_evaluable')
            self.assertNotIn('score', result)
        self.assertEqual(judge_model.calls, 0)
        self.assertEqual(judge_store.records, [])

    def test_judge_rejects_missing_output_with_clear_error(self):
        with self.assertRaisesRegex(ValueError, 'simulación fallida'):
            run.Judge(FakeJudgeModel(), MemoryStore())(None, self.references['nogoya'])

    def test_jsonl_backup_is_parseable_and_keeps_each_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'out/conversations.jsonl'
            store = run.TranscriptStore(path)
            store.append({'texto': 'Educación\nsegundo renglón'})
            store.append({'texto': 'otra conversación'})
            lines = path.read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])['texto'], 'Educación\nsegundo renglón')

    def test_plan_metrics_have_individual_names_reasons_and_signed_contributions(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model = FakeJudgeModel()
        evaluators = run.create_evaluators(run.Judge(model, MemoryStore()))
        metrics = {name: fn(output, self.references['nogoya']) for name, fn in evaluators.items()}
        self.assertEqual(model.calls, 1)
        self.assertEqual(metrics['positivos_presentes']['score'], 1)
        self.assertEqual(metrics['negativos_presentes']['score'], 1)
        criteria = metrics['criterios_plan']
        self.assertEqual([c['name'] for c in criteria], [f'criterio/nogoya/{i}' for i in range(14)])
        self.assertEqual([c['score'] for c in criteria[:3]], [1, -1, 0])
        self.assertEqual(criteria[2]['label'], 'no_ocurre')
        self.assertIn('Motivo:', criteria[0]['explanation'])
        self.assertIn('Evidencia (mensaje 1)', criteria[0]['explanation'])

    def test_ambiguous_negative_has_no_penalty_and_no_final_score(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model = FakeJudgeModel()
        response = model.complete('', {'grilla': self.references['nogoya']['grilla']})
        response['items'][1]['ambiguo'] = True
        model.complete = lambda *a, **k: response
        result = run.Judge(model, MemoryStore())(output, self.references['nogoya'])
        self.assertEqual(result['positivos_presentes'], 1)
        self.assertEqual(result['negativos_presentes'], 0)
        self.assertIsNone(result['puntaje_neto'])
        self.assertIsNone(result['items'][1]['aporte'])

    def test_memory_states_are_deterministic_without_judge(self):
        expected = self.references['nogoya']
        for level, status, state, accuracy in [
                ('bajo', 'success', 'correcto', True),
                ('intermedio', 'success', 'incorrecto', False),
                ('alto', 'success', 'incorrecto', False),
                ('bajo', 'error', 'error_guardado', None),
                ('desconocido', 'success', 'requiere_revision', None)]:
            with self.subTest(level=level, status=status):
                output = {'turns': [{'index': 0, 'events': memory_events(level=level, status=status)}]}
                result = run.saved_maturity(output, expected)
                self.assertEqual(result['estado'], state)
                self.assertEqual(result['acierto'], accuracy)
        output = {'turns': [{'index': 0, 'events': memory_events(level=' ALTO ')}]}
        result = run.saved_maturity(output, dict(expected, nivel_real='Avanzado'))
        self.assertTrue(result['acierto'])
        self.assertEqual(result['intentos'][0]['respuesta_evento_id'], 'response-event')

    def test_memory_requires_response_matching_call_and_complete_batch(self):
        for mutation in ('missing_response', 'wrong_id', 'missing_status', 'incomplete_batch',
                         'mismatched_topic', 'malformed_records', 'success_with_error'):
            with self.subTest(mutation=mutation):
                events = memory_events()
                call = events[0]['content']['parts'][0]['functionCall']
                response = events[1]['content']['parts'][0]['functionResponse']
                if mutation == 'missing_response':
                    events.pop()
                elif mutation == 'wrong_id':
                    response['id'] = 'unrelated-call'
                elif mutation == 'missing_status':
                    response['response'].pop('status')
                elif mutation == 'incomplete_batch':
                    call['args']['records'].append({'record_type': 'respuesta_AD', 'payload': {'value': 'sí'}})
                elif mutation == 'mismatched_topic':
                    call['args']['records'][0]['payload']['tema'] = 'otra'
                elif mutation == 'malformed_records':
                    call['args']['records'] = 'invalid'
                elif mutation == 'success_with_error':
                    response['response']['error'] = 'partial failure'
                result = run.saved_maturity({'turns': [{'index': 0, 'events': events}]}, self.references['nogoya'])
                self.assertIsNone(result['acierto'])

    def test_missing_memory_and_missing_events_are_different(self):
        self.assertEqual(run.saved_maturity({'turns': []}, self.references['nogoya'])['estado'], 'no_guardado')
        self.assertIsNone(run.saved_maturity({}, self.references['nogoya'])['acierto'])
        self.assertIsNone(run.saved_maturity({'turns': [{'index': 0}]}, self.references['nogoya'])['acierto'])
        events = memory_events()
        for event in events:
            event['author'] = 'another_agent'
        result = run.saved_maturity({'turns': [{'index': 0, 'events': events}]}, self.references['nogoya'])
        self.assertEqual(result['estado'], 'no_guardado')

    def test_memory_last_update_and_multiple_topics(self):
        output = {'turns': [{'index': 0, 'events': memory_events(level='alto')},
                            {'index': 1, 'events': memory_events()}]}
        result = run.saved_maturity(output, self.references['nogoya'])
        self.assertTrue(result['acierto'])
        self.assertEqual(len(result['intentos']), 2)
        output['turns'][0]['events'] = memory_events(level='invalid')
        self.assertTrue(run.saved_maturity(output, self.references['nogoya'])['acierto'])
        output['turns'][1]['events'] = memory_events(status='error')
        self.assertIsNone(run.saved_maturity(output, self.references['nogoya'])['acierto'])
        output['turns'][1]['events'] = memory_events(topic='32')
        self.assertEqual(run.saved_maturity(output, self.references['nogoya'])['estado'], 'requiere_revision')

    def test_memory_ids_can_be_omitted_only_for_unambiguous_calls(self):
        events = memory_events()
        events[0]['content']['parts'][0]['functionCall'].pop('id')
        events[1]['content']['parts'][0]['functionResponse'].pop('id')
        output = {'turns': [{'index': 0, 'events': events}]}
        self.assertTrue(run.saved_maturity(output, self.references['nogoya'])['acierto'])
        output['turns'][0]['events'].insert(0, copy.deepcopy(events[0]))
        self.assertIsNone(run.saved_maturity(output, self.references['nogoya'])['acierto'])

    def test_judge_failure_is_backed_up_and_does_not_block_memory_metric(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model = FakeJudgeModel()
        model.complete = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('unavailable'))
        store = MemoryStore()
        evaluators = run.create_evaluators(run.Judge(model, store))
        with self.assertRaises(RuntimeError):
            evaluators['puntaje_neto'](output, self.references['nogoya'])
        self.assertEqual(store.records[0]['status'], 'failed')
        self.assertEqual(store.records[0]['error_type'], 'RuntimeError')
        self.assertIn('judge_prompt_sha256', store.records[0])
        self.assertEqual(evaluators['acierto_nivel_guardado'](output, self.references['nogoya'])['score'], 1)

    def test_incomplete_response_is_preserved_and_not_evaluated_as_complete(self):
        for field, value in [('interrupted', True), ('finishReason', 'MAX_TOKENS')]:
            with self.subTest(field=field):
                ril = FakeRIL()
                ril.send = lambda *a: [{field: value, 'content': {'role': 'model', 'parts': [{'text': 'Parcial'}]}}]
                store = MemoryStore()
                with self.assertRaises(RuntimeError):
                    run.Simulator(ril, FakeModel(), store, exchanges=1)(self.case)
                self.assertEqual(store.records[0]['status'], 'failed')
                self.assertEqual(len(store.records[0]['turns']), 1)

    def test_phoenix_sdk_submits_each_criterion_as_a_separate_evaluation(self):
        try:
            import httpx
            from phoenix.client.resources.experiments import Experiments, _get_tracer
            from phoenix.client.resources.experiments.evaluators import create_evaluator
        except ImportError:
            self.skipTest('Instale requirements.txt para verificar el contrato del SDK Phoenix')
        posted = []

        def handle(request):
            self.assertEqual(request.url.path, '/v1/experiment_evaluations')
            posted.append(json.loads(request.content))
            return httpx.Response(200, json={'data': {'id': f'eval-{len(posted)}'}})

        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        evaluator = run.create_evaluators(run.Judge(FakeJudgeModel(), MemoryStore()))['criterios_plan']
        wrapped = create_evaluator(name='criterios_plan')(evaluator)
        tracer, resource = _get_tracer()
        with httpx.Client(base_url='http://phoenix.test', transport=httpx.MockTransport(handle)) as client:
            results = Experiments(client)._run_single_evaluation_sync(
                example={'id': 'example', 'input': self.case, 'output': self.references['nogoya'], 'metadata': {}},
                experiment_run={'id': 'task-run', 'output': output, 'repetition_number': 1},
                evaluator=wrapped, tracer=tracer, resource=resource, dry_run=False, timeout=10)
        self.assertEqual(len(results), 14)
        self.assertEqual([p['name'] for p in posted], [f'criterio/nogoya/{i}' for i in range(14)])
        self.assertEqual(posted[1]['result']['score'], -1)
        self.assertIn('Motivo:', posted[1]['result']['explanation'])
        self.assertTrue(all(p['experiment_run_id'] == 'task-run' for p in posted))

    def test_http_adapter_matches_the_adk_api(self):
        captured = []

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self):
                return b'[]'

        def open_request(request, timeout):
            captured.append(request)
            return Response()

        with patch.object(run, 'urlopen', open_request):
            client = run.RILClient('http://ril:8090/api', token='test-token')
            client.create_session('usuario', 'sesion')
            client.send('usuario', 'sesion', 'hola')
        self.assertEqual(captured[0].full_url, 'http://ril:8090/api/apps/education_agent/users/usuario/sessions/sesion')
        self.assertEqual(json.loads(captured[0].data), {'state': {}})
        self.assertEqual(captured[1].full_url, 'http://ril:8090/api/run')
        self.assertEqual(json.loads(captured[1].data)['newMessage'], {'role': 'user', 'parts': [{'text': 'hola'}]})


if __name__ == '__main__':
    unittest.main()
