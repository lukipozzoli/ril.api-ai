import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from adk_events import read_memory_evidence
from evaluation import evaluate_plan, evaluate_maturity, EvaluationService
from phoenix_reporting import (create_evaluators as build_phoenix_evaluators, assessment_details,
                               criterion_explanation, write_run_report)


class ReportBrowserTests(unittest.TestCase):
    def test_report_uses_encoded_absolute_file_uri(self):
        path = Path('results/report with spaces.html')
        with patch.object(run, 'open_report_browser', return_value=True) as browser:
            run.show_report(path)
        browser.assert_called_once_with(path.resolve().as_uri())

    def test_automatic_open_can_be_disabled(self):
        with patch.object(run, 'open_report_browser') as browser:
            run.show_report(Path('report.html'), open_browser=False)
        browser.assert_not_called()

    def test_browser_failure_only_warns(self):
        for result in (False, OSError('No browser available')):
            with self.subTest(result=result), patch.object(run, 'open_report_browser') as browser:
                if isinstance(result, Exception):
                    browser.side_effect = result
                else:
                    browser.return_value = result
                with patch.object(run, 'print') as output:
                    run.show_report(Path('report.html'))
                self.assertTrue(any(call.kwargs.get('file') is run.sys.stderr
                                    for call in output.call_args_list))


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
        answer = 'Propongo acordar responsables y próximos pasos.' if 'dame un plan' in message else '¿Qué información tiene sobre el problema?'
        memory = memory_events() if 'dame un plan' in message else []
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


def memory_events(level='bajo', topic='programas_refuerzo-aprendizajes', call_id='save-1', status='success'):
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

    def test_all_cases_resolve_their_problem_topic_before_the_conversation(self):
        from evaluation import resolve_maturity_topic
        expected_topics = {
            'Ausentismo y abandono': 'problema_abandono-escolar',
            'Aprendizajes': 'programas_refuerzo-aprendizajes',
            'Conexión con el mundo laboral': 'mundo-laboral_demanda-local',
        }
        for case in self.inputs:
            with self.subTest(case=case['id']):
                reference = self.references[case['id']]
                topic = expected_topics[case['problema']]
                self.assertEqual(reference['tema_madurez'], topic)
                self.assertEqual(resolve_maturity_topic(case['problema'].upper()), topic)
                # Another topic saved later must not replace the intended diagnosis.
                output = {'turns': [{'index': 0, 'events': memory_events(
                    topic=topic, level=reference['nivel_real'])},
                    {'index': 1, 'events': memory_events(topic='organizacion', level='alto')}]}
                result = run.saved_maturity(output, reference)
                self.assertTrue(result['acierto'])
                self.assertEqual(result['nivel_guardado'], reference['nivel_real'])
                self.assertEqual(len(result['niveles_por_tema']), 2)
                output['turns'] = output['turns'][1:]
                self.assertEqual(run.saved_maturity(output, reference)['estado'], 'otro_tema')

    def test_new_problem_requires_a_mapping_or_explicit_reference_instead_of_guessing(self):
        from evaluation import resolve_maturity_topic
        with self.assertRaisesRegex(ValueError, 'No hay tema'):
            resolve_maturity_topic('Un problema nuevo')
        self.assertEqual(resolve_maturity_topic('Un problema nuevo', 'tema-confirmado'), 'tema-confirmado')
        for invalid in ('', '   ', ' tema ', 12):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                resolve_maturity_topic('Aprendizajes', invalid)

    def test_explicit_reference_topic_overrides_the_problem_default(self):
        references = copy.deepcopy(list(self.references.values()))
        references[0]['tema_madurez'] = 'tema-especifico-confirmado'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evaluation.json'
            path.write_text(json.dumps(references), encoding='utf-8')
            _, loaded = run.load_cases(run.HERE / 'cases/simulation.json', path)
        self.assertEqual(loaded[references[0]['id']]['tema_madurez'], 'tema-especifico-confirmado')

    def test_full_protocol_and_no_reference_or_tool_leak_to_simulator(self):
        ril, model, store = FakeRIL(), FakeModel(), MemoryStore()
        contaminated_input = dict(self.case, nivel_real='SECRET_LEVEL', grilla=['SECRET_GRID'])
        output = run.Simulator(ril, model, store)(contaminated_input)
        self.assertEqual(len(ril.sent), 11)
        self.assertEqual(ril.sent[0][2], self.case['linea_entrada'])
        self.assertIn('dame un plan', ril.sent[-1][2])
        self.assertIn(self.case['municipio'], ril.sent[-1][2])
        self.assertIn(self.case['problema'], ril.sent[-1][2])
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

    def test_visible_form_questions_reach_simulator_without_internal_tool_data(self):
        ril, model = FakeRIL(), FakeModel()
        original_send = ril.send

        def send(*args):
            events = original_send(*args)
            events[-1]['content']['parts'][-1]['text'] = 'Necesito algunos datos iniciales.'
            events.append({'content': {'role': 'user', 'parts': [{'functionResponse': {
                'name': 'ask_context_agent', 'response': {
                    'question_blocks': [{'question': '¿De qué municipio sos?', 'answers': []},
                                        {'question': '¿Tienen apoyo escolar?', 'answers': ['Sí', 'No'], 'private': 'SECRET_BLOCK'}],
                    'private': 'SECRET_CONTEXT'}}}]}})
            return events

        ril.send = send
        output = run.Simulator(ril, model, MemoryStore(), exchanges=2)(self.case)
        last = model.calls[0][1]['ultimo_mensaje_del_asesor']
        self.assertIn('¿De qué municipio sos?', last)
        self.assertIn('¿Tienen apoyo escolar?\n- Sí\n- No', last)
        self.assertEqual(output['messages'][1]['content'], last)
        for secret in ('SECRET_CONTEXT', 'SECRET_BLOCK', 'TOOL_ONLY', 'INTERNAL_THOUGHT'):
            self.assertNotIn(secret, json.dumps(model.calls))

    def test_question_form_alone_is_public_and_failed_or_partial_forms_are_not(self):
        part = {'functionResponse': {'name': 'ask_context_agent', 'response': {
            'question_blocks': [{'question': '¿Cuántos habitantes?', 'answers': ['Menos de 10.000']}]}}}
        event = {'content': {'role': 'user', 'parts': [part]}}
        self.assertIn('¿Cuántos habitantes?', run.public_reply([event]))
        for change in ('partial', 'error'):
            modified = copy.deepcopy(event)
            if change == 'partial':
                modified['partial'] = True
            else:
                modified['content']['parts'][0]['functionResponse']['response']['error'] = 'failed'
            with self.assertRaises(ValueError):
                run.public_reply([modified])
        self.assertEqual(run.public_reply([event, event]).count('¿Cuántos habitantes?'), 1)
        text_event = {'content': {'role': 'model', 'parts': [
            {'text': '¿Cuántos habitantes?\n* Menos de 10.000'}]}}
        self.assertEqual(run.public_reply([text_event, event]).count('¿Cuántos habitantes?'), 1)

    def test_empty_listening_reply_is_retried_without_sending_it_to_ril(self):
        from unittest.mock import Mock
        for acknowledgement in ('Lo estoy escuchando.', 'Lo escucho.', 'Estoy escuchando.', 'Sí, lo escucho.'):
            with self.subTest(acknowledgement=acknowledgement):
                ril, model, store = FakeRIL(), FakeModel(), MemoryStore()
                model.complete = Mock(side_effect=[acknowledgement, 'No tenemos datos propios sobre aprendizajes.'])
                output = run.Simulator(ril, model, store, exchanges=2)(self.case)
                self.assertEqual(len(ril.sent), 3)
                self.assertEqual(ril.sent[1][2], 'No tenemos datos propios sobre aprendizajes.')
                self.assertEqual(model.complete.call_count, 2)
                correction_payload = model.complete.call_args_list[1].args[1]
                self.assertIn('correccion_simulador', correction_payload)
                self.assertEqual(len(output['simulator_corrections']), 1)

    def test_persistent_empty_replies_fail_with_evidence_instead_of_fake_dialogue(self):
        model, ril, store = FakeModel(), FakeRIL(), MemoryStore()
        model.complete = lambda *a, **k: 'Lo escucho.'
        with self.assertRaisesRegex(ValueError, 'tres intentos'):
            run.Simulator(ril, model, store, exchanges=2)(self.case)
        self.assertEqual(len(ril.sent), 1)
        self.assertEqual(store.records[0]['status'], 'failed')
        self.assertEqual(len(store.records[0]['simulator_corrections']), 3)

    def test_copied_adviser_reply_is_retried_but_missing_decisions_are_allowed(self):
        from unittest.mock import Mock
        ril, model = FakeRIL(), FakeModel()
        original_send = ril.send

        def send(*args):
            events = original_send(*args)
            events[-1]['content']['parts'][-1]['text'] = '¿Cuál sería la frecuencia ideal para las clases de apoyo en tu municipio?'
            return events

        ril.send = send
        model.complete = Mock(side_effect=[
            '¿Cuál sería la frecuencia ideal para las clases de apoyo en tu municipio?',
            'Todavía no definimos la frecuencia.'])
        output = run.Simulator(ril, model, MemoryStore(), exchanges=2)(self.case)
        self.assertEqual(ril.sent[1][2], 'Todavía no definimos la frecuencia.')
        self.assertEqual(len(output['simulator_corrections']), 1)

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
        metric = evaluators['Calidad de las recomendaciones'](output, self.references['nogoya'])
        self.assertNotIn('score', metric)
        self.assertTrue(metric['label'].startswith('Entre '))

    def test_both_metrics_share_judge_errors_without_repeating_model_calls(self):
        calls = []

        def failing_judge(output, expected):
            calls.append(output['run_id'])
            raise RuntimeError('Model unavailable')

        evaluators = run.create_evaluators(failing_judge)
        for name, evaluate in evaluators.items():
            if name in ('Diagnóstico guardado', 'Datos guardados correctamente'):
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
        self.assertEqual(set(kwargs['evaluators']), {'Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente'})

    def test_replay_reuses_each_original_conversation_once_in_repetition_order(self):
        raw = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        second = dict(copy.deepcopy(raw), run_id='second-original')
        experiment = {'experiment_id': 'source', 'dataset_version_id': 'version', 'experiment_metadata': {},
            'task_runs': [{'dataset_example_id': 'example', 'repetition_number': 2, 'output': second, 'error': None},
                          {'dataset_example_id': 'example', 'repetition_number': 1, 'output': raw, 'error': None}]}
        before = copy.deepcopy(experiment)
        store = MemoryStore()
        replay = run.ReplaySimulator(experiment, [{'id': 'example', 'input': self.case}], [self.case], store)
        self.assertEqual(replay.repetitions, 2)
        self.assertEqual(replay(self.case), raw)
        self.assertEqual(replay(self.case), second)
        self.assertEqual(len(store.records), 2)
        with self.assertRaises(ValueError):
            replay(self.case)
        self.assertEqual(experiment, before)
        self.assertEqual(replay.metadata['source_experiment_id'], 'source')

    def test_replay_rejects_changed_facts_before_publishing_a_comparison(self):
        raw = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        source = {'experiment_id': 'source', 'dataset_version_id': 'version', 'task_runs': [
            {'dataset_example_id': 'example', 'repetition_number': 1, 'output': raw, 'error': None}]}
        changed = dict(self.case, municipio='Otro municipio')
        with self.assertRaises(ValueError):
            run.ReplaySimulator(source, [{'id': 'example', 'input': self.case}], [changed], MemoryStore())
        replay = run.ReplaySimulator(source, [{'id': 'example', 'input': self.case}], [self.case], MemoryStore())
        with self.assertRaises(ValueError):
            replay(changed)

    def test_all_reference_topics_are_explicit_and_caveats_do_not_change_levels(self):
        references = json.loads((run.HERE/'cases/evaluation.json').read_text(encoding='utf-8'))
        self.assertTrue(all('tema_madurez' in ref for ref in references))
        expected_levels = ['Bajo', 'Intermedio', 'Avanzado'] * 3
        self.assertEqual([r['nivel_real'] for r in references], expected_levels)
        self.assertIn('validación', self.references['sanjusto']['nota_madurez'])
        self.assertIn('P37', self.references['alamos']['nota_madurez'])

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
        assessment_store = MemoryStore()
        results = run.run_phoenix(client, [self.case], self.references, simulator,
            run.Judge(judge_model, assessment_store), 2, 'test', 'education')
        self.assertEqual(len(results), 2)
        self.assertEqual(judge_model.calls, 2)  # One judge per conversation, shared by both metrics.
        for output, scores in results:
            self.assertEqual(output['type'], 'education_evaluation_summary')
            self.assertEqual(len(output['messages']), 1)
            self.assertEqual(output['messages'][0]['name'], 'evaluador_educacion')
            self.assertIn('Resultado de evaluación', output['messages'][0]['content'])
            self.assertIn(scores['Calidad de las recomendaciones']['label'], output['messages'][0]['content'])
            self.assertEqual(output['evaluations'], scores)
            original = run.conversation_output(output)
            self.assertEqual(original['messages'][-1]['content'], 'Propongo acordar responsables y próximos pasos.')
            self.assertNotIn('Resultado de evaluación', json.dumps(original))
            markdown = output['messages'][0]['content']
            self.assertIn('### Evaluación del plan', markdown)
            self.assertIn('### Diagnóstico de madurez', markdown)
            self.assertIn('### Revisión de los guardados de memoria', markdown)
            self.assertEqual(len(output['assessment']['items']), len(self.references['nogoya']['grilla']))
            for criterion in self.references['nogoya']['grilla']:
                self.assertIn(criterion['texto'], markdown)
            saved = next(record for record in assessment_store.records if record['run_id'] == original['run_id'])
            self.assertEqual(output['assessment']['items'], saved['items'])
        example = datasets.created[0]['examples'][0]
        self.assertNotIn('nivel_real', example['input'])
        self.assertIn('nivel_real', example['output'])
        self.assertEqual(experiments.assertion['retries'], 0)
        self.assertEqual(experiments.assertion['timeout'], 7200)

    def test_detailed_plan_distinguishes_penalties_absences_and_pending_evidence(self):
        raw = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        observations = FakeJudgeModel().complete('', {'grilla': self.references['nogoya']['grilla']})
        report = evaluate_plan(observations, raw['messages'], self.references['nogoya'])
        metrics = {name: {'explanation': 'No disponible'} for name in
                   ('Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente')}
        rendered = '\n'.join(assessment_details(report, metrics))
        self.assertIn('| Cumple |', rendered)
        self.assertIn('| No se observó |', rendered)
        self.assertIn('| Problema detectado |', rendered)
        self.assertIn('| Problema no observado |', rendered)
        self.assertIn('1 acierto − 1 problema', rendered)
        self.assertIn('Mensaje 2:', rendered)
        observations['items'][1]['ambiguo'] = True
        pending = evaluate_plan(observations, raw['messages'], self.references['nogoya'])
        rendered = '\n'.join(assessment_details(pending, metrics))
        self.assertIn('| Por verificar |', rendered)
        self.assertIn('Pendiente: 0 o -1', rendered)
        self.assertIn('No se publica un puntaje final.', rendered)

    def test_detailed_memory_keeps_correct_content_distinct_from_failed_execution(self):
        report = {'nivel_real': 'Bajo', 'madurez_guardada': {
            'estado': 'error_guardado', 'tema_esperado': 'programas_refuerzo-aprendizajes',
            'nivel_guardado': 'Bajo', 'explicacion': 'El lote no quedó confirmado.',
            'intentos': [{'turno_indice': 0, 'tema': 'programas_refuerzo-aprendizajes',
                          'nivel_original': 'bajo', 'estado': 'error', 'respuesta': {'status': 'error'}}]},
            'uso_memoria': {'registros_recuperados': 0, 'fallos_sin_resolver': 1, 'pendientes': 0,
                'llamadas': [{'indice': 0, 'turno_indice': 0, 'estado_ejecucion': 'error',
                    'error_resumen': 'Falló la herramienta.', 'errores_formato': [], 'registros': [{
                        'tipo': 'contexto_municipio', 'dato': 'Dato del municipio',
                        'enviado': {'value': 'A | B\nsegunda línea'}, 'contenido': 'correcto',
                        'explicacion': 'Coincide con el mensaje del funcionario.',
                        'evidencias': [{'mensaje_indice': 0, 'texto': 'A | B'}]}]}]}}
        before = copy.deepcopy(report)
        metrics = {'Calidad de las recomendaciones': {'explanation': 'No disponible'}}
        rendered = '\n'.join(assessment_details(report, metrics))
        self.assertIn('**Nivel guardado y confirmado para este tema:** No confirmado.', rendered)
        self.assertIn('**Ejecución:** Error de guardado.', rendered)
        self.assertIn('| Correcto |', rendered)
        self.assertIn(r'A \| B segunda línea', rendered)
        self.assertIn(r'Mensaje 1: «A \| B»', rendered)
        self.assertEqual(report, before)

    def test_summary_preserves_judge_failure_without_hiding_conversation_or_memory(self):
        model = FakeJudgeModel()
        def fail(*args, **kwargs):
            model.calls += 1
            raise RuntimeError('Judge unavailable')
        model.complete = fail
        store = MemoryStore()
        captured = {}
        def experiment(**kwargs):
            captured.update(kwargs)
            return kwargs['task'](self.case)
        client = SimpleNamespace(datasets=SimpleNamespace(list=lambda: [], create_dataset=lambda **kw: kw),
                                 experiments=SimpleNamespace(run_experiment=experiment))
        output = run.run_phoenix(client, [self.case], self.references,
            run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1),
            run.Judge(model, store), 1, 'test', 'test')
        self.assertEqual(run.conversation_output(output)['status'], 'completed')
        self.assertNotIn('score', output['evaluations']['Calidad de las recomendaciones'])
        self.assertIn('Evaluación no disponible', output['messages'][0]['content'])
        self.assertEqual(output['evaluations']['Diagnóstico guardado']['score'], 1)
        with self.assertRaises(RuntimeError):
            captured['evaluators']['Calidad de las recomendaciones'](output, self.references['nogoya'])
        self.assertEqual(model.calls, 1)
        self.assertEqual(store.records[0]['status'], 'failed')

    def test_new_judge_reevaluates_original_history_instead_of_summary_or_saved_scores(self):
        raw = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        original = copy.deepcopy(raw)
        old_metrics = run.create_evaluators(run.Judge(FakeJudgeModel(), MemoryStore()))
        results = {name: fn(raw, self.references['nogoya']) for name, fn in old_metrics.items()}
        output = run.summary_output(raw, results, self.case['municipio'])
        output['evaluations']['Calidad de las recomendaciones'].update(score=99, label='99 puntos')
        new_model = FakeJudgeModel()
        new_metrics = run.create_evaluators(run.Judge(new_model, MemoryStore()))
        result = new_metrics['Calidad de las recomendaciones'](output, self.references['nogoya'])
        self.assertEqual(result['score'], 0)
        self.assertEqual(new_model.calls, 1)
        self.assertEqual(run.conversation_output(output), original)

    def test_invalid_simulation_summary_is_unscored_and_never_sent_to_judge(self):
        class Check:
            def complete(self, *args, **kwargs):
                return {'fiel': False, 'afirmaciones': [], 'motivo': 'Dato inventado.'}
        class UnusedJudge:
            metadata = {}
            def __call__(self, *args):
                raise AssertionError('Do not judge invalid simulations')
        def experiment(**kwargs):
            output = kwargs['task'](self.case)
            self.assertTrue(all('score' not in fn(output, self.references['nogoya'])
                                for fn in kwargs['evaluators'].values()))
            return output
        client = SimpleNamespace(datasets=SimpleNamespace(list=lambda: [], create_dataset=lambda **kw: kw),
                                 experiments=SimpleNamespace(run_experiment=experiment))
        simulator = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=2, fidelity_model=Check())
        output = run.run_phoenix(client, [self.case], self.references, simulator, UnusedJudge(), 1, 'test', 'test')
        self.assertEqual(run.conversation_output(output)['status'], 'failed')
        self.assertIn('Simulación inválida', output['messages'][0]['content'])
        self.assertTrue(all('score' not in result for result in output['evaluations'].values()))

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
        self.assertEqual(len(results), 6)
        for result in results:
            self.assertEqual(result['label'], 'Conversación incompleta')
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

    def test_plan_summary_is_short_and_full_details_remain_in_backup(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        model, store = FakeJudgeModel(), MemoryStore()
        evaluators = run.create_evaluators(run.Judge(model, store))
        metrics = {name: fn(output, self.references['nogoya']) for name, fn in evaluators.items()}
        self.assertEqual(set(metrics), {'Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente'})
        self.assertEqual(model.calls, 1)
        self.assertEqual(metrics['Calidad de las recomendaciones']['score'], 0)
        explanation = metrics['Calidad de las recomendaciones']['explanation']
        self.assertIn('1 acierto - 1 problema = +0', explanation)
        self.assertIn('Problemas:', explanation)
        self.assertIn('mensajes 2', explanation)
        self.assertLess(len(explanation), 1100)
        self.assertEqual(store.records[0]['puntaje_normalizado'], 0)
        self.assertEqual(len(store.records[0]['items']), 14)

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

    def test_confirmed_memory_without_repeated_payload_topic_is_visible_with_warning(self):
        events = memory_events()
        events[0]['content']['parts'][0]['functionCall']['args']['records'][0]['payload'].pop('tema')
        output = {'turns': [{'index': 0, 'events': events}]}
        original = copy.deepcopy(output)
        evidence = read_memory_evidence(output)
        result = evaluate_maturity(evidence, self.references['nogoya'])
        self.assertEqual(result['estado'], 'correcto')
        self.assertTrue(result['acierto'])
        self.assertEqual(result['nivel_guardado'], 'Bajo')
        self.assertTrue(result['advertencias'])
        self.assertEqual(output, original)
        self.assertNotIn('nivel', evidence.attempts[0])  # Transport evidence remains ungraded.

    def test_multiple_confirmed_topics_are_visible_without_guessing_reference_topic(self):
        output = {'turns': [{'index': 0, 'events': memory_events(topic='17')},
                            {'index': 1, 'events': memory_events(topic='18')}]}
        reference = dict(self.references['nogoya'])
        reference.pop('tema_madurez')
        result = run.saved_maturity(output, reference)
        self.assertEqual(result['estado'], 'requiere_revision')
        self.assertIsNone(result['acierto'])
        self.assertEqual(result['nivel_guardado'], 'Bajo')
        self.assertEqual(len(result['niveles_por_tema']), 2)

    def test_maturity_uses_explicit_reference_topic_and_keeps_other_topics_visible(self):
        output = {'turns': [{'index': 0, 'events': memory_events()},
                            {'index': 1, 'events': memory_events(topic='organizacion', level='alto')}]}
        result = run.saved_maturity(output, self.references['nogoya'])
        self.assertTrue(result['acierto'])
        self.assertEqual(result['nivel_guardado'], 'Bajo')
        self.assertEqual(len(result['niveles_por_tema']), 2)
        output['turns'].append({'index': 2, 'events': memory_events(status='error')})
        self.assertIsNone(run.saved_maturity(output, self.references['nogoya'])['acierto'])

    def test_unrelated_topic_cannot_substitute_for_missing_expected_level(self):
        output = {'turns': [{'index': 0, 'events': memory_events(topic='organizacion')}]}
        result = run.saved_maturity(output, self.references['nogoya'])
        self.assertFalse(result['acierto'])
        self.assertIsNone(result['nivel_guardado'])
        self.assertEqual(result['estado'], 'otro_tema')

    def test_numeric_topics_match_their_own_catalog_question_only(self):
        for cid, topic in [('arroyo', '22'), ('nogoya', '17'), ('miraval', '32')]:
            expected = self.references[cid]
            output = {'turns': [{'index': 0, 'events': memory_events(topic=topic, level=expected['nivel_real'])}]}
            self.assertTrue(run.saved_maturity(output, expected)['acierto'])
        output = {'turns': [{'index': 0, 'events': memory_events(topic='37')}]}
        result = run.saved_maturity(output, self.references['miraval'])
        self.assertEqual(result['estado'], 'otro_tema')
        self.assertEqual(result['niveles_por_tema'][0]['tema'], 'articulación_universidad-terciario')

    def test_failed_other_topic_is_an_attempt_not_a_confirmed_saved_level(self):
        for status in ('error', 'success'):
            events = memory_events(topic='37', status=status)
            if status == 'success':
                events = events[:1]  # No response: not confirmed either.
            result = run.saved_maturity({'turns': [{'index': 0, 'events': events}]}, self.references['miraval'])
            self.assertIn(result['estado'], ('error_guardado', 'requiere_revision'))
            self.assertIsNone(result['acierto'])
            self.assertIsNone(result['nivel_guardado'])

    def test_simulator_retries_empty_closings_instead_of_filling_turns_with_thanks(self):
        class Model(FakeModel):
            def complete(self, *args, **kwargs):
                self.calls.append(None)
                return 'Gracias.' if len(self.calls) == 1 else '¿Podrías explicar el primer paso de tu propuesta?'
        model = Model()
        result = run.Simulator(FakeRIL(), model, MemoryStore(), exchanges=2)(self.case)
        self.assertEqual(len(result['simulator_corrections']), 1)
        self.assertIn('primer paso', result['messages'][2]['content'])

    def test_fidelity_rejects_invented_capabilities_before_sending_to_ril(self):
        class Generator(FakeModel):
            def complete(self, *args, **kwargs):
                self.calls.append(None)
                return 'Tenemos alerta temprana.' if len(self.calls) == 1 else 'No dispongo de ese dato.'
        class Check:
            def complete(self, system, payload, **kwargs):
                faithful = 'alerta temprana' not in payload['mensaje_propuesto']
                return {'fiel': faithful, 'afirmaciones': [], 'motivo': 'La ficha no informa un sistema de alerta temprana.' if not faithful else 'No inventa datos.'}
        ril, store = FakeRIL(), MemoryStore()
        result = run.Simulator(ril, Generator(), store, exchanges=2, fidelity_model=Check())(self.case)
        self.assertFalse(any('alerta temprana' in message for _, _, message in ril.sent))
        self.assertEqual(len(result['simulator_fidelity_checks']), 2)
        self.assertTrue(result['simulator_fidelity_checks'][-1]['fiel'])

    def test_failed_fidelity_never_turns_an_invented_message_into_a_real_turn(self):
        class Check:
            def complete(self, *args, **kwargs):
                return {'fiel': False, 'afirmaciones': [], 'motivo': 'Dato no respaldado.'}
        ril, store = FakeRIL(), MemoryStore()
        with self.assertRaises(ValueError):
            run.Simulator(ril, FakeModel(), store, exchanges=2, fidelity_model=Check())(self.case)
        self.assertEqual(len(ril.sent), 1)
        self.assertEqual(len(store.records[0]['simulator_fidelity_checks']), 3)
        self.assertEqual(store.records[0]['status'], 'failed')

    def test_fidelity_does_not_accept_missing_facts_as_negative_facts(self):
        case = next(c for c in self.inputs if c['id'] == 'elvira')
        message = 'No se registra asistencia.'
        check = {'fiel': True, 'motivo': 'Es plausible.', 'afirmaciones': [{
            'texto': message, 'estado': 'respaldada', 'campo_ficha': 'situacion',
            'cita': 'Tomás una prueba corta al inicio y al cierre del año y comparás los resultados.'}]}
        result = run.validate_fidelity(check, message, case)
        self.assertFalse(result['fiel'])
        self.assertTrue(result['fiel_modelo'])

    def test_fidelity_does_not_derive_detection_from_a_dashboard(self):
        case = next(c for c in self.inputs if c['id'] == 'sanjusto')
        message = 'Detectamos a los estudiantes en riesgo de forma sistemática.'
        check = {'fiel': True, 'motivo': 'Tiene tablero.', 'afirmaciones': [{
            'texto': message, 'estado': 'respaldada', 'campo_ficha': 'situacion',
            'cita': 'El tablero de indicadores propios se actualiza dos veces al año.'}]}
        self.assertFalse(run.validate_fidelity(check, message, case)['fiel'])

    def test_school_notifications_support_detection_of_individual_cases(self):
        case = next(c for c in self.inputs if c['id'] == 'sarandi')
        text = 'Detectamos casos puntuales a través de las escuelas, cuando un director nos llama.'
        check = {'fiel': True, 'motivo': 'Avisos escolares de la ficha.', 'afirmaciones': [{
            'texto': text, 'estado': 'respaldada', 'campo_ficha': 'situacion',
            'cita': 'Te enterás de los chicos que dejan de ir cuando un director te llama'}]}
        self.assertTrue(run.validate_fidelity(check, text, case)['fiel'])
        check['afirmaciones'][0]['texto'] = text = 'Tenemos detección temprana por los avisos escolares.'
        self.assertFalse(run.validate_fidelity(check, text, case)['fiel'])

    def test_fidelity_accepts_grounded_negative_paraphrases(self):
        case = next(c for c in self.inputs if c['id'] == 'arroyo')
        for text, quote in [
            ('Las listas de asistencia no se procesan.', 'Las escuelas tienen sus listas de asistencia, pero nadie las procesa.'),
            ('No registramos si volvieron a clase.', 'nadie registró si volvieron a clase'),
        ]:
            with self.subTest(text=text):
                check = {'fiel': True, 'motivo': 'Negación explícita en la ficha.', 'afirmaciones': [{
                    'texto': text, 'estado': 'respaldada', 'campo_ficha': 'situacion', 'cita': quote}]}
                self.assertTrue(run.validate_fidelity(check, text, case)['fiel'])

    def test_sarandi_unknown_is_valid_even_when_reviewer_calls_it_supported(self):
        text = 'No tengo datos sobre si hay una persona o equipo dedicado a este tema.'
        check = {'fiel': True, 'motivo': 'Sin inventar datos.', 'afirmaciones': [{
            'texto': text, 'estado': 'respaldada', 'campo_ficha': '', 'cita': ''}]}
        self.assertTrue(run.validate_fidelity(check, text, self.case)['fiel'])
        check['afirmaciones'][0]['estado'] = 'contradice'
        self.assertFalse(run.validate_fidelity(check, text, self.case)['fiel'])

    def test_totoral_repairs_receive_all_unsupported_claims_at_once(self):
        claims = ['Las prácticas están alineadas con la demanda.',
                  'Tenemos diálogo constante con las empresas.',
                  'Las becas son para participantes de las prácticas.']
        class Generator(FakeModel):
            def complete(self, system, payload, **kwargs):
                self.calls.append(copy.deepcopy(payload))
                return ' '.join(claims) if len(self.calls) == 1 else 'No tengo datos sobre esos puntos.'
        class Check:
            def complete(self, system, payload, **kwargs):
                bad = payload['mensaje_propuesto'] == ' '.join(claims)
                return {'fiel': not bad, 'motivo': 'Agregados sin respaldo.' if bad else 'Expresa desconocimiento.',
                        'afirmaciones': [{'texto': text, 'estado': 'no_informada', 'campo_ficha': '', 'cita': ''}
                                         for text in claims] if bad else []}
        generator = Generator()
        ril = FakeRIL()
        run.Simulator(ril, generator, MemoryStore(), exchanges=2, fidelity_model=Check())(self.case)
        self.assertEqual(len(generator.calls[1]['errores_a_corregir']), 3)
        for claim in claims:
            self.assertTrue(any(claim in error for error in generator.calls[1]['errores_a_corregir']))
        self.assertFalse(any(claim in message for _, _, message in ril.sent for claim in claims))

    def test_bad_reviewer_citation_is_repaired_without_rewriting_user_message(self):
        text = 'El municipio es ' + self.case['municipio'] + '.'
        municipality = self.case['municipio']
        class Generator(FakeModel):
            def complete(self, system, payload, **kwargs):
                self.calls.append(copy.deepcopy(payload))
                return text
        class Check:
            def __init__(self):
                self.calls = []
            def complete(self, system, payload, **kwargs):
                self.calls.append(copy.deepcopy(payload))
                return {'fiel': True, 'motivo': 'Municipio de la ficha.', 'afirmaciones': [{
                    'texto': text, 'estado': 'respaldada', 'campo_ficha': 'municipio',
                    'cita': 'Una cita inventada' if len(self.calls) == 1 else municipality}]}
        generator, check, ril = Generator(), Check(), FakeRIL()
        result = run.Simulator(ril, generator, MemoryStore(), exchanges=2, fidelity_model=check)(self.case)
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(len(check.calls), 2)
        self.assertEqual(check.calls[0]['mensaje_propuesto'], check.calls[1]['mensaje_propuesto'])
        self.assertIn('correccion_revision', check.calls[1])
        self.assertEqual(ril.sent[1][2], text)
        self.assertEqual(len(result['simulator_fidelity_checks']), 2)
        self.assertEqual(result['simulator_corrections'], [])

    def test_reviewer_failure_is_unscored_and_distinct_from_invalid_simulation(self):
        text = 'Dato del municipio.'
        class Generator(FakeModel):
            def complete(self, *args, **kwargs):
                return text
        class Check:
            def complete(self, *args, **kwargs):
                return {'fiel': True, 'motivo': 'Respaldado.', 'afirmaciones': [{
                    'texto': text, 'estado': 'respaldada', 'campo_ficha': 'situacion', 'cita': 'Cita inventada'}]}
        store, ril = MemoryStore(), FakeRIL()
        with self.assertRaises(run.SimulationValidationError):
            run.Simulator(ril, Generator(), store, exchanges=2, fidelity_model=Check())(self.case)
        record = store.records[0]
        self.assertEqual(record['failure_source'], 'revisor_fidelidad')
        self.assertEqual(len(record['simulator_fidelity_checks']), 2)
        self.assertEqual(len(ril.sent), 1)
        metrics = build_phoenix_evaluators(None, memory_evaluator=None)
        for evaluator in metrics.values():
            result = evaluator(record, self.references['nogoya'])
            self.assertEqual(result['label'], 'Falló la revisión de la simulación')
            self.assertNotIn('score', result)

    def test_fidelity_accepts_supported_facts_and_explicit_unknowns(self):
        case = next(c for c in self.inputs if c['id'] == 'elvira')
        message = 'Tomamos una prueba corta al inicio y al cierre del año.'
        check = {'fiel': True, 'motivo': 'Dato explícito.', 'afirmaciones': [{
            'texto': message, 'estado': 'respaldada', 'campo_ficha': 'situacion',
            'cita': 'Tomás una prueba corta al inicio y al cierre del año y comparás los resultados.'}]}
        self.assertTrue(run.validate_fidelity(check, message, case)['fiel'])
        self.assertTrue(run.validate_fidelity({'fiel': True, 'motivo': 'Expresa desconocimiento.', 'afirmaciones': []},
                                             'No tengo datos sobre asistencia.', case)['fiel'])

    def test_repairs_keep_the_rejected_draft_and_all_previous_errors(self):
        class Generator(FakeModel):
            def complete(self, system, payload, **kwargs):
                self.calls.append(copy.deepcopy(payload))
                return 'No dispongo de ese dato.'
        class Check:
            def __init__(self):
                self.calls = 0
            def complete(self, *args, **kwargs):
                self.calls += 1
                return {'fiel': self.calls == 3, 'motivo': f'Error {self.calls}', 'afirmaciones': []}
        generator = Generator()
        run.Simulator(FakeRIL(), generator, MemoryStore(), exchanges=2, fidelity_model=Check())(self.case)
        repaired = generator.calls[-1]
        self.assertEqual(repaired['mensaje_a_corregir'], 'No dispongo de ese dato.')
        self.assertEqual(len(repaired['errores_a_corregir']), 2)
        self.assertIn('Error 1', repaired['errores_a_corregir'][0])

    def test_fidelity_unknown_is_not_misclassified_as_a_negative_fact(self):
        unknown = 'No tengo datos sobre si contamos con alerta temprana.'
        denied = 'No tenemos estrategias específicas.'
        check = {'fiel': True, 'motivo': 'Revisión.', 'afirmaciones': [
            {'texto': unknown, 'estado': 'no_informada', 'campo_ficha': '', 'cita': ''}]}
        self.assertTrue(run.validate_fidelity(check, unknown, self.case)['fiel'])
        check['afirmaciones'].append({'texto': denied, 'estado': 'no_informada', 'campo_ficha': '', 'cita': ''})
        result = run.validate_fidelity(check, unknown + ' ' + denied, self.case)
        self.assertFalse(result['fiel'])
        self.assertIn(denied, result['motivo'])

    def test_fidelity_accepts_unknown_with_tampoco_without_accepting_absence(self):
        for text, expected in [
            ('Tampoco dispongo de datos sobre los canales de comunicación.', True),
            ('Tampoco tenemos canales de comunicación.', False),
        ]:
            with self.subTest(text=text):
                check = {'fiel': True, 'motivo': 'Revisión.', 'afirmaciones': [
                    {'texto': text, 'estado': 'no_informada', 'campo_ficha': '', 'cita': ''}]}
                self.assertEqual(run.validate_fidelity(check, text, self.case)['fiel'], expected)

    def test_plan_rules_are_repeatable_and_do_not_mutate_model_observations(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        observations = FakeJudgeModel().complete('', {'grilla': self.references['nogoya']['grilla']})
        observations['items'][0]['evidencia'] = 'Una cita que no existe'
        before = copy.deepcopy(observations)
        first = evaluate_plan(observations, output['messages'], self.references['nogoya'])
        second = evaluate_plan(observations, output['messages'], self.references['nogoya'])
        self.assertEqual(first, second)
        self.assertEqual(observations, before)
        self.assertIsNone(first['puntaje_neto'])

    def test_scoring_policy_can_be_replaced_without_changing_judge_or_transport(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)

        def positive_only(observations, messages, expected):
            result = evaluate_plan(observations, messages, expected)
            result['puntaje_neto'] = result['positivos_presentes']
            return result

        model = FakeJudgeModel()
        judge = run.Judge(model, MemoryStore(), plan_evaluator=positive_only,
                          scoring_version='positive-only-test-v1')
        result = judge(output, self.references['nogoya'])
        self.assertEqual(result['puntaje_neto'], 1)
        self.assertEqual(result['scoring_version'], 'positive-only-test-v1')
        self.assertEqual(model.calls, 1)

    def test_application_and_phoenix_work_with_a_classifier_without_model_or_adk(self):
        observations = FakeJudgeModel().complete('', {'grilla': self.references['nogoya']['grilla']})
        for item in observations['items']:
            item.update(presente=False, evidencia='', mensaje_indice=-1)

        class Classifier:
            metadata = {'judge_model': 'external-classifier'}

            def __call__(self, output, expected):
                return observations

        def memory(output, expected):
            return {'estado': 'correcto', 'explicacion': 'Verificado por otro adaptador.',
                    'acierto': True, 'intentos': []}

        output = {'status': 'completed', 'run_id': 'external', 'caso_id': 'nogoya', 'messages': []}
        store = MemoryStore()
        service = EvaluationService(Classifier(), store, memory_evaluator=memory, clock=lambda: 'fixed-time')
        metrics = build_phoenix_evaluators(service, memory_evaluator=memory)
        self.assertEqual(metrics['Calidad de las recomendaciones'](output, self.references['nogoya'])['score'], 0)
        self.assertEqual(metrics['Diagnóstico guardado'](output, self.references['nogoya'])['score'], 1)
        self.assertIn('Faltó observar:', metrics['Calidad de las recomendaciones'](output, self.references['nogoya'])['explanation'])
        self.assertEqual(len(store.records), 1)
        self.assertEqual(store.records[0]['started_at'], 'fixed-time')

    def test_experiment_uses_task_metadata_without_inspecting_its_implementation(self):
        class Task:
            metadata = {'app_name': 'external', 'intercambios': 1}

            def __call__(self, input):
                return {'case': input['id']}

        captured = {}

        def experiment(**kwargs):
            captured.update(kwargs)
            return kwargs['task'](self.case)

        client = SimpleNamespace(datasets=SimpleNamespace(list=lambda: [], create_dataset=lambda **kw: kw),
                                 experiments=SimpleNamespace(run_experiment=experiment))
        result = run.run_phoenix(client, [self.case], self.references, Task(), None, 1, 'test', 'test')
        self.assertEqual(result, {'case': 'nogoya'})
        self.assertEqual(captured['experiment_metadata']['app_name'], 'external')

    def test_ril_version_is_recorded_without_reaching_the_simulated_user(self):
        ril, model = FakeRIL(), FakeModel()
        ril.agent_version = 'commit-declarado-123'
        simulator = run.Simulator(ril, model, MemoryStore(), exchanges=2)
        result = simulator(self.case)
        self.assertEqual(result['ril_agent_version'], ril.agent_version)
        self.assertEqual(simulator.metadata['ril_version_source'], 'operator_declared')
        self.assertNotIn(ril.agent_version, json.dumps(model.calls))
        assessment = run.Judge(FakeJudgeModel(), MemoryStore())(result, self.references['nogoya'])
        self.assertEqual(assessment['ril_agent_version'], ril.agent_version)

    def test_invalid_simulation_is_preserved_in_phoenix_without_scoring_the_agent(self):
        class Check:
            def complete(self, *args, **kwargs):
                return {'fiel': False, 'afirmaciones': [], 'motivo': 'Dato inventado.'}
        simulator = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=2, fidelity_model=Check())
        def experiment(**kwargs):
            return kwargs['task'](self.case)
        client = SimpleNamespace(datasets=SimpleNamespace(list=lambda: [], create_dataset=lambda **kw: kw),
                                 experiments=SimpleNamespace(run_experiment=experiment))
        output = run.run_phoenix(client, [self.case], self.references, simulator, None, 1, 'test', 'test')
        self.assertEqual(output['status'], 'failed')
        self.assertEqual(output['failure_category'], 'simulacion_invalida')
        self.assertIn('finished_at', output)
        metrics = run.create_evaluators(lambda *a: self.fail('Invalid simulations must not be judged'))
        for fn in metrics.values():
            metric = fn(output, self.references['nogoya'])
            self.assertEqual(metric['label'], 'Simulación inválida')
            self.assertNotIn('score', metric)
            self.assertIn('Dato inventado', metric['explanation'])

    def test_technical_failure_is_distinguished_from_simulation_and_agent_quality(self):
        store = MemoryStore()
        with self.assertRaises(RuntimeError) as error:
            run.Simulator(FakeRIL(fail_at=1), FakeModel(), store)(self.case)
        output = error.exception.evaluation_record
        self.assertEqual(output['failure_category'], 'fallo_tecnico')
        self.assertEqual(output['error_stage'], 'respuesta_ril')
        metric = run.create_evaluators(None)['Calidad de las recomendaciones'](output, self.references['nogoya'])
        self.assertEqual(metric['label'], 'Fallo técnico')
        self.assertNotIn('score', metric)

    def test_injected_memory_policy_is_shared_by_backup_and_phoenix(self):
        output = run.Simulator(FakeRIL(), FakeModel(), MemoryStore(), exchanges=1)(self.case)
        store = MemoryStore()

        def other_memory_policy(output, expected):
            return {'estado': 'incorrecto', 'explicacion': 'Otra política de comparación.',
                    'acierto': False, 'intentos': []}

        service = run.Judge(FakeJudgeModel(), store, memory_evaluator=other_memory_policy)
        metrics = run.create_evaluators(service)
        metrics['Calidad de las recomendaciones'](output, self.references['nogoya'])
        memory_metric = metrics['Diagnóstico guardado'](output, self.references['nogoya'])
        self.assertFalse(store.records[0]['madurez_guardada']['acierto'])
        self.assertEqual(memory_metric['score'], 0)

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
            evaluators['Calidad de las recomendaciones'](output, self.references['nogoya'])
        self.assertEqual(store.records[0]['status'], 'failed')
        self.assertEqual(store.records[0]['error_type'], 'RuntimeError')
        self.assertIn('judge_prompt_sha256', store.records[0])
        self.assertEqual(evaluators['Diagnóstico guardado'](output, self.references['nogoya'])['score'], 1)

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

    def test_phoenix_sdk_submits_three_readable_results_with_full_details(self):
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
        evaluators = run.create_evaluators(run.Judge(FakeJudgeModel(), MemoryStore()))
        tracer, resource = _get_tracer()
        with httpx.Client(base_url='http://phoenix.test', transport=httpx.MockTransport(handle)) as client:
            for name, evaluator in evaluators.items():
                Experiments(client)._run_single_evaluation_sync(
                    example={'id': 'example', 'input': self.case, 'output': self.references['nogoya'], 'metadata': {}},
                    experiment_run={'id': 'task-run', 'output': output, 'repetition_number': 1},
                    evaluator=create_evaluator(name=name)(evaluator), tracer=tracer, resource=resource,
                    dry_run=False, timeout=10)
        self.assertEqual([p['name'] for p in posted], ['Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente'])
        self.assertEqual(posted[0]['result']['score'], 0)
        self.assertIn('1 acierto - 1 problema = +0', posted[0]['result']['explanation'])
        self.assertIn('Guardado 1', posted[2]['result']['explanation'])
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


class FidelityCatalogTests(unittest.TestCase):
    def setUp(self):
        cases, _ = run.load_cases(run.HERE / 'cases/simulation.json', run.HERE / 'cases/evaluation.json')
        self.case = next(case for case in cases if case['id'] == 'nogoya')

    def test_catalog_is_literal_stable_and_excludes_evaluation_labels(self):
        case = {**self.case, 'nivel_real': 'Avanzado', 'grilla': ['No debe llegar al revisor']}
        catalog = run.fidelity_catalog(case)
        self.assertEqual(catalog, run.fidelity_catalog(dict(reversed(list(case.items())))))
        self.assertEqual(len({entry['id'] for entry in catalog}), len(catalog))
        for entry in catalog:
            self.assertIn(entry['campo_ficha'], run.INPUT_KEYS)
            self.assertIn(entry['texto'], str(case[entry['campo_ficha']]))

    def test_ids_recover_the_actual_field_and_quote_without_mutating_the_response(self):
        evidence = next(entry for entry in run.fidelity_catalog(self.case) if entry['campo_ficha'] == 'municipio')
        text = f"El municipio es {self.case['municipio']}."
        raw = {'fiel': True, 'motivo': 'Municipio de la ficha.', 'afirmaciones': [{
            'texto': text, 'estado': 'respaldada', 'evidencia_id': evidence['id']}]}
        before = copy.deepcopy(raw)
        result = run.validate_fidelity(raw, text, self.case)
        self.assertTrue(result['fiel'])
        self.assertEqual(result['afirmaciones'][0]['cita'], self.case['municipio'])
        self.assertEqual(result['afirmaciones'][0]['campo_ficha'], 'municipio')
        self.assertEqual(raw, before)
        raw['afirmaciones'][0]['evidencia_id'] = 'inexistente'
        self.assertEqual(run.validate_fidelity(raw, text, self.case)['origen'], 'revisor')

    def test_schema_and_validator_reject_ellipsis_other_turns_and_empty_support(self):
        text = 'Tenemos dos convenios con universidades, pero uno no se usa.'
        catalog = run.fidelity_catalog(self.case)
        branches = run.fidelity_schema(text, catalog)['properties']['afirmaciones']['items']['anyOf']
        self.assertEqual(branches[0]['properties']['evidencia_ids']['minItems'], 1)
        self.assertNotIn('', branches[0]['properties']['evidencia_ids']['items']['enum'])
        for bad in ('Tenemos dos convenios [...] uno no se usa.', 'No hay convenio escrito ni seguro.'):
            self.assertNotIn(bad, branches[0]['properties']['texto']['enum'])
            check = {'fiel': True, 'motivo': 'Revisión.', 'afirmaciones': [{
                'texto': bad, 'estado': 'respaldada', 'evidencia_id': catalog[0]['id']}]}
            self.assertEqual(run.validate_fidelity(check, text, self.case)['origen'], 'revisor')
        check['afirmaciones'][0].update(texto=text, evidencia_id='')
        self.assertFalse(run.validate_fidelity(check, text, self.case)['fiel'])

    def test_one_excerpt_can_use_separate_literal_evidence_from_multiple_case_fields(self):
        case = {**self.case, 'situacion': 'Las listas de asistencia no se procesan.'}
        catalog = run.fidelity_catalog(case)
        evidence = [next(entry for entry in catalog if entry['campo_ficha'] == field)
                    for field in ('municipio', 'situacion')]
        text = f"En {case['municipio']} las listas de asistencia no se procesan."
        check = {'fiel': True, 'motivo': 'Ambos datos están en la ficha.', 'afirmaciones': [{
            'texto': text, 'estado': 'respaldada', 'evidencia_ids': [entry['id'] for entry in evidence]}]}
        result = run.validate_fidelity(check, text, case)
        self.assertTrue(result['fiel'])
        self.assertEqual(result['afirmaciones'][0]['evidencias_ficha'], evidence)

    def test_absent_goals_cannot_be_inferred_from_a_description_of_the_learning_problem(self):
        text = 'En la ficha no tenemos definidos objetivos medibles.'
        catalog = run.fidelity_catalog(self.case)
        evidence = next(entry for entry in catalog if entry['campo_ficha'] == 'problema')
        check = {'fiel': True, 'motivo': 'No se mencionan objetivos.', 'afirmaciones': [{
            'texto': text, 'estado': 'respaldada', 'evidencia_ids': [evidence['id']]}]}
        result = run.validate_fidelity(check, text, self.case)
        self.assertFalse(result['fiel'])
        self.assertEqual(result['problemas'][0]['tipo'], 'contenido')
        case = {**self.case, 'situacion': 'No tenemos objetivos definidos.'}
        check['afirmaciones'][0]['evidencia_ids'] = [next(entry['id'] for entry in run.fidelity_catalog(case)
                                                        if entry['campo_ficha'] == 'situacion')]
        self.assertTrue(run.validate_fidelity(check, text, case)['fiel'])

    def test_mixed_errors_repair_the_simulator_and_require_a_new_successful_review(self):
        bad, corrected = 'No ofrecemos becas.', 'No dispongo de ese dato.'
        class Generator:
            def __init__(self): self.calls = []
            def complete(self, system, payload, **kwargs):
                self.calls.append(copy.deepcopy(payload))
                return bad if len(self.calls) == 1 else corrected
        class Check:
            def complete(self, system, payload, **kwargs):
                claims = ([{'texto': bad, 'estado': 'no_informada', 'evidencia_id': ''},
                           {'texto': 'Cita de otro mensaje.', 'estado': 'respaldada', 'evidencia_id': 'c0'}]
                          if payload['mensaje_propuesto'] == bad else [])
                return {'fiel': not claims, 'motivo': 'Revisión del mensaje.', 'afirmaciones': claims}
        generator, ril, store = Generator(), FakeRIL(), MemoryStore()
        result = run.Simulator(ril, generator, store, exchanges=2, fidelity_model=Check())(self.case)
        self.assertEqual(len(generator.calls), 2)
        self.assertEqual(len(result['simulator_fidelity_checks']), 3)
        self.assertEqual(result['simulator_fidelity_checks'][0]['message'], result['simulator_fidelity_checks'][1]['message'])
        self.assertTrue(result['simulator_fidelity_checks'][-1]['fiel'])
        self.assertTrue(all('becas' in reason for reason in generator.calls[1]['errores_a_corregir']))
        self.assertEqual(ril.sent[1][2], corrected)
        self.assertFalse(any(message == bad for _, _, message in ril.sent))

    def test_mixed_errors_never_allow_an_unverified_replacement_through(self):
        bad = 'No ofrecemos becas.'
        class Generator:
            def complete(self, system, payload, **kwargs):
                return 'No dispongo de ese dato.' if 'mensaje_a_corregir' in payload else bad
        class Check:
            def complete(self, system, payload, **kwargs):
                claims = [{'texto': 'Cita ajena.', 'estado': 'respaldada', 'evidencia_id': 'inexistente'}]
                if payload['mensaje_propuesto'] == bad:
                    claims.append({'texto': bad, 'estado': 'no_informada', 'evidencia_id': ''})
                return {'fiel': False, 'motivo': 'Revisión defectuosa.', 'afirmaciones': claims}
        ril, store = FakeRIL(), MemoryStore()
        with self.assertRaises(run.SimulationValidationError):
            run.Simulator(ril, Generator(), store, exchanges=2, fidelity_model=Check())(self.case)
        self.assertEqual(len(ril.sent), 1)
        self.assertEqual(store.records[0]['failure_source'], 'revisor_fidelidad')

    def test_malformed_review_is_retried_on_the_same_message_and_audited(self):
        class Check:
            def __init__(self): self.calls = 0
            def complete(self, *args, **kwargs):
                self.calls += 1
                return None if self.calls == 1 else {'fiel': True, 'motivo': 'Expresa desconocimiento.', 'afirmaciones': []}
        reviewer = Check()
        record = {'messages': [{'role': 'assistant', 'content': '¿Hay presupuesto?'}],
                  'turns': [], 'simulator_corrections': []}
        simulator = run.Simulator(FakeRIL(), None, MemoryStore(), fidelity_model=reviewer)
        check = simulator._review_fidelity(self.case, record, 'No tengo ese dato.', '¿Hay presupuesto?', 0)
        self.assertTrue(check['fiel'])
        self.assertEqual(reviewer.calls, 2)
        self.assertIsNone(record['simulator_fidelity_checks'][0]['respuesta_original'])


class ReportPresentationTests(unittest.TestCase):
    def test_partial_match_does_not_reuse_a_judges_false_claim_of_full_compliance(self):
        item = {'texto': 'Preguntó por el equipo y de cuánta gente', 'ambiguo': False,
                'explicacion': 'No se observó: Y de cuánta gente.',
                'marcado_original': {'presente': True, 'ambiguo': False, 'explicacion': 'Cumplió todo.'},
                'requisitos': [{'texto': 'Preguntó por el equipo', 'estado': 'ocurre'},
                               {'texto': 'Y de cuánta gente', 'estado': 'no_ocurre'}]}
        before = copy.deepcopy(item)
        reason = criterion_explanation(item)
        self.assertIn('solo parte', reason)
        self.assertIn('Preguntar cuántas personas integran el equipo', reason)
        self.assertNotIn('Cumplió todo', reason)
        self.assertNotIn('Y de cuánta gente', reason)
        self.assertEqual(item, before)
        item['marcado_original'].update(presente=False, explicacion='Preguntó por el equipo, pero no por su cantidad de integrantes.')
        self.assertIn(item['marcado_original']['explicacion'], criterion_explanation(item))

    def test_global_report_includes_zero_unscored_and_failed_runs_without_mutating_them(self):
        names = ('Calidad de las recomendaciones', 'Diagnóstico guardado', 'Datos guardados correctamente')
        tasks = []
        for index, (label, score, status) in enumerate([
                ('Cero puntos', 0, 'completed'), ('Necesita revisión', None, 'completed'),
                ('Fallo técnico', None, 'failed')]):
            metrics = {name: {'label': label, 'explanation': 'Revisión del caso.'} for name in names}
            if score is not None:
                for metric in metrics.values():
                    metric['score'] = score
            tasks.append({'repetition_number': index + 1, 'output': run.summary_output(
                {'run_id': str(index), 'caso_id': 'repetido', 'status': status}, metrics, 'Municipio A')})
        experiment = {'task_runs': tasks, 'dataset_id': 'dataset', 'experiment_id': 'experiment'}
        before = copy.deepcopy(experiment)
        with tempfile.TemporaryDirectory() as directory:
            document = write_run_report(experiment, directory).read_text(encoding='utf-8')
            incomplete = write_run_report(experiment, directory, expected_count=4).read_text(encoding='utf-8')
        self.assertIn('<strong>3</strong> conversaciones registradas', document)
        self.assertIn('<strong>1</strong> casos distintos', document)
        self.assertIn('<strong>2 de 3</strong> conversaciones completas', document)
        for label in ('Cero puntos', 'Necesita revisión', 'Fallo técnico'):
            self.assertIn(f'{label}</span><strong>1 de 3</strong>', document)
        self.assertEqual(document.count('class="case-row"'), 3)
        self.assertIn('3 registradas, 4 esperadas', incomplete)
        self.assertIn('<strong>2 de 4</strong> conversaciones completas', incomplete)
        self.assertEqual(experiment, before)

    def test_report_escapes_source_html_and_handles_missing_results(self):
        attack = '<img src=x onerror=alert(1)>'
        experiment = {'name': attack, 'task_runs': [{'error': attack, 'output': {
            'status': 'failed', 'caso_id': 'case'}}]}
        with tempfile.TemporaryDirectory() as directory:
            document = write_run_report(experiment, directory, {'case': attack}).read_text(encoding='utf-8')
            empty = write_run_report({'task_runs': []}, directory).read_text(encoding='utf-8')
            with self.assertRaises(ValueError):
                write_run_report(experiment, directory, endpoint='javascript:alert(1)')
        self.assertNotIn('<img', document)
        self.assertIn('&lt;img', document)
        self.assertIn('Sin evaluación', document)
        self.assertIn('<strong>0 de 1</strong> conversaciones completas', document)
        self.assertIn('<strong>0</strong> conversaciones registradas', empty)


if __name__ == '__main__':
    unittest.main()
