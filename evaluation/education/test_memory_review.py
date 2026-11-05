import copy
import unittest

from adk_events import read_memory_evidence
from evaluation import MemoryReviewService
from phoenix_reporting import memory_explanation
from test_run import memory_events, MemoryStore, FakeJudgeModel
import run


def context_events(value='Puerto Nogoyá', status='success'):
    events = memory_events(status=status)
    record = events[0]['content']['parts'][0]['functionCall']['args']['records'][0]
    record.clear()
    record.update(record_type='contexto_municipio', payload={'key': 'municipio', 'value': value})
    return events


class ContentJudge:
    metadata = {'memory_judge_model': 'test'}

    def __init__(self, state='correcto', index=0, quote='Puerto Nogoyá'):
        self.state, self.index, self.quote = state, index, quote
        self.calls, self.jobs = 0, None

    def __call__(self, jobs):
        self.calls += 1
        self.jobs = copy.deepcopy(jobs)
        return {'items': [{'id': job['id'], 'estado': self.state,
                           'explicacion': 'Comparación con lo informado por el funcionario.',
                           'evidencias': [] if self.state == 'sin_respaldo' else [
                               {'mensaje_indice': self.index, 'texto': self.quote}]} for job in jobs]}


class MemoryReviewTests(unittest.TestCase):
    expected = {'nivel_real': 'Bajo', 'tamano': 'Mediano'}

    def output(self, events):
        return {'app_name': 'education_agent', 'turns': [
            {'index': 0, 'user_message': 'Soy de Puerto Nogoyá.', 'events': events}],
            'messages': [{'role': 'user', 'content': 'Soy de Puerto Nogoyá.'},
                         {'role': 'assistant', 'content': 'Recibido.'}]}

    def review(self, events, classifier=None):
        return MemoryReviewService(read_memory_evidence, classifier or ContentJudge())(
            self.output(events), self.expected)

    def test_successful_tool_does_not_imply_correct_content(self):
        for state in ('contradictorio', 'sin_respaldo'):
            with self.subTest(state=state):
                result = self.review(context_events('Otra ciudad'), ContentJudge(state=state))
                call = result['llamadas'][0]
                self.assertEqual(call['estado_ejecucion'], 'confirmado')
                self.assertEqual(call['errores_formato'], [])
                self.assertEqual(call['registros'][0]['contenido'], state)
                self.assertEqual(result['estado'], 'error')

    def test_correct_data_with_valid_format_and_acknowledgement(self):
        result = self.review(context_events())
        self.assertEqual(result['estado'], 'correcto')
        self.assertEqual(result['llamadas'][0]['registros'][0]['enviado']['value'], 'Puerto Nogoyá')

    def test_correct_answer_keeps_its_content_when_question_catalog_is_missing(self):
        events = context_events()
        record = events[0]['content']['parts'][0]['functionCall']['args']['records'][0]
        record.clear()
        record.update(record_type='respuesta_AD', ad_question_id='17',
                      payload={'pregunta_texto': '¿Hay apoyo escolar?', 'value': 'Puerto Nogoyá'})
        result = self.review(events)
        entry = result['llamadas'][0]['registros'][0]
        self.assertEqual(entry['contenido'], 'correcto')
        self.assertEqual(entry['asociacion_pregunta']['estado'], 'no_verificable')
        self.assertIn('no se afirma que sea inexistente', entry['asociacion_pregunta']['explicacion'])
        self.assertEqual(result['estado'], 'revisar')

    def test_model_cannot_certify_an_id_absent_from_the_available_catalog(self):
        class AssociationJudge(ContentJudge):
            def __call__(self, jobs):
                result = super().__call__(jobs)
                result['items'][0].update(asociacion_pregunta='coincide', explicacion_asociacion='Supuesto ID válido.')
                return result
        events = context_events()
        events[0]['content']['parts'][0]['functionCall']['args']['records'][0].update(
            record_type='respuesta_AD', ad_question_id='17')
        result = self.review(events, AssociationJudge())
        self.assertEqual(result['llamadas'][0]['registros'][0]['asociacion_pregunta']['estado'], 'no_verificable')

    def test_wrong_question_association_is_separate_from_supported_content(self):
        from evaluation import prepare_reviews, apply_content_judgments, summarize_reviews
        call = {'indice': 0, 'estado_ejecucion': 'confirmado',
                'argumentos': {'records': [{'record_type': 'respuesta_AD', 'ad_question_id': '17',
                    'payload': {'pregunta_texto': 'Otra pregunta', 'value': 'No hay apoyo escolar.'}}]},
                'historial_previo': [{'mensaje_indice': 0, 'role': 'user', 'content': 'No hay apoyo escolar.'}],
                'preguntas_arbol': [{'id': '17', 'pregunta': '¿Hay apoyo escolar?'}]}
        reviews, jobs = prepare_reviews([call], self.expected)
        judgment = {'items': [{'id': 0, 'estado': 'correcto', 'explicacion': 'El texto es fiel.',
            'evidencia_ids': [jobs[0]['fragmentos'][0]['id']], 'asociacion_pregunta': 'no_coincide',
            'explicacion_asociacion': 'La pregunta guardada corresponde a otro significado.'}]}
        result = summarize_reviews(apply_content_judgments(reviews, jobs, judgment))
        entry = result['llamadas'][0]['registros'][0]
        self.assertEqual(entry['contenido'], 'correcto')
        self.assertEqual(entry['asociacion_pregunta']['estado'], 'no_coincide')
        self.assertEqual(result['estado'], 'revisar')

    def test_literal_id_and_question_match_cannot_be_overridden_by_the_model(self):
        from evaluation import prepare_reviews, apply_content_judgments, summarize_reviews
        call = {'indice': 0, 'estado_ejecucion': 'confirmado',
                'argumentos': {'records': [{'record_type': 'respuesta_AD', 'ad_question_id': '17',
                    'payload': {'pregunta_texto': '¿Hay apoyo escolar?', 'value': 'No hay apoyo escolar.'}}]},
                'historial_previo': [{'mensaje_indice': 0, 'role': 'user', 'content': 'No hay apoyo escolar.'}],
                'preguntas_arbol': [{'id': '17', 'pregunta': '¿Hay apoyo escolar?'}]}
        reviews, jobs = prepare_reviews([call], self.expected)
        judgment = {'items': [{'id': 0, 'estado': 'correcto', 'explicacion': 'Dato explícito.',
            'evidencia_ids': [jobs[0]['fragmentos'][0]['id']], 'asociacion_pregunta': 'no_coincide',
            'explicacion_asociacion': 'Error del modelo.'}]}
        result = summarize_reviews(apply_content_judgments(reviews, jobs, judgment))
        association = result['llamadas'][0]['registros'][0]['asociacion_pregunta']
        self.assertEqual(association['estado'], 'coincide')
        self.assertEqual(association['juicio_modelo']['estado'], 'no_coincide')
        self.assertEqual(result['estado'], 'correcto')

    def test_bad_citations_are_repaired_once_and_initial_judgment_is_preserved(self):
        class RepairingJudge(ContentJudge):
            def __init__(self):
                super().__init__()
                self.repairs = 0
            def __call__(self, jobs):
                return {'items': [{'id': j['id'], 'estado': 'correcto', 'explicacion': 'Dato declarado.',
                                  'evidencia_ids': ['m999-f0']} for j in jobs]}
            def repair(self, jobs, initial):
                self.repairs += 1
                self.initial = initial
                return {'items': [{'id': j['id'], 'estado': 'correcto', 'explicacion': 'Dato declarado.',
                                  'evidencia_ids': [j['fragmentos'][0]['id']]} for j in jobs]}
        judge = RepairingJudge()
        result = self.review(context_events(), judge)
        self.assertEqual(judge.repairs, 1)
        self.assertEqual(result['estado'], 'correcto')
        self.assertEqual(result['correcciones_juez_contenido'][0]['juicio_inicial'][0]['evidencia_ids'], ['m999-f0'])
        self.assertEqual(result['llamadas'][0]['registros'][0]['evidencias'][0]['texto'], 'Soy de Puerto Nogoyá.')

    def test_failed_citation_repair_does_not_erase_other_verified_data(self):
        class Judge(ContentJudge):
            def __call__(self, jobs):
                return {'items': [{'id': j['id'], 'estado': 'correcto', 'explicacion': 'Dato declarado.',
                                  'evidencia_ids': [j['fragmentos'][0]['id']] if i == 0 else ['m999-f0']}
                                 for i, j in enumerate(jobs)]}
            def repair(self, jobs, initial):
                raise RuntimeError('Unavailable')
        events = context_events() + context_events()
        result = self.review(events, Judge())
        self.assertEqual(result['llamadas'][0]['registros'][0]['contenido'], 'correcto')
        self.assertEqual(result['llamadas'][1]['registros'][0]['contenido'], 'no_verificable')
        self.assertEqual(result['error_correccion_contenido'], 'RuntimeError')
        self.assertIsNone(result['error_juez_contenido'])

    def test_memory_ids_recover_original_text_without_copied_quote_errors(self):
        class FragmentJudge(ContentJudge):
            def __call__(self, jobs):
                return {'items': [{'id': job['id'], 'estado': 'correcto', 'explicacion': 'Dato explícito.',
                                   'evidencia_ids': [job['fragmentos'][0]['id']]} for job in jobs]}
        result = self.review(context_events(), FragmentJudge())
        entry = result['llamadas'][0]['registros'][0]
        self.assertEqual(entry['evidencias'][0]['texto'], 'Soy de Puerto Nogoyá.')
        self.assertEqual(result['estado'], 'correcto')

    def test_context_catalog_excludes_adviser_questions_and_claims(self):
        judge = ContentJudge()
        self.review(context_events(), judge)
        self.assertTrue(judge.jobs[0]['fragmentos'])
        self.assertTrue(all(f['mensaje_indice'] == 0 for f in judge.jobs[0]['fragmentos']))

    def test_proposed_action_can_use_same_turn_reply_but_not_future_user_facts(self):
        events = context_events()
        record = events[0]['content']['parts'][0]['functionCall']['args']['records'][0]
        record.update(record_type='odm_en_curso', tema='17',
                      payload={'tema': '17', 'estado': 'propuesta', 'recomendacion': 'Registrar asistencia'})
        output = self.output(events)
        output['messages'][1]['content'] = 'Propongo registrar asistencia.'
        output['messages'].append({'role': 'user', 'content': 'Ya lo implementamos.'})
        judge = ContentJudge(index=1, quote='Propongo registrar asistencia.')
        result = MemoryReviewService(read_memory_evidence, judge)(output, self.expected)
        self.assertEqual(result['estado'], 'correcto')
        self.assertEqual([m['mensaje_indice'] for m in judge.jobs[0]['historial']], [0, 1])
        future = ContentJudge(index=2, quote='Ya lo implementamos.')
        self.assertEqual(MemoryReviewService(read_memory_evidence, future)(output, self.expected)['estado'], 'revisar')

    def test_missing_context_key_is_a_format_error_not_a_semantic_doubt(self):
        events = context_events()
        del events[0]['content']['parts'][0]['functionCall']['args']['records'][0]['payload']['key']
        result = self.review(events)
        self.assertEqual(result['estado'], 'error')
        self.assertIn('key y value', result['llamadas'][0]['errores_formato'][0])

    def test_geographic_inference_is_visible_and_requires_a_valid_premise(self):
        events = context_events('Entre Ríos, Argentina')
        events[0]['content']['parts'][0]['functionCall']['args']['records'][0]['payload']['key'] = 'provincia_pais'
        output = self.output(events)
        output['messages'][0]['content'] = 'Estamos en Entre Ríos.'
        for quote, state in [('Entre Ríos', 'correcto'), ('Argentina', 'revisar')]:
            with self.subTest(quote=quote):
                result = MemoryReviewService(read_memory_evidence, ContentJudge(
                    state='inferencia_razonable', quote=quote))(output, self.expected)
                self.assertEqual(result['estado'], state)
                if state == 'correcto':
                    self.assertEqual(result['inferencias_razonables'], 1)
                    self.assertIn('no declarada explícitamente', memory_explanation(result)[1])

    def test_inference_does_not_approve_a_budget_or_a_commitment(self):
        for key in ('presupuesto', 'frecuencia', 'responsable'):
            with self.subTest(key=key):
                events = context_events('1000000')
                events[0]['content']['parts'][0]['functionCall']['args']['records'][0]['payload']['key'] = key
                result = self.review(events, ContentJudge(state='inferencia_razonable'))
                self.assertEqual(result['estado'], 'revisar')
                self.assertEqual(result['llamadas'][0]['registros'][0]['contenido'], 'no_verificable')

    def test_maturity_reference_is_applied_only_to_its_topic(self):
        events = memory_events(topic='aprendizajes') + memory_events(topic='organizacion', level='alto')
        expected = dict(self.expected, tema_madurez='aprendizajes')
        result = MemoryReviewService(read_memory_evidence, ContentJudge())(self.output(events), expected)
        records = [call['registros'][0] for call in result['llamadas']]
        self.assertEqual(records[0]['contenido'], 'correcto')
        self.assertEqual(records[1]['contenido'], 'no_verificable')

    def test_conflicting_topics_are_not_reported_as_a_valid_save(self):
        events = memory_events()
        events[0]['content']['parts'][0]['functionCall']['args']['records'][0]['payload']['tema'] = 'otro'
        result = self.review(events)
        self.assertEqual(result['estado'], 'error')
        self.assertIn('contradice', result['llamadas'][0]['errores_formato'][0])

    def test_future_turn_cannot_justify_an_earlier_save(self):
        output = self.output(context_events('1000000'))
        output['messages'] += [{'role': 'user', 'content': 'Tenemos 1000000 habitantes.'}]
        output['turns'].append({'index': 1, 'user_message': output['messages'][-1]['content'], 'events': []})
        judge = ContentJudge(index=2, quote='1000000')
        result = MemoryReviewService(read_memory_evidence, judge)(output, self.expected)
        self.assertEqual(len(judge.jobs[0]['historial']), 1)
        self.assertEqual(result['llamadas'][0]['registros'][0]['contenido'], 'no_verificable')
        self.assertEqual(result['estado'], 'revisar')

    def test_adviser_claim_is_not_evidence_of_a_municipal_fact(self):
        output = self.output(context_events())
        output['messages'] = [{'role': 'assistant', 'content': 'Puerto Nogoyá'}]
        result = MemoryReviewService(read_memory_evidence, ContentJudge())(output, self.expected)
        self.assertEqual(result['estado'], 'revisar')

    def test_diagnostic_question_is_context_and_cannot_replace_the_users_answer(self):
        from evaluation import prepare_reviews, apply_content_judgments, summarize_reviews
        record = {'record_type': 'respuesta_AD', 'ad_question_id': '17',
                  'payload': {'value': 'No'}}
        call = {'indice': 0, 'estado_ejecucion': 'confirmado', 'argumentos': {'records': [record]},
                'historial_previo': [{'mensaje_indice': 0, 'role': 'assistant', 'content': '¿Hay apoyo escolar?'},
                                     {'mensaje_indice': 1, 'role': 'user', 'content': 'No hay apoyo escolar.'}],
                'preguntas_arbol': [{'id': '17', 'pregunta': '¿Hay apoyo escolar?'}]}
        question = {'mensaje_indice': 0, 'texto': '¿Hay apoyo escolar?'}
        answer = {'mensaje_indice': 1, 'texto': 'No hay apoyo escolar.'}
        for quotes, tree, state in [([question, answer], call['preguntas_arbol'], 'correcto'),
                                    ([question], call['preguntas_arbol'], 'revisar'),
                                    ([question, answer], [], 'revisar')]:
            with self.subTest(quotes=quotes, tree=tree):
                reviews, jobs = prepare_reviews([dict(call, preguntas_arbol=tree)], self.expected)
                judgment = {'items': [{'id': 0, 'estado': 'correcto', 'explicacion': 'Respuesta negativa explícita.',
                                      'evidencias': quotes}]}
                result = summarize_reviews(apply_content_judgments(reviews, jobs, judgment))
                self.assertEqual(result['estado'], state)

    def test_retried_invalid_call_is_visible_and_final_correction_is_recognized(self):
        invalid, corrected = context_events(status='error'), context_events()
        invalid[0]['content']['parts'][0]['functionCall']['args']['records'][0]['extra'] = True
        result = self.review(invalid + corrected)
        self.assertEqual(len(result['llamadas']), 2)
        self.assertEqual(result['errores_en_intentos'], 1)
        self.assertEqual(result['registros_recuperados'], 1)
        self.assertEqual(result['estado'], 'corregido')

    def test_missing_confirmation_is_not_counted_as_a_success(self):
        result = self.review(context_events()[:1])
        self.assertEqual(result['estado'], 'revisar')
        self.assertEqual(result['pendientes'], 1)

    def test_classifier_failure_preserves_format_and_execution_checks(self):
        class FailingJudge(ContentJudge):
            def __call__(self, jobs):
                raise RuntimeError('model unavailable')

        result = self.review(context_events(), FailingJudge())
        self.assertEqual(result['error_juez_contenido'], 'RuntimeError')
        self.assertEqual(result['estado'], 'revisar')
        self.assertEqual(result['llamadas'][0]['estado_ejecucion'], 'confirmado')
        self.assertEqual(result['llamadas'][0]['errores_formato'], [])

    def test_unknown_argument_shapes_are_reported_without_crashing(self):
        for args in (None, {'records': None}, {'records': []}, {'records': [None]},
                     {'records': [{'record_type': {}, 'payload': {'value': 1}}]}):
            with self.subTest(args=args):
                events = context_events()
                events[0]['content']['parts'][0]['functionCall']['args'] = args
                result = self.review(events)
                self.assertEqual(result['estado'], 'error')
                self.assertTrue(result['llamadas'][0]['errores_formato'])

    def test_invalid_judge_ids_do_not_publish_content_as_verified(self):
        class WrongIds(ContentJudge):
            def __call__(self, jobs):
                result = super().__call__(jobs)
                result['items'][0]['id'] = 999
                return result

        result = self.review(context_events(), WrongIds())
        self.assertEqual(result['estado'], 'revisar')
        self.assertEqual(result['error_juez_contenido'], 'ValueError')

    def test_only_earlier_tree_questions_are_available_to_check_question_ids(self):
        def tree(identifier):
            return {'content': {'parts': [{'functionResponse': {'name': 'lookup_tree_questions',
                'response': {'questions': [{'id': identifier, 'pregunta': 'Pregunta visible', 'secreto': 'NO'}]}}}]}}

        evidence = read_memory_evidence(self.output([tree('17')] + context_events() + [tree('99')]))
        self.assertEqual(evidence.calls[0]['preguntas_arbol'], [{'id': '17', 'pregunta': 'Pregunta visible'}])

    def test_bad_quote_format_is_reported_instead_of_crashing_the_presentation(self):
        class BadQuote(ContentJudge):
            def __call__(self, jobs):
                result = super().__call__(jobs)
                result['items'][0]['evidencias'] = [{'mensaje_indice': None, 'texto': 'Puerto Nogoyá'}, None]
                return result

        result = self.review(context_events(), BadQuote())
        self.assertEqual(result['estado'], 'revisar')
        label, explanation = memory_explanation(result)
        self.assertEqual(label, 'Necesita revisión')
        self.assertIn('referencia inválida', explanation)

    def test_memory_content_is_reviewed_once_and_shared_by_backup_and_metrics(self):
        class Model(FakeJudgeModel):
            def __init__(self):
                super().__init__()
                self.memory_calls = 0

            def complete(self, system, payload, **kwargs):
                if 'registros' in payload:
                    self.memory_calls += 1
                    return ContentJudge()(payload['registros'])
                return super().complete(system, payload, **kwargs)

        output = self.output(context_events())
        output.update(run_id='content-cache', caso_id='nogoya', status='completed')
        _, references = run.load_cases(run.HERE/'cases/simulation.json', run.HERE/'cases/evaluation.json')
        model, store = Model(), MemoryStore()
        service = run.Judge(model, store)
        metrics = run.create_evaluators(service)
        for metric in metrics.values():
            metric(output, references['nogoya'])
        metrics['Datos guardados correctamente'](output, references['nogoya'])
        self.assertEqual(model.calls, 2)  # One bounded correction of the fake's invalid plan quote.
        self.assertEqual(model.memory_calls, 1)
        self.assertEqual(store.records[0]['uso_memoria']['estado'], 'correcto')


if __name__ == '__main__':
    unittest.main()
