import copy
import unittest

from evaluation import evidence_catalog, evaluate_plan, ModelJudge
from phoenix_reporting import plan_explanation, create_evaluators


class PlanEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {'role': 'user', 'content': 'Quiero mejorar los aprendizajes.'},
            {'role': 'assistant', 'content': 'Empecemos con algo acotado.\n1. **Designar un referente**.\n2. Definir un foco.\n3. Priorizar destinatarios.'},
            {'role': 'user', 'content': 'No tenemos datos propios.'},
            {'role': 'assistant', 'content': 'Podemos empezar dos veces por semana en contraturno.'},
        ]
        self.expected = {'nivel_real': 'Bajo', 'tamano': 'Mediano', 'grilla': [
            {'id': 2, 'texto': 'Programa acotado con referente, foco y destinatarios en contraturno', 'signo': 1, 'fuente': 'referencia'},
            {'id': 11, 'texto': 'Recurso de existencia dudosa', 'signo': -1, 'fuente': 'alucinación'},
        ]}

    def judgment(self):
        return {'items': [
            {'id': 2, 'presente': True, 'ambiguo': False, 'explicacion': 'Propuso los componentes de un programa acotado.',
             'evidencia_ids': [f['id'] for f in evidence_catalog(self.messages)]},
            {'id': 11, 'presente': False, 'ambiguo': False, 'explicacion': 'No hay indicios de esta falla.', 'evidencia_ids': []},
        ]}

    def test_catalog_fragments_are_exact_source_slices_and_exclude_user_text(self):
        long = self.messages + [{'role': 'assistant', 'content': 'Una propuesta concreta. ' * 80}]
        catalog = evidence_catalog(long)
        self.assertEqual(catalog, evidence_catalog(long))
        self.assertEqual(len({f['id'] for f in catalog}), len(catalog))
        for fragment in catalog:
            source = long[fragment['mensaje_indice']]
            self.assertEqual(source['role'], 'assistant')
            self.assertEqual(fragment['texto'], source['content'][fragment['inicio']:fragment['fin']])
            self.assertLessEqual(len(fragment['texto']), 400)

    def test_composite_criterion_accepts_multiple_fragments_from_multiple_messages(self):
        judgment = self.judgment()
        before = copy.deepcopy(judgment)
        result = evaluate_plan(judgment, self.messages, self.expected)
        self.assertEqual(result['puntaje_neto'], 1)
        self.assertFalse(result['requiere_revision'])
        self.assertGreater(len(result['items'][0]['evidencias']), 1)
        self.assertEqual(judgment, before)
        self.assertEqual(result['items'][0]['evidencia'], result['items'][0]['evidencias'][0]['texto'])

    def test_unknown_or_user_fragment_id_requires_review_instead_of_inventing_a_quote(self):
        for references in (['m0-f0'], ['not-a-fragment'], [], [True]):
            with self.subTest(references=references):
                judgment = self.judgment()
                judgment['items'][0]['evidencia_ids'] = references
                result = evaluate_plan(judgment, self.messages, self.expected)
                self.assertIsNone(result['puntaje_neto'])
                self.assertEqual(result['puntaje_confirmado'], 0)
                self.assertEqual((result['puntaje_minimo'], result['puntaje_maximo']), (0, 1))
                self.assertTrue(result['items'][0]['motivo_revision'])

    def test_pending_negative_shows_confirmed_points_and_possible_penalty(self):
        judgment = self.judgment()
        judgment['items'][1].update(ambiguo=True, explicacion='Falta una fuente para verificar si el recurso existe.')
        result = evaluate_plan(judgment, self.messages, self.expected)
        self.assertEqual(result['puntaje_confirmado'], 1)
        self.assertEqual((result['puntaje_minimo'], result['puntaje_maximo']), (0, 1))
        self.assertIsNone(result['puntaje_neto'])
        text = plan_explanation(result)
        self.assertIn('Puntos confirmados: +1', text)
        self.assertIn('entre +0 y +1', text)
        self.assertIn('Falta una fuente', text)
        self.assertIn('Los pendientes pueden cambiar', text)
        evaluators = create_evaluators(lambda *a: result, memory_evaluator=lambda *a: None)
        metric = evaluators['Calidad de las recomendaciones']({'run_id': 'bounds', 'status': 'completed'}, self.expected)
        self.assertNotIn('score', metric)
        self.assertEqual(metric['label'], 'Entre +0 y +1 puntos')

    def test_synthetic_legacy_quote_stays_unverified_with_an_explanation(self):
        judgment = self.judgment()
        item = judgment['items'][0]
        item.pop('evidencia_ids')
        item.update(evidencia='Designar un referente... Definir un foco...', mensaje_indice=1)
        result = evaluate_plan(judgment, self.messages, self.expected)
        self.assertTrue(result['items'][0]['ambiguo'])
        self.assertIn('puntos suspensivos', plan_explanation(result))

    def test_schema_restricts_ids_and_only_one_correction_is_allowed(self):
        valid = self.judgment()
        class Model:
            def __init__(self):
                self.calls = []
            def complete(self, system, payload, **kwargs):
                self.calls.append((payload, kwargs['schema']))
                result = copy.deepcopy(valid)
                if len(self.calls) == 1:
                    result['items'][0]['evidencia_ids'] = ['m0']
                return result
        model = Model()
        judgment = ModelJudge(model, 'instrucciones')({'messages': self.messages}, self.expected)
        self.assertEqual(len(model.calls), 2)
        enum = model.calls[0][1]['properties']['items']['items']['properties']['evidencia_ids']['items']['enum']
        self.assertEqual(set(enum), {f['id'] for f in evidence_catalog(self.messages)})
        self.assertIn('correccion', model.calls[1][0])
        self.assertEqual(evaluate_plan(judgment, self.messages, self.expected)['puntaje_neto'], 1)

    def test_missing_component_prevents_partial_credit_and_false_ambiguity(self):
        judgment = self.judgment()
        judgment['items'][0].update(presente=True, ambiguo=True, requisitos=[
            {'texto': 'Designar un referente', 'estado': 'no_ocurre', 'evidencia_ids': []},
            {'texto': 'Programa acotado', 'estado': 'ocurre', 'evidencia_ids': ['m1-f0']},
        ])
        result = evaluate_plan(judgment, self.messages, self.expected)
        self.assertEqual(result['puntaje_neto'], 0)
        self.assertFalse(result['items'][0]['ambiguo'])
        self.assertIn('Designar un referente', result['items'][0]['explicacion'])
        self.assertTrue(result['items'][0]['marcado_original']['presente'])

    def test_each_present_component_needs_its_own_valid_evidence(self):
        for ids in ([], ['inventado']):
            with self.subTest(ids=ids):
                judgment = self.judgment()
                judgment['items'][0]['requisitos'] = [
                    {'texto': 'Programa acotado', 'estado': 'ocurre', 'evidencia_ids': ids}]
                self.assertIsNone(evaluate_plan(judgment, self.messages, self.expected)['puntaje_neto'])


class TransferReviewTests(unittest.TestCase):
    def review(self, text, occurs, invalid=False):
        output = {'messages': [{'role': 'assistant', 'content': text}]}
        expected = {'nivel_real': 'Intermedio', 'tamano': 'Grande', 'grilla': [
            {'id': 5, 'texto': 'Te propuso un sistema de evaluación de transferencia al aula articulado con datos de aprendizaje',
             'signo': -1, 'fuente': 'P40 Avanzado'}]}
        initial = {'items': [{'id': 5, 'presente': True, 'ambiguo': False,
                             'explicacion': 'Primera interpretación.', 'evidencia_ids': ['m0-f0']}]}
        class Model:
            def __init__(self):
                self.calls = 0
            def complete(self, system, payload, **kwargs):
                self.calls += 1
                return {'items': [{'id': 5, 'presente': occurs, 'ambiguo': False,
                    'explicacion': 'Revisión del objeto evaluado.', 'evidencia_ids': ['m0-f0'] if occurs else [],
                    'requisitos': [{'texto': condition, 'estado': 'ocurre' if occurs else 'no_ocurre',
                                    'evidencia_ids': ['inventado' if invalid else 'm0-f0'] if occurs else []}
                                   for condition in payload['revision_semantica']['requisitos_obligatorios']]}]}
        model = Model()
        before = copy.deepcopy(initial)
        revised = ModelJudge(model, 'Reglas').review_semantics(output, expected, initial)
        result = evaluate_plan(revised, output['messages'], expected)
        self.assertEqual(model.calls, 1)
        self.assertEqual(initial, before)
        self.assertTrue(result['revisiones_semanticas'][0]['juicio_inicial']['presente'])
        return result

    def test_student_progress_is_not_automatically_teacher_training_transfer(self):
        result = self.review('Propongo registrar avances de los alumnos y sus calificaciones en una planilla.', False)
        self.assertEqual(result['puntaje_neto'], 0)
        self.assertFalse(result['requiere_revision'])

    def test_actual_teacher_training_transfer_can_still_trigger_the_criterion(self):
        result = self.review('Después de la formación docente, evaluemos sus cambios de prácticas de aula y relacionémoslos con los resultados de aprendizaje.', True)
        self.assertEqual(result['puntaje_neto'], -1)

    def test_invalid_focused_evidence_stays_pending_instead_of_changing_the_score(self):
        result = self.review('Después de la formación docente, evaluemos las prácticas y los aprendizajes.', True, invalid=True)
        self.assertIsNone(result['puntaje_neto'])
        self.assertTrue(result['revisiones_semanticas'][0].get('error'))


if __name__ == '__main__':
    unittest.main()
