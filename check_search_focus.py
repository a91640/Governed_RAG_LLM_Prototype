"""Offline search planning regression tests; no service calls or model imports."""
import ast
import re
from pathlib import Path
import unittest


class SearchFocusTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name('agentic_rag.py')
        if not path.exists():
            path = Path(__file__).with_name('agentic_rag.updated.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = ('_bgp_diagnostic_focus', 'n_plan', 'n_rewrite', 'n_grade')
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        self.env = dict(re=re, State=dict, MIN_SCORE=.4, MAX_SUBQUERIES=3,
                        SOURCES=['sonic','openconfig','open5gs','ietf'],
                        _add=lambda state,step: state.get('path',[])+[step],
                        _call_json=lambda *args: {}, _call=lambda *args: 'generic VRF setup')
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('PLAN_PROMPT','GRADE_PROMPT','REWRITE_PROMPT') for t in n.targets):
                self.env[n.targets[0].id] = ast.literal_eval(n.value)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),self.env)
        self.question = 'My BGP session is down. Details from the user: SONiC switch. The BGP neighbor is stuck in Active. I have not tried troubleshooting yet.'

    def test_exact_issue_preserved_without_planner_call(self):
        def unexpected(*args):
            raise AssertionError('Should not ask model to reinterpret the known symptom')
        self.env['_call_json']=unexpected
        r=self.env['n_plan'](dict(question=self.question))
        self.assertEqual(r['subqueries'],[dict(query='SONiC BGP neighbor stuck in Active troubleshooting diagnostic checks',source='sonic')])

    def test_followup_keeps_original_symptom(self):
        q='Original user request:\n'+self.question+'\nCurrent user request:\nWhat should I check next?'
        self.assertIn('Active',self.env['n_plan'](dict(question=q))['subqueries'][0]['query'])

    def test_retry_preserves_symptom_and_platform(self):
        r=self.env['n_rewrite'](dict(question=self.question,attempts=0))
        self.assertIn('SONiC BGP neighbor stuck in Active',r['subqueries'][0]['query'])
        self.assertNotIn('VRF',r['subqueries'][0]['query'])
        self.assertEqual(r['subqueries'][0]['source'],'sonic')
        self.assertEqual(r['attempts'],1)

    def test_user_source_filter_preserved_in_plan(self):
        r=self.env['n_plan'](dict(question=self.question,source='ietf'))
        self.assertEqual(r['subqueries'][0]['source'],'ietf')

    def test_user_source_filter_preserved_on_retry(self):
        r=self.env['n_rewrite'](dict(question=self.question,source='ietf'))
        self.assertEqual(r['subqueries'][0]['source'],'ietf')

    def test_other_bgp_stuck_state(self):
        r=self.env['n_plan'](dict(question=self.question.replace('Active','Idle')))
        self.assertIn('stuck in Idle',r['subqueries'][0]['query'])

    def test_definition_uses_existing_planner(self):
        self.env['_call_json']=lambda *args: dict(queries=[dict(query='OpenConfig overview',source='openconfig')])
        r=self.env['n_plan'](dict(question='What is OpenConfig?'))
        self.assertEqual(r['subqueries'][0]['query'],'OpenConfig overview')

    def test_generic_failure_does_not_invent_active_state(self):
        self.assertIsNone(self.env['_bgp_diagnostic_focus']('My SONiC BGP session is down'))

    def test_unrelated_protocol_is_not_rewritten_as_bgp(self):
        self.assertIsNone(self.env['_bgp_diagnostic_focus']('SONiC OSPF stuck in Active'))

    def test_multiple_platforms_are_not_assigned_one_platform(self):
        r=self.env['_bgp_diagnostic_focus']('SONiC and Open5GS BGP stuck in Active')
        self.assertEqual(r['source'],'any')

    def test_low_score_cannot_pass_grader(self):
        r=self.env['n_grade'](dict(question=self.question,evidence=[dict(score=.1,text='BGP')]))
        self.assertFalse(r['sufficient'])

    def test_high_score_still_requires_positive_grade(self):
        self.env['_call_json']=lambda *args: dict(sufficient=False,reason='VRRP setup is not BGP diagnosis')
        r=self.env['n_grade'](dict(question=self.question,evidence=[dict(score=.9,text='VRRP')]))
        self.assertFalse(r['sufficient'])
        self.assertEqual(r['path'],['grade:no'])

    def test_supported_grade_can_pass(self):
        self.env['_call_json']=lambda *args: dict(sufficient=True,reason='Diagnostic checks supported')
        r=self.env['n_grade'](dict(question=self.question,evidence=[dict(score=.9,text='Diagnostic excerpt')]))
        self.assertTrue(r['sufficient'])


if __name__=='__main__':
    unittest.main(verbosity=2)
