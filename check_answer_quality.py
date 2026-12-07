"""Offline regression checks. No Azure, Qdrant, or LangGraph imports/calls."""
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace
from answer_quality import finalize_answer, IDK


def hit(file='bgp.md', source='sonic', score=0.8):
    return dict(file=file, source=source, product=source, url='https://example.test/'+file,
                score=score, text='Approved evidence')


class AnswerQualityTests(unittest.TestCase):
    def test_duplicate_document_citations_are_remapped(self):
        r = finalize_answer(dict(answerable=True, answer='One [1]. Two [3]. Other [5].'),
                            [hit(), hit('unused'), hit(), hit('unused2'), hit('other')])
        self.assertEqual(r['answer'], 'One [1]. Two [1]. Other [2].')
        self.assertEqual([s['n'] for s in r['sources']], [1, 2])

    def test_sparse_citations_are_contiguous(self):
        r = finalize_answer(dict(answerable=True, answer='Check [5] then [2].'),
                            [hit(str(i)) for i in range(5)])
        self.assertEqual(r['answer'], 'Check [1] then [2].')
        self.assertEqual([s['file'] for s in r['sources']], ['4', '1'])

    def test_uncited_sources_are_not_shown(self):
        r = finalize_answer(dict(answerable=True, answer='Check [2].'), [hit('a'), hit('b')])
        self.assertEqual(len(r['sources']), 1)
        self.assertEqual(r['sources'][0]['file'], 'b')

    def test_distinct_documents_remain_distinct(self):
        r = finalize_answer(dict(answerable=True, answer='One [1], two [2].'), [hit(), hit('other')])
        self.assertEqual(len(r['sources']), 2)

    def test_invalid_citation_refuses(self):
        for citation in ('[0]', '[2]', '[99]'):
            with self.subTest(citation=citation):
                self.assertRefused(dict(answerable=True, answer='Check '+citation), [hit()])

    def test_missing_citations_refuses(self):
        self.assertRefused(dict(answerable=True, answer='Uncited advice'), [hit()])

    def test_false_answerability_refuses(self):
        self.assertRefused(dict(answerable=False, answer='Related features only [1].'), [hit()])

    def test_truthy_non_boolean_refuses(self):
        for value in ('true', 'false', 1, None):
            self.assertRefused(dict(answerable=value, answer='Check [1].'), [hit()])

    def test_malformed_structure_refuses(self):
        for value in (None, [], {}, 'bad', dict(answerable=True, answer=1)):
            self.assertRefused(value, [hit()])

    def test_empty_answer_refuses(self):
        self.assertRefused(dict(answerable=True, answer='  '), [hit()])

    def test_contradictory_idk_refuses(self):
        self.assertRefused(dict(answerable=True, answer=IDK+' [1]'), [hit()])

    def test_empty_evidence_refuses(self):
        self.assertRefused(dict(answerable=True, answer='Check [1]'), [])

    def assertRefused(self, data, evidence):
        self.assertEqual(finalize_answer(data, evidence),
                         dict(decision='refused_no_evidence', answer=IDK, sources=[]))

    def load_nodes(self, data, review=None):
        # Execute actual patched answer functions, without importing their dependencies.
        source = Path(__file__).with_name('agentic_rag.py')
        if not source.exists():
            source = Path(__file__).with_name('agentic_rag.updated.py')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('n_answer','plain_rag','_checked_answer')]
        for node in nodes:
            node.decorator_list = []
        env = dict(State=dict, Any=object, finalize_answer=finalize_answer, IDK=IDK,
                   ANSWER_PROMPT=SimpleNamespace(format=lambda **kwargs: ''),
                   _context=lambda ev: '', _call_json=lambda prompt, *args: (dict(approved=True) if review is None else review) if prompt.startswith('You independently review') else data,
                   REVIEW_PROMPT=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REVIEW_PROMPT' for t in n.targets)),
                   _add=lambda state, step: state.get('path', [])+[step],
                   _STATS=dict(llm=0, search=0), MIN_SCORE=.4, MAX_CONTEXT=5,
                   time=__import__('time'), uuid=__import__('uuid'),
                   rag_demo=SimpleNamespace(UNSAFE_QUESTION=__import__('re').compile('password')),
                   REFUSAL='Policy refusal', search_knowledge=lambda *args: [hit()])
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), env)
        return env

    def test_agentic_uses_validation(self):
        env = self.load_nodes(dict(answerable=False, answer='No diagnostic procedure [1].'))
        r = env['n_answer'](dict(question='What next?', evidence=[hit()]))
        self.assertEqual(r['decision'], 'refused_no_evidence')
        self.assertEqual(r['path'], ['answer:idk'])

    def test_plain_uses_validation(self):
        env = self.load_nodes(dict(answerable=False, answer='Related topics only [1].'))
        self.assertEqual(env['plain_rag']('What next?')['decision'], 'refused_no_evidence')

    def test_agentic_answer_citations_match_sources(self):
        env = self.load_nodes(dict(answerable=True, answer='Check [2] and [3].'))
        r = env['n_answer'](dict(question='What next?', evidence=[hit('unused'),hit(),hit()]))
        self.assertEqual(r['answer'], 'Check [1] and [1].')
        self.assertEqual(len(r['sources']), 1)

    def test_plain_policy_refusal_preserved(self):
        env = self.load_nodes({})
        self.assertEqual(env['plain_rag']('password')['decision'], 'refused_policy')

    def test_collapsed_excerpt_citations_do_not_repeat(self):
        r = finalize_answer(dict(answerable=True, answer='Check [1][2][1].'), [hit(), hit()])
        self.assertEqual(r['answer'], 'Check [1].')

    def test_adjacent_distinct_citations_preserved(self):
        r = finalize_answer(dict(answerable=True, answer='Check [1] [2][1].'), [hit(), hit('other')])
        self.assertEqual(r['answer'], 'Check [1][2].')

    def test_unsolicited_bgp_shutdown_rejected(self):
        for command in ('config bgp shutdown all', 'config bgp shutdown neighbor <IP>',
                        'clear ip bgp *', 'restart BGP', 'reset all sessions'):
            with self.subTest(command=command):
                r = finalize_answer(dict(answerable=True, answer=command+' [1].'),
                                    [hit()], 'My BGP neighbor is stuck in Active. What next?')
                self.assertEqual(r['decision'], 'refused_no_evidence')

    def test_explicit_shutdown_request_goes_to_reviewer(self):
        r = finalize_answer(dict(answerable=True, answer='config bgp shutdown neighbor <IP> [1].'),
                            [hit()], 'How do I shut down one neighbor?')
        self.assertEqual(r['decision'], 'answered')

    def test_observation_commands_remain_eligible(self):
        r = finalize_answer(dict(answerable=True, answer='Use show ip bgp summary [1].'),
                            [hit()], 'What should I check next?')
        self.assertEqual(r['decision'], 'answered')

    def test_reviewer_rejects_topical_but_irrelevant_draft(self):
        env = self.load_nodes(dict(answerable=True, answer='Feature test coverage [1].'),
                              dict(approved=False, reason='Does not address Active-state diagnosis'))
        self.assertEqual(env['_checked_answer']('BGP stuck Active', [hit()])['decision'], 'refused_no_evidence')

    def test_reviewer_malformed_or_nonboolean_fails_closed(self):
        for review in ({}, [], dict(approved='true'), dict(approved=1)):
            env = self.load_nodes(dict(answerable=True, answer='Check [1].'), review)
            self.assertEqual(env['_checked_answer']('Help', [hit()])['decision'], 'refused_no_evidence')

    def test_plain_reviewer_rejection(self):
        env = self.load_nodes(dict(answerable=True, answer='Related feature [1].'), dict(approved=False))
        self.assertEqual(env['plain_rag']('Help')['decision'], 'refused_no_evidence')

    def test_followup_objective_is_passed_to_both_calls(self):
        env = self.load_nodes({})
        prompts = []
        def fake(prompt, *args):
            prompts.append(prompt)
            return dict(answerable=True, answer='Check [1].') if len(prompts) == 1 else dict(approved=True)
        env['_call_json'] = fake
        env['ANSWER_PROMPT'] = SimpleNamespace(format=lambda **kwargs: kwargs['question'])
        question = 'Original user request:\nBGP stuck Active\nCurrent user request:\nWhat next?'
        self.assertEqual(env['_checked_answer'](question, [hit()])['decision'], 'answered')
        self.assertIn(question, prompts[0])
        self.assertIn(question, prompts[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
