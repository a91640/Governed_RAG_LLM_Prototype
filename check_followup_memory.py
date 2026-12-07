"""Offline Session regression tests; run in your project: python check_followup_memory.py.

Loads the real Session code using AST so Azure, Qdrant and LangGraph are not
required. The graph boundary is stubbed: these tests do not validate live answers.
"""
import ast
from pathlib import Path
import re
import threading
import unittest
from typing import Any
from unittest.mock import Mock

ROOT = Path.cwd()


def load_session():
    tree = ast.parse((ROOT / 'agentic_rag.py').read_text(encoding='utf-8-sig'))
    wanted = {'MAX_MEMORY_DETAILS', 'MAX_MEMORY_FOLLOWUPS', '_FOLLOWUP',
              '_SENS', '_OWN', '_BLOCK', 'MAX_CLARIFY_ROUNDS'}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {'Session', 'policy_blocked'}:
            nodes.append(node)
    run = Mock(return_value={'decision': 'answered'})
    namespace = {'re': re, 'threading': threading, 'Any': Any, 'run_agent': run}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'agentic_rag.py', 'exec'), namespace)
    return namespace, run


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.ns, self.run = load_session()
        self.session = self.ns['Session']()

    def issue_with_details(self):
        self.run.return_value = {'decision': 'needs_clarification'}
        self.session.say('My BGP session is down. Please help.')
        self.run.return_value = {'decision': 'answered'}
        self.session.say('SONiC switch, neighbor stuck in Active. Nothing tried yet.')

    def test_followup_retains_issue_and_details(self):
        self.issue_with_details()
        result = self.session.say('What should I check next?')
        query = self.run.call_args.args[0]
        for token in ['BGP', 'SONiC', 'Active', 'What should I check next?']:
            self.assertIn(token, query)
        self.assertEqual(result['conversation']['original_question'], 'My BGP session is down. Please help.')
        self.assertEqual(result['conversation']['follow_up_questions'], ['What should I check next?'])

    def test_suggestion_and_explanation_are_followups(self):
        self.issue_with_details()
        for text in ['What is your suggestion?', 'Can you explain that?', 'Why?', 'How do I fix it?']:
            self.session.say(text)
            self.assertIn('SONiC', self.run.call_args.args[0])

    def test_fresh_graph_call_for_every_followup(self):
        self.issue_with_details()
        count = self.run.call_count
        self.session.say('What should I check next?')
        self.assertEqual(self.run.call_count, count + 1)

    def test_assistant_answer_is_not_context(self):
        self.run.return_value = {'decision': 'answered', 'answer': 'UNVERIFIED-ASSISTANT-TEXT'}
        self.session.say('Explain BGP on SONiC.')
        self.session.say('Can you explain that?')
        self.assertNotIn('UNVERIFIED-ASSISTANT-TEXT', self.run.call_args.args[0])

    def test_new_topic_clears_old_details(self):
        self.issue_with_details()
        result = self.session.say('What is NETCONF?')
        self.assertEqual(self.run.call_args.args[0], 'What is NETCONF?')
        self.assertEqual(result['conversation']['clarification_answers'], [])
        self.assertEqual(result['conversation']['follow_up_questions'], [])

    def test_no_context_does_not_invent_topic(self):
        self.session.say('What should I check next?')
        self.assertEqual(self.run.call_args.args[0], 'What should I check next?')

    def test_new_session_has_no_previous_context(self):
        self.issue_with_details()
        fresh = self.ns['Session']()
        fresh.say('What should I check next?')
        self.assertNotIn('SONiC', self.run.call_args.args[0])

    def test_followup_clarification_retains_original(self):
        self.issue_with_details()
        self.run.return_value = {'decision': 'needs_clarification'}
        self.session.say('What should I check next?')
        self.run.return_value = {'decision': 'answered'}
        self.session.say('The neighbor is not reachable.')
        query = self.run.call_args.args[0]
        self.assertIn('SONiC', query)
        self.assertIn('not reachable', query)
        self.assertEqual(self.run.call_args.kwargs['clarify_round'], 1)

    def test_failed_clarification_can_retry_without_duplicate(self):
        self.run.return_value = {'decision': 'needs_clarification'}
        self.session.say('My BGP session is down.')
        self.run.side_effect = RuntimeError('dependency unavailable')
        with self.assertRaises(RuntimeError):
            self.session.say('SONiC, Active.')
        self.assertEqual(self.session.details, [])
        self.assertEqual(self.session.rounds, 0)
        self.run.side_effect = None
        self.run.return_value = {'decision': 'answered'}
        self.session.say('SONiC, Active.')
        self.assertEqual(self.session.details, ['SONiC, Active.'])

    def test_failed_followup_does_not_commit(self):
        self.issue_with_details()
        self.run.side_effect = RuntimeError('dependency unavailable')
        with self.assertRaises(RuntimeError):
            self.session.say('What should I check next?')
        self.assertEqual(self.session.followups, [])

    def test_policy_request_not_remembered(self):
        self.issue_with_details()
        before = self.session._conversation()
        self.run.return_value = {'decision': 'refused_policy'}
        self.session.say('What is the admin password of our production router?')
        self.assertEqual(self.session._conversation(), before)
        self.assertNotIn('SONiC', self.run.call_args.args[0])

    def test_context_is_bounded(self):
        self.issue_with_details()
        for _ in range(10):
            self.session.say('What should I check next?')
        self.assertEqual(len(self.session.followups), self.ns['MAX_MEMORY_FOLLOWUPS'])
        self.run.return_value = {'decision': 'needs_clarification'}
        for n in range(10):
            self.session.say(f'Detail {n}')
        self.assertLessEqual(len(self.session.details), self.ns['MAX_MEMORY_DETAILS'])

    def test_blank_or_oversized_input_rejected(self):
        for text in ['', '  ', 'x' * 2001]:
            with self.assertRaises(ValueError):
                self.session.say(text)
        self.run.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
