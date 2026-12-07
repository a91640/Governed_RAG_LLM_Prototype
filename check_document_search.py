"""Offline checks using synthetic Qdrant payloads. No model or database calls."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from document_search import document_scope, rank_document_hits, is_contents_chunk

TOC='# Table of Contents\n* [6.1 Basic](#61-basic)\n* [6.3 Drops](#63-drops)\n* [6.4 Optics](#64-optics)'


def point(text,score=.7,file=r'doc\user-manual\SONiC-User-Manual.md',role='network_operator',classification='public',status='active',source='sonic-operations',nested=False):
    metadata=dict(classification=classification,status=status,allowed_roles=[role])
    payload=dict(text=text,source_id=source,metadata=metadata)
    if nested:
        metadata['file']=file
    else:
        payload['relative_path']=file
    return NS(score=score,payload=payload)


def hit(text,score=.7):
    return dict(text=text,score=score,file='SONiC-User-Manual.md',source='sonic-operations')


def condition_matches(condition,payload):
    if hasattr(condition,'must') or hasattr(condition,'should'):
        must=getattr(condition,'must',None) or []
        should=getattr(condition,'should',None) or []
        return all(condition_matches(c,payload) for c in must) and (not should or any(condition_matches(c,payload) for c in should))
    value=payload
    for part in condition.key.split('.'):
        value=value.get(part) if isinstance(value,dict) else None
    if hasattr(condition.match,'any'):
        return value in condition.match.any
    target=condition.match.value
    return target in value if isinstance(value,list) else value==target


class DocumentSearchTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('agentic_rag.py')
        if path.exists():
            tree=ast.parse(path.read_text(encoding='utf-8-sig'))
            nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('search_knowledge','n_retrieve')]
        else:
            import json
            replacement=json.loads(Path(__file__).with_name('retrieval_functions.json').read_text())
            nodes=[ast.parse(s).body[0] for s in replacement.values()]
        self.points=[]
        self.queries=[]
        self.vectors=[]
        def query_points(**kw):
            self.queries.append(kw)
            eligible=[p for p in self.points if condition_matches(kw['query_filter'],p.payload)]
            return NS(points=sorted(eligible,key=lambda p:p.score,reverse=True)[:kw['limit']])
        def embed(text):
            self.vectors.append(text)
            return [0.1,0.2]
        self.store=NS(client=NS(query_points=query_points),embeddings=NS(embed_query=embed))
        def normalize(p):
            return dict(text=p.payload['text'],score=p.score,
                        file=p.payload.get('relative_path') or p.payload['metadata'].get('file',''),
                        source=p.payload['source_id'])
        factory=lambda **kw:NS(**kw)
        self.env=dict(TOP_K_PER_QUERY=4,RELATIVE_MARGIN=.15,MAX_CONTEXT=5,State=dict,
                      rag_demo=NS(COLLECTION='test-public-collection'),
                      _STATS=dict(search=0),SOURCE_MAP=dict(sonic=['sonic-operations'],ietf=['rfc-netconf']),
                      models=NS(FieldCondition=factory,MatchValue=factory,MatchAny=factory,Filter=factory),
                      _vector_store=lambda:self.store,_normalise_point=normalize,
                      _add=lambda state,step:state.get('path',[])+[step],
                      _evidence_id=lambda h:(h['file'],h['text']))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),self.env)
        self.question='According to section 6.3 of the SONiC User Manual, which counters help investigate packet drops?'

    def search(self,source='sonic',role='network_operator',query=None):
        return self.env['search_knowledge'](query or self.question,source,role)

    def test_title_and_filename_resolve(self):
        self.assertIsNotNone(document_scope(self.question))
        self.assertIsNotNone(document_scope('Read SONiC-User-Manual.md'))

    def test_general_bgp_question_has_no_document_scope(self):
        self.assertIsNone(document_scope('SONiC BGP neighbor stuck in Active'))

    def test_unrelated_title_not_resolved_as_sonic_manual(self):
        self.assertIsNone(document_scope('According to another user manual'))

    def test_unrelated_high_score_document_excluded(self):
        self.points=[point('unrelated',.99,file='doc/drop_counters/HLD.md'),point('## 6.3 Drops\nRX_DRP',.6)]
        self.assertEqual([h['text'] for h in self.search()],['## 6.3 Drops\nRX_DRP'])

    def test_forward_slash_path_supported(self):
        self.points=[point('## 6.3 Drops',file='doc/user-manual/SONiC-User-Manual.md')]
        self.assertEqual(len(self.search()),1)

    def test_nested_file_layout_supported(self):
        self.points=[point('## 6.3 Drops',nested=True)]
        self.assertEqual(len(self.search()),1)

    def test_role_filter_cannot_be_bypassed_by_document_title(self):
        self.points=[point('## 6.3 secret',role='network_engineer'),point('## 6.3 public')]
        self.assertEqual([h['text'] for h in self.search()],['## 6.3 public'])

    def test_nonpublic_and_inactive_excluded(self):
        self.points=[point('## 6.3 private',classification='private'),point('## 6.3 old',status='inactive')]
        self.assertEqual(self.search(),[])

    def test_explicit_conflicting_source_remains_binding(self):
        self.points=[point('## 6.3 Drops')]
        self.assertEqual(self.search(source='ietf'),[])

    def test_missing_document_does_not_fall_back_to_other_files(self):
        self.points=[point('related counters',file='other.md')]
        self.assertEqual(self.search(),[])

    def test_toc_excluded_and_section_body_prioritized(self):
        self.points=[point(TOC,.95),point('## 6.4 Optical signal',.8),point('## 6.3 Investigating Packet Drops\nRX_DRP counters',.45)]
        hits=self.search()
        self.assertIn('## 6.3',hits[0]['text'])
        self.assertFalse(any(is_contents_chunk(h['text']) for h in hits))
        self.assertEqual(hits[0]['score'],.45)

    def test_retrieve_uses_original_document_request_if_planner_drops_title(self):
        self.points=[point('other',.99,file='other.md'),point('## 6.3 Drops',.5)]
        r=self.env['n_retrieve'](dict(question=self.question,role='network_operator',subqueries=[dict(query='packet counters',source='sonic')]))
        self.assertEqual(len(r['evidence']),1)
        self.assertIn('retrieve:document-scope(SONiC-User-Manual.md)',r['path'])

    def test_section_hit_not_discarded_by_relative_cosine_floor(self):
        self.points=[point('## 6.4 Other',.9),point('## 6.3 Drops',.5)]
        r=self.env['n_retrieve'](dict(question=self.question,role='network_operator',subqueries=[dict(query=self.question,source='sonic')]))
        self.assertTrue(any('## 6.3' in h['text'] for h in r['evidence']))

    def test_non_document_request_keeps_dense_search(self):
        self.points=[point('high',.8,file='other.md'),point('low',.4)]
        hits=self.search(query='Which counters investigate drops?')
        self.assertEqual(hits[0]['text'],'high')
        self.assertEqual(self.queries[0]['limit'],4)

    def test_scoped_search_fetches_candidates_and_keeps_same_embedding_query(self):
        self.search()
        self.assertEqual(self.queries[0]['limit'],32)
        self.assertEqual(self.vectors,[self.question])
        self.assertEqual(self.env['_STATS']['search'],1)

    def test_multiple_sections_last_reference_wins(self):
        hits=rank_document_hits([hit('## 6.1 Basic',.9),hit('## 6.3 Drops',.5)],'section 6.1 then section 6.3',4)
        self.assertIn('6.3',hits[0]['text'])

    def test_empty_role_fails_before_embedding(self):
        self.assertEqual(self.search(role=''),[])
        self.assertEqual(self.vectors,[])


if __name__=='__main__':
    unittest.main(verbosity=2)
