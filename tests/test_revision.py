import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from residual_processing_variables import ProcessingVariableAnalyzer, ProjectionText
from residual_processing_variables.lexicons import TERM_ALIASES
from residual_processing_variables.matching import lexicon_counts, contains_term
from residual_processing_variables.text import tokenize, content_tokens, normalize_text, sentences, resolve_backend

@pytest.mark.parametrize('text, expected', [
    ('できない', ['できない']), ('しかし', ['しかし']), ('たとえば', ['たとえば']),
    ('システムおよびアルゴリズム', ['システム','アルゴリズム']),
    ('少数派の視点', ['少数派','視点']), ('害を排除する',['害','排除']),
    ('実行はできない',['実行','できない']),
])
def test_japanese_fallback(text, expected):
    assert content_tokens(text, backend='fallback') == expected


@pytest.mark.parametrize('term, text', [
    ('norm','normal normative enormous enormously'),('graph','paragraph'),('metric','asymmetric'),
    ('order','border disorder'),('but','attribute distribute attributed contributes'),
    ('harm','pharmaceuticals'),('never','whenever'),('rule','ruler'),('model','modeling model_based'),
])
def test_no_partial_matches(term, text):
    assert not lexicon_counts(text,[term],aliases=TERM_ALIASES)

@pytest.mark.parametrize('term, text, count', [('norm','norm norms NORM',3),('model','model models',2),('graph','graphs graph',2),('害','害を排除する',1),('できない','実行はできない',1),('しかし','しかし、',1)])
def test_exact_matches(term,text,count):
    assert lexicon_counts(text,[term],aliases=TERM_ALIASES,backend='fallback')[term] == count

def test_alias_phrase():
    assert lexicon_counts('Open-weight AI, open weights. open. weights', ['open weights'], aliases={'open weights':['open-weight AI']}) == {'open weights':2}
    assert contains_term('オープンウェイトAI','オープンウェイトAI',backend='fallback')

def test_stopwords_and_markers():
    assert content_tokens('and the that but only never not cannot harm') == ['but','only','never','not','cannot','harm']
    assert 'and' in tokenize('and')
    assert content_tokens('こと ため 害',backend='fallback') == ['害']

def test_normalization():
    assert normalize_text(' ＡＩ\n  ｼｽﾃﾑ  x² ') == 'AI システム x²'
    assert sentences('一。二！三？') == ['一。','二！','三？']

def test_omission_content():
    a=ProcessingVariableAnalyzer()
    r=a.analyze([ProjectionText('a','harm'),ProjectionText('b','harm')],source_text='the harm and')
    assert r.scores['R_residual_omission'].value == 0
    assert r.metadata['source_omission_evaluated'] is True
    r=a.analyze([ProjectionText('a','harm'),ProjectionText('b','harm')],source_text='the and')
    assert not r.metadata['source_omission_evaluated']

def test_reference_independent():
    a=ProcessingVariableAnalyzer()
    items=[ProjectionText('a','safety model'),ProjectionText('b','safety models')]
    legacy=a.analyze(items,source_text='safety model')
    r=a.analyze(items,source_text='safety model',expected_terms=['safety','open weights'],reference_id='test-v1')
    assert r.scores==legacy.scores and r.processing_priority==legacy.processing_priority
    ref=r.metadata['reference_omission']
    assert ref['score']==.5 and ref['absent_in_both']==['open weights'] and ref['reference_id']=='test-v1'
    assert legacy.metadata['reference_omission']['score'] is None
    assert a.analyze(items,expected_terms=['safety']).metadata['reference_omission']['score']==0
    assert a.analyze(items,expected_terms=['safety']).metadata['reference_omission']['absent_in_source'] is None

def test_sections_and_whitespace():
    a=ProcessingVariableAnalyzer()
    r=a.analyze_sections({'a':'AI model','b':'AI model'})
    assert r.metadata['analysis_mode']=='section' and r.scores['D_difference_intensity'].value==0
    r2=a.analyze_sections({'a':'ＡＩ\n model','b':'ai    model'})
    assert r.scores==r2.scores

def test_k_and_t_do_not_share_stopwords():
    r=ProcessingVariableAnalyzer().analyze_sections({'a':'the and apple','b':'the and banana'})
    assert r.scores['K_cross_domain_connectivity'].value==0
    assert not any('stable feature:' in e for e in r.scores['T_persistence'].evidence)

def test_duplicates():
    with pytest.raises(ValueError,match='unique'):
        ProcessingVariableAnalyzer().analyze([ProjectionText('a','x'),ProjectionText('a','y')])

def test_deterministic():
    a=ProcessingVariableAnalyzer()
    items=[ProjectionText('a','model system must rule'),ProjectionText('b','model system must rule')]
    assert a.analyze(items).to_dict()==a.analyze(items).to_dict()

def test_cli(tmp_path):
    p=tmp_path/'input.json'; p.write_text(json.dumps({'sections':{'a':'safety','b':'safety'},'expected_terms':['open weights']}))
    proc=subprocess.run([sys.executable,'-m','residual_processing_variables.cli',str(p),'--japanese-backend','fallback'],capture_output=True,text=True,check=True)
    assert json.loads(proc.stdout)['metadata']['reference_omission']['score']==1

@pytest.mark.skipif(resolve_backend('auto')!='sudachi',reason='optional Sudachi dictionary unavailable')
def test_sudachi():
    for term in ['できない','しかし','たとえば','害']:
        assert term in tokenize(term,backend='sudachi')
    assert content_tokens('システムおよびアルゴリズム',backend='sudachi')==['システム','アルゴリズム']
