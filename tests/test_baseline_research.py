"""Experimental contracts: temporal isolation and stable symmetric features."""
import numpy as np
import pandas as pd
import pytest

from cs2_predictor.symmetric import RAW_COLUMNS, swap_frame
from scripts.baseline_research_models import ResearchFeatures, temporal_split, apply_policy, FitBudget


def small_frame():
    frame=pd.DataFrame({c:[0.,0.,0.,0.] for c in RAW_COLUMNS})
    frame['elo_diff']=[-50.,10.,80.,0.]
    frame['best_of']=[3.,1.,5.,np.nan]
    frame['history_count']=[0.,5.,20.,50.]
    for p in ('wr5','wr10','wr20','h2h'):
        frame[p+'_a']=[.2,.5,.6,np.nan]
        frame[p+'_b']=[.7,.6,.5,np.nan]
    frame['rest_a']=[1.,10.,.1,np.nan]
    frame['rest_b']=[2.,2.,.2,np.nan]
    return frame


@pytest.mark.fast
@pytest.mark.parametrize('variant',['base','minimal','shared_bo','reliability','context'])
def test_research_features_are_odd_and_context_is_even_without_refitting(variant):
    train=small_frame()
    features=ResearchFeatures(variant).fit(train)
    original=features.transform(train)
    reverse=features.transform(swap_frame(train,legacy_elo_sentinel=False))
    odd=[not c.startswith('context_') for c in original.columns]
    np.testing.assert_allclose(original.loc[:,odd],-reverse.loc[:,odd],atol=1e-12)
    np.testing.assert_allclose(original.loc[:,np.logical_not(odd)],reverse.loc[:,np.logical_not(odd)],atol=1e-12)
    assert np.isfinite(original).all().all()
    saved=features.scales_.copy()
    changed=train.copy()
    changed['elo_diff']*=1000
    features.transform(changed)
    np.testing.assert_array_equal(features.scales_,saved)
    pd.testing.assert_frame_equal(original,features.transform(train[train.columns[::-1]]))


@pytest.mark.fast
def test_shared_bo_uses_shared_scale_instead_of_exploding_rare_support():
    frame=small_frame()
    features=ResearchFeatures('shared_bo').fit(frame)
    base=features.transform(frame.assign(best_of=3))
    bo5=features.transform(frame.assign(best_of=5))
    np.testing.assert_allclose(bo5['elo_diff__bo'],.25*base['elo_diff'])
    probe=frame.assign(elo_diff=np.nan,rest_a=np.nan,rest_b=np.nan)
    assert np.isfinite(features.transform(probe)).all().all()
    with pytest.raises(ValueError,match='Infinite'):
        features.transform(frame.assign(elo_diff=np.inf))
    with pytest.raises(ValueError,match='best_of'):
        features.transform(frame.assign(best_of=2))


@pytest.mark.fast
def test_research_split_purges_straddling_labels_and_excludes_future():
    frame=pd.DataFrame(dict(id=[1,2,3,4],start=['2026-01-01T00:00Z','2026-01-09T00:00Z','2026-01-10T00:00Z','2026-01-20T00:00Z'],
                            end=['2026-01-01T01:00Z','2026-01-10T01:00Z','2026-01-10T02:00Z','2026-01-20T02:00Z']))
    train,val=temporal_split(frame,'2026-01-10T00:00Z','2026-01-20T00:00Z')
    assert train.id.tolist()==[1]
    assert val.id.tolist()==[3]


@pytest.mark.fast
def test_history_policies_preserve_cold_contract_and_swap():
    from cs2_predictor.features import baseline
    frame=small_frame()
    for policy in ('raw','historical','smooth'):
        p=apply_policy(np.array([.8,.4,.6,.5]),frame,policy)
        inverse=apply_policy(np.array([.2,.6,.4,.5]),swap_frame(frame,legacy_elo_sentinel=False),policy)
        np.testing.assert_allclose(p+inverse,1,atol=1e-12)
        if policy!='raw':
            assert p[0]==pytest.approx(baseline(frame)[0])


@pytest.mark.fast
def test_research_budget_prevents_repeated_or_extra_fits(tmp_path):
    budget=FitBudget(tmp_path/'ledger',1)
    budget.claim('a')
    with pytest.raises(FileExistsError):
        budget.claim('a')
    with pytest.raises(ValueError,match='budget'):
        budget.claim('b')


@pytest.mark.fast
def test_fixed_ensemble_uses_named_members_and_preserves_swap():
    from scripts.analyze_baseline_research import fixed_average
    columns=pd.MultiIndex.from_tuples([('r','a/raw'),('r','b/raw')])
    frame=pd.DataFrame([[.2,.6],[.7,.5]],columns=columns,index=[5,2])
    np.testing.assert_allclose(fixed_average(frame,['r'],['a','b'],'raw'),[.4,.6])
    np.testing.assert_allclose(fixed_average(frame[frame.columns[::-1]],['r'],['a','b'],'raw'),[.4,.6])
    np.testing.assert_allclose(fixed_average(1-frame,['r'],['a','b'],'raw'),[.6,.4])
    with pytest.raises(ValueError,match='Missing'):
        fixed_average(frame.mask(frame<.3),['r'],['a','b'],'raw')


@pytest.mark.fast
def test_team_network_encoder_is_sparse_signed_and_unknown_neutral():
    from scripts.team_strength_research import team_matrix
    frame=pd.DataFrame(dict(team_a=[1,2,99],team_b=[2,3,98]))
    x=team_matrix(frame,[1,2,3])
    np.testing.assert_array_equal(x.toarray(),[[1,-1,0],[0,1,-1],[0,0,0]])
    reverse=frame.rename(columns={'team_a':'team_b','team_b':'team_a'})
    np.testing.assert_array_equal(team_matrix(reverse,[1,2,3]).toarray(),-x.toarray())


@pytest.mark.integration
def test_team_strength_fit_is_serializable_symmetric_and_neutral_for_unknowns(tmp_path):
    import joblib
    from scripts.team_strength_models import TeamStrengthModel
    frame=pd.DataFrame(dict(team_a=[1,1,2,3],team_b=[2,3,3,1],y=[1,1,0,0],
                            start=['2026-01-01T00:00Z']*4,end=['2026-01-01T01:00Z']*4))
    model=TeamStrengthModel().fit(frame,'2026-02-01T00:00Z')
    p=model.predict(frame)
    q=model.predict(frame.rename(columns={'team_a':'team_b','team_b':'team_a'}))
    np.testing.assert_allclose(p+q,1,atol=1e-12)
    np.testing.assert_allclose(model.predict(frame.assign(team_a=-1,team_b=-2)),.5,atol=1e-12)
    path=tmp_path/'strength.joblib'
    joblib.dump(model,path)
    np.testing.assert_array_equal(joblib.load(path).predict(frame),p)
    assert type(model).__module__=='scripts.team_strength_models'


@pytest.mark.integration
def test_expanded_history_uses_lower_tiers_without_relabeling_or_reading_old_test(tmp_path,monkeypatch):
    import hashlib
    import sqlite3
    from types import SimpleNamespace
    import scripts.run_baseline_research as runner
    from cs2_predictor.features import build_features
    records=[dict(id=90,source_key='pandascore:90',start='2026-05-13T00:00:00+00:00',end='2026-05-13T01:00:00+00:00',
                  status='finished',winner=3,team_a=1,team_b=3,best_of=3,tier='D'),
             dict(id=100,source_key='pandascore:100',start='2026-06-01T00:00:00+00:00',end='2026-06-01T01:00:00+00:00',
                  status='finished',winner=1,team_a=1,team_b=2,best_of=3,tier='S'),
             dict(id=101,source_key='pandascore:101',start='2026-06-03T00:00:00+00:00',end='2026-06-03T01:00:00+00:00',
                  status='finished',winner=2,team_a=1,team_b=2,best_of=3,tier='S'),
             dict(id=999,source_key='pandascore:999',start='2026-10-15T00:00:00+00:00',end='2026-10-15T01:00:00+00:00',
                  status='finished',winner=2,team_a=1,team_b=2,best_of=3,tier='S')]
    frozen=tmp_path/'frozen.csv'
    build_features([SimpleNamespace(**r) for r in records if r['tier']=='S' and r['id']!=999]).to_csv(frozen,index=False)
    monkeypatch.setattr(runner,'FROZEN',frozen)
    path=tmp_path/'source.db'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE tournaments(id INTEGER,tier TEXT)')
        db.executemany('INSERT INTO tournaments VALUES (?,?)',[(1,'S'),(2,'D')])
        db.execute('CREATE TABLE matches(id INTEGER,source_key TEXT,start TEXT,end TEXT,status TEXT,winner INTEGER,team_a INTEGER,team_b INTEGER,best_of INTEGER,tournament_id INTEGER,demo INTEGER)')
        for row in records:
            db.execute('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       tuple(row[k] for k in ('id','source_key','start','end','status','winner','team_a','team_b','best_of'))+(1 if row['tier']=='S' else 2,0))
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    variants,source=runner.datasets(path,'2026-10-12T00:00Z')
    original=variants['frozen_SAB'][1]
    expanded=variants['all_tier_history_SAB_labels'][1]
    assert original.id.tolist()==expanded.id.tolist()==[100,101]
    assert original.y.tolist()==expanded.y.tolist()
    assert original.elo_diff.iloc[0]==0 and expanded.elo_diff.iloc[0]==-12
    assert 999 not in {r['id'] for r in source}
    assert set(variants['all_tier_history_all_tier_labels'][0].id)=={90,100,101}
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


@pytest.mark.integration
@pytest.mark.parametrize('spec',[
    dict(name='elo',family='elo'),
    dict(name='lr',family='logistic',C=.1,variant='base'),
    dict(name='lr_bo',family='logistic',C=.1,variant='shared_bo',decay=True),
    dict(name='cb',family='catboost',depth=2,iterations=5,variant='context'),
    dict(name='v3',family='v3')])
def test_synthetic_research_fit_swap_cold_schema_and_serialization(spec,tmp_path):
    import joblib
    from scripts.baseline_research_models import ResearchClassifier, fit_temperature, temperature
    frame=pd.concat([small_frame()]*16,ignore_index=True)
    frame['start']=pd.date_range('2026-01-01',periods=len(frame),freq='h',tz='UTC').astype(str)
    frame['end']=(pd.to_datetime(frame.start)+pd.Timedelta(minutes=30)).astype(str)
    y=(np.arange(len(frame))%3==0).astype(int)
    model=ResearchClassifier(spec).fit(frame,y,'2026-02-01T00:00Z')
    for bo in (1,3,5,np.nan):
        probe=frame.assign(best_of=bo)
        p=model.predict_proba(probe)[:,1]
        q=model.predict_proba(swap_frame(probe,legacy_elo_sentinel=False))[:,1]
        np.testing.assert_allclose(p+q,1,atol=1e-12)
    probe=frame.copy()
    probe[RAW_COLUMNS]=np.nan
    probe['history_count']=0
    np.testing.assert_allclose(model.predict_proba(probe)[:,1],.5,atol=1e-12)
    path=tmp_path/'model.joblib'
    joblib.dump(model,path)
    np.testing.assert_array_equal(model.predict_proba(frame),joblib.load(path).predict_proba(frame))
    np.testing.assert_array_equal(model.predict_proba(frame),model.predict_proba(frame[frame.columns[::-1]]))
    slope=fit_temperature(y,model.predict_proba(frame)[:,1])
    p=model.predict_proba(frame)[:,1]
    np.testing.assert_allclose(temperature(p,slope)+temperature(1-p,slope),1,atol=1e-12)
    assert 0<=slope<=4
    with pytest.raises(ValueError,match='cutoff'):
        ResearchClassifier(spec).fit(frame.assign(end='2026-02-02T00:00Z'),y,'2026-02-01T00:00Z')
