"""Pre-commit the design before opening validation for Guard.
No classifier for the final evaluation or test examples is used here.
"""
from pathlib import Path
import json,time
from next_ear import digest,write
from next_model import SEEDS
from next_lock import read,verify

OUT=Path('results/guard')
PRIOR=Path('results/next')
TRIALS=(0,36,84,144)
SETTINGS={
 'language':'yue single syllable',
 'parent':'locked projected WORLD waveform policies (wave)',
 'seeds':list(SEEDS), 'seed_for_training_diagnostic':2795,
 'goal':'protect nucleus, reduce duration error, improve onset recognition, retain coda and joint recognition',
 'duration':'train split only, regularized pseudo-Huber calibration on baseline total lengths using onset, nucleus, coda, tone, rime and stop-by-tone features. Compare direct total, fitted total and equal mixture. Pick lowest validation timing MAE with stable tie order, independent of final recognizer.',
 'duration_candidates':[1.,.5,0.],
 'duration_caps':'central vowel correction only, within ±12 percent / six frames; onset adjustment within ±12 percent. First and last base timings preserved otherwise.',
 'active_initials':'sample classes with train-only Ear errors most often; restrict activation to initials with at least 1 percent errors in frozen seed 2795 training diagnostic. Use same rule across seeds.',
 'spectral':'edit initial 32 of 96 aligned cells only, protect vowel centre and tail. Bounded edits, train-only prototype contrasts. No individual test-syllable edits.',
 'candidate_steps':list(TRIALS),'batch':20,'group':4,
 'reward':'Frozen Ear on WORLD PCM16. Hard errors, recognition losses, deviation from frozen wave and true training lengths. No final recognizer.',
 'eligibility':{'duration_improvement_ms':0.15,'max_nucleus_error_increase':0,
                'max_tone_error_increase':0,'max_coda_error_increase':3,
                'max_joint_loss':2,'max_onset_error_increase':0,
                'max_normalized_mean_spectral_change':.030},
 'criterion':'minimum 1.0 onset cost + 1.2 nucleus + 0.85 coda + 0.5 tone + 0.004 duration MAE(ms) + 0.30 mean spectral change. Cost per head = mean(log(1 + CE(logit/1.40))) + 0.075 error rate.',
 'fallback':'Always include unchanged wave. A candidate must improve this validation criterion and pass every guard. Best validated seed exported. Original weights are never overwritten.',
 'metrics':'Independent judge joint count, onset/nucleus/coda/tone, stop codas, summed per-head NLL, mean total duration absolute error. Five paired seeds on reused holdout. Cluster bootstrap 10000 draws, 89 onset+rime groups.',
 'decision':'A guarded candidate can be recommended only if the five-seed mean test joint and onset improve, duration MAE drops, mean nucleus and tone do not decline, and mean coda drops by at most one item. Otherwise keep wave as recommended baseline. No changes or follow-up selection from test results.',
 'prior_access':'The same holdout was previously reported. Not a new blind test. No test-based hyperparameter or syllable-specific optimization.'
}

def protocol():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Protocol exists')
    parent=read(PRIOR/'selection.json')
    verify(parent)
    assert parent['seeds']==list(SEEDS)
    diag=read(OUT/'diagnostic.json')
    assert sum(row[1]for row in diag['0'])==4290
    assert not (OUT/'selection.json').exists()
    payload=dict(SETTINGS,recorded=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                 parent_sha256=digest(PRIOR/'selection.json'),ear_sha256=digest(PRIOR/'ear.safetensors'),
                 diagnostic_sha256=digest(OUT/'diagnostic.json'))
    write(OUT/'protocol.json',payload)
    print('Protocol recorded',digest(OUT/'protocol.json'))

def check():
    locked=read(OUT/'protocol.json')
    assert all(locked[k]==v for k,v in SETTINGS.items())
    for file,key in [(PRIOR/'selection.json','parent_sha256'),(PRIOR/'ear.safetensors','ear_sha256'),
                     (OUT/'diagnostic.json','diagnostic_sha256')]:
        assert locked[key]==digest(file)
    verify(read(PRIOR/'selection.json'))
    return locked

if __name__=='__main__':protocol()
