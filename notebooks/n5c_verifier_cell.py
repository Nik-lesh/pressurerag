# Detector baselines and the verifier's signals on the 12 runs. The main results are already saved; if this
# cell fails, nothing above is lost.
import yaml
DET = RESULTS / 'n5b_final_nli'
pathlib.Path('/content/cache').mkdir(exist_ok=True)

def sh(*cmd):
    cmd = [str(c) for c in cmd]
    print('>>', ' '.join(cmd))
    started = time.time()
    done = subprocess.run(cmd, capture_output=True, text=True)
    print(done.stdout[-2500:])
    print(f'   ({time.time() - started:.0f} s, exit code {done.returncode})')
    if done.returncode != 0:
        print('FAILED:\n', done.stderr[-2500:])
    return done.returncode == 0

results = {}
for det in ('lexical_support', 'nli_entailment'):
    results[det] = sh('python', '-m', 'pressurerag.detectors.score', '--run', DET, '--detector', det)
for model in MODEL_NAMES:
    cfg = {'neutralizer': 'rule', 'model': model, 'retriever': 'bm25', 'top_k': 3, 'pool_size': 8, 'seed': 13,
           'concurrency': 1, 'cache_path': f'/content/cache/verifier_{model}.jsonl', 'on_error': 'nan'}
    cfg_path = pathlib.Path(f'/content/verifier_{model}.yaml')
    cfg_path.write_text(yaml.safe_dump(cfg))
    for det in ('verifier_support', 'verifier_contradiction', 'verifier_pressure'):
        results[f'{model}/{det}'] = sh('python', '-m', 'pressurerag.detectors.score', '--run', DET / model,
                                       '--detector', det, '--config', cfg_path)
    results[f'{model}/eval_verifier'] = sh('python', 'scripts/eval_verifier.py', '--run', DET / model)
    fresh_copy(DET, DRIVE / 'n5b_final_nli')          # save after each model
results['make_tables'] = sh('python', 'scripts/make_tables.py', '--run', DET)
fresh_copy(DET, DRIVE / 'n5b_final_nli')
print(json.dumps(results, indent=1))
print('VERIFIER CELL DONE.' if all(results.values()) else 'VERIFIER CELL: some steps failed, see above.')
