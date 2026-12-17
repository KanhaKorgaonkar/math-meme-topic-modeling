import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DEFAULT = ROOT / 'data/archive.zip'
STAGES = {
    'ocr': [
        'work/run_sample_ocr.py',
        'work/tesseract_sample.py',
        'work/run_pix2text_sample.py',
        'work/test_pix2text.py',
    ],
    'pilot': [
        'work/run_kmeans.py',
        'work/run_plan_models.py',
        'work/compare_vectorizers.py',
        'work/kmeans_diagnostics.py',
        'work/cluster_audit.py',
    ],
    'models': [
        'work/run_extended_models.py',
        'work/run_math_segment.py',
        'work/run_lsa_clusters.py',
        'work/run_classical_topics.py',
        'work/run_prose_topics.py',
        'work/msc_topic_models.py',
        'work/optimize_topics.py',
        'output/png/run_m4_topic_sweep.py',
        'output/png/test_notation_weight.py',
        'output/png/test_ocr_length_filter.py',
        'output/png/run_main_410_sweep.py',
        'output/png/run_lda_k2_to_k12.py',
        'output/png/run_lda_baseline_k2_to_k12.py',
        'work/model_agreement.py',
        'work/stability_check.py',
    ],
    'milestone5': [
        'work/run_milestone5_bertopic.py',
        'work/run_milestone5_zsc.py',
        'work/run_milestone5_zsc_rephrased.py',
    ],
    'charts': [
        'work/make_pilot_outputs.py',
        'outputs/math_meme_workflow_diagram.py',
        'work/silhouette_plot.py',
        'work/kmeans_projection.py',
        'work/make_final_figures.py',
        'work/make_lda_figure.py',
        'work/topic_audit.py',
        'output/png/plot_m4_experiment.py',
        'output/png/plot_main_410_deep.py',
        'output/png/plot_k12_topics.py',
        'output/png/make_k12_audit.py',
        'output/png/make_main_k12_audit.py',
        'output/png/find_nmf_evidence.py',
        'output/png/make_nmf_evidence.py',
        'output/png/make_nmf_evidence_panels.py',
        'output/png/build_nmf_evidence_charts.py',
        'output/png/audit_lda_human_samples.py',
        'output/png/plot_lda_human_audit.py',
        'output/png/export_model_figures.py',
        'output/png/plot_nmf_slide_evidence_matplotlib.py',
        'output/png/plot_lda_slide_evidence_matplotlib.py',
    ],
}


def load_env():
    path = ROOT / '.env'
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        if key == 'MATH_MEME_DATASET_ZIP':
            os.environ.setdefault(key, value.strip().strip('"\''))


def dataset_path(args):
    return Path(args.dataset or os.environ.get('MATH_MEME_DATASET_ZIP', DATASET_DEFAULT)).expanduser()


def run_script(path, env):
    print(f'\n>>> {path}', flush=True)
    log_dir = ROOT / 'results/reproduction_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / (path.replace('/', '__').replace('.py', '') + '.log')
    with log.open('w') as stream:
        process = subprocess.Popen([sys.executable, path], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, [sys.executable, path])


def run_notebooks(env, notebook=None):
    import nbformat
    from nbclient import NotebookClient
    spec_root = ROOT / 'results/.jupyter/kernels/math-memes'
    spec_root.mkdir(parents=True, exist_ok=True)
    (spec_root / 'kernel.json').write_text(__import__('json').dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'Math Memes', 'language': 'python'}))
    os.environ['JUPYTER_PATH'] = str(ROOT / 'results/.jupyter')
    os.environ['MATH_MEME_DATASET_ZIP'] = env['MATH_MEME_DATASET_ZIP']
    paths = [ROOT / 'notebooks' / notebook] if notebook else sorted((ROOT / 'notebooks').glob('*.ipynb'))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f'\n>>> {path.relative_to(ROOT)}', flush=True)
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, timeout=3600, kernel_name='math-memes', resources={'metadata': {'path': str(ROOT)}}).execute()
        nbformat.write(book, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=[*STAGES, 'notebooks', 'all'], default='models')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--notebook', help='Notebook filename for --stage notebooks')
    args = parser.parse_args()
    load_env()
    selected = list(STAGES) + ['notebooks'] if args.stage == 'all' else [args.stage]
    path = dataset_path(args)
    needs_dataset = any(x in selected for x in ('ocr', 'pilot', 'charts', 'notebooks'))
    if needs_dataset and not args.dry_run and not path.is_file():
        parser.error(f'dataset ZIP not found: {path}. Copy .env.example to .env and edit the path, or pass --dataset.')
    env = dict(os.environ)
    env['MATH_MEME_DATASET_ZIP'] = str(path.resolve())
    for stage in selected:
        if stage == 'notebooks':
            if args.dry_run:
                for book in sorted((ROOT / 'notebooks').glob('*.ipynb')):
                    print(book.relative_to(ROOT))
            else:
                run_notebooks(env, args.notebook)
            continue
        for script in STAGES[stage]:
            if args.dry_run:
                print(script)
            else:
                run_script(script, env)
    if not args.dry_run:
        run_script('work/index_results.py', env)


if __name__ == '__main__':
    main()
