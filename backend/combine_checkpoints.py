"""Pre-specified checkpoint votes; optional conservative validation-only selection."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from train_local import LABELS, PREPROCESSING, dataset, write_json
from improve_model import metrics
from improve_joint import qualifies

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--conservative', action='store_true')
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(min(8, os.cpu_count() or 4))
    tf.config.threading.set_inter_op_parallelism_threads(2)
    started = time.time()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = BASE / 'reports' / f'training-{"conservative" if args.conservative else "checkpoint"}-vote-{stamp}'
    run.mkdir()
    refined = BASE / 'reports' / 'training-refined-20261221T224630Z'
    baseline = json.loads((BASE / 'reports' / 'local_evaluation.json').read_text())
    second = json.loads((refined / 'evaluation.json').read_text())
    if baseline['model_version'] != second['comparison']['baseline_version']:
        raise RuntimeError('Baseline changed')
    manifest = json.loads((refined / 'split_manifest.json').read_text())
    write_json(run / 'split_manifest.json', manifest)
    # Protocol is persisted before loading/reading the test-score caches.
    write_json(run / 'experiment_protocol.json', {
        'method': 'conservative checkpoint vote' if args.conservative else 'one equal-weight average of calibrated outputs',
        'members': [baseline['model_version'], second['model_version']],
        'candidate_refined_weights': [.125, .25, .5, .75] if args.conservative else [.5],
        'weight_rule': 'lowest refined weight with strictly fewer calibration pneumonia FN and no more NORMAL FP' if args.conservative else 'fixed equal weights',
        'threshold': 'argmax of mean scores; no further threshold fit',
        'calibration_guard': 'NORMAL FP <= baseline, PNEUMONIA FN <= baseline',
        'promotion_guard': 'accuracy > .90, NORMAL FP <= 47, PNEUMONIA FN < 11',
        'test_cache_use': 'only after calibration guard and selection lock; same files/order/labels required',
        'test_used_for_weights_or_threshold': False,
        'limitations': 'Both members and test have already been compared during development; not an independent final evaluation',
    })
    backup = run / 'baseline'
    backup.mkdir()
    for name in ['model_klasifikasi_pneumonia.keras', 'model_metadata.json', 'inference_reference.json']:
        shutil.copyfile(BASE / 'models' / name, backup / name)
    for name in ['local_evaluation.json', 'test_predictions.csv', 'live_api_test.json', 'PERBANDINGAN_MODEL.md']:
        shutil.copyfile(BASE / 'reports' / name, backup / name)
    def status(phase, **extra):
        write_json(BASE / 'reports' / 'training_status.json', {'phase': phase, 'epoch': 0, 'steps_per_epoch': 0,
                   'elapsed_seconds': round(time.time() - started), 'run_directory': str(run), 'history': [], **extra})
    status('verifying_checkpoint_vote_calibration')
    old = tf.keras.models.load_model(BASE / 'models' / 'model_klasifikasi_pneumonia.keras', compile=False, safe_mode=True)
    new = tf.keras.models.load_model(refined / 'model_klasifikasi_pneumonia.keras', compile=False, safe_mode=True)
    inputs = tf.keras.Input((180, 180, 3), name='serving_input')
    old_output = old(inputs, training=False)
    new_output = new(inputs, training=False)
    class Progress(tf.keras.callbacks.Callback):
        def on_predict_batch_end(self, batch, logs=None):
            if batch % 10 == 0:
                print(f'CALIBRATION {batch + 1}/33', flush=True)
    calibration = manifest['calibration']
    before = baseline['calibration_metrics']['confusion_matrix']
    member_model = tf.keras.Model(inputs, tf.keras.layers.Concatenate()([old_output, new_output]))
    member_scores = member_model.predict(dataset(calibration, batch_size=16), verbose=0, callbacks=[Progress()])
    np.savez_compressed(run / 'calibration_predictions.npz', old=member_scores[:, :2], refined=member_scores[:, 2:])
    candidate_results = []
    for weight in ([.125, .25, .5, .75] if args.conservative else [.5]):
        scores = member_scores[:, :2] * np.float32(1 - weight) + member_scores[:, 2:] * np.float32(weight)
        result_cal = metrics(np.array([label for _, label in calibration]), scores)
        matrix_cal = result_cal['confusion_matrix']
        feasible = matrix_cal[0][1] <= before[0][1] and (matrix_cal[1][0] < before[1][0] if args.conservative else matrix_cal[1][0] <= before[1][0])
        candidate_results.append({'refined_weight': weight, 'calibration_metrics': result_cal, 'eligible': bool(feasible)})
    eligible_candidates = [item for item in candidate_results if item['eligible']]
    if not eligible_candidates:
        write_json(run / 'selection_locked.json', {'candidates': candidate_results, 'calibration_eligible': False, 'test_used_for_weights_or_threshold': False})
        status('candidate_not_deployed', reason='calibration_constraint_failed')
        print('BASELINE RETAINED: no calibration-eligible vote', flush=True)
        return
    selected = min(eligible_candidates, key=lambda item: item['refined_weight'])
    refined_weight = selected['refined_weight']
    result_cal = selected['calibration_metrics']
    outputs = tf.keras.layers.Add(name='weighted_checkpoint_vote')([
        tf.keras.layers.Rescaling(1 - refined_weight)(old_output),
        tf.keras.layers.Rescaling(refined_weight)(new_output)])
    final = tf.keras.Model(inputs, outputs, name='pneumoscan_densenet_checkpoint_vote')
    after = result_cal['confusion_matrix']
    eligible = after[0][1] <= before[0][1] and after[1][0] <= before[1][0]
    policy = {'method': 'checkpoint_vote_of_previously_calibrated_outputs', 'raw_pneumonia_threshold': .5,
              'embedded_in_model': True, 'calibration_images': len(calibration),
              'minimum_calibration_pneumonia_recall': baseline['calibration_metrics']['per_class']['PNEUMONIA']['recall'],
              'calibration_normal_false_positive_budget': before[0][1], 'clinical_threshold': False}
    write_json(run / 'selection_locked.json', {'weights': [1 - refined_weight, refined_weight], 'candidates': candidate_results, 'decision_policy': policy,
               'calibration_metrics': result_cal, 'calibration_eligible': bool(eligible),
               'test_used_for_weights_or_threshold': False})
    print('CALIBRATION LOCKED', json.dumps(result_cal), 'ELIGIBLE', eligible, flush=True)
    if not eligible:
        status('candidate_not_deployed', reason='calibration_constraint_failed')
        return
    status('evaluating_locked_checkpoint_vote')
    def read_scores(path):
        with path.open(encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        files = [row['file'].replace('\\', '/') for row in rows]
        labels = [row['actual'] for row in rows]
        return rows, files, labels, np.array([[float(row['score_normal']), float(row['score_pneumonia'])] for row in rows], np.float32)
    rows, files, labels, first_scores = read_scores(backup / 'test_predictions.csv')
    _, second_files, second_labels, second_scores = read_scores(refined / 'test_predictions.csv')
    root = BASE.parent / 'dataset_uas_deeplearning' / 'chest_xray'
    if files != second_files or labels != second_labels or files != [Path(path).relative_to(root).as_posix() for path, _ in manifest['test']]:
        raise ValueError('Cached predictions do not refer to the same ordered test images')
    mean_scores = first_scores * np.float32(1 - refined_weight) + second_scores * np.float32(refined_weight)
    result = metrics(np.array([LABELS.index(label) for label in labels]), mean_scores)
    deploy = qualifies(result, baseline)
    matrix = result['confusion_matrix']
    version = f'densenet121-{"conservative" if args.conservative else "checkpoint"}-vote-{stamp}'
    evaluation = {'model_version': version, 'created_at': datetime.now(timezone.utc).isoformat(),
        'source': 'checkpoint vote; test scores composed from verified source predictions; reused development test',
        'train_images': baseline['train_images'], 'validation_images': baseline['validation_images'],
        'selection_images': baseline['selection_images'], 'calibration_images': len(calibration), 'test_images': len(rows),
        'epochs_completed': 0, 'best_epoch': 0, 'history': [], **result,
        'architecture': f'Probability vote: DenseNet121 original {1-refined_weight:.3f} + refined {refined_weight:.3f}',
        'training_method': 'reuse calibrated checkpoints; minimum refined weight meeting strict calibration error guard; no fitted threshold' if args.conservative else 'fixed equal-weight vote of calibrated checkpoints',
        'ensemble_members': {baseline['model_version']: 1-refined_weight, second['model_version']: refined_weight},
        'parameter_count': final.count_params(), 'decision_policy': policy, 'calibration_metrics': result_cal,
        'comparison': {'baseline_version': baseline['model_version'], 'baseline_accuracy': baseline['accuracy'],
            'baseline_confusion_matrix': baseline['confusion_matrix'],
            'normal_false_positives_before': baseline['confusion_matrix'][0][1], 'normal_false_positives_after': matrix[0][1],
            'pneumonia_false_negatives_before': baseline['confusion_matrix'][1][0], 'pneumonia_false_negatives_after': matrix[1][0]},
        'limitations': 'Development test reused; not external or clinical validation. Exact duplicates found between train and validation. Split per image, not verified patient identity. Scores not calibrated diagnostic probabilities.',
        'deployed': bool(deploy), 'target_over_90_met': bool(result['accuracy'] > .90), 'joint_constraints_met': bool(deploy)}
    write_json(run / 'evaluation.json', evaluation)
    with (run / 'test_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['file', 'actual', 'predicted', 'score_normal', 'score_pneumonia', 'correct'])
        for filename, label, row in zip(files, labels, mean_scores):
            predicted = LABELS[int(np.argmax(row))]
            writer.writerow([filename, label, predicted, float(row[0]), float(row[1]), predicted == label])
    artifact = run / 'model_klasifikasi_pneumonia.keras'
    final.save(artifact)
    write_json(run / 'model_metadata.json', {'model_version': version, 'class_names': LABELS,
        'tensorflow_version': tf.__version__, 'keras_version': tf.keras.__version__,
        'model_sha256': hashlib.sha256(artifact.read_bytes()).hexdigest(), 'preprocessing': PREPROCESSING,
        'architecture': evaluation['architecture'], 'decision_policy': policy})
    probe = (np.arange(137 * 193 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(137, 193, 3)
    image = tf.cast(tf.image.resize(probe, (224, 224)), tf.uint8)
    image = tf.expand_dims(tf.cast(tf.image.resize(image, (180, 180)), tf.float32) / 255., 0)
    expected = np.asarray(final(image, training=False))[0]
    restored = tf.keras.models.load_model(artifact, compile=False, safe_mode=True)
    np.testing.assert_allclose(restored(image, training=False)[0], expected, atol=1e-5, rtol=1e-4)
    # A real image from each class verifies the cache composition against the saved graph.
    probe_samples = [next(sample for sample in manifest['test'] if sample[1] == label) for label in (0, 1)]
    actual_probe = restored.predict(dataset(probe_samples, batch_size=2), verbose=0)
    indices = [files.index(Path(path).relative_to(root).as_posix()) for path, _ in probe_samples]
    np.testing.assert_allclose(actual_probe, mean_scores[indices], atol=1e-4, rtol=1e-4)
    write_json(run / 'inference_reference.json', {'probe': 'uint8-arange-137x193x3-v1', 'scores': expected.tolist()})
    if deploy:
        for name in [artifact.name, 'model_metadata.json', 'inference_reference.json']:
            temporary = BASE / 'models' / (name + '.installing')
            shutil.copyfile(run / name, temporary)
            temporary.replace(BASE / 'models' / name)
        write_json(BASE / 'reports' / 'local_evaluation.json', evaluation)
        shutil.copyfile(run / 'test_predictions.csv', BASE / 'reports' / 'test_predictions.csv')
    status('completed' if deploy else 'candidate_not_deployed', model_version=version,
           deployed=bool(deploy), test_accuracy=result['accuracy'])
    print('FINAL', json.dumps(evaluation, indent=2), flush=True)
    print(f'DEPLOYED={deploy}; RUN={run}', flush=True)


if __name__ == '__main__':
    main()
