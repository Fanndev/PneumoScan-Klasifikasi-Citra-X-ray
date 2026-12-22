"""Continue DenseNet training; promote only if both error counts improve jointly."""
import csv
import hashlib
import json
import math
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
from improve_joint import add_operating_point, cutoff_at_normal_budget, qualifies

BASE = Path(__file__).resolve().parent


def main():
    tf.config.threading.set_intra_op_parallelism_threads(min(8, os.cpu_count() or 4))
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(5051)
    started = time.time()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = BASE / 'reports' / f'training-refined-{stamp}'
    run.mkdir()
    original = BASE / 'reports' / 'training-densenet-20261221T220743Z'
    current = json.loads((BASE / 'reports' / 'local_evaluation.json').read_text())
    if current['model_version'] != 'densenet121-plain-20261221T220743Z':
        raise RuntimeError('Baseline changed; define a new experiment before continuing')
    backup = run / 'baseline'
    backup.mkdir()
    for name in ['model_klasifikasi_pneumonia.keras', 'model_metadata.json', 'inference_reference.json']:
        shutil.copyfile(BASE / 'models' / name, backup / name)
    for name in ['local_evaluation.json', 'test_predictions.csv', 'live_api_test.json', 'PERBANDINGAN_MODEL.md']:
        shutil.copyfile(BASE / 'reports' / name, backup / name)
    manifest = json.loads((original / 'split_manifest.json').read_text())
    write_json(run / 'split_manifest.json', manifest)
    train, selection, calibration, test = [manifest[key] for key in ['train', 'selection', 'calibration', 'test']]
    calibration_fp_budget = current['calibration_metrics']['confusion_matrix'][0][1]
    protocol = {
        'source_checkpoint': str(original / 'fine_best.keras'),
        'additional_epochs': 2, 'learning_rate': 5e-6,
        'trainable_layers': 'same top 35 DenseNet layers; BatchNormalization remains frozen',
        'checkpoint_rule': 'lowest class-weighted selection loss; no calibration/test used for checkpoint choice',
        'calibration_rule': 'minimize pneumonia FN subject to baseline NORMAL FP budget',
        'calibration_normal_fp_budget': calibration_fp_budget,
        'calibration_pneumonia_fn_at_most': current['calibration_metrics']['confusion_matrix'][1][0],
        'promotion_rule': 'accuracy > .90, NORMAL FP <= 47, PNEUMONIA FN < 11 on reused development test',
        'test_used_for_checkpoint_or_threshold': False,
    }
    write_json(run / 'experiment_protocol.json', protocol)
    history_rows = []
    def status(phase, **extra):
        write_json(BASE / 'reports' / 'training_status.json', {
            'phase': phase, 'epoch': 0, 'steps_per_epoch': 0,
            'elapsed_seconds': round(time.time() - started), 'run_directory': str(run),
            'history': history_rows, **extra,
        })
    status('preparing_refinement')
    raw = tf.keras.models.load_model(original / 'fine_best.keras', compile=False, safe_mode=True)
    raw.compile(optimizer=tf.keras.optimizers.Adam(5e-6),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
    counts = np.bincount([label for _, label in train], minlength=2)
    weights = len(train) / (2 * counts)
    class_weights = dict(enumerate(map(float, weights)))
    weighted_selection = dataset(selection, batch_size=16).map(
        lambda x, y: (x, y, tf.gather(tf.constant(weights, dtype=tf.float32), y)))
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch + 1
        def on_train_batch_end(self, batch, logs=None):
            if batch % 30 == 0:
                status('refining_densenet', epoch=self.epoch, batch=batch + 1, steps_per_epoch=math.ceil(len(train) / 16))
                print(f'REFINE epoch {self.epoch}/2 batch {batch + 1}: {logs}', flush=True)
        def on_epoch_end(self, epoch, logs=None):
            history_rows.append({'epoch': epoch + 1, **{k: float(v) for k, v in logs.items()}})
            status('refining_densenet', epoch=epoch + 1)
    raw.fit(dataset(train, training=True, batch_size=16), validation_data=weighted_selection,
            class_weight=class_weights, epochs=2, verbose=2,
            callbacks=[Progress(), tf.keras.callbacks.ModelCheckpoint(str(run / 'fine_best.keras'),
                       monitor='val_loss', save_best_only=True), tf.keras.callbacks.CSVLogger(str(run / 'history.csv'))])
    raw = tf.keras.models.load_model(run / 'fine_best.keras', compile=False, safe_mode=True)
    status('selecting_refined_operating_point')
    y_selection = np.array([y for _, y in selection])
    selection_logits = raw.predict(dataset(selection, batch_size=16), verbose=0)
    selection_cutoff, selection_result = cutoff_at_normal_budget(y_selection, selection_logits, 0)
    y_calibration = np.array([y for _, y in calibration])
    calibration_logits = raw.predict(dataset(calibration, batch_size=16), verbose=0)
    cutoff, calibration_result = cutoff_at_normal_budget(y_calibration, calibration_logits, calibration_fp_budget)
    final = add_operating_point(raw, cutoff)
    verified_calibration = metrics(y_calibration, final.predict(dataset(calibration, batch_size=16), verbose=0))
    eligible = (verified_calibration['confusion_matrix'][0][1] <= calibration_fp_budget
                and verified_calibration['confusion_matrix'][1][0] <= protocol['calibration_pneumonia_fn_at_most'])
    policy = {'method': 'pneumonia_recall_at_fixed_normal_fp_budget', 'logit_margin_cutoff': cutoff,
              'raw_pneumonia_threshold': float(1 / (1 + np.exp(-np.clip(cutoff, -700, 700)))),
              'embedded_in_model': True, 'implementation': 'fixed nontrainable logit projection and softmax',
              'calibration_images': len(calibration), 'calibration_normal_false_positive_budget': calibration_fp_budget,
              'minimum_calibration_pneumonia_recall': current['calibration_metrics']['per_class']['PNEUMONIA']['recall'],
              'clinical_threshold': False}
    locked = {'selection_metrics': selection_result, 'selection_cutoff': selection_cutoff,
              'calibration_metrics': verified_calibration, 'decision_policy': policy,
              'calibration_eligible': bool(eligible), 'test_used_for_checkpoint_or_threshold': False,
              'best_epoch': int(np.argmin([row['val_loss'] for row in history_rows])) + 1}
    write_json(run / 'selection_locked.json', locked)
    print('LOCKED', json.dumps(locked), flush=True)
    if not eligible:
        status('candidate_not_deployed', reason='calibration_constraint_failed')
        print('BASELINE RETAINED: calibration guard failed', flush=True)
        return
    status('evaluating_locked_refined_candidate')
    scores = final.predict(dataset(test, batch_size=16), verbose=0)
    result = metrics(np.array([y for _, y in test]), scores)
    deploy = qualifies(result, current)
    version = f'densenet121-refined-{stamp}'
    matrix, old = result['confusion_matrix'], current['confusion_matrix']
    evaluation = {'model_version': version, 'created_at': datetime.now(timezone.utc).isoformat(),
                  'source': 'continued DenseNet fine-tuning; reused development test',
                  'train_images': len(train), 'validation_images': len(selection) + len(calibration),
                  'selection_images': len(selection), 'calibration_images': len(calibration), 'test_images': len(test),
                  'epochs_completed': 2, 'best_epoch': locked['best_epoch'], **result, 'history': history_rows,
                  'architecture': 'DenseNet121 ImageNet, top 35 layers fine-tuned, BatchNormalization frozen',
                  'parameter_count': final.count_params(), 'training_method': 'continue previous fine-tuned checkpoint for 2 epochs at learning rate 5e-6; select checkpoint on weighted selection loss',
                  'decision_policy': policy, 'selection_metrics': selection_result, 'calibration_metrics': verified_calibration,
                  'comparison': {'baseline_version': current['model_version'], 'baseline_accuracy': current['accuracy'],
                                 'baseline_confusion_matrix': old, 'normal_false_positives_before': old[0][1],
                                 'normal_false_positives_after': matrix[0][1], 'pneumonia_false_negatives_before': old[1][0],
                                 'pneumonia_false_negatives_after': matrix[1][0]},
                  'limitations': 'Test reused for development; no external or clinical validation. Split per image, not patient. Scores are not calibrated diagnostic probabilities.',
                  'deployed': bool(deploy), 'target_over_90_met': bool(result['accuracy'] > .90), 'joint_constraints_met': bool(deploy)}
    write_json(run / 'evaluation.json', evaluation)
    root = BASE.parent / 'dataset_uas_deeplearning' / 'chest_xray'
    with (run / 'test_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['file', 'actual', 'predicted', 'score_normal', 'score_pneumonia', 'correct'])
        for (filename, label), row in zip(test, scores):
            guess = int(np.argmax(row))
            writer.writerow([str(Path(filename).relative_to(root)), LABELS[label], LABELS[guess], float(row[0]), float(row[1]), bool(guess == label)])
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
    np.testing.assert_allclose(restored(image, training=False)[0], expected, rtol=1e-4, atol=1e-5)
    write_json(run / 'inference_reference.json', {'probe': 'uint8-arange-137x193x3-v1', 'scores': expected.tolist()})
    if deploy:
        for name in [artifact.name, 'model_metadata.json', 'inference_reference.json']:
            temporary = BASE / 'models' / (name + '.installing')
            shutil.copyfile(run / name, temporary)
            temporary.replace(BASE / 'models' / name)
        write_json(BASE / 'reports' / 'local_evaluation.json', evaluation)
        shutil.copyfile(run / 'test_predictions.csv', BASE / 'reports' / 'test_predictions.csv')
    status('completed' if deploy else 'candidate_not_deployed', deployed=bool(deploy),
           model_version=version, test_accuracy=result['accuracy'])
    print('FINAL', json.dumps(evaluation, indent=2), flush=True)
    print(f'DEPLOYED={deploy}; RUN={run}', flush=True)


if __name__ == '__main__':
    main()
