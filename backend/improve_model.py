"""Frozen ImageNet features, class-balanced heads, validation-only model/threshold selection."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(BASE / ".keras"))
import numpy as np
import tensorflow as tf
from train_local import LABELS, PREPROCESSING, collect, dataset, write_json


def metrics(labels, scores):
    predicted = np.asarray(scores).argmax(axis=1)
    matrix = np.zeros((2, 2), dtype=int)
    for actual, guess in zip(labels, predicted):
        matrix[actual, guess] += 1
    classes = {}
    for i, label in enumerate(LABELS):
        tp = int(matrix[i, i])
        precision = tp / max(int(matrix[:, i].sum()), 1)
        recall = tp / max(int(matrix[i].sum()), 1)
        classes[label] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12), "support": int(matrix[i].sum())}
    return {"accuracy": float(np.trace(matrix) / matrix.sum()), "balanced_accuracy": float(np.mean([m['recall'] for m in classes.values()])), "confusion_matrix": matrix.tolist(), "matrix_rows": "true class", "matrix_columns": "predicted class", "class_names": LABELS, "per_class": classes}


def choose_threshold(labels, probabilities, minimum_recall=.95):
    # Maximize balanced accuracy subject to a predefined pneumonia-recall floor.
    # Candidates derive ONLY from the separate calibration subset, never test.
    distinct = np.unique(probabilities[:, 1].astype(np.float64))
    midpoints = (distinct[:-1] + distinct[1:]) / 2
    points = np.unique(np.concatenate(([.001, .5, .999], midpoints)))
    options = []
    for threshold in points:
        if not .001 <= threshold <= .999:
            continue
        guesses = (probabilities[:, 1] >= threshold).astype(int)
        result = metrics(labels, np.eye(2)[guesses])
        if result['per_class']['PNEUMONIA']['recall'] >= minimum_recall:
            options.append((result['balanced_accuracy'], result['per_class']['NORMAL']['recall'], -abs(threshold - .5), float(threshold), result))
    if not options:
        raise RuntimeError("No calibration threshold meets the pneumonia recall floor")
    selected = max(options, key=lambda x: x[:3])
    return selected[3], selected[4]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(2027)
    started = time.time()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = BASE / 'reports' / f'training-transfer-{stamp}'
    run.mkdir(parents=True)
    status_path = BASE / 'reports' / 'training_status.json'
    baseline_report = json.loads((BASE / 'reports' / 'local_evaluation.json').read_text(encoding='utf-8'))
    baseline = run / 'baseline'
    baseline.mkdir()
    for filename in ('model_klasifikasi_pneumonia.keras', 'model_metadata.json', 'inference_reference.json'):
        shutil.copyfile(BASE / 'models' / filename, baseline / filename)
    for filename in ('local_evaluation.json', 'test_predictions.csv', 'live_api_test.json', 'HASIL_PENGUJIAN.md'):
        source = BASE / 'reports' / filename
        if source.exists():
            shutil.copyfile(source, baseline / filename)
    def status(phase, **extra):
        write_json(status_path, {"phase": phase, "epoch": 0, "steps_per_epoch": 0, "elapsed_seconds": round(time.time()-started), "run_directory": str(run), "history": [], **extra})
    status('preparing_transfer_learning')
    old_manifest = BASE / 'reports' / 'training-20261221T212828Z' / 'split_manifest.json'
    manifest = json.loads(old_manifest.read_text(encoding='utf-8'))
    train = manifest['train']
    original_validation = manifest['validation']
    # Preserve the old train split for a fair experiment. Split its validation
    # into independent head-selection and operating-point calibration portions.
    rng = np.random.default_rng(2027)
    selection, calibration = [], []
    for label in range(2):
        samples = [item for item in original_validation if item[1] == label]
        order = rng.permutation(len(samples))
        pivot = len(samples) // 2
        selection.extend(samples[i] for i in order[:pivot])
        calibration.extend(samples[i] for i in order[pivot:])
    write_json(run / 'split_manifest.json', {"train": train, "selection": selection, "calibration": calibration, "test": manifest['test'], "seed": 2027, "method": "reuse original train split; stratified half selection/half calibration from original validation"})
    print(f'Train {len(train)}; selection {len(selection)}; calibration {len(calibration)}. Test not loaded until selection is locked.', flush=True)
    base = tf.keras.applications.MobileNetV2(input_shape=(180,180,3), include_top=False, weights='imagenet', pooling='avg')
    base.trainable = False
    inputs = tf.keras.Input((180,180,3))
    scaled = tf.keras.layers.Rescaling(2., offset=-1., name='imagenet_preprocessing')(inputs)
    features = base(scaled, training=False)
    extractor = tf.keras.Model(inputs, features, name='mobilenet_feature_extractor')
    class FeatureProgress(tf.keras.callbacks.Callback):
        def __init__(self, name, total):
            super().__init__(); self.name, self.total = name, total
        def on_predict_batch_end(self, batch, logs=None):
            if batch % 20 == 0:
                status('extracting_features', batch=batch+1, steps_per_epoch=self.total, subset=self.name)
                print(f'FEATURES {self.name} {batch+1}/{self.total}', flush=True)
    def extract(samples, name):
        return extractor.predict(dataset(samples), verbose=0, callbacks=[FeatureProgress(name, math.ceil(len(samples)/32))])
    x_train = extract(train, 'train'); y_train = np.array([label for _, label in train])
    x_selection = extract(selection, 'selection'); y_selection = np.array([label for _, label in selection])
    x_calibration = extract(calibration, 'calibration'); y_calibration = np.array([label for _, label in calibration])
    np.savez_compressed(run / 'features.npz', train=x_train, selection=x_selection, calibration=x_calibration)
    counts = np.bincount(y_train, minlength=2)
    weights = len(y_train) / (2 * counts)
    class_weights = dict(enumerate(map(float, weights)))
    selection_weights = weights[y_selection]
    print('CLASS WEIGHTS', class_weights, flush=True)
    candidates = []
    for name, hidden in [('balanced_linear', 0), ('balanced_mlp', 128)]:
        tf.keras.utils.set_random_seed(2027)
        normalization = tf.keras.layers.Normalization(name=f'{name}_normalization')
        normalization.adapt(x_train)
        layers = [tf.keras.layers.Input((1280,)), normalization]
        if hidden:
            layers += [tf.keras.layers.Dense(hidden, activation='relu', kernel_regularizer=tf.keras.regularizers.L2(.001)), tf.keras.layers.Dropout(.4)]
        layers += [tf.keras.layers.Dense(2, name=f'{name}_logits')]
        head = tf.keras.Sequential(layers, name=name)
        head.compile(optimizer=tf.keras.optimizers.Adam(.001), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
        class HeadProgress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 5 == 0:
                    print(f'HEAD {name} EPOCH {epoch+1}: {logs}', flush=True)
                status('training_head', epoch=epoch+1, steps_per_epoch=math.ceil(len(train)/64), head=name)
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=3, min_lr=1e-5), tf.keras.callbacks.CSVLogger(str(run/f'{name}_history.csv')), HeadProgress()]
        history = head.fit(x_train, y_train, validation_data=(x_selection, y_selection, selection_weights), class_weight=class_weights, batch_size=64, epochs=args.epochs, callbacks=callbacks, verbose=0)
        probabilities = tf.nn.softmax(head(x_selection, training=False)).numpy()
        selection_metrics = metrics(y_selection, probabilities)
        head.save(run / f'{name}.keras')
        info = {"name": name, "selection_metrics": selection_metrics, "epochs_completed": len(history.history['loss']), "best_epoch": int(np.argmin(history.history['val_loss']))+1, "history": [{"epoch": i+1, **{key: float(value[i]) for key,value in history.history.items()}} for i in range(len(history.history['loss']))]}
        candidates.append(info)
        print('CANDIDATE', json.dumps({k:v for k,v in info.items() if k != 'history'}), flush=True)
    selected = max(candidates, key=lambda c: c['selection_metrics']['balanced_accuracy'])
    head = tf.keras.models.load_model(run / f"{selected['name']}.keras", compile=False)
    calibration_probabilities = tf.nn.softmax(head(x_calibration, training=False)).numpy()
    threshold, calibration_metrics = choose_threshold(y_calibration, calibration_probabilities)
    policy = {"method": "validation_operating_point", "raw_pneumonia_threshold": threshold, "embedded_in_model": True, "implementation": "fixed output-logit bias shift, followed by softmax; served scores use argmax", "calibration_images": len(calibration), "minimum_calibration_pneumonia_recall": .95, "selection_objective": "balanced accuracy with pneumonia recall >= 0.95", "clinical_threshold": False}
    # Set a fixed output bias so standard argmax is exactly the chosen raw threshold.
    classifier = head.layers[-1]
    kernel, bias = classifier.get_weights()
    delta = float(np.log(threshold/(1-threshold)))
    classifier.set_weights([kernel, bias + np.array([delta/2, -delta/2], dtype=np.float32)])
    embedded_calibration = metrics(y_calibration, tf.nn.softmax(head(x_calibration, training=False)).numpy())
    if embedded_calibration['per_class']['PNEUMONIA']['recall'] < .95:
        raise RuntimeError('Serialized operating point does not preserve calibration recall floor')
    calibration_metrics = embedded_calibration
    output = tf.keras.layers.Softmax(name='operating_point_scores')(head(extractor(inputs), training=False))
    final = tf.keras.Model(inputs, output, name='pneumoscan_mobilenetv2_balanced')
    locked = {"selected_head": selected['name'], "selection_metrics": selected['selection_metrics'], "calibration_metrics": calibration_metrics, "decision_policy": policy, "candidates": [{k:v for k,v in c.items() if k!='history'} for c in candidates], "test_used_for_selection": False, "deployment_gate": "test accuracy > baseline; NORMAL false positives < baseline; pneumonia recall >= .90; no retuning on test"}
    write_json(run/'selection_locked.json', locked)
    print('SELECTION LOCKED', json.dumps(locked), flush=True)
    status('evaluating_selected_transfer_model')
    test = manifest['test']
    scores = final.predict(dataset(test), verbose=0)
    actual = np.array([label for _,label in test])
    result = metrics(actual, scores)
    old_matrix = baseline_report['confusion_matrix']; matrix=result['confusion_matrix']
    deploy = result['accuracy'] > baseline_report['accuracy'] and matrix[0][1] < old_matrix[0][1] and result['per_class']['PNEUMONIA']['recall'] >= .90
    version=f'mobilenetv2-balanced-{stamp}'
    evaluation = {"model_version":version,"created_at":datetime.now(timezone.utc).isoformat(),"source":"local MobileNetV2 transfer learning; original test reused for development comparison","train_images":len(train),"validation_images":len(original_validation),"selection_images":len(selection),"calibration_images":len(calibration),"test_images":len(test),"epochs_completed":selected['epochs_completed'],"best_epoch":selected['best_epoch'],**result,"history":selected['history'],"architecture":"MobileNetV2 ImageNet frozen + balanced classification head","parameter_count":final.count_params(),"training_method":"cached frozen features; weighted classification loss; head and threshold selected without test predictions","decision_policy":policy,"selection_metrics":selected['selection_metrics'],"calibration_metrics":calibration_metrics,"comparison":{"baseline_version":baseline_report['model_version'],"baseline_accuracy":baseline_report['accuracy'],"baseline_confusion_matrix":old_matrix,"normal_false_positives_before":old_matrix[0][1],"normal_false_positives_after":matrix[0][1],"pneumonia_false_negatives_before":old_matrix[1][0],"pneumonia_false_negatives_after":matrix[1][0]},"limitations":"Validation image-level, not patient-grouped. Test was previously inspected and is reused for development comparison, not fresh external validation. Scores are softmax after an operating-point bias shift and are not calibrated disease probabilities.","deployed":bool(deploy)}
    write_json(run/'evaluation.json',evaluation)
    with (run/'test_predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle); writer.writerow(['file','actual','predicted','score_normal','score_pneumonia','correct'])
        root=BASE.parent/'dataset_uas_deeplearning'/'chest_xray'
        for (filename,label), row in zip(test,scores):
            predicted=int(np.argmax(row));writer.writerow([str(Path(filename).relative_to(root)),LABELS[label],LABELS[predicted],float(row[0]),float(row[1]),bool(label==predicted)])
    artifact=run/'model_klasifikasi_pneumonia.keras'
    final.save(artifact)
    metadata={"model_version":version,"class_names":LABELS,"tensorflow_version":tf.__version__,"keras_version":tf.keras.__version__,"model_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest(),"preprocessing":PREPROCESSING,"architecture":evaluation['architecture'],"decision_policy":policy}
    write_json(run/'model_metadata.json',metadata)
    probe=(np.arange(137*193*3,dtype=np.uint32)%256).astype(np.uint8).reshape(137,193,3)
    x=tf.cast(tf.image.resize(probe,(224,224)),tf.uint8);x=tf.expand_dims(tf.cast(tf.image.resize(x,(180,180)),tf.float32)/255.,0)
    expected=np.asarray(final(x,training=False))[0]
    restored=tf.keras.models.load_model(artifact,compile=False,safe_mode=True)
    np.testing.assert_allclose(restored(x,training=False)[0],expected,rtol=1e-4,atol=1e-5)
    write_json(run/'inference_reference.json',{"probe":"uint8-arange-137x193x3-v1","scores":expected.tolist()})
    if deploy:
        for filename in (artifact.name,'model_metadata.json','inference_reference.json'):
            temporary=BASE/'models'/(filename+'.installing');shutil.copyfile(run/filename,temporary);temporary.replace(BASE/'models'/filename)
        write_json(BASE/'reports'/'local_evaluation.json',evaluation)
        shutil.copyfile(run/'test_predictions.csv',BASE/'reports'/'test_predictions.csv')
        status('completed',model_version=version,test_accuracy=result['accuracy'],deployed=True)
    else:
        status('candidate_not_deployed',deployed=False)
    print('FINAL EVALUATION',json.dumps(evaluation,indent=2),flush=True)
    print(f'DEPLOYED={deploy}; RUN={run}',flush=True)


if __name__=='__main__':
    main()
