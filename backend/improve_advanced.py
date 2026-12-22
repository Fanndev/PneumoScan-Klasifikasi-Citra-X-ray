"""DenseNet transfer experiment: validation-only selection, contrast views, light fine-tuning."""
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
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('KERAS_HOME', str(BASE / '.keras'))
import numpy as np
import tensorflow as tf
from train_local import LABELS, PREPROCESSING, dataset, write_json
from improve_model import metrics


def choose_normal_cutoff(labels, logits, minimum_recall=.95):
    """Choose a logit margin, avoiding softmax saturation and exact-score ties."""
    margins = np.asarray(logits[:, 1], dtype=np.float64) - logits[:, 0].astype(np.float64)
    values = np.unique(margins)
    points = np.concatenate(([values[0]-1, 0., values[-1]+1], (values[:-1]+values[1:])/2))
    options = []
    for cutoff in points:
        guesses = (margins >= cutoff).astype(int)
        result = metrics(labels, np.eye(2)[guesses])
        normal = result['per_class']['NORMAL']['recall']
        pneumonia = result['per_class']['PNEUMONIA']['recall']
        if pneumonia >= minimum_recall:
            options.append(((normal, pneumonia, result['balanced_accuracy'], -abs(cutoff)), float(cutoff), result))
    if not options:
        raise ValueError('No operating point meets the calibration recall floor')
    _, cutoff, result = max(options, key=lambda item: item[0])
    return cutoff, result


def selection_key(result):
    return (result['per_class']['NORMAL']['recall'], result['balanced_accuracy'], result['per_class']['PNEUMONIA']['recall'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--head-epochs',type=int,default=45)
    parser.add_argument('--fine-epochs',type=int,default=1)
    parser.add_argument('--features-from',type=Path,default=None)
    parser.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 4))
    args=parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(3031)
    started=time.time(); stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run=BASE/'reports'/f'training-densenet-{stamp}';run.mkdir(parents=True)
    current=json.loads((BASE/'reports'/'local_evaluation.json').read_text(encoding='utf-8'))
    backup=run/'baseline';backup.mkdir()
    for name in ['model_klasifikasi_pneumonia.keras','model_metadata.json','inference_reference.json']:
        shutil.copyfile(BASE/'models'/name,backup/name)
    for name in ['local_evaluation.json','test_predictions.csv','live_api_test.json','PERBANDINGAN_MODEL.md']:
        if (BASE/'reports'/name).exists():shutil.copyfile(BASE/'reports'/name,backup/name)
    def status(phase,**extra):
        write_json(BASE/'reports'/'training_status.json',{'phase':phase,'epoch':0,'steps_per_epoch':0,'elapsed_seconds':round(time.time()-started),'run_directory':str(run),'history':[],**extra})
    status('preparing_densenet')
    source=BASE/'reports'/'training-transfer-20261221T214827Z'/'split_manifest.json'
    manifest=json.loads(source.read_text(encoding='utf-8'))
    if args.features_from:
        cached_manifest=json.loads((args.features_from/'split_manifest.json').read_text(encoding='utf-8'))
        if cached_manifest!=manifest:raise ValueError('Cached feature split does not match this experiment')
    write_json(run/'split_manifest.json',manifest)
    train,selection,calibration,test=[manifest[name] for name in ['train','selection','calibration','test']]
    y_train=np.array([label for _,label in train]);y_selection=np.array([label for _,label in selection]);y_calibration=np.array([label for _,label in calibration])
    counts=np.bincount(y_train,minlength=2);weights=len(train)/(2*counts);class_weights=dict(enumerate(map(float,weights)))
    print(f'TRAIN={len(train)} SELECT={len(selection)} CALIBRATE={len(calibration)}; test predictions deferred',flush=True)
    # ImageNet normalization is embedded in standard serializable Keras layers.
    base=tf.keras.applications.DenseNet121(include_top=False,weights='imagenet',input_shape=(224,224,3),pooling='avg')
    base.trainable=False
    inputs=tf.keras.Input((180,180,3),name='image_input')
    image=tf.keras.layers.Resizing(224,224,name='imagenet_resolution')(inputs)
    mean=[.485,.456,.406];variance=[.229**2,.224**2,.225**2]
    plain=tf.keras.layers.Normalization(mean=mean,variance=variance,name='plain_imagenet_normalization')(image)
    contrast=tf.keras.layers.LayerNormalization(axis=[1,2,3],center=False,scale=False,epsilon=1e-4,name='image_contrast_standardization')(image)
    contrast=tf.keras.layers.Activation('tanh',name='bounded_contrast')(contrast)
    contrast=tf.keras.layers.Rescaling(.5,.5,name='contrast_to_unit_interval')(contrast)
    contrast=tf.keras.layers.Normalization(mean=mean,variance=variance,name='contrast_imagenet_normalization')(contrast)
    plain_features=base(plain,training=False);contrast_features=base(contrast,training=False)
    plain_extractor=tf.keras.Model(inputs,plain_features,name='plain_feature_extractor')
    contrast_extractor=tf.keras.Model(inputs,contrast_features,name='contrast_feature_extractor')
    fused_extractor=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='feature_fusion')([plain_features,contrast_features]),name='fused_feature_extractor')
    extractors={'plain':plain_extractor,'contrast':contrast_extractor,'fused':fused_extractor}
    cache={}
    class FeatureProgress(tf.keras.callbacks.Callback):
        def __init__(self,view,subset,steps):super().__init__();self.view,self.subset,self.steps=view,subset,steps
        def on_predict_batch_end(self,batch,logs=None):
            if batch%20==0:
                status('extracting_densenet_features',view=self.view,subset=self.subset,batch=batch+1,steps_per_epoch=self.steps)
                print(f'FEATURES {self.view}/{self.subset}: {batch+1}/{self.steps}',flush=True)
    for view,extractor in [('plain',plain_extractor),('contrast',contrast_extractor)]:
        cache[view]={}
        cached_file=args.features_from/f'{view}_features.npz' if args.features_from else None
        if cached_file and cached_file.is_file():
            with np.load(cached_file) as loaded:
                for subset,samples in [('train',train),('selection',selection),('calibration',calibration)]:
                    values=loaded[subset]
                    if values.shape!=(len(samples),1024) or not np.isfinite(values).all():raise ValueError('Invalid feature cache')
                    cache[view][subset]=values
            shutil.copyfile(cached_file,run/f'{view}_features.npz')
            print(f'REUSED {view} feature cache from {cached_file}',flush=True)
            continue
        for subset,samples in [('train',train),('selection',selection),('calibration',calibration)]:
            cache[view][subset]=extractor.predict(dataset(samples,batch_size=16),verbose=0,callbacks=[FeatureProgress(view,subset,math.ceil(len(samples)/16))])
        np.savez_compressed(run/f'{view}_features.npz',**cache[view])
    cache['fused']={name:np.concatenate([cache['plain'][name],cache['contrast'][name]],axis=1) for name in ['train','selection','calibration']}
    candidates=[]
    def candidate_info(name,view,head,history,stage):
        logits=np.asarray(head(cache[view]['selection'],training=False))
        cutoff,result=choose_normal_cutoff(y_selection,logits)
        history_values=history.history
        return {'name':name,'view':view,'stage':stage,'selection_metrics':result,'selection_cutoff':cutoff,'epochs_completed':len(history_values['loss']),'best_epoch':int(np.argmin(history_values['val_loss']))+1,'history':[{'epoch':i+1,**{k:float(v[i]) for k,v in history_values.items()}} for i in range(len(history_values['loss']))]}
    for view,hidden in [('plain',0),('plain',64),('contrast',64),('fused',64)]:
        name=f'{view}_{"linear" if not hidden else "mlp"}'
        tf.keras.utils.set_random_seed(3031)
        norm=tf.keras.layers.Normalization(name=f'{name}_feature_normalization');norm.adapt(cache[view]['train'])
        layers=[tf.keras.layers.Input((cache[view]['train'].shape[1],)),norm]
        if hidden:layers.extend([tf.keras.layers.Dense(hidden,activation='relu',kernel_regularizer=tf.keras.regularizers.L2(.01)),tf.keras.layers.Dropout(.5)])
        layers.append(tf.keras.layers.Dense(2,kernel_regularizer=tf.keras.regularizers.L2(.001),name=f'{name}_logits'))
        head=tf.keras.Sequential(layers,name=f'{name}_head')
        head.compile(optimizer=tf.keras.optimizers.Adam(.001),loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])
        class HeadProgress(tf.keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                if epoch%5==0:print(f'HEAD {name} epoch={epoch+1} {logs}',flush=True)
                status('training_densenet_head',head=name,epoch=epoch+1)
        history=head.fit(cache[view]['train'],y_train,validation_data=(cache[view]['selection'],y_selection,weights[y_selection]),class_weight=class_weights,epochs=args.head_epochs,batch_size=64,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=7,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=3,min_lr=1e-5),HeadProgress(),tf.keras.callbacks.CSVLogger(str(run/f'{name}_history.csv'))])
        head.save(run/f'{name}.keras')
        info=candidate_info(name,view,head,history,'frozen_features');candidates.append(info)
        print('HEAD RESULT',json.dumps({k:v for k,v in info.items() if k!='history'}),flush=True)
    selected=max(candidates,key=lambda item:selection_key(item['selection_metrics']))
    view=selected['view'];head=tf.keras.models.load_model(run/f"{selected['name']}.keras",compile=False)
    extractor=extractors[view]
    frozen_model=tf.keras.Model(inputs,head(extractor(inputs),training=False),name='frozen_densenet_logits')
    frozen_model.save(run/'frozen_logits.keras')
    frozen_info=selected.copy()
    if args.fine_epochs:
        base.trainable=True
        for layer in base.layers[:-35]:layer.trainable=False
        for layer in base.layers[-35:]:
            if isinstance(layer,tf.keras.layers.BatchNormalization):layer.trainable=False
        fine_input=tf.keras.Input((180,180,3),name='fine_tuning_input')
        augmentation=tf.keras.Sequential([tf.keras.layers.RandomRotation(.015),tf.keras.layers.RandomZoom(.03)],name='fine_tuning_augmentation')
        fine_model=tf.keras.Model(fine_input,head(extractor(augmentation(fine_input),training=False)),name='fine_tuned_densenet_logits')
        fine_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])
        validation_weights=tf.constant(weights,dtype=tf.float32)
        weighted_selection=dataset(selection,batch_size=16).map(lambda x,y:(x,y,tf.gather(validation_weights,y)))
        class FineProgress(tf.keras.callbacks.Callback):
            def on_epoch_begin(self,epoch,logs=None):
                self.epoch=epoch;status('fine_tuning_densenet',epoch=epoch+1,steps_per_epoch=math.ceil(len(train)/16));print(f'FINE TUNE epoch {epoch+1}',flush=True)
            def on_train_batch_end(self,batch,logs=None):
                if batch%30==0:
                    status('fine_tuning_densenet',epoch=self.epoch+1,batch=batch+1,steps_per_epoch=math.ceil(len(train)/16))
                    print(f'FINE TUNE epoch {self.epoch+1} batch {batch+1}: {logs}',flush=True)
        history=fine_model.fit(dataset(train,training=True,batch_size=16),validation_data=weighted_selection,class_weight=class_weights,epochs=args.fine_epochs,verbose=2,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True),tf.keras.callbacks.ModelCheckpoint(str(run/'fine_best.keras'),monitor='val_loss',save_best_only=True),FineProgress(),tf.keras.callbacks.CSVLogger(str(run/'fine_history.csv'))])
        fine_best=tf.keras.models.load_model(run/'fine_best.keras',compile=False,safe_mode=True)
        fine_logits=fine_best.predict(dataset(selection,batch_size=16),verbose=0)
        cutoff,result=choose_normal_cutoff(y_selection,fine_logits)
        fine_info={'name':f"{selected['name']}_fine_tuned",'view':view,'stage':'fine_tuned_top_35_layers_bn_frozen','selection_metrics':result,'selection_cutoff':cutoff,'epochs_completed':len(history.history['loss']),'best_epoch':int(np.argmin(history.history['val_loss']))+1,'history':[{'epoch':i+1,**{k:float(v[i]) for k,v in history.history.items()}} for i in range(len(history.history['loss']))]}
        candidates.append(fine_info)
        print('FINE RESULT',json.dumps({k:v for k,v in fine_info.items() if k!='history'}),flush=True)
        if selection_key(result)>selection_key(frozen_info['selection_metrics']):
            selected=fine_info;selected_model=fine_best
        else:
            selected=frozen_info;selected_model=tf.keras.models.load_model(run/'frozen_logits.keras',compile=False)
    else:selected_model=tf.keras.models.load_model(run/'frozen_logits.keras',compile=False)
    calibration_logits=selected_model.predict(dataset(calibration,batch_size=16),verbose=0)
    cutoff,calibration_metrics=choose_normal_cutoff(y_calibration,calibration_logits)
    # Both variants end in the same nested Sequential head. Its final Dense bias
    # stores the operating point so the web can retain its normal argmax contract.
    selected_head=next(layer for layer in selected_model.layers if isinstance(layer,tf.keras.Sequential) and layer.name.endswith('_head'))
    classifier=selected_head.layers[-1];kernel,bias=classifier.get_weights()
    classifier.set_weights([kernel,bias+np.array([cutoff/2,-cutoff/2],dtype=np.float32)])
    final_input=tf.keras.Input((180,180,3),name='serving_input')
    final=tf.keras.Model(final_input,tf.keras.layers.Softmax(name='operating_point_scores')(selected_model(final_input,training=False)),name='pneumoscan_densenet121')
    actual_calibration=metrics(y_calibration,final.predict(dataset(calibration,batch_size=16),verbose=0))
    if actual_calibration['per_class']['PNEUMONIA']['recall']<.95:raise RuntimeError('Embedded threshold failed calibration recall floor')
    threshold=float(1/(1+np.exp(-np.clip(cutoff,-700,700))))
    policy={'method':'normal_specificity_at_recall_floor','raw_pneumonia_threshold':threshold,'logit_margin_cutoff':cutoff,'embedded_in_model':True,'implementation':'fixed output logit bias shift followed by softmax; served label is argmax','calibration_images':len(calibration),'minimum_calibration_pneumonia_recall':.95,'selection_objective':'maximize NORMAL recall subject to PNEUMONIA recall >= .95; then maximize pneumonia recall','clinical_threshold':False}
    locked={'selected_candidate':selected['name'],'view':selected['view'],'stage':selected['stage'],'selection_metrics':selected['selection_metrics'],'calibration_metrics':actual_calibration,'decision_policy':policy,'candidates':[{k:v for k,v in item.items() if k!='history'} for item in candidates],'test_used_for_candidate_or_threshold_selection':False,'deployment_gate':'accuracy > current model, NORMAL false positives < current model, PNEUMONIA recall >= .90; target accuracy > .90, no tuning on test'}
    write_json(run/'selection_locked.json',locked);print('SELECTION LOCKED',json.dumps(locked),flush=True)
    status('evaluating_locked_densenet')
    scores=final.predict(dataset(test,batch_size=16),verbose=0);labels=np.array([label for _,label in test]);result=metrics(labels,scores)
    old_matrix=current['confusion_matrix'];matrix=result['confusion_matrix']
    deploy=result['accuracy']>current['accuracy'] and matrix[0][1]<old_matrix[0][1] and result['per_class']['PNEUMONIA']['recall']>=.90
    version=f'densenet121-{selected["view"]}-{stamp}'
    evaluation={'model_version':version,'created_at':datetime.now(timezone.utc).isoformat(),'source':'DenseNet validation-selected experiment; same development test reused','train_images':len(train),'validation_images':len(selection)+len(calibration),'selection_images':len(selection),'calibration_images':len(calibration),'test_images':len(test),'epochs_completed':selected['epochs_completed'],'best_epoch':selected['best_epoch'],**result,'history':selected['history'],'architecture':f'DenseNet121 ImageNet, {selected["view"]} view, {selected["stage"]}, balanced head','parameter_count':final.count_params(),'training_method':'four weighted frozen-feature heads; optional top-block fine-tuning; candidate and operating point chosen using validation only','decision_policy':policy,'selection_metrics':selected['selection_metrics'],'calibration_metrics':actual_calibration,'comparison':{'baseline_version':current['model_version'],'baseline_accuracy':current['accuracy'],'baseline_confusion_matrix':old_matrix,'normal_false_positives_before':old_matrix[0][1],'normal_false_positives_after':matrix[0][1],'pneumonia_false_negatives_before':old_matrix[1][0],'pneumonia_false_negatives_after':matrix[1][0]},'limitations':'Test reused for development; not external validation. Validation split per image, not patient. Softmax scores after operating-point correction are not calibrated diagnostic probabilities.','deployed':bool(deploy),'target_over_90_met':bool(result['accuracy']>.90)}
    write_json(run/'evaluation.json',evaluation)
    with (run/'test_predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle);writer.writerow(['file','actual','predicted','score_normal','score_pneumonia','correct'])
        root=BASE.parent/'dataset_uas_deeplearning'/'chest_xray'
        for (filename,label),row in zip(test,scores):
            guess=int(np.argmax(row));writer.writerow([str(Path(filename).relative_to(root)),LABELS[label],LABELS[guess],float(row[0]),float(row[1]),bool(label==guess)])
    artifact=run/'model_klasifikasi_pneumonia.keras';final.save(artifact)
    metadata={'model_version':version,'class_names':LABELS,'tensorflow_version':tf.__version__,'keras_version':tf.keras.__version__,'model_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),'preprocessing':PREPROCESSING,'architecture':evaluation['architecture'],'decision_policy':policy}
    write_json(run/'model_metadata.json',metadata)
    probe=(np.arange(137*193*3,dtype=np.uint32)%256).astype(np.uint8).reshape(137,193,3)
    x=tf.cast(tf.image.resize(probe,(224,224)),tf.uint8);x=tf.expand_dims(tf.cast(tf.image.resize(x,(180,180)),tf.float32)/255.,0)
    expected=np.asarray(final(x,training=False))[0];restored=tf.keras.models.load_model(artifact,compile=False,safe_mode=True)
    np.testing.assert_allclose(restored(x,training=False)[0],expected,rtol=1e-4,atol=1e-5)
    write_json(run/'inference_reference.json',{'probe':'uint8-arange-137x193x3-v1','scores':expected.tolist()})
    if deploy:
        for name in [artifact.name,'model_metadata.json','inference_reference.json']:
            temporary=BASE/'models'/(name+'.installing');shutil.copyfile(run/name,temporary);temporary.replace(BASE/'models'/name)
        write_json(BASE/'reports'/'local_evaluation.json',evaluation);shutil.copyfile(run/'test_predictions.csv',BASE/'reports'/'test_predictions.csv')
    status('completed' if deploy else 'candidate_not_deployed',model_version=version,test_accuracy=result['accuracy'],deployed=bool(deploy),target_over_90_met=evaluation['target_over_90_met'])
    print('FINAL EVALUATION',json.dumps({k:v for k,v in evaluation.items() if k!='history'},indent=2),flush=True)
    print(f'DEPLOYED={deploy}; RUN={run}',flush=True)


if __name__=='__main__':main()
