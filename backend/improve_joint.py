"""Validation-selected ensembles with a strict no-worse-NORMAL promotion rule."""
import csv
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from train_local import LABELS, PREPROCESSING, dataset, write_json
from improve_model import metrics


def cutoff_at_normal_budget(labels, logits, normal_fp_budget):
    labels=np.asarray(labels);logits=np.asarray(logits)
    if logits.shape!=(len(labels),2) or not np.isfinite(logits).all() or not all(np.any(labels==i) for i in (0,1)):
        raise ValueError('Two-class labels and finite two-column logits are required')
    if normal_fp_budget<0:raise ValueError('False-positive budget must be nonnegative')
    margins=logits[:,1].astype(np.float64)-logits[:,0].astype(np.float64)
    distinct=np.unique(margins)
    points=np.unique(np.concatenate(([distinct[0]-1,0.,distinct[-1]+1],(distinct[:-1]+distinct[1:])/2)))
    guesses=margins[:,None]>=points[None,:]
    fp=guesses[labels==0].sum(axis=0);fn=(~guesses[labels==1]).sum(axis=0)
    feasible=np.flatnonzero(fp<=normal_fp_budget)
    order=np.lexsort((np.abs(points[feasible]),fp[feasible],fn[feasible]))
    index=feasible[order[0]];cutoff=float(points[index])
    result=metrics(labels,np.eye(2)[guesses[:,index].astype(int)])
    return cutoff,result


def qualifies(candidate,baseline):
    matrix=candidate['confusion_matrix'];old=baseline['confusion_matrix']
    return candidate['accuracy']>.90 and matrix[0][1]<=old[0][1] and matrix[1][0]<old[1][0]


def blend_numpy(source,weights,mode):
    values=[]
    for name,weight in weights.items():
        raw=source[name]
        value=tf.nn.softmax(raw).numpy() if mode=='probability' else raw
        values.append(value*np.float32(weight))
    pooled=np.sum(values,axis=0)
    return np.log(np.clip(pooled,1e-7,1.)) if mode=='probability' else pooled


def blend_model(raw_models,weights,mode,name='ensemble_raw_logits'):
    inputs=tf.keras.Input((180,180,3))
    values=[]
    for index,(member,weight) in enumerate(weights.items()):
        value=raw_models[member](inputs,training=False)
        if mode=='probability':value=tf.keras.layers.Softmax(name=f'member_probability_{index}')(value)
        values.append(tf.keras.layers.Rescaling(weight,name=f'member_weight_{index}')(value))
    pooled=tf.keras.layers.Add(name='pooled_evidence')(values) if len(values)>1 else values[0]
    if mode=='probability':pooled=tf.keras.ops.log(tf.keras.ops.clip(pooled,1e-7,1.))
    return tf.keras.Model(inputs,pooled,name=name)


def add_operating_point(raw_model,cutoff):
    inputs=tf.keras.Input((180,180,3),name='serving_input')
    logits=raw_model(inputs,training=False)
    shifted=tf.keras.layers.Dense(2,kernel_initializer=tf.keras.initializers.Identity(),bias_initializer=tf.keras.initializers.Constant([cutoff/2,-cutoff/2]),trainable=False,name='fixed_validation_operating_point')(logits)
    return tf.keras.Model(inputs,tf.keras.layers.Softmax(name='class_scores')(shifted),name='pneumoscan_joint_guard_ensemble')


def main():
    tf.config.threading.set_intra_op_parallelism_threads(min(8,os.cpu_count() or 4))
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(4041)
    started=time.time();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run=BASE/'reports'/f'training-joint-{stamp}';run.mkdir(parents=True)
    source_run=BASE/'reports'/'training-densenet-20261221T220743Z'
    mobile_run=BASE/'reports'/'training-transfer-20261221T214827Z'
    current=json.loads((BASE/'reports'/'local_evaluation.json').read_text(encoding='utf-8'))
    source_evaluation=json.loads((source_run/'evaluation.json').read_text(encoding='utf-8'))
    if current['model_version']!=source_evaluation['model_version']:
        raise RuntimeError('Active baseline changed; specify a fresh experiment instead of overwriting it')
    backup=run/'baseline';backup.mkdir()
    for name in ['model_klasifikasi_pneumonia.keras','model_metadata.json','inference_reference.json']:
        shutil.copyfile(BASE/'models'/name,backup/name)
    for name in ['local_evaluation.json','test_predictions.csv','live_api_test.json','PERBANDINGAN_MODEL.md']:
        if (BASE/'reports'/name).exists():shutil.copyfile(BASE/'reports'/name,backup/name)
    def status(phase,**extra):
        write_json(BASE/'reports'/'training_status.json',{'phase':phase,'epoch':0,'steps_per_epoch':0,'elapsed_seconds':round(time.time()-started),'run_directory':str(run),'history':[],**extra})
    status('preparing_joint_guard_experiment')
    manifest=json.loads((source_run/'split_manifest.json').read_text(encoding='utf-8'))
    if manifest!=json.loads((mobile_run/'split_manifest.json').read_text(encoding='utf-8')):
        raise ValueError('Cached sources have different sample ordering')
    write_json(run/'split_manifest.json',manifest)
    selection,calibration,test=[manifest[name] for name in ['selection','calibration','test']]
    labels={name:np.array([y for _,y in manifest[name]]) for name in ['selection','calibration']}
    raw_models={};cache={name:{} for name in ['selection','calibration']}
    fine=tf.keras.models.load_model(source_run/'fine_best.keras',compile=False,safe_mode=True)
    raw_models['fine']=fine
    class PredictionProgress(tf.keras.callbacks.Callback):
        def on_predict_batch_end(self,batch,logs=None):
            if batch%15==0:print(f'VALIDATION FEATURES batch {batch+1}',flush=True)
    for name,samples in [('selection',selection),('calibration',calibration)]:
        status('predicting_validation_sources',subset=name)
        cache[name]['fine']=fine.predict(dataset(samples,batch_size=16),verbose=0,callbacks=[PredictionProgress()])
    cutoff_old=current['decision_policy']['logit_margin_cutoff']
    def baseline_metrics(name):
        logits=cache[name]['fine']+np.array([cutoff_old/2,-cutoff_old/2],dtype=np.float32)
        return metrics(labels[name],logits)
    old_selection=baseline_metrics('selection');old_calibration=baseline_metrics('calibration')
    if old_calibration['confusion_matrix']!=current['calibration_metrics']['confusion_matrix']:
        raise RuntimeError('Baseline validation predictions do not match the deployed experiment')
    fp_selection=old_selection['confusion_matrix'][0][1];fp_calibration=old_calibration['confusion_matrix'][0][1]
    print('NORMAL FP BUDGETS',fp_selection,fp_calibration,flush=True)
    frozen=tf.keras.models.load_model(source_run/'frozen_logits.keras',compile=False,safe_mode=True)
    plain_extractor=frozen.get_layer('plain_feature_extractor')
    base=plain_extractor.get_layer('densenet121')
    inputs=tf.keras.Input((180,180,3),name='source_image')
    plain_features=plain_extractor(inputs,training=False)
    image=tf.keras.layers.Resizing(224,224)(inputs)
    image=tf.keras.layers.LayerNormalization(axis=[1,2,3],center=False,scale=False,epsilon=1e-4)(image)
    image=tf.keras.layers.Activation('tanh')(image)
    image=tf.keras.layers.Rescaling(.5,.5)(image)
    image=tf.keras.layers.Normalization(mean=[.485,.456,.406],variance=[.229**2,.224**2,.225**2])(image)
    contrast_features=base(image,training=False)
    fused_features=tf.keras.layers.Concatenate()([plain_features,contrast_features])
    dense_features={}
    for view in ['plain','contrast']:
        with np.load(source_run/f'{view}_features.npz') as values:dense_features[view]={name:values[name] for name in ['selection','calibration']}
    dense_features['fused']={name:np.concatenate([dense_features['plain'][name],dense_features['contrast'][name]],axis=1) for name in ['selection','calibration']}
    tensors={'plain':plain_features,'contrast':contrast_features,'fused':fused_features}
    for member,view,filename in [('plain','plain','plain_mlp.keras'),('contrast','contrast','contrast_mlp.keras'),('fused','fused','fused_mlp.keras'),('linear','plain','plain_linear.keras')]:
        head=tf.keras.models.load_model(source_run/filename,compile=False)
        raw_models[member]=tf.keras.Model(inputs,head(tensors[view],training=False),name=f'raw_dense_{member}')
        for name in cache:cache[name][member]=np.asarray(head(dense_features[view][name],training=False))
    mobile=tf.keras.models.load_model(mobile_run/'model_klasifikasi_pneumonia.keras',compile=False)
    mobile_extractor=mobile.get_layer('mobilenet_feature_extractor')
    mobile_head=tf.keras.models.load_model(mobile_run/'balanced_mlp.keras',compile=False)
    raw_models['mobile']=tf.keras.Model(inputs,mobile_head(mobile_extractor(inputs),training=False),name='raw_mobile')
    with np.load(mobile_run/'features.npz') as values:
        for name in cache:cache[name]['mobile']=np.asarray(mobile_head(values[name],training=False))
    specs=[{'mode':'logit','weights':{name:1.}} for name in raw_models]
    for other in ['plain','contrast','fused','linear','mobile']:
        for weight in [.5,.7,.85,.95]:
            for mode in ['logit','probability']:specs.append({'mode':mode,'weights':{'fine':weight,other:1-weight}})
    for weights in [{'fine':.6,'contrast':.2,'mobile':.2},{'fine':.75,'contrast':.125,'mobile':.125},{'fine':.5,'plain':.25,'contrast':.25},{'fine':.6,'contrast':.2,'fused':.2}]:
        for mode in ['logit','probability']:specs.append({'mode':mode,'weights':weights})
    write_json(run/'experiment_protocol.json',{'candidate_specs':specs,'selection_normal_false_positive_budget':fp_selection,'calibration_normal_false_positive_budget':fp_calibration,'selection_goal':'maximize pneumonia recall without exceeding baseline NORMAL FP; ties prefer fewer FP, fewer members, more weight on active fine-tuned model','deployment_gate':{'accuracy_greater_than':.90,'normal_fp_at_most':current['confusion_matrix'][0][1],'pneumonia_fn_less_than':current['confusion_matrix'][1][0]},'test_used_for_selection':False})
    status('selecting_joint_ensemble')
    candidates=[]
    for index,spec in enumerate(specs):
        raw=blend_numpy(cache['selection'],spec['weights'],spec['mode'])
        cutoff,result=cutoff_at_normal_budget(labels['selection'],raw,fp_selection)
        candidates.append({'index':index,**spec,'selection_cutoff':cutoff,'selection_metrics':result})
    def rank(item):
        matrix=item['selection_metrics']['confusion_matrix']
        return (-matrix[1][0],-matrix[0][1],-len(item['weights']),item['weights'].get('fine',0),item['mode']=='logit')
    selected=max(candidates,key=rank)
    print('SELECTED VALIDATION ENSEMBLE',json.dumps(selected),flush=True)
    calibration_raw=blend_numpy(cache['calibration'],selected['weights'],selected['mode'])
    cutoff,cal_result=cutoff_at_normal_budget(labels['calibration'],calibration_raw,fp_calibration)
    raw_model=blend_model(raw_models,selected['weights'],selected['mode'])
    final=add_operating_point(raw_model,cutoff)
    status('verifying_joint_calibration')
    actual_cal=metrics(labels['calibration'],final.predict(dataset(calibration,batch_size=16),verbose=0,callbacks=[PredictionProgress()]))
    if actual_cal['confusion_matrix'][0][1]>fp_calibration:
        raise RuntimeError('Exported graph violates the NORMAL validation budget')
    # Calibration has to be at least as good as baseline before touching test.
    calibration_eligible=actual_cal['confusion_matrix'][1][0]<=old_calibration['confusion_matrix'][1][0]
    policy={'method':'pneumonia_recall_at_fixed_normal_fp_budget','logit_margin_cutoff':cutoff,'raw_pneumonia_threshold':float(1/(1+np.exp(-np.clip(cutoff,-700,700)))),'embedded_in_model':True,'implementation':'fixed nontrainable logit projection and softmax','calibration_images':len(calibration),'minimum_calibration_pneumonia_recall':old_calibration['per_class']['PNEUMONIA']['recall'],'calibration_normal_false_positive_budget':fp_calibration,'selection_objective':'maximize PNEUMONIA recall without raising baseline NORMAL false positives','clinical_threshold':False}
    locked={'selected_candidate':selected,'calibration_metrics':actual_cal,'baseline_selection_metrics':old_selection,'baseline_calibration_metrics':old_calibration,'decision_policy':policy,'calibration_eligible':bool(calibration_eligible),'candidates':candidates,'test_used_for_candidate_or_threshold_selection':False}
    write_json(run/'selection_locked.json',locked);print('CALIBRATION',json.dumps(actual_cal),'ELIGIBLE',calibration_eligible,flush=True)
    if not calibration_eligible:
        status('candidate_not_deployed',reason='calibration_not_improved');print('BASELINE RETAINED: calibration constraint failed',flush=True);return
    status('evaluating_locked_joint_candidate')
    scores=final.predict(dataset(test,batch_size=16),verbose=0,callbacks=[PredictionProgress()]);actual=np.array([y for _,y in test]);result=metrics(actual,scores)
    deploy=qualifies(result,current);matrix=result['confusion_matrix'];old=current['confusion_matrix'];version=f'joint-ensemble-{stamp}'
    members=', '.join(f'{name}:{weight:.3f}' for name,weight in selected['weights'].items())
    evaluation={'model_version':version,'created_at':datetime.now(timezone.utc).isoformat(),'source':'validation-selected joint-constraint ensemble; reused development test','train_images':current['train_images'],'validation_images':current['validation_images'],'selection_images':len(selection),'calibration_images':len(calibration),'test_images':len(test),'epochs_completed':0,'best_epoch':0,**result,'history':[],'architecture':f'{selected["mode"]} ensemble ({members})','training_method':'reuse trained CNN checkpoints; validation-only ensemble and operating point selection','ensemble_members':selected['weights'],'ensemble_mode':selected['mode'],'parameter_count':final.count_params(),'decision_policy':policy,'selection_metrics':selected['selection_metrics'],'calibration_metrics':actual_cal,'comparison':{'baseline_version':current['model_version'],'baseline_accuracy':current['accuracy'],'baseline_confusion_matrix':old,'normal_false_positives_before':old[0][1],'normal_false_positives_after':matrix[0][1],'pneumonia_false_negatives_before':old[1][0],'pneumonia_false_negatives_after':matrix[1][0]},'limitations':'Same development test reused repeatedly; no external or prospective clinical validation. Validation split per image, not patient. Scores are not calibrated clinical probabilities.','deployed':bool(deploy),'target_over_90_met':bool(result['accuracy']>.90),'joint_constraints_met':bool(deploy)}
    write_json(run/'evaluation.json',evaluation)
    root=BASE.parent/'dataset_uas_deeplearning'/'chest_xray'
    with (run/'test_predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle);writer.writerow(['file','actual','predicted','score_normal','score_pneumonia','correct'])
        for (filename,label),row in zip(test,scores):
            guess=int(np.argmax(row));writer.writerow([str(Path(filename).relative_to(root)),LABELS[label],LABELS[guess],float(row[0]),float(row[1]),bool(guess==label)])
    artifact=run/'model_klasifikasi_pneumonia.keras';final.save(artifact)
    write_json(run/'model_metadata.json',{'model_version':version,'class_names':LABELS,'tensorflow_version':tf.__version__,'keras_version':tf.keras.__version__,'model_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),'preprocessing':PREPROCESSING,'architecture':evaluation['architecture'],'decision_policy':policy})
    probe=(np.arange(137*193*3,dtype=np.uint32)%256).astype(np.uint8).reshape(137,193,3)
    x=tf.cast(tf.image.resize(probe,(224,224)),tf.uint8);x=tf.expand_dims(tf.cast(tf.image.resize(x,(180,180)),tf.float32)/255.,0)
    expected=np.asarray(final(x,training=False))[0];restored=tf.keras.models.load_model(artifact,compile=False,safe_mode=True)
    np.testing.assert_allclose(restored(x,training=False)[0],expected,rtol=1e-4,atol=1e-5)
    write_json(run/'inference_reference.json',{'probe':'uint8-arange-137x193x3-v1','scores':expected.tolist()})
    if deploy:
        for name in [artifact.name,'model_metadata.json','inference_reference.json']:
            temporary=BASE/'models'/(name+'.installing');shutil.copyfile(run/name,temporary);temporary.replace(BASE/'models'/name)
        write_json(BASE/'reports'/'local_evaluation.json',evaluation);shutil.copyfile(run/'test_predictions.csv',BASE/'reports'/'test_predictions.csv')
    status('completed' if deploy else 'candidate_not_deployed',model_version=version,deployed=bool(deploy),test_accuracy=result['accuracy'])
    print('FINAL RESULT',json.dumps(evaluation,indent=2),flush=True)
    print(f'DEPLOYED={deploy}; RUN={run}',flush=True)


if __name__=='__main__':main()
