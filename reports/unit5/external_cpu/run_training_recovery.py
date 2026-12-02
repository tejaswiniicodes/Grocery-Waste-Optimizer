from pathlib import Path
import os,sys,json,hashlib,platform,time
os.environ.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--csv',type=Path,required=True);args=parser.parse_args()
r=args.root.resolve();sys.path.insert(0,str(r/'src'))
import pandas as pd,numpy as np,torch,joblib,sklearn,matplotlib
from grocery_optimizer.deep_learning.dataset import DatasetPartitions,MODEL_FEATURES,NUMERIC_FEATURES,CATEGORICAL_FEATURES
from grocery_optimizer.deep_learning.training import train_multitask
from grocery_optimizer.deep_learning.evaluation import evaluate_saved_model
from grocery_optimizer.deep_learning.model import DemandSpoilageNetwork
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=r/'data/processed/unit5/joint_daily_dataset.parquet';c=args.csv.resolve();a=json.loads((s.parent/'joint_dataset_audit.json').read_text());cfg=json.loads((r/'colab/unit5_training_config.json').read_text());assert sha(s)==cfg['dataset']['sha256']
f=pd.read_csv(c,float_precision='round_trip');f['decision_ts']=pd.to_datetime(f.decision_ts,utc=True).dt.tz_convert('Asia/Kolkata');counts={k:int((f.split==k).sum()) for k in ('train','validation','test')};assert counts==cfg['dataset']['partition_rows'];assert len(f)==a['rows'];assert f.origin.eq('synthetic').all();assert not f.duplicated(['store_id','sku_id','decision_ts']).any();assert f.decision_ts.dt.hour.eq(8).all();assert f.demand_label_rows.eq(24).all();assert f.demand_target.ge(0).all();assert f.spoilage_units_target.ge(0).all();assert f.spoilage_units_target.le(f.spoilage_exposure_units).all();assert np.allclose(f.spoilage_rate_target,f.spoilage_units_target/f.spoilage_exposure_units);assert (f.spoilage_target==(f.spoilage_units_target>0).astype(int)).all();assert MODEL_FEATURES==a['feature_names'];assert not a['expiry_and_quarantine_used_as_predictors']
for k in counts:
 g=f[f.split==k];assert int(g.spoilage_target.sum())==a['spoilage_event_positive_counts'][k];assert int(g.spoilage_exposure_units.sum())==a['spoilage_exposure_units'][k];assert int(g.spoilage_units_target.sum())==a['spoilage_positive_units'][k]
for x,y in [('train','validation'),('validation','test')]:assert f[f.split==x].decision_ts.max()+pd.Timedelta(hours=24)<=f[f.split==y].decision_ts.min()
parts=DatasetPartitions(f,MODEL_FEATURES.copy(),NUMERIC_FEATURES.copy(),CATEGORICAL_FEATURES.copy(),a);reports=r/'reports/unit5';reports.mkdir(parents=True,exist_ok=True)
def write(n,o):(reports/n).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
t=time.perf_counter();torch.set_num_threads(2);print('TRAIN',counts,flush=True)
result=train_multitask(parts,r,epochs=cfg['epochs'],batch_size=cfg['batch_size'],seed=cfg['seed']);write('training_result.json',result);print('TRAINED',result,flush=True)
orig=pd.DataFrame.to_parquet
def csv_output(self,path,*args,**kwargs):
 p=Path(path);assert p.name=='test_predictions.parquet';return self.to_csv(p.with_suffix('.csv'),index=False)
pd.DataFrame.to_parquet=csv_output
try:m=evaluate_saved_model(r,parts)
finally:pd.DataFrame.to_parquet=orig
assert m['status']=='complete' and m['rows']==counts;print('METRICS',json.dumps(m),flush=True)
md=r/'outputs/models/unit5';mc=json.loads((md/'model_config.json').read_text());pp=joblib.load(md/'feature_preprocessor.joblib');state=torch.load(md/'demand_spoilage_model.pt',map_location='cpu',weights_only=True);assert all(torch.isfinite(v).all() for v in state.values());model=DemandSpoilageNetwork(mc['input_features'],tuple(mc['hidden_sizes']));model.load_state_dict(state);model.eval();x=pp.transform(parts.split('test')[MODEL_FEATURES]).astype('float32')
with torch.no_grad():d,l=model(torch.as_tensor(x));p=torch.sigmoid(l)
assert d.shape==p.shape==(counts['test'],1);assert torch.isfinite(d).all() and torch.isfinite(p).all();assert (d>=0).all() and ((p>=0)&(p<=1)).all();pred=pd.read_csv(s.parent/'test_predictions.csv');assert np.allclose(d.numpy().ravel()*mc['target_scale_demand_units'],pred.demand_prediction,rtol=1e-5,atol=1e-5);assert np.allclose(p.numpy().ravel(),pred.spoilage_unit_risk,rtol=1e-5,atol=1e-6)
env={'runtime':'ChatGPT sandbox Linux CPU (not Google Colab)','python':platform.python_version(),'device':'cpu','torch':torch.__version__,'threads':torch.get_num_threads(),'dependencies':{'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__,'matplotlib':matplotlib.__version__},'parquet_engine_available':False,'dataset_read':'user-exported CSV; original bundled Parquet checksum independently verified, exact CSV-to-Parquet equality not verified here','prediction_output':'CSV; original evaluator unchanged except runtime output serialization adapter'};write('execution_environment.json',env)
v={'status':'complete','runtime':env['runtime'],'dataset_sha256':sha(s),'dataset_csv_sha256':sha(c),'dataset_rows':len(f),'partition_rows':counts,'training':result,'model_reload':'passed','reload_inference_rows':len(x),'reload_outputs':{'demand_shape':list(d.shape),'spoilage_probability_shape':list(p.shape),'demand_min':float(d.min()),'demand_max':float(d.max()),'spoilage_probability_min':float(p.min()),'spoilage_probability_max':float(p.max())},'held_out_test_metrics':{'demand':m['demand']['model_test'],'spoilage_event':m['spoilage']['event_level_model_test'],'spoilage_per_unit':m['spoilage']['per_unit_model_test']},'threshold_selection':m['spoilage']['threshold_selection'],'elapsed_training_and_evaluation_seconds':time.perf_counter()-t,'data_audit_checks':'split counts, chronology, unique keys, origin, targets, class counts and exposures matched bundled audit; CSV numerical equivalence to parquet not directly tested'};write('recovery_verification.json',v);print('RELOAD PASS',v['elapsed_training_and_evaluation_seconds'],flush=True)
