import json,csv
from pathlib import Path
from statistics import mean
root=Path('runs_ablation_k4'); old=Path('runs_wirelessnet_full/grid_all')
configs=['F07','F03','F08','F07','F08','F07','F03']; metrics=['MAE_kbps','RMSE_kbps','MAPE_percent','R2','Acc10_percent']; rows=[]
for i,c in enumerate(configs,1):
 sc=f'SC{i:02d}'
 for name,folder in [('WirelessNet-with-delay',old/c/sc/'throughput'),('WirelessNet-no-delay',root/f'wirelessnet_{c}'/sc/'throughput'),('AFQL-Lite-no-delay',root/'afql_lite_K4'/sc/'throughput')]:
  p=folder/'test_metrics.json'
  if not p.exists(): print('MISSING',sc,name); continue
  m=json.loads(p.read_text()); rows.append(dict(scenario=sc,model=name,parameters=m['parameters'],**{k:m[k] for k in metrics}))
  print(sc,name,'params',m['parameters'],*(f'{k}={m[k]:.5f}' for k in metrics))
if rows:
 with (root/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for name in dict.fromkeys(r['model'] for r in rows):
 sub=[r for r in rows if r['model']==name]
 if len(sub)==7: print('MACRO',name,*(f'{k}={mean(r[k] for r in sub):.5f}' for k in metrics))
