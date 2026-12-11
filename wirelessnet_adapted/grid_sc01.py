"""Sequential, validation-only SC01 grid; evaluate the selected checkpoint once."""
import csv, itertools, json, math, subprocess, sys
from pathlib import Path

ROOT=Path('runs_wirelessnet/grid_SC01_v2')
REF='checkpoints_journal_afql_v3_seed42'

def command(out,h,loss,lr):
    return [sys.executable,'-u','-m','wirelessnet_adapted.run','--reference',REF,'--scenario','SC01','--device','cuda','--hidden-dim',str(h),'--loss',loss,'--lr',str(lr),'--epochs','120','--patience','15','--output',str(out)]

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,(h,loss,lr) in enumerate(itertools.product((64,512),('mae','mape'),(.0007,.001)),1):
        tag=f'W{i:02d}'; out=ROOT/tag; dest=out/'SC01/throughput'; metric=dest/'validation_metrics.json'; protocol=dest/'validation_protocol.json'
        print(f'\n===== {tag} h={h} loss={loss} lr={lr} =====',flush=True)
        if not (metric.is_file() and protocol.is_file()):
            if dest.exists(): raise RuntimeError(f'Incomplete {dest}; move it aside before restarting (do not delete checkpoints blindly)')
            out.mkdir(parents=True,exist_ok=True)
            with (out/'train.log').open('w') as log:
                proc=subprocess.Popen(command(out,h,loss,lr)+['--validation-only'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    print(line,end='',flush=True); log.write(line); log.flush()
                if proc.wait(): raise RuntimeError(f'{tag} failed; see {out}/train.log')
        m=json.loads(metric.read_text()); p=json.loads(protocol.read_text()); assert (p['hidden_dim'],p['loss'],p['lr'],p['epochs'],p['patience'])==(h,loss,lr,120,15)
        if not all(math.isfinite(m[k]) for k in ('MAE_kbps','MAPE_percent','Acc20_percent','R2')): raise RuntimeError(f'Nonfinite validation metrics {tag}')
        rows.append(dict(id=tag,hidden_dim=h,loss=loss,lr=lr,**m))
        with (ROOT/'validation_grid.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Predeclared common ranking, not loss-specific or test-specific.
    rows.sort(key=lambda r:(-r['Acc20_percent'],r['MAE_kbps'],r['id']))
    winner=rows[0]; (ROOT/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
    print('WINNER (validation Acc@20%, then MAE):',json.dumps(winner),flush=True)
    out=ROOT/winner['id']
    subprocess.run(command(out,winner['hidden_dim'],winner['loss'],winner['lr'])+['--evaluate-only'],check=True)
    print('Final comparison:',out/'comparison.csv',flush=True)

if __name__=='__main__': main()
