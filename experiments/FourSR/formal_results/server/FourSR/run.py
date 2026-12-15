"""Single-server entry point. Same invocation can be used after interruption."""
import argparse,subprocess,sys,os
from pathlib import Path
def run(*args):
    cmd=[sys.executable,'-B','-u',*map(str,args)]
    print('+',*cmd,flush=True)
    subprocess.run(cmd,check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--div',type=Path,default=Path('data/DIV2K'))
    p.add_argument('--vimeo',type=Path)
    p.add_argument('--external-only',action='store_true',help='Vimeo is used only as an evaluation domain.')
    p.add_argument('--out',type=Path)
    p.add_argument('--fetch',action='store_true',help='Fetch missing DIV2K files before running.')
    p.add_argument('--stress',action='store_true',help='Additional Q15, Q85 and uncompressed control.')
    p.add_argument('--mode',choices=['smoke','pilot','formal'],default='formal')
    p.add_argument('--vimeo-test',type=int,default=1000,help='0 for every sequence in the official test list.')
    p.add_argument('--seeds',type=int,nargs='+',default=[100])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seed')
    if a.vimeo_test<0:p.error('Negative Vimeo limit')
    if a.external_only and not a.vimeo:p.error('--external-only needs --vimeo')
    if a.mode=='pilot' and a.vimeo and not a.external_only:p.error('Pilot uses only 64 DIV2K images to train.')
    if a.mode=='formal' and a.device=='cpu':print('Warning: formal CPU training will be slow')
    a.div=a.div.resolve()
    if a.vimeo:a.vimeo=a.vimeo.resolve()
    label='mix' if a.vimeo and not a.external_only else 'div'
    out=(a.out or Path('runs')/(a.mode+'_'+label)).resolve()
    os.chdir(Path(__file__).resolve().parent)
    run('check.py','--device',a.device)
    if a.fetch:run('fetch_div2k.py','--div',a.div)
    if a.mode=='formal' and not a.fetch:run('fetch_div2k.py','--div',a.div,'--check-only')
    from data import test_paths
    smoke=a.mode=='smoke'
    extra=['--vimeo',a.vimeo] if a.vimeo else []
    lim=1 if smoke else 0
    test_paths(a.div,None,'dev',lim)
    if not smoke:test_paths(a.div,None,'test')
    if a.vimeo:test_paths(a.div,a.vimeo,'vimeo',1 if smoke else a.vimeo_test)
    base=['--div',a.div,'--out',out,'--device',a.device,'--seeds',*a.seeds]
    run('train.py',*base,'--mode',a.mode,*([] if a.external_only else extra))
    for split in (['dev'] if smoke else ['dev','test'])+(['vimeo'] if a.vimeo else []):
        opts=['--limit',1 if smoke else (a.vimeo_test if split=='vimeo' else 0)]
        if split=='vimeo':opts+=['--compact',*extra]
        if smoke:opts+=['--groups','q25','--ssim','off']
        tag=split if split!='vimeo' or a.vimeo_test==1000 else 'vimeo_'+str(a.vimeo_test or 'all')
        run('evaluate.py',*base,'--split',split,'--tag',tag,*opts)
        if len(a.seeds)>1:run('merge.py','--out',out,'--tag',tag,'--seeds',*a.seeds)
        if a.stress and not smoke and split!='dev':
            more='stress' if split=='test' else tag+'_stress'
            run('evaluate.py',*base,'--split',split,'--tag',more,*opts,'--compact',
                '--arms','full','q_only','--groups','q15','q85','clean','--ssim','off')
            if len(a.seeds)>1:run('merge.py','--out',out,'--tag',more,'--seeds',*a.seeds)
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()

