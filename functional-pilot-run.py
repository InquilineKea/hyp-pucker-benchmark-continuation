"""Fixed-coordinate Hyp calibration. No external services, credentials, or paid compute."""
import argparse,hashlib,json,os,pathlib,sys,time,datetime,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
G=ROOT/'geom.json'
EXPECTED='e1bf781611738b00373623768a2504886b3672e0effd813d94ec57ef2c7f1531'
assert hashlib.sha256(G.read_bytes()).hexdigest()==EXPECTED
d=json.loads(G.read_text())
methods=[('M06','m06'),('omegaB97X-V','wb97x-v'),('M06-2X','m062x')]
jobs=[{'method':'M06-2X','xc':'m062x','environment':'gas','index':0,'control':True}]
for name,xc in methods:
 for env in (['water'] if name=='M06-2X' else ['gas','water']):
  for idx in [0,1,8]:
   jobs.append({'method':name,'xc':xc,'environment':env,'index':idx,'control':False})
def identity(j):
 return ('control-' if j['control'] else '')+j['method']+'-'+j['environment']+'-'+str(j['index'])
def atomic(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def single(j):
 from pyscf import gto,dft,lib,solvent
 import pyscf
 import numpy as np
 lib.num_threads(3)
 idx=j['index']; point=d['points'][idx]
 mol=gto.M(atom=[(s,tuple(x)) for s,x in zip(d['symbols'],point['xyz'])],basis='def2-svp',unit='Angstrom',charge=0,spin=0,verbose=3,max_memory=3500)
 mf=dft.RKS(mol,xc=j['xc']).density_fit()
 mf.grids.level=4;mf.conv_tol=1e-9;mf.max_cycle=80
 # wb97x-v contains its parameterized VV10 nonlocal term, not D3.
 if mf.do_nlc():mf.nlcgrids.level=2
 if j['environment']=='water':
  mf=solvent.ddCOSMO(mf);mf.with_solvent.eps=78.3553
 sw=mf.with_solvent if j['environment']=='water' else None
 start=time.monotonic()
 energy=mf.kernel()
 result={**j,'label':point['label'],'constraints':point['constraints'],'geom_file_sha256':EXPECTED,'geometry_record_sha256':hashlib.sha256(json.dumps({'symbols':d['symbols'],'xyz':point['xyz']},sort_keys=True,separators=(',',':')).encode()).hexdigest(),'basis':'def2-SVP','method_settings':{'dispersion':'built-in VV10' if mf.do_nlc() else 'none','density_fit':True,'xc_grid_level':4,'nlc_grid_level':2 if mf.do_nlc() else None,'conv_tol':1e-9,'max_cycle':80,'solvent':None if sw is None else {'model':'ddCOSMO','eps':sw.eps,'lebedev_order':sw.lebedev_order,'lmax':sw.lmax},'threads':3,'max_memory_MB':3500},'versions':{'pyscf':pyscf.__version__,'libxc':dft.libxc.libxc_version(),'numpy':np.__version__},'converged':bool(mf.converged),'e_tot_Eh':float(energy),'nbas':mol.nao_nr(),'seconds':time.monotonic()-start,'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'observable':'fixed-coordinate electronic energy, no relaxation or thermal/ensemble correction'}
 atomic(ROOT/(identity(j)+'.json'),result)
 print(json.dumps({k:result[k] for k in ('method','environment','index','converged','e_tot_Eh','seconds')}),flush=True)
p=argparse.ArgumentParser();p.add_argument('--one',type=int);a=p.parse_args()
if a.one is not None:
 single(jobs[a.one]);sys.exit(0)
atomic(ROOT/'jobs.json',jobs)
for i,j in enumerate(jobs):
 key=identity(j);dest=ROOT/(key+'.json')
 if not dest.exists():
  with open(ROOT/(key+'.log'),'w') as log:
   try:
    r=subprocess.run([sys.executable,__file__,'--one',str(i)],stdout=log,stderr=subprocess.STDOUT,timeout=360)
    if r.returncode!=0:raise RuntimeError('process failed '+str(r.returncode))
   except Exception as ex:
    atomic(ROOT/(key+'.failure.json'),{**j,'status':'failed','error':str(ex)})
    print(key,'failed:',str(ex),flush=True)
    if j['control']: break
    continue
 res=json.loads(dest.read_text());print(key,res['converged'],res['e_tot_Eh'],round(res['seconds'],1),flush=True)
 if j['control']:
  delta=(res['e_tot_Eh']-(-647.7250316812565))*627.509474
  atomic(ROOT/'control-check.json',{'delta_kcal_mol':delta,'threshold':0.02,'passed':res['converged'] and abs(delta)<0.02})
  print('control delta kcal/mol',delta,flush=True)
  if not res['converged'] or abs(delta)>=0.02:
   print('Control gate failed; no new jobs launched.',flush=True);break
atomic(ROOT/'finished.json',{'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
