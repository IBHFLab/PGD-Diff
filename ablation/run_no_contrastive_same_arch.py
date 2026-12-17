"""Same native architecture; zero only intra/inter contrastive losses.

Preserve 0.9 diffusion scaling, optimizer groups, full ESMC and both modalities.
The retained contrastive heads are not supervised in this arm: do not use them
directly for a claimed shared-space retrieval comparison.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,importlib.util,sys,json
B=_PGD_ROOT
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['check','smoke','train','generate'],required=True);p.add_argument('--seed',type=int,default=2025);p.add_argument('--resume',action='store_true');p.add_argument('--n',type=int,default=10000);a=p.parse_args()
 spec=importlib.util.spec_from_file_location('cl_native_runnerAI',_pgd_script_path('run_Figure2C_dual_ablation_server.py'));mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 mod.ROOT=B/'contrastive_loss_ablationAI';setup=mod.setup
 def adapted_setup(args,w,dest):
  Model,kw=setup(args,w,dest);init=Model.__init__
  def initialize(self,*xs,**kwargs):
   init(self,*xs,**kwargs);assert self.use_contrastive
   def zero(*values,**unused):return values[0].sum()*0.0
   self.metric_loss.forward=zero;self.match_loss.forward=zero
  Model.__init__=initialize
  return Model,kw
 mod.setup=adapted_setup
 w=mod.ROOT/f'seed{a.seed}'/'both';w.mkdir(parents=True,exist_ok=True)
 recipe=dict(contrastive_loss_weight_effective=0,architecture_unchanged=True,diffusion_loss_scale=.9,retained_heads_not_contrastively_trained=True,epochs=200,seed=a.seed,ESMC_training='full',reference='original full PGD-Diff',intended_analysis='matched mean-pooled encoder features; any post-hoc alignment fitted on training data only')
 f=w/'loss_ablation_recipeAI.json'
 if f.exists():assert json.loads(f.read_text())==recipe
 else:f.write_text(json.dumps(recipe,indent=2))
 sys.argv=[str(_pgd_script_path('run_Figure2C_dual_ablation_server.py')),'--stage',a.stage,'--arm','both','--epochs','200','--seed',str(a.seed),'--n',str(a.n)]
 if a.resume:sys.argv.append('--resume')
 mod.main()
if __name__=='__main__':main()
