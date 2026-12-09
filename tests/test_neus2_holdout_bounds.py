"""Held-out silhouette changes must not affect reconstruction inputs."""
import json,subprocess,sys,os
from pathlib import Path
from PIL import Image,ImageDraw
from augenblick.reconstruction.base import LIBS_DIR
from augenblick.eval.split import write_split
LIB=LIBS_DIR/'neus2'
def prep(root,out,*extra):
 p=subprocess.run([sys.executable,str(LIB/'prepare.py'),'-s',str(root),'-m',str(out),'--eval',*extra],cwd=LIB,capture_output=True,text=True,env={**os.environ,'SLURM_CPUS_PER_TASK':'2'})
 assert p.returncode==0,p.stderr
 return json.loads((out/'neus2/normalization.json').read_text())
def test_heldout_masks_do_not_change_training_inputs(ring_scene,tmp_path):
 root=ring_scene(n_views=16);write_split(root);split=json.loads((root/'split.json').read_text());before=tmp_path/'before';after=tmp_path/'after';a=prep(root,before)
 for stem in split['test']:
  path=root/'masks'/(stem+'.png');im=Image.open(path).convert('L');ImageDraw.Draw(im).ellipse((20,4,144,112),fill=255);im.save(path)
 b=prep(root,after)
 assert a['radius']==b['radius'];assert a['r_mask']==b['r_mask'];assert a['centre']==b['centre']
 assert (before/'neus2/scene/transforms_train.json').read_bytes()==(after/'neus2/scene/transforms_train.json').read_bytes()
 aa=before/'neus2/scene/images';bb=after/'neus2/scene/images'
 assert sorted(p.name for p in aa.iterdir())==sorted(stem+'.png' for stem in split['train'])
 for p in aa.iterdir():assert p.read_bytes()==(bb/p.name).read_bytes()
