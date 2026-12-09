"""Registration regression tests: preserve good seeds, fallback search and provenance."""
import hashlib,json
import numpy as np
import pytest
from augenblick.eval import mesh

def points():
 rng=np.random.default_rng(42)
 return rng.normal(size=(180,3))*[1.,.55,.18]

def simple_search(monkeypatch):
 monkeypatch.setattr(mesh,'DECRUFT_PERCENTILES',(100.,))
 monkeypatch.setattr(mesh,'ORIENTATIONS',[np.eye(3)])
 monkeypatch.setattr(mesh,'REFINE_CANDIDATES',1)

def test_unrefined_good_pose_survives_icp_drift(monkeypatch):
 simple_search(monkeypatch)
 monkeypatch.setattr(mesh,'_icp',lambda *a,**k:(1.,np.eye(3),np.array([8.,0.,0.])))
 p=points();initial=mesh.Transform(1.,np.eye(3),np.zeros(3))
 result=mesh.fit_transform(p,p,initial_transforms=[initial])
 np.testing.assert_allclose(result.apply(p),p,atol=1e-12)

def test_supplied_pose_recovers_when_pca_has_no_candidate(monkeypatch):
 monkeypatch.setattr(mesh,'ORIENTATIONS',[])
 p=points();r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
 initial=mesh.Transform(2.,r,np.array([4.,-3.,2.]));q=initial.apply(p)
 result=mesh.fit_transform(p,q,initial_transforms=[initial])
 np.testing.assert_allclose(result.apply(p),q,atol=1e-10)

def test_bad_seed_cannot_replace_better_pca_objective(monkeypatch):
 simple_search(monkeypatch)
 p=points();q=p+[.4,-.2,.1];baseline=mesh.fit_transform(p,q)
 result=mesh.fit_transform(p,q,initial_transforms=[mesh.Transform(1.,np.eye(3),np.array([50.,0.,0.]))])
 assert mesh._symmetric_chamfer(q,result.apply(p))<=mesh._symmetric_chamfer(q,baseline.apply(p))+1e-12

@pytest.mark.parametrize('scale,rotation,translation',[
 (-1.,np.eye(3),np.zeros(3)),(float('nan'),np.eye(3),np.zeros(3)),
 (1.,np.diag([-1.,1.,1.]),np.zeros(3)),(1.,np.eye(3)*2,np.zeros(3)),
 (1.,np.eye(2),np.zeros(3)),(1.,np.eye(3),np.array([0.,float('inf'),0.])),
 (1.,np.eye(3),np.zeros(2))])
def test_invalid_initial_pose_rejected(scale,rotation,translation):
 with pytest.raises(ValueError):mesh.validate_transform(mesh.Transform(scale,rotation,translation))

def test_rigid_mode_does_not_silently_accept_scale():
 with pytest.raises(ValueError,match='unit-scale'):
  mesh.fit_transform(points(),points(),rigid=True,initial_transforms=[mesh.Transform(2.,np.eye(3),np.zeros(3))])

def test_cli_initials_bind_input_bytes_and_scale(tmp_path):
 a=tmp_path/'a.ply';b=tmp_path/'b.obj';a.write_bytes(b'original mesh');b.write_bytes(b'reference')
 p=tmp_path/'initials.json';payload={'source_sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'reference_sha256':hashlib.sha256(b.read_bytes()).hexdigest(),'scale_ours':1.,'transforms':[{'scale':1.,'rotation':np.eye(3).tolist(),'translation':[0,0,0]}]};p.write_text(json.dumps(payload))
 assert len(mesh.load_initial_transforms(p,a,b))==1
 with pytest.raises(ValueError,match='gauge'):mesh.load_initial_transforms(p,a,b,scale_ours=1000.)
 a.write_bytes(b'different specimen')
 with pytest.raises(ValueError,match='source_sha256'):mesh.load_initial_transforms(p,a,b)
 a.write_bytes(b'original mesh');b.write_bytes(b'new GT')
 with pytest.raises(ValueError,match='reference_sha256'):mesh.load_initial_transforms(p,a,b)

def test_no_align_and_initials_are_incompatible():
 with pytest.raises(SystemExit) as exc:
  mesh.main(['--ours','unused','--reference','unused','--no-align','--initial-transforms','unused'])
 assert exc.value.code==2
