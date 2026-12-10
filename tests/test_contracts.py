import copy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'fixtures/sphere_smoke_v1/dataset'
ASSET=ROOT/'fixtures/sphere_smoke_v1/asset'
sys.path.insert(0,str(ROOT))
from t3dgs.data import Dataset,safe_path,split_name
from t3dgs.asset import load_asset,validate_arrays

class Contracts(unittest.TestCase):
    def test_dataset_and_material_aovs(self):
        d=Dataset(DATA);self.assertEqual(d.validate()['frames'],24)
        image=d.load(d.frames('train')[0]);valid=image['valid_surface'][...,0]>.5
        np.testing.assert_allclose(image['albedo'][valid].mean(0),[.45,.2,.08],atol=1e-4)
        self.assertAlmostEqual(float(image['roughness'][valid].mean()),.35,places=4)
        radial=image['position_ws'][valid]
        radial=radial/np.linalg.norm(radial,axis=-1,keepdims=True)
        self.assertGreater(float((radial*image['normal_ws'][valid]).sum(-1).mean()),.99)
    def test_reject_split_leakage(self):
        d=Dataset(DATA)
        next(f for f in d.manifest['frames'] if f['split']=='test_light')['split']='train'
        with self.assertRaises(ValueError):d.validate()
    def test_reject_wrong_camera(self):
        d=Dataset(DATA)
        d.manifest['cameras']['c000']['camera_to_world_cv'][0][3]+=1
        with self.assertRaises(ValueError):d.validate()
    def test_reject_paths_outside_dataset(self):
        with self.assertRaises(ValueError):safe_path(ROOT/'data','../AGENTS.md')
    def test_asset_and_invalid_raw_parameters(self):
        arrays,meta=load_asset(ASSET)
        self.assertEqual(meta['count'],1024)
        arrays['scale'][0,0]=-1
        with self.assertRaises(ValueError):validate_arrays(arrays)
    def test_checksum_detects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            for file in ASSET.iterdir():shutil.copy(file,tmp)
            with (Path(tmp)/'gaussians.npz').open('ab') as out:out.write(b'corruption')
            with self.assertRaises(ValueError):load_asset(tmp)
    def test_no_validation_test_mix_in_train(self):
        self.assertEqual(split_name('val','test'),'unused')
        self.assertEqual(split_name('train','test'),'test_light')
        self.assertEqual(split_name('test','train'),'test_view')

if __name__=='__main__':unittest.main()
