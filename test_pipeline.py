import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from core import geometry, patch, evaluate, iou
import experiment as ex


class MockDetector:
    names = {0:'bottle',1:'mouse',2:'book'}
    def class_id(self, target):
        return next(k for k,v in self.names.items() if v==target)
    def predict(self, images):
        return [np.array([[20,20,180,180,.7 if np.any(im==128) else .8,int(im[0,0,0])]]) for im in images]


def main():
    detector=MockDetector()
    ref=np.array([20.,20.,180.,180.])
    assert np.isclose(iou(ref,ref[None,:])[0],1)
    objects={}
    rows=[]
    for cid,target in detector.names.items():
        image=np.full((200,200,3),cid,dtype=np.uint8)
        objects[target]=(image,ref,.8,{})
        for ratio in ex.RATIOS:
            w,h,x,y,actual=geometry(ref,image.shape,ratio)
            assert len(set(x))==len(set(y))==10 and abs(actual-ratio)<.005
            assert not np.array_equal(patch(image,x[0],y[0],w,h,'checkerboard'),image)
        rows.extend(ex.run_object(detector,target,image,ref,.8,4))
    df=pd.DataFrame(rows)
    assert len(df)==1800 and df.groupby(['object','ratio','pattern']).size().eq(100).all()
    assert np.allclose(df[df.pattern=='gray'].relative_drop,12.5)
    assert evaluate(np.array([[20,20,180,180,.1,0]]),ref,0,detector.names)['status']=='not_detected'
    assert evaluate(np.array([[20,20,180,180,.8,1]]),ref,0,detector.names)['status']=='misclassified'
    assert evaluate(np.empty((0,6)),ref,0,detector.names)['status']=='not_detected'
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        ex.DPI=80
        ex.maps(df,objects,out)
        summary=ex.summarize(df,['object','ratio','pattern'])
        threshold=pd.DataFrame([{'object':o,'threshold':t,'failure_rate':0} for o in objects for t in ex.THRESHOLDS])
        ex.plots(df,summary,threshold,out)
        cases=ex.example_images(df,objects,out)
        verification=ex.verify(detector,cases,objects)
        assert len(summary)==18 and verification.consistent.all()
        assert len(list(out.glob('*.png')))==12
    print('PASS: 1800 synthetic trials, 18 conditions, figures and verification.')


if __name__=='__main__':
    main()
