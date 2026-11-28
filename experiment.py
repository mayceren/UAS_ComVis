import argparse
from pathlib import Path
from datetime import datetime
from itertools import product
import shutil
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
from core import (Detector, RATIOS, PATTERNS, GRID, THRESHOLD, MATCH_IOU, baseline, iou,
                  geometry, patch, evaluate, status_at, annotated_pair, digest, save_json, load_json)

THRESHOLDS = (0.10, 0.25, 0.40, 0.50, 0.60, 0.75)
DPI = 300


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--captures', default='captures')
    p.add_argument('--output', default='results')
    p.add_argument('--objects', nargs=3, default=['bottle','mouse','book'], choices=['bottle','mouse','book','keyboard'])
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--weights', default='yolo11n.pt')
    p.add_argument('--preview', action='store_true')
    return p.parse_args()


def prepare(root, target, detector):
    path = root / f'{target}.png'
    meta = load_json(root / f'{target}.json')
    if digest(path) != meta['image_sha256']:
        raise ValueError(f'Image hash mismatch: {target}')
    if meta['inference']['weights_sha256'] != detector.config['weights_sha256'] or meta['inference']['imgsz'] != detector.config['imgsz']:
        raise ValueError(f'Model or image size differs from capture: {target}')
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    detector.warmup(image)
    det = detector.predict([image])[0]
    row = baseline(det, detector.class_id(target))
    if row is None or row[4] < .5:
        raise ValueError(f'Baseline too low: {target}; recapture.')
    ref = row[:4].copy()
    if iou(meta['bbox'], ref[None,:])[0] < .95 or abs(float(row[4])-meta['confidence']) > .01:
        raise ValueError(f'Baseline differs from capture: {target}. Use same model/settings and recapture.')
    for ratio in RATIOS:
        geometry(ref, image.shape, ratio)
    return image, ref, float(row[4]), meta


def run_object(detector, target, image, ref, base, batch, preview=False):
    records = []
    cid = detector.class_id(target)
    for ratio, pattern in product(RATIOS, PATTERNS):
        pw, ph, xs, ys, actual = geometry(ref, image.shape, ratio)
        positions = [(r,c,int(x),int(y)) for r,y in enumerate(ys) for c,x in enumerate(xs)]
        for start in range(0,len(positions),batch):
            chunk = positions[start:start+batch]
            images = [patch(image,x,y,pw,ph,pattern) for r,c,x,y in chunk]
            outputs = detector.predict(images)
            for (r,c,x,y), detections in zip(chunk, outputs):
                row = evaluate(detections,ref,cid,detector.names)
                drop = base-row['target_confidence']
                records.append(dict(object=target,ratio=ratio,pattern=pattern,row=r,col=c,
                    x=x,y=y,patch_width=pw,patch_height=ph,actual_ratio=actual,
                    baseline_confidence=base,drop=drop,relative_drop=100*drop/base,**row))
            if preview:
                a,b = annotated_pair(image,ref,target,base,images[-1],records[-1])
                cv2.imshow('Sliding window experiment (Q to cancel)', np.hstack((a,b)))
                if cv2.waitKey(1)&255 in (ord('q'),27):
                    raise KeyboardInterrupt
        print(f'{target:9} | {ratio:.0%} | {pattern:12} | {len(records)}/600',flush=True)
    return records


def summarize(df, group):
    return df.groupby(group,sort=False).agg(n=('status','size'),baseline=('baseline_confidence','first'),
        mean_confidence=('target_confidence','mean'),median_confidence=('target_confidence','median'),
        min_confidence=('target_confidence','min'),std_confidence=('target_confidence','std'),
        mean_drop=('drop','mean'),mean_relative_drop=('relative_drop','mean'),
        max_relative_drop=('relative_drop','max'),mean_predicted_iou=('predicted_iou','mean'),
        correct=('status',lambda x:(x=='correct').sum()),misclassified=('status',lambda x:(x=='misclassified').sum()),
        not_detected=('status',lambda x:(x=='not_detected').sum()),improved=('drop',lambda x:(x<0).sum())).reset_index()


def savefig(fig,path):
    fig.savefig(path,dpi=DPI,bbox_inches='tight')
    plt.close(fig)


def maps(df, objects, out):
    maxdrop=max(.001,df['drop'].max())
    mindrop=min(-.001,df['drop'].min())
    norm=TwoSlopeNorm(vmin=mindrop,vcenter=0,vmax=maxdrop)
    for target,(image,ref,base,meta) in objects.items():
        sub=df[df.object==target]
        for metric in ('target_confidence','drop','overlay'):
            fig, axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
            for i,pattern in enumerate(PATTERNS):
                for j,ratio in enumerate(RATIOS):
                    ax=axes[i,j]
                    g=sub[(sub.pattern==pattern)&(sub.ratio==ratio)].sort_values(['row','col'])
                    values=g['target_confidence' if metric=='target_confidence' else 'drop'].to_numpy().reshape(GRID,GRID)
                    if metric=='overlay':
                        x=g.x.to_numpy().reshape(GRID,GRID)[0]+g.patch_width.iloc[0]/2
                        y=g.y.to_numpy().reshape(GRID,GRID)[:,0]+g.patch_height.iloc[0]/2
                        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                        artist=ax.pcolormesh(x,y,values,cmap='coolwarm',norm=norm,alpha=.68,shading='nearest')
                        ax.add_patch(Rectangle(ref[:2],ref[2]-ref[0],ref[3]-ref[1],fill=False,edgecolor='lime',linewidth=1))
                        ax.set_xlim(0,image.shape[1]);ax.set_ylim(image.shape[0],0)
                    elif metric=='drop':
                        artist=ax.imshow(values,cmap='coolwarm',norm=norm)
                    else:
                        artist=ax.imshow(values,cmap='RdYlGn',vmin=0,vmax=1)
                    ax.set_title(f'{pattern} | {ratio:.0%}')
                    if metric!='overlay':
                        ax.set_xlabel('Column');ax.set_ylabel('Row')
            fig.colorbar(artist,ax=axes,label='Target confidence' if metric=='target_confidence' else 'Confidence drop')
            fig.suptitle(f'{target} | baseline {base:.4f} | {metric}')
            savefig(fig,out/f'{target}_{metric}.png')


def plots(df, summary, threshold, out):
    fig, axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,(obj,g) in zip(axes,summary.groupby('object',sort=False)):
        for pattern,h in g.groupby('pattern'):
            ax.plot(h.ratio*100,h.mean_relative_drop,marker='o',label=pattern)
        ax.set(title=obj,xlabel='Patch area (%)',ylabel='Mean relative drop (%)',xticks=[10,15,20]);ax.legend();ax.grid(alpha=.25)
    savefig(fig,out/'size_pattern_comparison.png')
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,(obj,g) in zip(axes,df.groupby('object',sort=False)):
        labels=[]; values=[]
        for ratio,pattern in product(RATIOS,PATTERNS):
            labels.append(f'{ratio:.0%}\n{pattern[:4]}')
            values.append(g[(g.ratio==ratio)&(g.pattern==pattern)].target_confidence)
        ax.boxplot(values);ax.set_xticks(range(1,7),labels);ax.set_ylim(0,1);ax.set_title(obj);ax.set_ylabel('Target confidence')
    savefig(fig,out/'confidence_boxplot.png')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for obj,g in threshold.groupby('object',sort=False):
        ax.plot(g.threshold,g.failure_rate,marker='o',label=obj)
    ax.axvline(THRESHOLD,ls='--',color='gray');ax.set(xlabel='Decision threshold',ylabel='Detection failure (%)');ax.legend();ax.grid(alpha=.25)
    savefig(fig,out/'threshold_analysis.png')


def example_images(df, objects, out):
    worst=df.loc[df.groupby(['object','ratio','pattern']).target_confidence.idxmin()]
    failures=df[df.status!='correct']
    cases=pd.concat([worst,failures]).drop_duplicates(['object','ratio','pattern','row','col'])
    folder=out/'examples';folder.mkdir()
    visual_cases=pd.concat([worst,failures.sort_values('target_confidence').groupby(['object','ratio','pattern']).head(3)]).drop_duplicates(['object','ratio','pattern','row','col'])
    for _,r in visual_cases.iterrows():
        image,ref,base,_=objects[r.object]
        patched=patch(image,int(r.x),int(r.y),int(r.patch_width),int(r.patch_height),r.pattern)
        a,b=annotated_pair(image,ref,r.object,base,patched,r)
        fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
        for ax,img,title in zip(axs,(a,b),('Original','Patched | '+r.status)):
            ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));ax.set_title(title);ax.axis('off')
        fig.suptitle(f'{r.object} | {r.ratio:.0%} {r.pattern} | grid ({r.row},{r.col}) | drop {r.relative_drop:.2f}%')
        savefig(fig,folder/f'{r.object}_{int(r.ratio*100)}_{r.pattern}_{r.row}_{r.col}.png')
    return cases


def verify(detector, cases, objects):
    records=[]
    for target,(image,ref,base,_) in objects.items():
        for repeat in range(1,4):
            row=baseline(detector.predict([image])[0],detector.class_id(target))
            score=float(row[4]) if row is not None else 0.
            records.append(dict(object=target,kind='baseline',repeat=repeat,expected_confidence=base,observed_confidence=score,
                consistent=bool(row is not None and abs(score-base)<=.001 and iou(ref,row[None,:4])[0]>=.99)))
    for _,r in cases.iterrows():
        image,ref,base,_=objects[r.object]
        patched=patch(image,int(r.x),int(r.y),int(r.patch_width),int(r.patch_height),r.pattern)
        for repeat in range(1,4):
            result=evaluate(detector.predict([patched])[0],ref,detector.class_id(r.object),detector.names)
            score=result['target_confidence']
            records.append(dict(object=r.object,kind='patched',ratio=r.ratio,pattern=r.pattern,row=r.row,col=r.col,repeat=repeat,
                expected_confidence=r.target_confidence,observed_confidence=score,expected_status=r.status,observed_status=result['status'],
                consistent=bool(abs(score-r.target_confidence)<=.001 and result['status']==r.status)))
    return pd.DataFrame(records)


def main():
    args=arguments()
    if len(set(args.objects))!=3 or args.batch<1:
        raise SystemExit('Choose three distinct objects and a positive batch size.')
    root=Path(args.captures)
    for obj in args.objects:
        if not all((root/f'{obj}.{ext}').exists() for ext in ('png','json')):
            raise SystemExit(f'Missing capture: {obj}. Run live.py first.')
    detector=Detector(args.weights,args.imgsz,args.threads)
    objects={obj:prepare(root,obj,detector) for obj in args.objects}
    out=Path(args.output)/datetime.now().strftime('run_%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    records=[]
    try:
        for obj,(image,ref,base,meta) in objects.items():
            for file in root.glob(f'{obj}.*'):
                shutil.copy2(file,out/file.name)
            demo=root/f'{obj}_live_demo.png'
            if demo.exists():shutil.copy2(demo,out/demo.name)
            records.extend(run_object(detector,obj,image,ref,base,args.batch,args.preview))
            pd.DataFrame(records).to_csv(out/'partial_results.csv',index=False)
    finally:
        if args.preview:cv2.destroyAllWindows()
    df=pd.DataFrame(records)
    assert len(df)==1800 and not df.duplicated(['object','ratio','pattern','row','col']).any()
    assert df.groupby(['object','ratio','pattern']).size().eq(100).all()
    df.to_csv(out/'hasil_pengujian.csv',index=False)
    summary=summarize(df,['object','ratio','pattern']);summary.to_csv(out/'ringkasan.csv',index=False)
    summarize(df,['object']).to_csv(out/'ringkasan_objek.csv',index=False)
    df[df.status!='correct'].to_csv(out/'kasus_gagal.csv',index=False)
    df.sort_values('target_confidence').groupby(['object','ratio','pattern']).head(5).to_csv(out/'top5.csv',index=False)
    paired=df.pivot(index=['object','ratio','row','col','x','y'],columns='pattern',values='relative_drop').reset_index()
    paired['checker_minus_gray']=paired.checkerboard-paired.gray
    paired.to_csv(out/'paired_patterns.csv',index=False)
    thresholds=[]
    for (obj,ratio,pattern),g in df.groupby(['object','ratio','pattern']):
        for t in THRESHOLDS:
            status=[status_at(c,s,obj,t) for c,s in zip(g.candidate_class,g.candidate_confidence)]
            thresholds.append(dict(object=obj,ratio=ratio,pattern=pattern,threshold=t,n=len(g),correct=status.count('correct'),misclassified=status.count('misclassified'),not_detected=status.count('not_detected')))
    thresholds=pd.DataFrame(thresholds);thresholds.to_csv(out/'analisis_threshold.csv',index=False)
    overall=thresholds.groupby(['object','threshold'])[['n','not_detected']].sum().reset_index()
    overall['failure_rate']=100*overall.not_detected/overall.n
    maps(df,objects,out);plots(df,summary,overall,out)
    cases=example_images(df,objects,out)
    verification=verify(detector,cases,objects);verification.to_csv(out/'verifikasi_inferensi.csv',index=False)
    pd.DataFrame(detector.log).to_csv(out/'inference_log.csv',index=False)
    save_json(out/'config.json',dict(**detector.config,grid=GRID,ratios=RATIOS,patterns=PATTERNS,batch=args.batch,objects=args.objects,
        patch_geometry='bbox-proportional rectangle',threshold_analysis=THRESHOLDS,verification_consistent=bool(verification.consistent.all()),
        captures={k:v[3] for k,v in objects.items()}))
    (out/'partial_results.csv').unlink()
    archive=shutil.make_archive(str(out)+'_hasil','zip',out)
    print(summary.to_string(index=False));print(f'Verification: {verification.consistent.sum()}/{len(verification)}');print(f'ZIP: {archive}')


if __name__=='__main__':
    main()
