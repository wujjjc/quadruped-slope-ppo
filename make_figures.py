"""Rasterize measured logs and kinematic reconstructions, no synthetic trial data.
Set CJK_FONT (a .ttf/.ttc) and FONT_INDEX if auto-detection does not find one.
"""
import numpy as np
import os,json,csv,math
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent; F=ROOT/'figures';F.mkdir(exist_ok=True)
DATA=ROOT/'results'; cfg=json.loads((ROOT/'configs/experiment.json').read_text())
C=cfg['sim'];SEEDS=cfg['seeds']
textcolor='#142F43';muted='#486478';faint='#D6E1E6';ocean='#006B68';orange='#BB4A21';blue='#375C85'
colors={'B':orange,'M':'#877445','I':blue,'MI':ocean,'MI0':'#62848F'}
paths=[('/System/Library/Fonts/STHeiti Light.ttc',1),('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',2),('C:/Windows/Fonts/msyh.ttc',0),('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',0)]
if os.getenv('CJK_FONT'):paths.insert(0,(os.getenv('CJK_FONT'),int(os.getenv('FONT_INDEX','0'))))
def getfont():
    for path,ix in paths:
        if Path(path).is_file():return path,ix
    raise RuntimeError('Please install Noto Sans CJK or set CJK_FONT.')
fp,idx=getfont()
@lru_cache(120)
def font(size,b=False):
    path=fp.replace('STHeiti Light','STHeiti Medium').replace('CJK-Regular','CJK-Bold') if b else fp
    return ImageFont.truetype(path if Path(path).exists() else fp,size,index=idx)
def label(draw,x,y,txt,size=33,col=textcolor,b=False,anchor='lm'):
    draw.text((int(x),int(y)),str(txt),font=font(size,b),fill=col,anchor=anchor)
def line(d,coords,col,w=3):d.line([(round(x),round(y)) for x,y in coords],fill=col,width=w,joint='curve')
def circle(d,x,y,r,c):d.ellipse((int(x-r),int(y-r),int(x+r),int(y+r)),fill=c)
def new(w=1920,h=810):
    im=Image.new('RGB',(w,h),'white');return im,ImageDraw.Draw(im)
def save(im,name):im.save(F/(name+'.png'))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def logs(m,s):return read(ROOT/'logs'/f'{m}_{s}.csv')
def plotframe(d,box,xt,yt,px,py,xf,yf,annot=None):
    l,t,r,b=box
    X=lambda v:l+(r-l)*(v-px[0])/(px[1]-px[0]);Y=lambda v:b-(b-t)*(v-py[0])/(py[1]-py[0])
    if annot:d.rectangle((X(annot[0]),t,X(annot[1]),b),fill='#F6E9DB')
    for y in yt:
        line(d,[(l,Y(y)),(r,Y(y))],faint,2);label(d,l-22,Y(y),yf(y),31,muted,False,'rm')
    for x in xt:
        line(d,[(X(x),b),(X(x),b+10)],muted,2);label(d,X(x),b+38,xf(x),30,muted,False,'mm')
    line(d,[(l,t),(l,b),(r,b)],muted,3)
    return X,Y
def leg(d,x,y,txt,c):
    line(d,[(x,y),(x+63,y)],c,8);label(d,x+80,y,txt,34,c,True)
def trainfigure(metric):
    im,d=new(1920,800);reward=metric=='reward';legend='单步奖励' if reward else '速度 RMSE（m/s）'
    label(d,55,54,legend,41,textcolor,True);leg(d,1230,55,'基线 B',orange);leg(d,1510,55,'完整方法 MI',ocean)
    for j in range(2):
        x0=j*955
        label(d,x0+55,136,['训练回合（含探索）','固定验证集（无探索）'][j],34,muted,True)
        key=(['reward_mean','val_reward'] if reward else ['vx_rmse','val_rmse'])[j]
        allcurves={}
        for m in ('B','MI'):
            rows=[[(float(v['iter']),float(v[key])) for v in logs(m,s) if v[key]] for s in SEEDS]
            a=np.array(rows);allcurves[m]=(a[0,:,0],a[:,:,1].mean(0))
        values=np.concatenate([a[1] for a in allcurves.values()])
        step=.05 if reward else .04
        lo=np.floor(values.min()/step)*step;hi=np.ceil(values.max()/step)*step
        X,Y=plotframe(d,(x0+135,202,x0+889,655),range(0,101,20),np.arange(lo,hi+.001,step),(0,100),(lo,hi),lambda x:str(x),lambda y:f'{y:.2f}')
        for m,(xs,ys) in allcurves.items():
            line(d,[(X(x),Y(y)) for x,y in zip(xs,ys)],colors[m],6)
            if j==1:
                for x,y in zip(xs,ys):circle(d,X(x),Y(y),7,colors[m])
        label(d,x0+507,758,'PPO 更新轮次',31,muted,False,'mm')
    save(im,'train_'+metric)
summary=read(DATA/'summary.csv');byseed=read(DATA/'by_seed.csv')
def val(m,sc,key='v_rmse'):return float(next(a for a in summary if a['method']==m and a['scene']==sc)[key])
def bars(abl=False):
    im,d=new(1920,855);label(d,48,58,'上坡速度 RMSE（m/s）' if abl else '速度 RMSE（m/s）',40,textcolor,True)
    if not abl:leg(d,1190,56,'基线 B',orange);leg(d,1475,56,'完整方法 MI',ocean)
    else:label(d,1855,60,'圆点为各训练种子的均值',32,muted,False,'rm')
    X,Y=plotframe(d,(149,147,1859,684),[],np.arange(0,.221,.05),(0,1),(0,.225),str,lambda y:f'{y:.2f}')
    keys=list(cfg['variants']) if abl else cfg['test']['scenes']
    names=['B  基线','M  镜像','I  积分','MI  完整','MI0  无平滑项'] if abl else ['平地','上坡','反向推力','指令阶跃']
    for i,(k,n) in enumerate(zip(keys,names)):
        x=X((i+.5)/len(keys));label(d,x,737,n,35,textcolor,True,'mm')
        for j,m in enumerate([k] if abl else ['B','MI']):
            sc='grade' if abl else k;xc=x if abl else x+(-79 if j==0 else 79);bw=84 if abl else 59
            mean=val(m,sc);sd=np.sqrt(val(m,sc,'v_rmse_var'))
            d.rectangle((xc-bw,Y(mean),xc+bw,Y(0)-1),fill=colors[m])
            if not abl:
                line(d,[(xc,Y(mean-sd)),(xc,Y(mean+sd))],textcolor,4)
                for z in [-sd,sd]:line(d,[(xc-19,Y(mean+z)),(xc+19,Y(mean+z))],textcolor,4)
                ac=mean+sd
            else:
                pts=[float(z['v_rmse']) for z in byseed if z['method']==m and z['scene']==sc]
                ac=max([mean,*pts])
                for offset,z in enumerate(pts):
                    circle(d,xc+(offset-1)*40,Y(z),12,textcolor);circle(d,xc+(offset-1)*40,Y(z),7,'white')
            label(d,xc,Y(ac)-35,f'{mean:.4f}',34,colors[m],True,'mm')
    label(d,1003,814,'柱高为三个训练种子的均值，误差线为样本标准差' if not abl else '各方法均独立训练三次，每个模型测试 48 个上坡回合',29,muted,False,'mm')
    save(im,'ablation_grade' if abl else 'paired_scenes')
def trace(sc,key):return np.load(DATA/f'{sc}_{key}_17_0.npz')
def traces(scenes,name):
    im,d=new(1920,800);label(d,45,53,'前进速度（m/s）',42,textcolor,True)
    leg(d,968,52,'基线 B',orange);leg(d,1230,52,'完整方法 MI',ocean);leg(d,1600,52,'指令',muted)
    for j,sc in enumerate(scenes):
        l=955*j;left=l+125;right=l+900
        cap={'grade':'上坡','push':'反向推力','flat':'平地','step':'指令阶跃'}[sc]
        A=trace(sc,'MI');slope=np.rad2deg(A['domain'][4]);force=A['domain'][5]
        cap+=dict(grade=f'  {slope:.2f}°',push=f'  {abs(force):.1f} N，持续 0.12 s',flat='  恒定指令',step='  0.35 至 1.30 m/s')[sc]
        label(d,l+55,133,cap,34,textcolor,True)
        X,Y=plotframe(d,(left,195,right,656),[0,1,2,3,4],np.arange(0,1.51,.3),(0,4),(0,1.5),str,lambda v:f'{v:.1f}',(1.8,1.92) if sc=='push' else None)
        for m in ['B','MI']:
            data=trace(sc,m)
            line(d,[(X(0),Y(0))]+[(X((i+1)*C['dt']),Y(v)) for i,v in enumerate(data['s'][:,3])],colors[m],7)
        for i,v in enumerate(A['d'][:,0]):
            if i%6<3:line(d,[(X(i*.02),Y(v)),(X((i+1)*.02),Y(v))],muted,4)
        if sc=='step':line(d,[(X(1.8),Y(.35)),(X(1.8),Y(1.30))],muted,3)
        label(d,l+500,757,'时间（s）',32,muted,False,'mm')
    save(im,name)
def render_pose(d,sc,tr,t,ox,oy):
    s=tr['s'][t];x,y,z=s[:3];r,p,yaw=s[6:9];sgn=int(tr['d'][t,1]);grade=tr['domain'][4]
    # Follow the trunk horizontally. Keep the ground lattice fixed in world coordinates.
    def project(a):
        dx,dy,h=a[0]-x,a[1]-y,a[2]
        xx=math.cos(grade)*dx-math.sin(grade)*h;zz=math.sin(grade)*dx+math.cos(grade)*h
        return (round(ox+462+731*(.895*xx+.445*dy)),round(oy+395-731*(.966*zz+.26*(-.445*xx+.895*dy))))
    def world(a,b,c):
        return np.array([x+math.cos(yaw)*a-math.sin(yaw)*b,y+math.sin(yaw)*a+math.cos(yaw)*b,z+c+r*b-p*a])
    for yy in np.arange(-.32,.321,.16):
        line(d,[project([x+j,y+yy,0]) for j in (-.49,.49)],'#D5E0E5',3)
    for xx in np.arange((x-.45)//.16*.16,x+.49,.16):
        if xx<x-.49:continue
        line(d,[project([xx,y+b,0]) for b in [-.32,.32]],'#DBE5E7',2)
    def limb(a,b):
        support=a*b==sgn;leg=0 if a>0 else 1;hip=world(a*C['half_length'],b*C['half_width'],0)
        if support:foot=np.r_[s[12+2*leg:14+2*leg],0.]
        else:
            k=t%C['support'];f=(k+1)/C['support'];w=f*f*(3-2*f)
            prev=s[24+2*leg:26+2*leg]
            nxt=tr['s'][t-k+C['support'],12+2*leg:14+2*leg]
            foot=np.r_[prev*(1-w)+nxt*w,C['swing']*np.sin(math.pi*f)]
        v=foot-hip;axis=np.array([math.cos(yaw),math.sin(yaw),0.])
        side=axis-v*(axis@v)/(v@v)
        knee=(hip+foot)/2+side/np.linalg.norm(side)*np.sqrt(max(0,C['limb']**2-(v@v)/4))
        col=('#388C8A' if b==1 else '#005B59') if support else ('#DA956E' if b==1 else '#AE431C')
        pts=list(map(project,[hip,knee,foot]))
        line(d,pts,'#F6F8F8',30);line(d,pts,col,22);circle(d,*pts[0],22,col)
        circle(d,*pts[1],18,col);circle(d,*pts[1],8,'#F6F8F8');circle(d,*pts[2],15,col)
        if support:line(d,[(pts[2][0]-24,pts[2][1]+5),(pts[2][0]+24,pts[2][1]+5)],col,9)
    for a in [-1,1]:limb(a,1)
    def poly(corners,c):d.polygon([project(world(*pt)) for pt in corners],fill=c,outline='#F7FAF9',width=2)
    l=.257;b=.133;h=.063
    poly([(-l,-b,-h),(l,-b,-h),(l,-b,h),(-l,-b,h)],'#19384D')
    poly([(l,-b,-h),(l,b,-h),(l,b,h),(l,-b,h)],'#446174')
    poly([(-l,-b,h),(l,-b,h),(l,b,h),(-l,b,h)],'#6F909E')
    poly([(.155,-b,h),(.19,-b,h),(.19,b,h),(.155,b,h)],'#F5B965')
    for a in [-1,1]:limb(a,-1)
    if abs(tr['d'][t,2])>1:
        xx,yy=project(world(.265,0,0));line(d,[(xx+183,yy),(xx+43,yy)],orange,13)
        d.polygon([(xx+8,yy),(xx+56,yy-24),(xx+56,yy+24)],fill=orange)
        label(d,xx+117,yy-36,'推力',29,orange,True,'mm')
def frames(sc,ts):
    tr=trace(sc,'MI');im,d=new(1920,1270)
    scene='上坡 %.2f°'%np.rad2deg(tr['domain'][4]) if sc=='grade' else '反向推力 %.1f N（1.80 至 1.92 s）'%abs(tr['domain'][5])
    label(d,35,45,scene,40,textcolor,True);label(d,1870,47,'MI    指令 %.3f m/s    训练种子 17    回合 0'%tr['domain'][6],31,muted,False,'rm')
    for i,t in enumerate(ts):
        x=22+i%2*949;y=100+(i//2)*536;v=tr['s'][t,3]
        d.rectangle((x,y,x+920,y+512),fill='#F6F8F8')
        label(d,x+24,y+36,f'{(t+1)*C["dt"]:.2f} s',35,textcolor,True)
        label(d,x+895,y+36,'速度 %.3f m/s'%v,34,ocean,True,'rm')
        render_pose(d,sc,tr,t,x,y+7)
        label(d,x+25,y+480,'沿程 %.2f m'%tr['s'][t,0],29,muted)
        label(d,x+893,y+480,'左前、右后支撑' if tr['d'][t,1]>0 else '右前、左后支撑',29,muted,False,'rm')
    leg(d,50,1213,'支撑腿',ocean);leg(d,354,1213,'摆动腿',orange)
    label(d,1860,1213,'机身随动视角，依据仿真轨迹和逆运动学重建',30,muted,False,'rm')
    save(im,sc+'_sequence')
if __name__=='__main__':
    trainfigure('reward'); trainfigure('rmse'); bars(); bars(True)
    traces(['grade','flat'],'grade_flat_tracking');traces(['push','step'],'push_step_tracking')
    frames('grade',[27,67,108,149]);frames('push',[87,93,100,116])
