"""Offline full-frame comparison. Uses the previously saved, unmodified inference PNGs."""
from pathlib import Path
import base64,csv,json
R=Path(__file__).resolve().parent
B=R/'EdgeStudy_1213'
if not B.exists():B=R.parent/'EdgeStudy_1213'
def readcsv(p):
    with p.open(encoding='utf-8-sig')as f:return {r['method']:float(r['psnr'])for r in csv.DictReader(f)}
scores={**readcsv(R/'results/camera.csv'),**readcsv(B/'adaptive_direct/metrics.csv')}
files={'input':B/'camera/input.png','reference':B/'camera/reference.png','plain':B/'adaptive_direct/plain.png'}
titles={'input':'待修复的小图','reference':'高清原图','plain':'A 自适应放大','team':'B 校正后放大','one':'C 单路修正','blend':'D 原版双候选','coupled':'改版双候选 · 传差值','nocue':'改版双候选 · 不传差值','single':'改版单候选 · 传差值','mean_only':'改版只调亮度'}
data={}
for k,t in titles.items():
    p=files.get(k,R/'results/camera'/(k+'.png'))
    info='256 × 256' if k=='input' else '512 × 512'
    if k in scores:info+='　%.3f dB'%scores[k]
    data[k]=dict(name=t,info=info,src='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode('ascii'))
html=(B/'make_viewer.py').read_text(encoding='utf-8').split('html="""',1)[1].split('"""',1)[0]
def rep(a,b):
    global html
    assert a in html,a
    html=html.replace(a,b)
rep("const strong=!!data.sb,base=strong?'st':'team',blend=strong?'sb':'blend',one=strong?'so':'one';","const base='team',blend='blend',one='one';")
rep("['修复前后','input',blend],['对照高清原图',blend,'reference'],['加入双候选',base,blend],['单路与双候选',one,blend],['插值与修复','bicubic',blend]","['修复前后','input',base],['对照高清原图',base,'reference'],['A 与 B','plain',base],['C 与 D',one,blend],['传不传差值','nocue','coupled'],['一个或两个候选','single','coupled'],['只调亮度与完整输出','mean_only','coupled']")
rep("button('pairs','先校正的作用',()=>pair('raw',base));","button('pairs','改版与高清原图',()=>pair('coupled','reference'));")
rep("['三脚架 ×8',8,288,336]","['三脚架 ×8',8,288,336],['三脚架局部 ×16',16,288,336],['第 4 页像素 ×32',32,281,351]")
rep("pair('input',blend);","pair('input',base);")
rep("['input',base,blend,'reference']","['input',base,'coupled','reference']")
rep('小图以整数倍像素显示来对齐视野。三脚架和衣领是之前局部图的位置。放大只改变显示比例，分数始终按整张图片计算。','默认看整张照片。放大只改变视野，分数始终按整张图计算。最后一个按钮把讨论稿第 4 页的四个像素放到正中间。拖开白线即可观察。')
rep('先对照修复结果和高清原图，看发丝、镜头刻线和草地还丢了哪些细节。再切到两种修法，看衣领和支架的边界。','先比较 A 和 B，观察背景方格与三脚架。再看 C 和 D。最后选“只调亮度与完整输出”，检查改版的细节分支到底动了哪里。')
rep('摄影师的照片，放大后还原了多少？','摄影师的照片，放大后还原了多少？')
rep('数字图像处理　/　二倍超分辨率','小组讨论　/　二倍超分辨率　/　AI 辅助试验')
rep('模糊半径 0.8','模糊半径 0.8')
rep('四周各去掉两像素。页面不需要联网。','四周各去掉两像素。C、D 与改版是 AI 辅助试验。页面不需要联网。')
(R/'摄影师-从输入到高清原图.html').write_text(html.replace('__DATA__',json.dumps(data,ensure_ascii=False)),encoding='utf-8')

