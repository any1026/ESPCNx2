"""Build a portable slider. Embed original inference PNGs without editing them."""
import csv,base64,json
from pathlib import Path
R=Path(__file__).resolve().parent
labels={'input':'待修小图','reference':'高清原图','bicubic':'传统插值','plain':'直接放大','team':'先校正再放大','select':'两种修法硬选','one':'单路修正','blend':'双候选融合','st':'自适应主干','so':'自适应＋单路','sb':'自适应＋双候选'}
labels['plain']='普通主干直接放大'
labels['team']='普通主干＋校正'
labels['one']='普通主干＋校正＋单路'
labels['blend']='普通主干＋校正＋双候选'
labels['select']='普通主干＋校正＋硬选'
labels['st']='团队版（自适应＋校正）'
labels['so']='单路修正（团队版）'
labels['sb']='双候选融合（团队版）'
labels['raw']='直接放大（自适应）'
labels={k:labels[k]for k in ['input','reference','raw','st','so','sb','bicubic','plain','team','select','one','blend']}
D={}
for k,title in labels.items():
    alt=k in ['st','so','sb']
    folder=(R/'strong' if alt else R)/'camera'
    m={'st':'team','so':'one','sb':'blend'}.get(k,k)
    if k=='raw':
        folder=R/'adaptive_direct'
        m='plain'
    file=folder/(m+'.png')
    if not file.is_file():
        if alt:continue
        raise FileNotFoundError(file)
    rows=csv.DictReader((folder/'metrics.csv').open(encoding='utf-8-sig'))
    metric=next((r for r in rows if r['method']==m),{})
    spec='256 × 256' if m=='input' else '512 × 512'
    if metric:spec+='　'+format(float(metric['psnr']),'.3f')+' dB'
    D[k]=dict(name=title,info=spec,src='data:image/png;base64,'+base64.b64encode(file.read_bytes()).decode())
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>摄影师 ｜ 二倍超分辨率整图对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f3;color:#16312f;font-family:system-ui,"Microsoft Yahei",sans-serif;line-height:1.6}main{width:min(1050px,96%);margin:22px auto 36px;padding:0 12px}
header{display:flex;justify-content:space-between;align-items:end;gap:12px;flex-wrap:wrap}h1{font-size:clamp(23px,3vw,33px);letter-spacing:-.02em;margin:4px 0}h2{font-size:18px;margin:0 0 10px}p{margin:5px 0 14px}small,.note{font-size:13px;color:#526863}header small{font-weight:700;color:#00685e;letter-spacing:2px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(275px,35%);gap:22px;align-items:start}aside{background:white;border:1px solid #dce5e2;padding:21px;border-radius:12px}
#view{position:relative;aspect-ratio:1;overflow:hidden;background:#dfe6e4;cursor:ew-resize;touch-action:none;border-radius:8px;user-select:none}#view img{position:absolute;pointer-events:none;top:0;left:0;display:block;width:100%;max-width:none;image-rendering:pixelated}#cut{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}#bar{position:absolute;width:2px;left:50%;height:100%;background:white;box-shadow:0 0 4px #18282275}#bar b{position:absolute;top:50%;left:1px;transform:translate(-50%,-50%);background:white;border-radius:22px;width:38px;height:38px;text-align:center;line-height:35px;font-size:21px;color:#00675e}
.cap{display:flex;justify-content:space-between;gap:10px;margin-bottom:8px;font-weight:700}.cap div:last-child{text-align:right}.cap small{display:block;font-weight:400;font-size:12px}label{font-size:14px;font-weight:600}select,button{font:inherit;font-size:14px;border:1px solid #c1d2cd;border-radius:7px;background:#fff;color:#193d39;cursor:pointer;padding:7px 10px}select{display:block;width:100%;margin:4px 0 12px}button:hover,button[aria-pressed=true]{color:white;background:#006b60;border-color:#006b60}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #cb8509}
#range{width:100%;margin:13px 0 4px;accent-color:#02695f;cursor:ew-resize}.buttons{display:flex;flex-wrap:wrap;gap:6px;margin:5px 0 12px}.pairs button{font-size:13px}hr{height:1px;border:0;background:#dfe7e4;margin:16px 0}figure{margin:0}#strip{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:10px 0}#strip img{display:block;width:100%;border-radius:7px}figcaption{font-weight:600;font-size:14px;padding:5px 0}figcaption small{display:block;font-size:12px;font-weight:400}
@media(max-width:735px){.grid{grid-template-columns:1fr;gap:10px}main{margin:11px auto;padding:0 4px}#strip{grid-template-columns:repeat(2,1fr)}aside{padding:15px}aside>.sel{display:grid;grid-template-columns:1fr 1fr;gap:10px;min-width:0}.sel label{min-width:0}.note{font-size:12px}}
</style>
<main>
<header><div><small>数字图像处理　/　二倍超分辨率</small><h1>摄影师的照片，放大后还原了多少？</h1></div></header>
<p class="note">高清照片先做模糊、缩小，再进行 JPEG 重压缩。模型只看到小图。拖动白线比较同一位置，也可以用下方滑杆和方向键。</p>
<div class="grid"><section>
<div class="cap"><div id="lc"></div><div id="rc"></div></div>
<div id="view"><img id="r" alt="右侧图像"><div id="cut"><img id="l" alt="左侧图像"></div><div id="bar"><b>↔</b></div></div>
<input id="range" type="range" min="0" max="100" value="50" aria-label="控制左图显示比例">
<div class="note" id="region"></div></section>
<aside>
<h2>选择两张图</h2><div class="sel"><label>左侧<select id="a"></select></label><label>右侧<select id="b"></select></label></div>
<div class="buttons pairs" id="pairs"></div><hr>
<h2>在同一位置放大</h2><div class="buttons" id="views"></div>
<p class="note">小图以整数倍像素显示来对齐视野。三脚架和衣领是之前局部图的位置。放大只改变显示比例，分数始终按整张图片计算。</p>
<hr><h2>怎么看这张图</h2><p class="note">先对照修复结果和高清原图，看发丝、镜头刻线和草地还丢了哪些细节。再切到两种修法，看衣领和支架的边界。</p>
<p class="note">分数越高，平均像素误差越小。这张照片仅作演示，不能代表 80 张图的平均表现。</p>
</aside></div>
<hr><h2>从输入到结果，最后对照高清原图</h2><div id="strip"></div>
<p class="note">原图来自 scikit-image 的 camera。模糊半径 0.8，双三次缩小至 256 × 256，JPEG 质量 25，解码后取亮度。所有网络输出为 512 × 512。PSNR 按 8 位亮度计算，四周各去掉两像素。页面不需要联网。</p>
<noscript>请在支持 JavaScript 的浏览器打开此文件以使用滑动对照。</noscript>
</main>
<script>
const data=__DATA__,q=id=>document.getElementById(id),v=q('view'),a=q('a'),b=q('b'),slider=q('range');
const strong=!!data.sb,base=strong?'st':'team',blend=strong?'sb':'blend',one=strong?'so':'one';
for(const s of [a,b])for(const k in data)s.add(new Option(data[k].name,k));
function draw(){for(const [key,side] of [[a.value,'l'],[b.value,'r']]){const d=data[key],e=q(side+'c');q(side).src=d.src;q(side).alt=d.name;e.textContent=(side=='l'?'左 · ':'右 · ')+d.name;let f=document.createElement('small');f.textContent=d.info;e.appendChild(f)}}
function pair(x,y){a.value=x;b.value=y;draw();update(50)}
function button(root,t,fn){let el=document.createElement('button');el.type='button';el.textContent=t;el.onclick=fn;q(root).appendChild(el);return el}
for(const [t,x,y] of [['修复前后','input',blend],['对照高清原图',blend,'reference'],['加入双候选',base,blend],['单路与双候选',one,blend],['插值与修复','bicubic',blend]])button('pairs',t,()=>pair(x,y));
button('pairs','先校正的作用',()=>pair('raw',base));
button('pairs','交换左右',()=>pair(b.value,a.value));
for(const [t,z,x,y] of [['整图',1,256,256],['人脸 ×2',2,223,149],['镜头 ×4',4,292,166],['衣领 ×8',8,176,200],['三脚架 ×8',8,288,336]]){
const el=button('views',t,()=>{for(let child of q('views').children)child.setAttribute('aria-pressed',String(child===el));
for(let id of ['l','r']){const st=q(id).style;st.width=z*100+'%';st.left=(50-z*100*x/512)+'%';st.top=(50-z*100*y/512)+'%'}
q('region').textContent='当前视野为原图中的 '+512/z+' × '+512/z+' 像素，左右位置同步。';update(50)});
if(z===1)el.click()}
function update(n){n=Math.max(0,Math.min(100,n));slider.value=n;q('cut').style.clipPath='inset(0 '+(100-n)+'% 0 0)';q('bar').style.left=n+'%'}
const move=e=>{const r=v.getBoundingClientRect();update((e.clientX-r.left)/r.width*100)};
v.onpointerdown=e=>{v.setPointerCapture(e.pointerId);move(e)};v.onpointermove=e=>{if(v.hasPointerCapture(e.pointerId))move(e)};
slider.oninput=()=>update(+slider.value);a.onchange=b.onchange=draw;pair('input',blend);
for(const k of ['input',base,blend,'reference']){const f=document.createElement('figure'),x=new Image(),c=document.createElement('figcaption'),s=document.createElement('small');x.src=data[k].src;x.alt=c.textContent=data[k].name;s.textContent=data[k].info;c.appendChild(s);f.append(x,c);q('strip').appendChild(f)}
</script></html>"""
(R/'摄影师-全图对照.html').write_text(html.replace('__DATA__',json.dumps(D,ensure_ascii=False)),encoding='utf-8')
print('Viewer ready',list(D))

