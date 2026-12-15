"""Standalone architecture figures with readings from a single aligned test patch."""
from pathlib import Path
import math,fitz,zipfile,json,xml.etree.ElementTree as ET
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor as C
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image
from pypdf import PdfReader
R=Path(__file__).resolve().parent
P=R/'ABCD'
P.mkdir(exist_ok=True)
D=R.parent/'EdgeStudy_1213'
T=R/'renders'
T.mkdir(exist_ok=True)
names=['A-自适应放大','B-压缩校正与自适应放大','C-单路修正','D-双候选融合']
pdf=P/'ESPCN-四种网络架构图.pdf'
files=[D/'adaptive_direct/plain.png',D/'strong/camera/team.png',D/'strong/camera/one.png',D/'strong/camera/blend.png']
low=D/'camera/input.png'
reference=D/'camera/reference.png'
assert Image.open(low).getpixel((140,175))==246
grids=[]
for f in files+[reference]:
 with Image.open(f) as im:grids.append([im.getpixel((x,y))for y in [350,351] for x in [280,281]])
assert grids==[[242,246,255,250],[240,236,251,240],[248,244,255,248],[247,244,255,248],[220,253,236,252]]
for tag,filename in [('R','msyh'),('B','msyhbd')]:
 pdfmetrics.registerFont(TTFont(tag,'C:/Windows/Fonts/'+filename+'.ttc',subfontIndex=0))
W,H=1600,800
g=canvas.Canvas(str(pdf),pagesize=(W,H))
g.setTitle('从压缩小图到两倍放大图 | A、B、C、D 网络架构')
g.setAuthor('ESPCN ×2')
ink='#132F45';muted='#476073';accent='#007262';rule='#C8D7DD';pale='#EDF3F7';mint='#DCF4EB';jade='#076658';white='#FFFFFF';sec='#2357A0';light='#EAF0FC';amber='#A64823';peach='#FDEBDF'
def box(x,y,w,h,col,edge=None,lw=1.5):
 g.setFillColor(C(col));g.setLineWidth(lw)
 if edge:g.setStrokeColor(C(edge))
 g.rect(x,H-y-h,w,h,fill=1,stroke=bool(edge))
def tx(x,y,s,size=26,col=ink,b=False,align='center',limit=1600):
 font='B'if b else 'R'
 width=pdfmetrics.stringWidth(s,font,size)
 if width>limit:
  if limit/width<.88:print('tight',s,round(limit/width,2))
  size=size*limit/width
 g.setFillColor(C(col));g.setFont(font,size)
 {'left':g.drawString,'center':g.drawCentredString,'right':g.drawRightString}[align](x,H-y,s)
def draw(pts,col=muted,w=3,dash=False,ar=True):
 g.saveState();g.setStrokeColor(C(col));g.setFillColor(C(col));g.setLineWidth(w);g.setLineJoin(1)
 if dash:g.setDash(10,6)
 x,y=pts[0];p=g.beginPath();p.moveTo(x,H-y)
 for a,b in pts[1:]:p.lineTo(a,H-b)
 g.drawPath(p)
 if ar:
  x,y=pts[-1];a,b=pts[-2];dx=x-a;dy=y-b;l=math.hypot(dx,dy);dx/=l;dy/=l
  f=g.beginPath();f.moveTo(x,H-y);f.lineTo(x-14*dx+6.6*dy,H-y+14*dy+6.6*dx);f.lineTo(x-14*dx-6.6*dy,H-y+14*dy-6.6*dx);f.close();g.drawPath(f,stroke=0,fill=1)
 g.restoreState()
def dot(x,y,col=muted):
 g.setFillColor(C(col));g.circle(x,H-y,5.6,fill=1,stroke=0)
def hor(x,X,y=340,col=muted):draw([(x,y),(X,y)],col)
def node(x,y,w,title,line='',mode='base',h=108):
 bg,fg,sub,border={'base':(pale,ink,muted,rule),'on':(mint,jade,jade,'#72BBA6'),'blue':(light,sec,sec,'#A3BAE3'),'key':(accent,white,'#EDFFFB',accent),'warm':(peach,amber,amber,'#EBC1A8')}[mode]
 box(x,y-h/2,w,h,bg,border)
 tx(x+w/2,y-3 if line else y+9,title,28,fg,True,limit=w-20)
 if line:tx(x+w/2,y+33,line,22,sub,False,limit=w-17)
def pic(f,x,y,w):
 g.drawImage(str(f),x,H-y-w,w,w)
def grid(x,label,ns,key=False):
 y=611
 tx(x+76,y-19,label,24,jade if key else ink,True,limit=180)
 for j,n in enumerate(ns):
  a=x+(j%2)*77;b=y+int(j/2)*62
  fill='#%02x%02x%02x'%(n,n,n)
  box(a,b,76,61,fill,jade if key else '#A4BBC6',1.7)
  tx(a+38,b+41,str(n),28,jade if key else ink,True)
def begin(i,title,idea):
 tag='ABCD'[i]
 g.bookmarkPage(tag);g.addOutlineEntry(tag+'  '+title,tag)
 box(0,0,W,H,white)
 tx(44,68,tag,55,accent,True,'left')
 tx(115,65,title,44,ink,True,'left',606)
 tx(1552,61,idea,31,muted,False,'right',825)
 draw([(44,100),(1556,100)],rule,2,ar=False)
 pic(low,44,258,164);pic(files[i],1392,258,164)
 tx(126,460,'低清输入',26,ink,True)
 tx(1474,460,tag+' 的输出',26,ink,True)
 tx(126,492,'256 × 256',22,muted);tx(1474,492,'512 × 512',22,muted)
def end(i,title,rows):
 draw([(44,522),(1556,522)],rule,2,ar=False)
 # The small marker is a vector annotation, the source photo is included intact.
 pic(reference,44,553,192)
 cx=44+(281/512)*192;cy=553+(351/512)*192
 for color,r,width in [(white,11,6.5),(amber,11,3.8)]:
  g.setStrokeColor(C(color));g.setLineWidth(width);g.circle(cx,H-cy,r,stroke=1,fill=0)
 tx(140,777,'高清原图',22,muted,True)
 tx(275,595,title,31,jade,True,'left',697)
 for j,l in enumerate(rows):tx(275,648+42*j,l,25,ink,False,'left',699)
 tx(275,767,'三脚架边缘的同一小块，数值越大越亮。',21,muted,False,'left')
 if i==0:
  tx(1059,592,'输入像素',24,ink,True)
  box(1009,626,100,94,'#F6F6F6','#A4BBC6');tx(1059,685,'246',32,ink,True)
 elif i==1:grid(980,'A 的结果',grids[0])
 else:grid(980,'B 的结果',grids[1])
 hor(1143,1177,675,accent)
 grid(1187,'ABCD'[i]+' 的结果',grids[i],True)
 grid(1393,'高清原图',grids[4])
 g.showPage()
def rearrange():
 node(1231,340,126,'重排','2 × 2')
 hor(1357,1392)
def common(dual=False):
 hor(208,244);node(244,340,163,'压缩校正','同 B 的前端')
 hor(407,447);node(447,340,190,'自适应提取','32 通道特征')
 hor(637,704);dot(667,340)
 node(704,340,184,'基础预测','4 个亮度值')
 if not dual:
  draw([(667,340),(667,205),(704,205)],accent)
begin(0,'自适应放大','先判断整张图受了什么影响，再调节特征')
hor(208,249);node(249,340,194,'前两层卷积','提取局部特征')
hor(443,509);dot(474,340)
node(509,340,167,'第 3 层卷积','32 个通道')
hor(676,752)
node(752,340,220,'逐通道调节','缩放并平移特征','key')
draw([(474,340),(474,184),(523,184)],accent)
node(523,184,232,'全图退化判断','模糊和压缩概率','on',98)
hor(755,798,184,accent);node(798,184,218,'生成调节参数','每个通道一组','on',98)
draw([(907,233),(907,286)],accent)
hor(972,1022);node(1022,340,169,'第 4 层卷积','预测 4 个值')
hor(1191,1231);rearrange()
tx(810,465,'像素重排（PixelShuffle）把每个位置的 4 个亮度值排成 2 × 2 像素块。',26,muted)
end(0,'一个位置，为什么能预测四个值？',['网络结合周围像素，预测左上、右上、左下、右下的亮度。','整张图的宽和高各变成两倍。'])
begin(1,'压缩校正与自适应放大','在放大之前，先减轻小图上的压缩痕迹')
hor(208,281);dot(243,340)
node(281,340,225,'预测像素改动','4 层卷积','on')
hor(506,562,340,accent)
node(562,340,183,'控制幅度','改动 × 置信度','on')
draw([(243,340),(243,184),(308,184)],sec)
node(308,184,347,'估计全图压缩置信度','检测每隔 8 像素出现的接缝','blue',98)
draw([(655,184),(677,184),(677,286)],sec,2.8,True)
hor(745,790,340,accent)
node(790,340,175,'加回小图','限制亮度范围','key')
draw([(243,340),(243,462),(878,462),(878,394)],muted)
tx(555,450,'原始小图',22,muted,True)
hor(965,1006)
node(1006,340,186,'沿用 A','调节特征并预测')
hor(1192,1231);rearrange()
end(1,'先改输入，后做放大',['在圈出的位置，校正器把小图亮度从 246 调到约 237。','校正后的整张小图再交给 A，预测结果随之改变。'])
begin(2,'单路修正','沿用 B 的基础预测，在重排前加一组修正')
common()
draw([(326,286),(326,162),(704,162)],sec,2.6,True)
tx(477,149,'全图压缩置信度',22,sec,True)
node(704,181,261,'单路修正分支','预测 4 个改动并限幅','on',100)
draw([(965,181),(1071,181),(1071,286)],accent)
hor(888,968)
node(968,340,206,'逐项相加','基础值 ＋ 修正','key')
hor(1174,1231);rearrange()
tx(811,465,'每个位置只提出一组改法，四个数分别对应四个子像素。',26,muted)
end(2,'只多做一次修正，能改善轮廓吗？',['这里的四个亮度值在截断前都增加了约 8。','整块变亮了，但原图左暗右亮的关系仍然没有恢复。'])
begin(3,'双候选融合','从同一个 B 出发，为同一位置提出两种改法')
common(True)
draw([(326,286),(326,165),(519,165)],sec,2.6,True)
tx(405,146,'压缩置信度',22,sec,True)
node(519,184,208,'双候选分支','共享局部特征','on',100)
draw([(667,340),(667,234)],accent)
draw([(727,184),(755,184),(755,150),(785,150)],accent)
draw([(755,184),(755,228),(785,228)],accent)
dot(755,184,accent)
node(785,150,193,'修正一 · 4 项','','on',58)
node(785,228,193,'修正二 · 4 项','','on',58)
draw([(978,150),(1138,150),(1138,263)],accent)
draw([(978,228),(1033,228),(1033,263)],accent)
hor(888,953)
node(953,340,248,'打分并加权融合','不改、修法一、修法二','key',154)
hor(1201,1231);rearrange()
tx(810,465,'同一个打分器结合局部特征和基础值，为每个 2 × 2 小块分配三个权重。',25,muted)
end(3,'提出两种改法，就能选对吗？',['此处不改的权重约为 5%，两种修法各占 40% 和 55%。','两种修法都倾向于提亮，融合后仍然没有还原这段轮廓。'])
g.save()
doc=fitz.open(pdf)
assert len(doc)==4
for i,page in enumerate(doc):
 name=names[i]
 page.get_pixmap(matrix=fitz.Matrix(1.6,1.6)).save(P/(name+'.png'))
 page.get_pixmap(matrix=fitz.Matrix(.65,.65)).save(T/('network'+str(i)+'.png'))
 svg=page.get_svg_image(text_as_path=True)
 ET.fromstring(svg)
 (P/(name+'.svg')).write_text(svg,encoding='utf8')
 assert len(PdfReader(pdf).pages[i].extract_text())>100
print('done',grids)

