"""Render the accompanying Chinese readout. Fonts are read locally from Windows."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import csv, json
r=Path(__file__).resolve().parent
for n,f in [('B','msyhbd'),('R','msyh')]:
    pdfmetrics.registerFont(TTFont(n,'C:/Windows/Fonts/'+f+'.ttc',subfontIndex=0))
W,H=852,570
c=Canvas(str(r/'ESPCN-双候选实测与同类对比.pdf'),pagesize=(W,H),pageCompression=1)
c.setTitle('压缩照片放大两倍，怎样保住轮廓？｜双候选实测与同类对比')
c.setAuthor('数字图像处理大课设 · AI 辅助实验记录')
K='#102C38';gray='#48616A';gr='#006A60';line='#CEDDDC';pale='#E3F3ED';gold='#97441D';warm='#FAEEE3';blue='#D7E9EE'
def box(x,t,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-t-h,w,h,fill=1,stroke=0)
def txt(x,t,s,size=12,col=K,font='R',limit=None,right=False):
    s=str(s)
    w=pdfmetrics.stringWidth(s,font,size)
    if limit and w>limit:
        print('Long text',s[:22],round(w),limit)
        size=size*limit/w
    assert (x if right else x+pdfmetrics.stringWidth(s,font,size))<=W-20, s
    c.setFillColor(HexColor(col));c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,H-t,s)
def rule(t,x=36,w=780):box(x,t,w,.7,line)
def page(num,section,title,sub):
    box(0,0,W,H,'#FEFEFC')
    box(36,23,20,4,gr)
    txt(65,30,'压缩图像的二倍超分辨率     /     '+section,10,gr,'B')
    txt(816,30,'数字图像处理     ·     2026.12.13',10,gray,'R',right=True)
    txt(36,68,title,25,K,'B',780)
    txt(36,94,sub,12,gray,'R',780)
    rule(532)
    txt(36,552,'小组讨论用   /   新增实验由 AI 辅助实现和运行，原仓库成果与本轮探索分开记录。',9,gray)
    txt(816,552,f'{num:02d}   /   06',10,gr,'B',right=True)
def end():c.showPage()
def head(y,s):txt(36,y,s,15,gr,'B')
def body(t,s):txt(36,t,s,12,K,'R',779)
def note(t,s):txt(36,t,s,10.2,gray,'R',780)
def call(t,title,detail,h=65):
    box(36,t,780,h,pale);box(36,t,4,h,gr)
    txt(51,t+24,title,14,gr,'B',744)
    txt(51,t+46,detail,11.5,K,'R',744)
def table(t,widths,headers,rows,rh=31,mark=None,fs=11.7):
    assert sum(widths)==780
    for i,items in enumerate([headers]+rows):
        y=t+rh*i
        if i==0:box(36,y,780,rh,K)
        elif i==mark:box(36,y,780,rh,pale)
        elif i%2==0:box(36,y,780,rh,'#EFF4F3')
        x=36
        for j,(s,w) in enumerate(zip(items,widths)):
            txt(x+11,y+rh/2+4,s,fs if i else fs-.5,'#FFFFFF' if not i else gr if i==mark else K,'B' if not i or not j or i==mark else 'R',w-17)
            x+=w
    rule(t+(len(rows)+1)*rh)
def link(x,y,label,url):
    txt(x,y,label,10.4,gr,'B')
    w=pdfmetrics.stringWidth(label,'B',10.4)
    box(x,y+2.5,w,.55,gr)
    c.linkURL(url,(x,H-y-5,x+w,H-y+12),relative=0,thickness=0)
def photo(x,t,size,name):
    c.drawImage(str(r/name),x,H-t-size,size,size,preserveAspectRatio=True)
def load(p):return list(csv.DictReader((r/p).open(encoding='utf-8-sig')))
metrics={v['method']:v for v in load('strong/summary.csv')if v['group']=='mixed_q25'}
times={v['method']:float(v['median_ms']) for v in load('evaluation/latency_all.csv')}
def f(k,m,n=3):return format(float(metrics[k][m]),f'.{n}f')
assert abs(float(metrics['blend']['delta_psnr'])-.041506)<.000001
repo='https://github.com/any1026/ESPCNx2/blob/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/experiments/'
paper1='https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shi_Real-Time_Single_Image_CVPR_2016_paper.html'
paper2='https://www.mdpi.com/2079-9292/12/5/1209'
paper3='https://openaccess.thecvf.com/content/WACV2022/papers/Michelini_edge-SR_Super-Resolution_for_the_Masses_WACV_2022_paper.pdf#page=4'
paper4='https://openaccess.thecvf.com/content/ICCV2021W/AIM/papers/Liang_SwinIR_Image_Restoration_Using_Swin_Transformer_ICCVW_2021_paper.pdf'
paper5='https://openaccess.thecvf.com/content_cvpr_2017_workshops/w12/papers/Lim_Enhanced_Deep_Residual_CVPR_2017_paper.pdf'
page(1,'整图对照','一张压缩小图，放大后还剩多少细节？','左边是模型实际收到的照片，中间是团队自适应主干加双候选的输出。右边保留了拍摄场景的原始细节，供评测使用。')
for j,(a,b,img) in enumerate([('待修小图','256 × 256  ·  JPEG 重压缩','camera/input.png'),('双候选修复结果','512 × 512  ·  整图输出','strong/camera/blend.png'),('高清原图','512 × 512  ·  仅用于对照','camera/reference.png')]):
    x=36+265*j
    txt(x,127,a,15,gr if j==1 else K,'B')
    photo(x,140,250,img)
    txt(x,409,b,11,gray)
body(442,'看头发、相机刻线和远处草地。修复后，一部分方块感减弱了。原图里能分辨的细纹理仍有不少没有恢复。')
body(466,'之前的两张小图是衣领和三脚架附近各 32 × 32 的局部。这次从整张照片重新生成输入，三张图显示相同视野。')
note(497,'原图取自 scikit-image 的 camera。先做半径 0.8 的高斯模糊，双三次缩小一半，再以 JPEG 质量 25 压缩，解码后取亮度。')
note(516,'同一张摄影师照片上，团队版为 27.696 dB，单路为 27.783 dB，双候选为 27.781 dB。单张图用于观察，主要结论看第 3 页。')
end()
page(2,'小组分工如何连起来','讲清楚一个问题，每一步只取一个名字','JPEG 会留下方块接缝。放大时，模型可能把接缝当成物体边缘。反过来，去接缝也可能抹掉衣领和支架的真边。')
for j,(name,line1,line2) in enumerate([('①  制造可验证的输入','用同一张高清图生成模糊、缩小、','压缩的小图，保留答案。'),('②  先校正压缩痕迹','从像素估计压缩痕迹强弱，','决定把亮度修正多少。'),('③  再放大两倍','让主干根据图像调整特征，','为每个小图像素预测四个值。'),('④  尝试局部修正','在四个值排成 2 × 2 之前，','比较一种修法与两种修法。')]):
    x=36+198*j;box(x,116,186,88,pale if j==3 else '#EDF3F3')
    txt(x+10,140,name,12.5,gr,'B',168);txt(x+10,164,line1,10.7,K,'R',166);txt(x+10,182,line2,10.7,K,'R',166)
head(235,'答辩时只保留下面四行，其他实验放在追问页')
table(249,[145,338,297],['讲解名称','做了什么','回答的问题'],[
['直接放大','让同一套自适应主干直接处理小图。','不先处理压缩痕迹会怎样？'],
['团队版','先校正小图，再交给自适应主干。','接缝少了，真边还在吗？'],
['单路修正','保留团队版，只额外预测一组四像素修正。','多加一点计算本身能带来多少提升？'],
['双候选融合','为同一位置提供两组修正，也允许维持原样。','多给一种选择，能否更好地保住轮廓？']],32,4)
call(431,'“先增加信息，再筛选”在这里具体指什么？','对同一个 2 × 2 小块，先提出两种可能画法，再从小图估计两种修法和原样各占多少。新增的是假设，原图不会传给模型。')
note(517,'新增分支从主干末端的 32 张特征图取信息。所有原有参数保持不变。两种候选由网络学习，没有预先规定哪条边必须向哪边移。')
end()
page(3,'主实验','双候选有小幅增益，单路修正的平均分更高','80 张 DIV2K 整图接受同一组模糊和重压缩。下表使用同一套自适应主干，比较每张图的亮度误差和结构相似度。')
data=[['直接放大','27.3161','−0.3991','0.75911','0 / 80','60,422','1.52 ms']]
for m,label,n in [('team','团队版','71,295'),('one','单路修正','75,524'),('blend','双候选融合','75,596')]:
    a=metrics[m]
    data.append([label,f(m,'mean_psnr',4),('+'+f(m,'delta_psnr',4)) if m!='team' else '基准',f(m,'mean_ssim',5),a['wins']+' / 80' if m!='team' else '—',n,'%.2f ms'%times['adaptive_'+m]])
table(117,[140,105,126,108,107,96,98],['方法','PSNR ↑','相对团队版','SSIM ↑','提高的图','总参数','推理中位数'],data,32,4)
note(296,'四种方法均在本机重新运行。直接放大与团队版各自对照仓库归档，单图最大偏差小于 0.000004 dB。PSNR 单位为 dB。')
head(326,'把总效果和个人新增效果拆开讲')
body(349,'团队校正带来约 0.399 dB。加双候选后，共比直接放大高 0.441 dB，80 张都提高。其中双候选额外贡献 0.0415 dB。')
body(371,'这相当于逐图均方误差的几何平均值再降约 0.95%。这个量级很小，不能换算成“人眼觉得清晰了多少”。')
body(393,'双候选相对团队版的 95% 配对区间为 +0.0274 到 +0.0559 dB。与单路直接比，双候选有 11 张得分更高，69 张更低。')
call(412,'如果只按重压缩下的平均分和速度选演示版，单路修正更合适。','双候选比单路多 72 个参数。单独打分和加权仍带来额外计算，在这台电脑上每张多约 0.81 毫秒。')
note(498,'测速使用 RTX 4060 Laptop，单张 256 × 256 亮度图，单精度，预热 30 次后同步计时 100 次。直接放大单独计时，其余三项交错计时。')
note(516,'输入已在显存，计时包含压缩置信度计算，不含读写、解码或传输。没有据此估算手机速度。区间按原图配对重抽 10,000 次。')
end()
page(4,'轮廓检查','少了假接缝，真边缘就一定更准吗？','JPEG 的方块边界有时落在平坦草地上，有时刚好穿过三脚架。分开计算这两种位置，可以查出平均分掩盖了什么。')
table(116,[159,165,159,148,149],['自适应主干','假接缝率 ↓','强边误差 ↓','阶跃位置误差 ↓','细线位置误差 ↓'],[
['团队版','2.625%','43.285','0.1081','0.1295'],['单路修正','1.982%','43.828','0.1074','0.1243'],['双候选融合','2.106%','43.437','0.1015','0.1257']],31,3)
note(259,'前两列取自 80 张真实照片的合成退化。原图块界亮度差小于 8、输出达到 16 记为假接缝。真值差至少为 64 时计算有符号差值的绝对误差。')
note(277,'后两列来自单独生成的 60 幅明暗阶跃与 60 幅细线，每幅 72 个截面。误差单位为高清像素。两列不和照片的灰度误差混算。')
head(308,'双候选保住了什么？')
body(331,'假接缝率从 2.625% 降到 2.106%，相对减少约五分之一。单路降得更多，但它在真实强边处的亮度跳变误差也更大。')
body(353,'双候选的强边误差比团队版高 0.152 个灰度级，区间从 −0.080 到 +0.375。三轮中有两轮好于单路，一轮略差。')
body(375,'合成直边的平均定位误差更小，但相对单路仅 25 / 60 个场景占优。细线的定位则略逊于单路。')
head(407,'再看真实照片中的孤立轮廓')
body(431,'按原图筛出 405,369 处孤立明暗分界，先在每张图内平均，再让 80 张图等权。团队版平均位置误差为 0.38893 个高清像素。')
body(454,'双候选为 0.38741，单路为 0.38576。双候选比团队版少约 0.0015 个像素，远不足以据此声称肉眼可见的轮廓改善。')
note(486,'横纵截面按原图两侧亮度的中点定位。无法唯一匹配或偏离超过 3 像素时计 4 像素。此诊断仅覆盖两侧平坦、对比明显的孤立边缘。')
note(508,'对外可讲的结论是重压缩下假接缝减少。真实轮廓是否普遍更接近原图，现有结果还不能确定。')
end()
page(5,'相关工作与团队特色','能复用的小校正器，是团队最有证据的优势','已有研究做过先去伪影再放大，也做过多路预测加权。这个课设的价值可以落到可复用性、额外开销和轮廓代价上。')
for j,(name,desc,url) in enumerate([('Shi 等 · CVPR 2016','ESPCN 在小图上计算，末端将通道重排成大图。团队沿用这种高效的放大方法。',paper1),('Zhang 等 · 2023','先去掉小图上的压缩伪影，再做超分辨率。团队额外检验前端能否直接换到别的主干。',paper2),('Michelini 等 · WACV 2022','edge-SR 已对多路放大结果加权。本轮把原样保留和两个有界修正放在同一个局部比较。',paper3)]):
    y=127+27*j;link(36,y,name,url);txt(225,y,desc,11.6,K,'R',590)
head(219,'同一个 10,873 参数的原版校正器，换三个冻结主干')
table(233,[166,118,120,125,119,132],['主干','主干参数','直接放大','加校正器','重压缩提升','干净图直接放大'],[
['团队 ESPCN','58,212','25.723','25.976','+0.252','29.464'],
['SwinIR-S','910,152','25.504','25.935','+0.431','32.347'],
['EDSR-baseline','1,369,883','25.554','25.942','+0.388','32.015']],29,1)
note(367,'来源为团队 Kodak 24 张照片的中心区域评测，112 × 112 输入、224 × 224 输出。表中分数是 PSNR-Y，单位 dB。增量按未舍入值计算。')
body(392,'三套主干在重压缩下各有 24 / 24 张提高。校正器在主干之间直接复用。双候选分支依赖内部特征，尚未完成同样的迁移。')
body(415,'干净图上，两种外部模型都明显更高。各主干的训练条件不同，单凭重压缩小样本不能宣称小网络全面超过大网络。')
body(438,'旧插件也有代价。可测的 22 张图上，三种主干的强边误差平均分别增加 3.26、5.69、5.40 个灰度级。')
note(468,'这里按仓库的 360 条逐图记录重新计算，未重跑两个外部模型。原版校正器与第 3 页的配套重训权重分属不同实验，增量不能相加。')
link(36,504,'团队的跨主干实验与数据',repo+'espcn_jpeg_plugin_transfer_20261210/README.md')
link(253,504,'SwinIR 原论文',paper4);link(403,504,'EDSR 原论文',paper5);txt(816,504,'绿色下划线可打开原始材料',10,gray,right=True)
end()
page(6,'实验记录与答辩备查','硬选为什么失败，软融合又解决了多少？','先在普通主干上测试你的想法，再固定训练设置，换到团队已有的自适应主干。两套主干分别训练各自的新增分支。')
head(129,'第一轮   /   一块只选一种修法')
body(152,'冻结普通主干及前端。用 48 张图训练两种修法，再用另外 16 张训练选择器。每个小块可以选原样、第一种或第二种。')
body(174,'在重压缩的 80 张图中，有 1.54% 的小块被改动。约 40.2 万块误差减小，46.3 万块增大，平均分比原来低 0.0029 dB。')
body(196,'如果事后看答案再选，可高 0.971 dB。这只能诊断候选里有更好的局部解，实际推理看不到答案，也无法保证从小图推断出来。')
head(229,'第二轮   /   同时学习候选和权重')
body(253,'单路与双候选在同一批 64 张训练图的 4,096 对小块上各更新 2,250 步。修正幅度上限为 8 个灰度级，双候选另有方向辅助损失。')
body(275,'普通主干上，双候选比原模型高 0.0443 dB，比用同一批候选做等权平均高 0.0261 dB。单路仍高于双候选。')
table(291,[221,192,182,185],['相对自适应团队版的变化','单路修正 / dB','双候选融合 / dB','双候选减单路 / dB'],[
['重压缩 · 三次训练均值','+0.0531','+0.0425','−0.0105'],
['轻压缩 · 主实验','+0.0008','−0.0066','−0.0074'],
['无额外压缩 · 主实验','0.0000','0.0000','0.0000']],28,1)
note(421,'三次初始化依次为 100、101、102。正文以预先指定的 100 为主。轻压缩下两种方法相对团队版的区间均跨零。')
note(440,'DIV2K 训练取 0001 至 0064，开发用 0801 至 0820，整图复评用 0821 至 0900。沿用团队验证集，不能当作新的独立盲测。')
note(459,'整图高斯模糊半径在 0.4 到 1.2 之间，缩小两倍后 JPEG 质量取 25 或 80。对照组只做双三次缩小。8 位亮度图四边各去两像素。')
note(478,'新增模块属于 AI 辅助探索。课程要求学生本人完成的部分，应由组员独立实现、复核，并按任课教师的要求说明使用情况。')
link(36,507,'普通主干及重建前端',repo+'espcn_jpeg_correction_reconstruction_20261203/README.md')
link(240,507,'自适应主干及配套前端',repo+'espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204/README.md')
txt(816,507,'实验包附逐图数据、模型与复核脚本',10,gray,right=True)
end();c.save()

