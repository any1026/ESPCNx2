"""Rebuild the offline pilot note from the archived per-image summaries."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT/'pilot'
def pairs(run,part):
    with (P/run/part/'comparisons.csv').open(encoding='utf-8-sig') as f:
        return {(r['group'],r['ref'],r['metric']):r for r in csv.DictReader(f) if r['method']=='full'}
m=pairs('mean_100_101_102','test')
m.update(pairs('mean_100_101_102','stress'))
one=pairs('100','test')
def fm(v,signed=False):return format(float(v),'+.4f' if signed else '.4f').replace('-','−')
def ci(r):return '['+fm(r['lo'],True)+', '+fm(r['hi'],True)+']'
def table(header,rows):
    row=lambda name,vals:'<tr>'+''.join(f'<{name}>{v}</{name}>' for v in vals)+'</tr>'
    return '<div class="scroll"><table><thead>'+row('th',header)+'</thead><tbody>'+''.join(row('td',v) for v in rows)+'</tbody></table></div>'
groups={'q25':'重压缩 Q25','mixed':'随机 Q45–85','q80':'轻压缩 Q80','avg3':'三档等权均值','q15':'极重压缩 Q15','q85':'轻压缩 Q85','clean':'无模糊、无 JPEG'}
rows=[]
for g,name in groups.items():
    b=m[g,'base','psnr'];d=m[g,'direct','psnr'];q=m[g,'q_only','psnr']
    rows.append([name,fm(d['base']),fm(b['base']),fm(q['base']),'<strong>'+fm(b['mean'])+'</strong>',fm(b['delta'],True),f"{b['better']} / {b['tie']} / {b['worse']}"])
headers=['输入条件','直接放大','校正主干','仅加质量提示¹','完整模型','相对主干','胜 / 平 / 负']
vis=[]
for g in ['q15','q25','mixed','q80','q85','avg3']:
    r=m[g,'q_only','psnr']
    a,b,c=[100*(float(r[k])+.005)/.025 for k in ('lo','hi','delta')]
    assert 0<=a<=c<=b<=100
    mark=f'<div class="plot"><i style="left:{a}%;width:{b-a}%"></i><b style="left:{c}%"></b></div>'
    vis.append([groups[g],mark,fm(r['delta'],True),ci(r),r['better']+'/80'])
ab=[]
for k,name in [('no_front','绕过原低清校正器'),('fixed_condition','将退化条件固定为 0.5'),('mean_only','关闭 X、Y 方向细节，保留共同亮度'),('no_x','仅关闭 X 方向细节'),('no_y','仅关闭 Y 方向细节'),('detail_only','关闭共同亮度，保留方向细节'),('hint','去掉显式质量值，保留跨块提示'),('q_only','保留质量值，去掉跨块提示'),('neither','同时去掉质量值与跨块提示')]:
    r=one['avg3',k,'psnr']
    ab.append([name,'重新训练' if k in ('q_only','hint','neither') else '推理开关',fm(r['base']),fm(r['delta'],True),ci(r)])
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四部分融合与消融结果</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#16324b;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}main{max-width:1080px;margin:24px auto;background:white;padding:4% 5%}h1{font-size:clamp(25px,4vw,36px);margin:.35em 0;line-height:1.35}h2{font-size:22px;margin:1.5em 0 .4em}h3{font-size:18px}p{margin:.6em 0}header{border-top:5px solid #0b776e;padding-top:14px}header span,strong{color:#006c60;font-weight:700}small,.note{color:#4a6172;font-size:14px}.lead{font-size:18px}.scroll{overflow:auto;margin:14px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}td,th{padding:9px 8px;text-align:right;border-bottom:1px solid #dae4e9}td:first-child,th:first-child{text-align:left}th{background:#eaf1f4}section:first-of-type tr:nth-child(4) td{background:#e6f4f0;font-weight:bold}.plot{height:16px;background:linear-gradient(90deg,transparent 19.7%,#8ca0ad 19.7%,#8ca0ad 20.3%,transparent 20.3%);position:relative;min-width:170px}.plot i,.plot b{position:absolute;background:#008678;top:7px;height:3px}.plot b{width:9px;height:9px;top:4px;border-radius:50%;transform:translateX(-50%);background:#16324b}aside{border-left:4px solid #bd7130;padding:10px 16px;background:#fff7ec;margin:18px 0}footer{border-top:1px solid #cfdbe0;margin-top:24px;padding-top:12px}code{color:#00685c} @media print{body{background:white}main{padding:0;margin:0}h2,h3{break-after:avoid}tr,aside{break-inside:avoid}.scroll{overflow:visible}table{font-size:11px}th,td{padding:5px}body{font-size:13px}.more{break-before:page}*{print-color-adjust:exact}}
</style><main><header><span>ESPCN ×2　/　DIV2K 复评　/　64 图试训</span>
<h1>完整模型在三档压缩下均有提升</h1>
<p class="lead">三次训练取均值后，完整模型比直接放大高 <strong>0.2530 dB</strong>，比已有校正主干高 <strong>0.0789 dB</strong>。同图三档取平均后，80 张里有 71 张超过校正主干。后一个差值的 95% 配对区间为 [+0.0540, +0.1033] dB。</p></header>
<section><h2>整图评测 <small>PSNR-Y，单位 dB，越高越好</small></h2>"""+table(headers,rows[:4])+"""
<p class="note">¹ 此列也训练 X/Y 分支，输入保留 JPEG 质量值，跨块差值通道置零。完整模型给出这两种信息。胜平负相对原校正主干。每图先平均种子 100、101、102 的得分，三档再按同图等权平均，最后平均 80 张。显示值四舍五入。</p>
<p>在种子 100 上，结构相似性 SSIM 由 0.8116 提高到 0.8158，79 张提高。SSIM 仅测了这次主实验。</p></section>
<h2>跨块修正图能额外贡献多少</h2>
<p>给两个网络相同的质量值、样本、训练步数和初始权重，只改变一张输入图。图中的点是完整模型相对仅用质量提示的增量，横线是 95% 配对区间，竖线为零。</p>"""+table(['输入条件','−0.005 至 +0.020 dB','增量','95% 区间','提高图数'],vis)+"""
<p>主实验三档合计只多 0.0020 dB，40 张升、40 张降。额外测试的 Q15 有 64 张升，平均多 0.0135 dB。可以在新数据上检验一个具体猜想，重压缩时块缝更明显，知道它的位置可能更有用。</p>
<aside>Q25 下，完整模型把低反差区域的假接缝率从 2.63% 降至 1.57%，强边缘的亮度跳变误差也从 43.29 升至 45.63。平均分提高的同时，一部分真边缘受到过度平滑。Q80 下，强边缘误差下降，假接缝率略升。</aside>
<h2 class="more">四部分如何放在一个模型里</h2>
<p>低清校正器先处理压缩痕迹，自适应 ESPCN 根据模糊和压缩特征给出初步放大结果。跨块网络并行读取原图，在 8×8 网格上计算局部修正。最后，双方向分支读取 32 通道特征、原校正差值、JPEG 质量值和跨块差值。两个方向分别补左右差和上下差，两路还共同估计亮度变化。</p>
<h2>固定种子 100 的消融 <small>完整模型为 29.0192 dB</small></h2>"""+table(['去掉或固定的部分','对照方式','对照 PSNR','完整减对照','95% 区间'],ab)+"""
<p>同一权重下，方向细节的增量为 0.0139 dB，亮度修正的贡献更大。单独关闭某部分与移除后重新训练回答的问题不同，各行差值不能相加。跨块提示本身仍使用质量值。单个种子和三个种子合并的区间可能不同。</p>
<h2>补充测试 <small>单独汇报，不计入三档平均</small></h2>"""+table(headers,rows[4:])+"""
<p>对无模糊、无 JPEG 的输入，额外分支按设计旁路，结果与校正主干完全相同，低于普通 ESPCN。正式实验建议额外在 Vimeo-90K 官方测试清单中选定的中间帧上复验，尤其关注 Q15 与轻压缩下的差异。</p>
<footer class="note">这是本机的 AI 辅助探索实验。冻结已训练的主干、条件模块、校正器和跨块权重，仅训练 4888 个参数。64 张训练图生成 4096 对裁块，每批 16 对，2250 步。复用 DIV2K 0821–0900 的 80 张整图，模拟模糊、缩小、JPEG 压缩，在已知压缩质量及网格对齐条件下计算两倍输出相对高清原图的 8 位 Y 通道误差，四周裁 2 像素。区间按图重抽 10000 次，反映图像间的不确定性。全量训练及 Vimeo 外部实测仍待运行。数据见包内 pilot/mean_100_101_102 和 pilot/100。</footer></main></html>"""
(ROOT/'FourSR-results.html').write_text(html,encoding='utf8')

