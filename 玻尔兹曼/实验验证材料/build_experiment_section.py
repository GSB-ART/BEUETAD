"""Create a manuscript-ready experimental section from the frozen Boltzmann run."""
import copy
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

RUN = Path(__file__).resolve().parent.parent
OUT = Path(__file__).parent / 'output/boltzmann_experiment_20261125'
MANUSCRIPT = Path(__file__).resolve().parent / '基于玻尔兹曼方程的恶意流量检测.docx'
REFERENCE = Path(__file__).resolve().parent / '基于BiLSTM-TF混合模型的航班延误时间预测_高明金.docx'


def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def draw_model():
    w, h = 2000, 1400
    im = Image.new('RGB', (w, h), 'white'); draw = ImageDraw.Draw(im)
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    def f(size): return ImageFont.truetype(font_path, size)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="white"/>']
    def text(x, y, s, size=36, fill='#172b3a'):
        draw.multiline_text((x,y), s, font=f(size), fill=fill, anchor='mm', align='center', spacing=14)
        lines=s.split('\n'); start=y-(len(lines)-1)*(size+14)/2
        for n,line in enumerate(lines):
            svg.append(f'<text x="{x}" y="{start+n*(size+14)}" dominant-baseline="central" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="{size}" fill="{fill}">{escape(line)}</text>')
    def box(x,y,bw,bh,s,fill='#eef5fa',size=36):
        draw.rounded_rectangle((x,y,x+bw,y+bh),radius=16,fill=fill,outline='#66839a',width=3)
        svg.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="16" fill="{fill}" stroke="#66839a" stroke-width="3"/>')
        text(x+bw/2,y+bh/2,s,size)
    def arrow(points, color='#607386'):
        draw.line(points,fill=color,width=4)
        x,y=points[-1];px,py=points[-2]
        import math
        a=math.atan2(y-py,x-px)
        tri=[(x,y),(x-18*math.cos(a-.5),y-18*math.sin(a-.5)),(x-18*math.cos(a+.5),y-18*math.sin(a+.5))]
        draw.polygon(tri,fill=color)
        svg.append('<polyline fill="none" stroke="'+color+'" stroke-width="4" points="'+' '.join(f'{a},{b}' for a,b in points)+'"/>')
        svg.append('<polygon fill="'+color+'" points="'+' '.join(f'{a},{b}' for a,b in tri)+'"/>')
    text(1000,40,'玻尔兹曼残差检测流程',50)
    box(60,120,550,190,'Testbed D 流级 Parquet\nTLS流筛选与时间划分\n训练 / 验证 / 测试',size=35)
    box(730,120,550,190,'四维相空间映射\n双向字节数与双向速率\n正常训练流拟合尺度',size=35)
    box(1400,120,550,190,'60秒窗口与12⁴分箱\n高斯平滑带宽0.5\n正常训练窗口参考强度',size=35)
    arrow([(610,215),(730,215)]);arrow([(1280,215),(1400,215)])
    arrow([(1675,310),(1675,390),(275,390),(275,470)])
    for center in [765,1255,1745]: arrow([(1675,390),(center,390),(center,470)])
    terms=[('时间演化项 T\n相邻窗口的密度变化',60),('统计漂移项 D\n速率与统计梯度作用',550),('外力驱动项 F\n预处理映射偏移修正',1040),('碰撞项 C\n相似度 聚集度 互信息',1530)]
    for s,x in terms: box(x,470,430,190,s,size=32)
    for center in [275,765,1255,1745]: arrow([(center,660),(center,735),(500,735),(500,810)])
    box(80,810,840,190,'逐流计算方程残差\nR = |T + D + F − C|\n碰撞项独立计算，不拟合其他方程项',size=35)
    box(1100,810,830,190,'训练正常残差确定 μ、σ\n验证集F1选择 k = 2.5\n固定阈值 θ = μ + kσ',fill='#fff5e6',size=35)
    arrow([(500,1000),(500,1095),(1000,1095),(1000,1160)])
    arrow([(1515,1000),(1515,1095),(1000,1095)])
    box(570,1160,860,170,'固定配置评估全部992条测试流\nR > θ 判为恶意，否则判为正常',size=37)
    text(1000,1370,'窗口级离线数值实现；尺度与基准仅由训练数据确定',30)
    svg.append('</svg>')
    im.save(OUT/'模型示意图.png',dpi=(300,300));(OUT/'模型示意图.svg').write_text(''.join(svg),encoding='utf-8')


def draw_confusion(m):
    im=Image.new('RGB',(1300,780),'white');d=ImageDraw.Draw(im)
    def font(n):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    def t(x,y,s,n=35):d.multiline_text((x,y),s,font=font(n),fill='#17324a',anchor='mm',align='center',spacing=12)
    t(650,55,'测试集混淆矩阵  N = 992',43)
    t(510,135,'预测正常');t(970,135,'预测恶意')
    t(125,320,'真实\n正常');t(125,570,'真实\n恶意')
    for x,y,code,val,col in [(285,200,'TN',m['tn'],'#e4eff7'),(745,200,'FP',m['fp'],'#fff0ed'),(285,450,'FN',m['fn'],'#fff0ed'),(745,450,'TP',m['tp'],'#e4eff7')]:
        d.rectangle((x,y,x+450,y+240),fill=col,outline='#b9c9d5',width=3)
        t(x+225,y+95,str(val),60);t(x+225,y+175,code,31)
    t(650,745,'正常969条，恶意23条；误报1条，漏检4条',31)
    im.save(OUT/'测试集混淆矩阵.png',dpi=(300,300))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selected=load(RUN/'results/selection.json')['selected']; metrics=load(RUN/'results/split_metrics.json')
    cfg=load(RUN/'results/trial-06/config.json')
    assert selected['metrics']['validation']==metrics['validation']
    assert (cfg['window_seconds'],cfg['bins_per_dimension'],cfg['gaussian_sigma_bins'],selected['k'])==(60,12,.5,2.5)
    assert metrics['test']['tp']==19 and metrics['test']['fp']==1 and metrics['test']['flows']==992
    draw_model();draw_confusion(metrics['test'])
    doc=Document();s=doc.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7)
    s.top_margin=Cm(2.5);s.bottom_margin=Cm(2.54);s.left_margin=Cm(1.9);s.right_margin=Cm(1.9)
    styles=doc.styles
    for name in ['Normal','Title','Heading 1','Heading 2','Heading 3','Caption']:
        st=styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体' if name in ['Normal','Caption'] else '黑体')
    styles['Normal'].font.size=Pt(10.5)
    styles['Normal'].paragraph_format.line_spacing=1.2
    styles['Normal'].paragraph_format.space_after=Pt(4)
    styles['Normal'].paragraph_format.keep_with_next=False
    styles['Normal'].paragraph_format.keep_together=False
    styles['Title'].font.size=Pt(18)
    for name,size in [('Heading 1',15),('Heading 2',12),('Heading 3',11)]:
        styles[name].font.size=Pt(size);styles[name].paragraph_format.space_before=Pt(10);styles[name].paragraph_format.space_after=Pt(7)
    styles['Caption'].font.size=Pt(10);styles['Caption'].paragraph_format.space_after=Pt(7)
    md=[]; pending_page=[False]
    def p(text):
        para=doc.add_paragraph(text);para.paragraph_format.first_line_indent=Cm(.74);md.append(text+'\n');return para
    def heading(text,level=2):
        para=doc.add_heading(text,level=level)
        if pending_page[0]:para.paragraph_format.page_break_before=True;pending_page[0]=False
        md.append('#'*level+' '+text+'\n')
    def cap(text):
        para=doc.add_paragraph(text,style='Caption');para.alignment=WD_ALIGN_PARAGRAPH.CENTER;md.append(text+'\n')
    def table(headers,rows,widths):
        t=doc.add_table(rows=1,cols=len(headers));t.autofit=False
        for c,width in zip(t.columns,widths):c.width=Cm(width)
        for c,h in zip(t.rows[0].cells,headers):c.text=h
        for row in rows:
            for c,val in zip(t.add_row().cells,row):c.text=str(val)
        for ri,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
            if ri==0:repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
            for ci,cell in enumerate(row.cells):
                cell.width=Cm(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                pr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
                for edge in ['top','left','bottom','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
                pr.append(borders)
                mar=OxmlElement('w:tcMar')
                for edge in ['top','bottom','left','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:w'),'70');e.set(qn('w:type'),'dxa');mar.append(e)
                pr.append(mar)
                if ri==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EDF2');pr.append(sh)
                for para in cell.paragraphs:
                    para.paragraph_format.space_after=Pt(1);para.paragraph_format.space_before=Pt(1);para.paragraph_format.line_spacing=1.08
                    para.alignment=WD_ALIGN_PARAGRAPH.CENTER if ci==0 or len(str(row.cells[ci].text))<18 else WD_ALIGN_PARAGRAPH.LEFT
                    for run in para.runs:run.font.size=Pt(10);run.bold=ri==0
        md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in rows)+'\n')
        doc.add_paragraph().paragraph_format.space_after=Pt(1)
    def picture(name,width=16.6):
        para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(OUT/name),width=Cm(width));md.append(f'![{name}]({name})\n')
    def equation(text):
        para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
        math=OxmlElement('m:oMath');r=OxmlElement('m:r');t=OxmlElement('m:t');t.text=text;r.append(t);math.append(r);para._p.append(math);md.append(text+'\n')
    def newpage():pending_page[0]=True

    doc.add_paragraph('玻尔兹曼方程恶意流量检测实验验证',style='Title')
    heading('3 实验验证',1)
    p('为评估基于玻尔兹曼方程的恶意流量检测方法，采用TQH-C2 Testbed D的流级特征开展实验。实验保留时间演化、统计漂移、外力驱动及碰撞四个分项，通过正常训练流拟合参考尺度与残差统计量，在验证集选择数值超参数，并对固定配置的测试结果进行分析。')
    heading('3.1 实验环境与数据划分')
    p('实验在同一台Windows计算机上完成，使用VS Code管理项目，并通过Conda环境执行数值计算。当前实现依赖NumPy、SciPy及scikit-learn，不使用GPU或神经网络优化器。硬件及软件信息于2026年11月25日核对，如表2所示。')
    cap('表2 实验环境')
    table(['项目','配置'],[
        ['操作系统','Windows 11家庭版，版本10.0.26100，64位'],
        ['处理器','AMD Ryzen 7 6800H，8核16线程'],
        ['系统可见内存','约15.19 GiB'],['显卡','NVIDIA GeForce RTX 3060 Laptop GPU；本模型未使用GPU'],
        ['开发及运行环境','VS Code；Conda enc-ratio-tqh-d；CPU计算'],
        ['Python及数值计算','Python 3.12.16；NumPy 2.2.6；SciPy 1.18.1'],
        ['数据与评估工具','pandas 2.3.3；PyArrow 21.0.0；scikit-learn 1.7.2；joblib 1.6.0']], [4,13.2])
    p('原始Parquet共11528条记录，筛选TCP且具有TLS JA4标记的记录后得到9919条流。按流开始时间排序，依据冻结清单划分训练、验证和测试集，比例约为8∶1∶1，如表3所示。流标识不跨分区重复；该划分按流数执行，边界处同一抓包可能覆盖不同分区。')
    cap('表3 数据集划分')
    table(['划分','总流数','正常流','恶意流','恶意占比'],[['训练集',7935,6063,1872,'23.59%'],['验证集',992,968,24,'2.42%'],['测试集',992,969,23,'2.32%']],[3.4,3.1,3.1,3.1,4.5])
    p('正常训练流用于确定坐标变换、密度参考及残差均值和标准差；验证标签仅用于候选配置比较；全部992条测试流用于最终评估，不再取历史950条子集。')

    newpage();heading('3.2 评价指标与检测流程')
    p('将恶意流定义为正类，采用Accuracy、F1、Recall和Precision评价检测性能。TP、TN、FP、FN分别表示正确检出的恶意流、正确识别的正常流、误报正常流和漏检恶意流。F1、Recall及Precision均采用恶意类二分类口径。')
    equation('Accuracy = (TP + TN) / (TP + TN + FP + FN)')
    equation('F1 = 2TP / (2TP + FP + FN)')
    equation('Recall = TP / (TP + FN)    Precision = TP / (TP + FP)')
    p('模型处理流程如图1所示。统计坐标采用双向载荷字节数，时序坐标采用双向字节速率，构成四维特征空间，时间按窗口离散。目的IP与端口用于计算连接聚集度，不直接作为统计坐标输入。')
    picture('模型示意图.png',16.0);cap('图1 基于玻尔兹曼残差的恶意流量检测流程')
    p('四分项合成逐流残差R=|T+D+F−C|。碰撞项由元数据相似度、目的连接重复比例及局部互信息贡献等权汇总；其中相似度为流统计代理，而非原始载荷模式相似度。该实现为窗口级离线检测，前向差分使用同一分区的相邻窗口，末窗采用后向差分，单窗口分段采用内部观测割线，未跨分区借用未来数据。')

    newpage();heading('3.3 超参数设置')
    p('窗口长度、每维分箱数、高斯平滑带宽及阈值系数共同影响残差分布。候选范围为窗口{60，180，300}秒、分箱{6，8，12}、平滑带宽{0.5，0.75，1.0}以及k从2到8、步长0.25。共拟合27套密度配置，每套比较25个阈值，形成675组候选。')
    p('以验证集F1最大为选择标准，F1相同时比较验证Accuracy，仍相同时按固定遍历次序保留配置。最终采用60秒窗口、12分箱、带宽0.5和k=2.5。该配置为本轮候选范围内保留的并列最优之一，不表示全局唯一最优。具体参数见表4。')
    cap('表4 模型超参数及数值设置')
    table(['参数','说明','值'],[
        ['Δt','时间窗口长度；验证集选择','60 s'],['B','每个特征维度的分箱数量；验证集选择','12'],
        ['σg','高斯平滑带宽，以分箱宽度为单位；验证集选择','0.5'],['k','正常残差标准差的阈值系数；验证集选择','2.5'],
        ['h','流间高斯相似度带宽；本轮固定','0.25'],['qL，qU','正常训练流log1p特征参考分位点','0.005，0.995'],
        ['dmin','计算字节速率的时长下限','0.001 s'],['d','统计2维＋时序2维的特征空间维数','4'],
        ['Nref','训练窗口正常流平均计数，含零正常流窗口','12.1503006012'],
        ['Agg','碰撞项聚合算子；独立于方程导数','三指标等权平均'],
        ['采样方式','相空间网格分项取值','线性插值'],['边界方式','末窗及单窗口分段的时间差分处理','后向差分／内部割线'],
        ['μR','正常训练流残差均值','1102.09613938'],['σR','正常训练流残差总体标准差','1060.90986102'],
        ['θ','按μR+kσR计算的实际判定阈值','3754.37079193'],['seed','配置记录的随机种子；未做种子搜索','31415']], [2.8,9.2,5.2])
    p('μR、σR与Nref为训练数据计算得到的拟合量，不是人工搜索的超参数；σg与σR含义不同。当前模型没有epoch、学习率、batch size或Adam配置。坐标经log1p和训练分位数缩放后采用arctan连续映射；密度使用正常训练窗口计数作固定参考。')
    p('外力项按预处理前后映射偏移与窗口时长构造，是无量纲数值修正；固定参考密度保留窗口流量强度，属于强度估计解释，与每窗积分为1的条件概率密度不同。上述数值约定的物理量纲一致性仍待进一步论证。')

    newpage();heading('3.4 实验结果')
    heading('3.4.1 检测结果分析',3)
    p('固定所选配置后，对三分区计算检测指标，结果见表5。测试集Accuracy为99.50%、F1为88.37%、Recall为82.61%、Precision为95.00%。训练结果用于拟合诊断；验证结果用于参数选择；测试结果用于报告本配置下的检测表现。')
    cap('表5 玻尔兹曼模型的检测结果')
    table(['数据划分','流数','Accuracy','F1','Recall','Precision'],[[label,m['flows'],f"{m['accuracy']:.2%}",f"{m['f1']:.2%}",f"{m['recall']:.2%}",f"{m['precision']:.2%}"] for split,label in [('train','训练集'),('validation','验证集'),('test','测试集')] for m in [metrics[split]]],[2.7,2.1,3.1,3.1,3.1,3.1])
    picture('测试集混淆矩阵.png',13.2);cap('图2 测试集检测混淆矩阵')
    p('在969条正常流中，968条被正确识别，误报1条，正常流误报率为0.10%；在23条恶意流中，检出19条，漏检4条，漏检率为17.39%。20条报警中有19条为恶意，因此Precision为95.00%。模型具有较低误报率，但仍存在漏检，不能据此表述为全面检出。')
    p('正常流占测试集的97.68%，全部预测为正常也可获得97.68%的Accuracy，因此较高Accuracy不等于较高恶意检出能力。应同时关注F1与Recall；本模型比全部判正常的Accuracy高约1.81个百分点，同时检出19条恶意流。')
    p('训练Recall为96.69%，测试Recall降至82.61%，反映当前时间划分下存在检测差异，但单次结果不足以确定差异来自过拟合或分布变化。测试恶意流仅23条，每增加或减少1条检出，Recall便变化约4.35个百分点，仍需扩大测试规模。')

    newpage();heading('3.4.2 不同模型性能对比',3)
    p('采用同一批992条测试流及相同二分类指标比较四个模型，结果见表6。β-VAE为正常训练缩放适配版，ET-SSL为流统计适配版，RAPIER为作者流水线的本地适配。各模型输入及实现差异按基线实验说明保留。')
    cap('表6 不同模型在完整测试集上的性能对比')
    table(['模型','Accuracy','F1','Recall','Precision'],[['β-VAE＋ANOVA–MI','98.29%','73.02%','100.00%','57.50%'],['ET-SSL','94.86%','30.14%','47.83%','22.00%'],['RAPIER','42.54%','7.47%','100.00%','3.88%'],['本文模型','99.50%','88.37%','82.61%','95.00%']],[5.2,3,3,3,3])
    p('本文模型的Accuracy、F1及Precision在表中最高。相较β-VAE，F1和Precision分别高15.35、37.50个百分点，但Recall低17.39个百分点。优势体现为减少误报和改善F1，同时仍漏检4条恶意流，不能据此宣称全面优于其他模型。')
    heading('3.4.3 超参数选择结果分析',3)
    grid=RUN/'results/grid_search_figures/selected_k2p5_grid_27.png'
    import shutil
    shutil.copy2(grid,OUT/'验证集超参数网格图.png')
    picture('验证集超参数网格图.png',16.6);cap('图3 固定k=2.5时的27组验证集F1切片')
    p('图3的数值为验证F1百分数，红星标记60秒、12分箱、带宽0.5的保留组合，验证F1为80.00%。该图只展示最终k=2.5下的27组切片；完整675组中有2组并列最高，红星不表示唯一最优。')
    p('在60秒窗口、带宽0.5下，分箱8的F1为76.92%，分箱12为80.00%；分箱12的带宽增至1.0时，F1降至62.86%。密度分辨率和平滑程度影响检测表现，结论限于本次候选范围。')
    heading('3.4.4 实现范围与泛化讨论',3)
    p('本实验直接对2.2—2.3.4的原始残差设阈值，尚未验证2.4的归一化和贡献归因；相似度代理、强度参考及边界规则为数值实现约定。同一验证、测试数据已多轮查看，后续应冻结配置，另用独立时段或测试床开展消融及泛化验证；当前不作跨域或实时性结论。')
    # Local reproducibility appendix stays separate from the paper-ready section.
    doc.core_properties.title='玻尔兹曼方程恶意流量检测实验验证';doc.core_properties.author=''
    # Remove inherited decorative title rules from the default Word template.
    for element in [doc.element, doc.styles.element]:
        for border in list(element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    target=OUT/'玻尔兹曼模型实验验证.docx';doc.save(target)
    (OUT/'玻尔兹曼模型实验验证.md').write_text('\n'.join(md),encoding='utf-8')
    sources=[RUN/'results/selection.json',RUN/'results/split_metrics.json',RUN/'results/trial-06/config.json',RUN/'results/checkpoint_replay_audit.json',MANUSCRIPT,REFERENCE]
    audit={'created':'2026-11-25','scope':'Standalone section3; source manuscripts unchanged; no model training or tuning.',
           'runtime':'enc-ratio-tqh-d Python3.12.16 NumPy2.2.6 SciPy1.18.1 pandas2.3.3 sklearn1.7.2 pyarrow21.0.0 joblib1.6.0',
           'selected':{k:selected[k] for k in ['window_seconds','bins_per_dimension','gaussian_sigma_bins','k','mu','sigma','threshold']},
           'metrics':metrics,'source_sha256':{str(p):sha(p) for p in sources}}
    (OUT/'实验依据与数据核对.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'复现文件索引.md').write_text(f'# 玻尔兹曼实验复现文件\n\n实验根目录：`{RUN.as_posix()}`\n\n入口：`run_search.py`；保存模型评分核对：`verify_saved_model.py`。\n\n最终配置：`results/trial-06/config.json`；选参记录：`results/selection.json`；模型：`results/best_model.joblib`；指标：`results/split_metrics.json`；逐流预测：`results/predictions.jsonl`；全部候选：`results/all_675_combinations.csv`；图与数据：`results/grid_search_figures`。\n\n本文档与图仅整理既有实验，不触发重跑，也不改动原稿和参考文档。原始残差阈值为3754.3707919334333，未实施攻击类型归因。\n',encoding='utf-8')
    (OUT/'artifact.md').write_text('Reference structure only: chapter3 environment, evaluation metrics, hyperparameter table (parameter/explanation/value), results and comparisons. Author manuscript supplies model terminology, A4 page size and margins1.9/1.9/2.5/2.54cm. Standalone section, no source edits; no flight-prediction metrics, epochs, five-fold cross-validation or RTX4060 borrowed. Figures native schematic, validation grid and actual confusion matrix. Expected5 pages; verify all final pages with native Word rendering because bundled LibreOffice is absent.\n',encoding='utf-8')
    print(target)


if __name__=='__main__':main()
