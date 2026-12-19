import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
)

OUT_PDF = r"E:\BeFriendsWithLatency\Be_Friends_With_Latency_Technical_Report_ZH.pdf"
FIG_DIR_S1 = r"E:\BeFriendsWithLatency\FlappyTransformer_Archive\figures"
FIG_DIR_S2 = r"E:\BeFriendsWithLatency\WindPendulum_Stage2\results"

# Register Microsoft YaHei (regular + bold) from Windows Fonts
pdfmetrics.registerFont(TTFont("MSYH", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("MSYH-Bold", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))
pdfmetrics.registerFontFamily("MSYH", normal="MSYH", bold="MSYH-Bold", italic="MSYH", boldItalic="MSYH-Bold")

NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F1F5F9")
HIGHLIGHT_BG = colors.HexColor("#EFF6FF")

PAGE_W, PAGE_H = letter
MARGIN_L = 0.72 * inch
MARGIN_R = 0.72 * inch
MARGIN_T = 0.72 * inch
MARGIN_B = 0.72 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R


def build_styles():
    s = {}
    s["title"] = ParagraphStyle(
        "TitleZH", fontName="MSYH-Bold", fontSize=15.5, leading=22.0,
        alignment=TA_CENTER, textColor=NAVY, spaceAfter=6, wordWrap="CJK",
    )
    s["subtitle"] = ParagraphStyle(
        "SubtitleZH", fontName="MSYH", fontSize=9.8, leading=14.5,
        alignment=TA_CENTER, textColor=SLATE, spaceAfter=8, wordWrap="CJK",
    )
    s["author"] = ParagraphStyle(
        "AuthorZH", fontName="MSYH-Bold", fontSize=10.5, leading=14.0,
        alignment=TA_CENTER, textColor=colors.black, spaceAfter=2, wordWrap="CJK",
    )
    s["affiliation"] = ParagraphStyle(
        "AffZH", fontName="MSYH", fontSize=9.0, leading=13.0,
        alignment=TA_CENTER, textColor=MUTED, spaceAfter=10, wordWrap="CJK",
    )
    s["abstract_body"] = ParagraphStyle(
        "AbsZH", fontName="MSYH", fontSize=8.8, leading=14.0,
        alignment=TA_JUSTIFY, textColor=colors.HexColor("#1E293B"), wordWrap="CJK",
    )
    s["h1"] = ParagraphStyle(
        "H1ZH", fontName="MSYH-Bold", fontSize=11.8, leading=16.5,
        textColor=NAVY, spaceBefore=12, spaceAfter=5.0, keepWithNext=True, wordWrap="CJK",
    )
    s["h2"] = ParagraphStyle(
        "H2ZH", fontName="MSYH-Bold", fontSize=10.0, leading=14.5,
        textColor=SLATE, spaceBefore=8, spaceAfter=3.5, keepWithNext=True, wordWrap="CJK",
    )
    s["body"] = ParagraphStyle(
        "BodyZH", fontName="MSYH", fontSize=9.2, leading=15.0,
        alignment=TA_JUSTIFY, textColor=colors.HexColor("#0F172A"), spaceAfter=5.5, wordWrap="CJK",
    )
    s["bullet"] = ParagraphStyle(
        "BulletZH", fontName="MSYH", fontSize=9.0, leading=14.5,
        alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-9,
        textColor=colors.HexColor("#0F172A"), spaceAfter=3.8, wordWrap="CJK",
    )
    s["eq"] = ParagraphStyle(
        "EqZH", fontName="Times-Italic", fontSize=9.8, leading=14.0,
        alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), spaceBefore=3, spaceAfter=4,
    )
    s["caption"] = ParagraphStyle(
        "CapZH", fontName="MSYH", fontSize=8.2, leading=12.4,
        alignment=TA_JUSTIFY, textColor=SLATE, spaceBefore=3, spaceAfter=8, wordWrap="CJK",
    )
    s["th"] = ParagraphStyle(
        "THZH", fontName="MSYH-Bold", fontSize=7.6, leading=10.5,
        alignment=TA_CENTER, textColor=colors.white, wordWrap="CJK",
    )
    s["td"] = ParagraphStyle(
        "TDZH", fontName="MSYH", fontSize=7.6, leading=10.5,
        alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), wordWrap="CJK",
    )
    s["td_left"] = ParagraphStyle(
        "TDLeftZH", fontName="MSYH", fontSize=7.6, leading=10.5,
        alignment=TA_LEFT, textColor=colors.HexColor("#0F172A"), wordWrap="CJK",
    )
    s["td_bold"] = ParagraphStyle(
        "TDBoldZH", fontName="MSYH-Bold", fontSize=7.6, leading=10.5,
        alignment=TA_CENTER, textColor=NAVY, wordWrap="CJK",
    )
    s["ref"] = ParagraphStyle(
        "RefZH", fontName="MSYH", fontSize=8.3, leading=12.4,
        alignment=TA_JUSTIFY, leftIndent=16, firstLineIndent=-16,
        textColor=colors.HexColor("#1E293B"), spaceAfter=3.5, wordWrap="CJK",
    )
    return s


def add_header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    if page_num > 1:
        canvas.setFont("MSYH", 8.0)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_L, PAGE_H - 0.48 * inch, "Be Friends With Latency（与延迟做朋友）：200Hz 实时闭环控制中的确定性缓冲与随机抖动研究")
        canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 0.48 * inch, "Wang Zuozhi  |  技术报告")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_L, PAGE_H - 0.54 * inch, PAGE_W - MARGIN_R, PAGE_H - 0.54 * inch)
    canvas.setFont("MSYH", 8.2)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(PAGE_W / 2.0, 0.42 * inch, f"— {page_num} —")
    canvas.restoreState()


def make_figure(img_path, width, aspect_w_over_h, caption_text, styles):
    img = Image(img_path, width=width, height=width / aspect_w_over_h)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 2), img, Paragraph(caption_text, styles["caption"])])


def make_side_by_side(img1_path, aspect1, img2_path, aspect2, caption_text, styles, gap=0.14 * inch):
    w_each = (CONTENT_W - gap) / 2.0
    h_target = min(w_each / aspect1, w_each / aspect2)
    im1 = Image(img1_path, width=h_target * aspect1, height=h_target)
    im2 = Image(img2_path, width=h_target * aspect2, height=h_target)
    tbl = Table([[im1, "", im2]], colWidths=[w_each, gap, w_each])
    tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return KeepTogether([Spacer(1, 2), tbl, Paragraph(caption_text, styles["caption"])])


def make_table(headers, rows, col_widths, styles, left_cols=(0,), highlight_rows=()):
    data = [[Paragraph(h, styles["th"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        styled_row = []
        for c_idx, cell in enumerate(row):
            st = styles["td_bold"] if r_idx in highlight_rows else (styles["td_left"] if c_idx in left_cols else styles["td"])
            styled_row.append(Paragraph(cell, st))
        data.append(styled_row)
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for r_idx in range(1, len(data)):
        if (r_idx - 1) in highlight_rows:
            ts.append(("BACKGROUND", (0, r_idx), (-1, r_idx), HIGHLIGHT_BG))
        elif r_idx % 2 == 0:
            ts.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ROW_ALT))
    tbl.setStyle(TableStyle(ts))
    return tbl


def build_pdf():
    styles = build_styles()
    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=letter,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R, topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title="Be Friends With Latency（与延迟做朋友）：200Hz 实时闭环控制中的确定性缓冲与随机抖动研究",
        author="Wang Zuozhi",
    )
    story = []

    # 标题
    story.append(Paragraph("Be Friends With Latency（与延迟做朋友）：<br/>200Hz 实时闭环控制中的确定性缓冲与随机抖动研究", styles["title"]))
    story.append(Paragraph("从可预判离散动力学到突发阵风连续不稳定系统的两阶段实证与逐包队列审计", styles["subtitle"]))
    story.append(Paragraph("Wang Zuozhi", styles["author"]))
    story.append(Paragraph("技术报告  |  2026 年 12 月", styles["affiliation"]))

    # 摘要框
    abs_text = (
        "<b>摘要：</b>基于学习的实时闭环控制器很少运行在零延迟信道上，而传统系统设计通常优先压低平均端到端延迟，忽视了延迟的时变方差（抖动，Jitter）。"
        "本报告在 200Hz（<i>dt</i> = 5 ms）控制频率下开展两阶段实证研究，检验在有限策略容量与训练预算下，接收端确定性播放缓冲（Playout Buffer）何时能够优于未缓冲的随机抖动以及直接做抖动域随机化的强化学习。"
        "<b>第一阶段（200Hz Flappy Bird 动作端无损延迟信道）</b>中，0.95M 参数的 AdaLN-Zero Causal Transformer 在 0–70 ms 全部 15 档静态延迟上均达到 200.0/200 管上限，但一旦延迟波动幅度超过 ~12 ms 便急剧崩溃；"
        "去除不现实的延迟上帝视角后，Lag 50ms 与 EMA 估计器暴跌至 ~17 管，55M 步的抖动随机化 PPO 微调在测试预算下亦远低于缓冲基线，而无需在线测量的 60 ms 固定缓冲在全频段维持 200.0 &plusmn; 0.0 管。"
        "<b>第二阶段（200Hz Wind Pendulum 连续不稳定倒立摆 + 不可预测 Poisson 阵风）</b>引入了延迟的真实物理代价：统一多延迟 PPO 随静态延迟从 0 增至 80 ms，稳态前倾角由 24.79&deg; 平滑降至 21.04&deg;（安全裕度扩大 4.8 倍）。"
        "在 3 个独立训练种子、配对轨迹与三类均值匹配（~30 ms）抖动族（Sinusoidal、AR(1)、重尾 Log-Normal）上，45 ms 缓冲将有界正弦下的 20 秒存活率从 21.0% 提升至 93.4%（与确定性 45 ms 对照完全一致），将 AR(1) 存活率从 36.3% 提升至 92.2%；"
        "在重尾 Log-Normal 下，将缓冲从 45 ms 加深至 60 ms 使存活率提升 12.8 个百分点（58.3% &rarr; 71.1%），而平均回报仅增加 5.2 分，表明最优深度取决于回报与存活率目标的权衡。"
        "进一步地，我们完成了<b>逐包事件驱动队列审计</b>、<b>2&times;2 因子设计补全（Jitter-DR + Buffer）</b>以及<b>等分位数突发度重排诊断</b>：在完全相同的 Log-Normal 延迟多重集（均龄 29.83 ms、<i>p</i><sub>95</sub> = 55.0 ms、迟到率 7.79%）下，孤立打散的迟到包（2637.0 分）与突发聚集的迟到簇（2257.3 分）相差高达 <b>379.7 分</b>，直接证明仅靠边缘分位数不足以预测缓冲性能，为后续突发感知自适应缓冲算法指明了清晰方向。"
    )
    abs_box = Table([[Paragraph(abs_text, styles["abstract_body"])]], colWidths=[CONTENT_W])
    abs_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(abs_box)
    story.append(Spacer(1, 5))

    # 1. 引言
    story.append(Paragraph("1. 引言与研究边界", styles["h1"]))
    story.append(Paragraph(
        "部署在无线网络、云边协同或变长推理流水线中的神经网络控制器不可避免地面临端到端延迟。工程实践往往执着于压缩<b>平均延迟</b>，却忽视了网络拥塞、重传与动态批处理带来的<b>随机延迟抖动（Jitter）</b>。"
        "本报告围绕 <b>Be Friends With Latency（与延迟做朋友）</b> 这一核心命题展开：在 200Hz 高频闭环控制中，主动通过接收端播放缓冲接纳略高但确定的延迟，往往比直接暴露在低均值随机抖动下——甚至比在抖动环境中直接做域随机化强化学习（Jitter-DR PPO）——获得显著更高的闭环稳定性。",
        styles["body"],
    ))
    story.append(Paragraph(
        "为保持严格的学术克制，本文明确将结论限定在 200Hz 受控仿真环境下：区分“消除时序方差”与“增加名义有效延迟”两个独立因素，分别审计读取年龄模型与真实逐包事件队列，并不将当前仿真数值直接外推至未经验证的真机或 VLA 系统。",
        styles["body"],
    ))

    # 2. 信道模型与两种缓冲语义
    story.append(Paragraph("2. 信道建模与两种因果缓冲语义", styles["h1"]))
    story.append(Paragraph(
        "两阶段环境均运行在 200Hz（<i>dt</i> = 5 ms）。第一阶段（Flappy Bird）采用动作端无损延迟信道（<i>LosslessDelayChannel</i>），避免延迟缩小时静默丢弃在途 <i>flap</i>=1 指令；第二阶段（Wind Pendulum）采用观测端 32 步环形历史缓存（最长 160 ms），策略接收延迟状态与已提交执行器的在途动作历史。",
        styles["body"],
    ))
    story.append(Paragraph(
        "为了消除缓冲建模歧义，我们在第二阶段严格区分并并行审计了两种因果缓冲语义：",
        styles["body"],
    ))
    story.append(Paragraph(
        "&bull; <b>读取年龄模拟（Observation-Age Model）：</b> <i>D</i><sub>eff</sub>(<i>t</i>) = max(<i>D</i>(<i>t</i>), <i>B</i>)，离散步长 <i>d</i><sub>eff</sub>(<i>t</i>) = round(<i>D</i><sub>eff</sub>(<i>t</i>)/<i>dt</i>)。",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "&bull; <b>逐包事件驱动队列（Packet-Level Event Queue）：</b> 第 <i>k</i> 个包在时刻 <i>k</i> 生成，到达时刻 <i>a</i><sub><i>k</i></sub> = <i>k</i> + <i>D</i><sub><i>k</i></sub>，缓冲释放时刻 <i>r</i><sub><i>k</i></sub> = max(<i>a</i><sub><i>k</i></sub>, <i>k</i> + <i>B</i>)；决策时刻 <i>t</i> 读取最新已释放包 <i>k</i>*(<i>t</i>) = max{<i>k</i> &le; <i>t</i> : <i>r</i><sub><i>k</i></sub> &le; <i>t</i>}，实际信息年龄 <i>A</i>(<i>t</i>) = <i>t</i> &minus; <i>k</i>*(<i>t</i>)。我们在代码中加入自动化断言，确保因果性（<i>r</i><sub><i>k</i>*(<i>t</i>)</sub> &le; <i>t</i>）与序号单调性（<i>k</i>*(<i>t</i>) &ge; <i>k</i>*(<i>t</i>&minus;1)）全程零违例。",
        styles["bullet"],
    ))

    # 3. 第一阶段
    story.append(Paragraph("3. 第一阶段：200Hz Flappy Bird 中的抖动阈值与盲飞缓冲", styles["h1"]))
    story.append(Paragraph(
        "在 200Hz 向量化 Flappy Bird（200 管上限）中，我们训练了 0.95M 参数的 4 层 Pre-LN Causal Transformer（AdaLN-Zero 延迟条件化），覆盖 0–70 ms 共 15 档静态延迟。如图 1 左所示，15&times;15 静态评估矩阵对角线在 0–70 ms 全部达到 200.0/200 满分；但如图 1 右所示，一旦延迟波动幅度超过 ~12 ms（该批次 Power-Hinge 拟合 <i>A</i><sub>0</sub> &approx; 12.10 ms, <i>R</i><sup>2</sup> = 0.9749），得分便呈断崖式下跌。",
        styles["body"],
    ))
    story.append(make_side_by_side(
        os.path.join(FIG_DIR_S1, "transformer_200_15x15_heatmap.png"), 1.159,
        os.path.join(FIG_DIR_S1, "transformer_200_amplitude_vs_score.png"), 1.405,
        "<b>图 1（第一阶段）：</b><i>左：</i>15&times;15 静态延迟热力图（20 birds/cell），0–70 ms 对角线全满 200 管；<i>右：</i>150 episodes &times; 40 birds 延迟波动幅度扫描，在 ~12 ms 附近出现尖锐退化阈值（图中批次拟合 <i>A</i><sub>0</sub> &approx; 12.10 ms, <i>R</i><sup>2</sup> = 0.9749）。",
        styles,
    ))

    t1_headers = ["抖动间隔", "Buf60 (盲飞)", "PPO-2000 (55M)", "PPO-620 (10M)", "PPO-120 (2M)", "Oracle &tau;", "Lag 50ms", "EMA", "BC Fixed35"]
    t1_rows = [
        ["25 ms", "200.0 &plusmn; 0.0", "6.7 &plusmn; 1.3", "8.5", "4.0", "12.7", "0.5", "1.8", "1.3"],
        ["0.2 s", "200.0 &plusmn; 0.0", "4.8 &plusmn; 0.7", "4.4", "3.2", "66.2", "3.0", "4.0", "1.2"],
        ["0.5 s", "200.0 &plusmn; 0.0", "6.0 &plusmn; 0.5", "5.9", "4.4", "124.8", "8.5", "8.4", "0.8"],
        ["1.0 s", "200.0 &plusmn; 0.0", "14.5 &plusmn; 2.4", "13.8", "9.3", "152.7", "17.4", "16.8", "0.8"],
        ["2.0 s", "200.0 &plusmn; 0.0", "25.0 &plusmn; 2.4", "22.2", "13.6", "178.3", "40.4", "32.6", "1.6"],
        ["5.0 s", "200.0 &plusmn; 0.0", "53.1 &plusmn; 9.7", "43.7", "27.4", "188.6", "76.9", "68.4", "3.3"],
    ]
    story.append(make_table(t1_headers, t1_rows, [0.68*inch, 0.94*inch, 0.96*inch, 0.86*inch, 0.80*inch, 0.72*inch, 0.68*inch, 0.58*inch, 0.84*inch], styles))
    story.append(Paragraph(
        "<b>表 1（第一阶段）：</b>不同抖动间隔下的平均过管数（200 管上限，320 birds/点）。去除上帝视角后，Lag 50ms、EMA 与 55M 步 PPO 微调均远低于无需在线延迟估计的 60 ms 固定缓冲（200.0 &plusmn; 0.0）。",
        styles["caption"],
    ))
    story.append(make_side_by_side(
        os.path.join(FIG_DIR_S1, "transformer_200_blind_tau.png"), 1.917,
        os.path.join(FIG_DIR_S1, "transformer_200_ppo2000_vs_buffer.png"), 1.855,
        "<b>图 2（第一阶段）：</b><i>左：</i>盲飞 Buf60 对比真实延迟估计器（Lag 50ms / EMA）；<i>右：</i>抖动随机化 PPO 从 2M 扩展至 55M 步仍显著落后于 60 ms 缓冲。",
        styles,
    ))

    # 4. 第二阶段
    story.append(Paragraph("4. 第二阶段：阵风倒立摆（Wind Pendulum）与保守策略偏移", styles["h1"]))
    story.append(Paragraph(
        "由于 Flappy Bird 水管完全可预判，静态延迟不产生性能代价。为此我们在第二阶段构建了 200Hz 连续不稳定倒立摆（<i>L</i> = 0.40 m，倾倒角 &theta;<sub>max</sub> = 0.45 rad &approx; 25.78&deg;，20 秒/4000 步），结合超线性前倾冲刺奖励 (max(0, &theta;)/&theta;<sub>max</sub>)<sup>2</sup>、&minus;35.0 倾倒惩罚与不可预测的 Poisson 阵风（&lambda; = 1.5 次/秒，持续 50 ms，强度 &plusmn;15.0 rad/s<sup>2</sup>）。",
        styles["body"],
    ))
    story.append(Paragraph(
        "在不可预测扰动下，沿用第一阶段的“0 ms 专家离线重标”策略在 10 ms 延迟即崩溃至 0.0% 存活，而统一多延迟闭环 PPO（覆盖 0–80 ms 共 17 档）则展现出平滑的<b>保守策略偏移</b>（图 3）：稳态前倾角从 24.79&deg; 降至 21.04&deg;，距倾倒边界的安全裕度扩大 4.8 倍（0.99&deg; &rarr; 4.74&deg;），与回报—存活率权衡一致。",
        styles["body"],
    ))
    story.append(make_figure(
        os.path.join(FIG_DIR_S2, "fig1_smooth_phase_transition.png"), CONTENT_W, 3.37,
        "<b>图 3（第二阶段原型扫描）：</b>统一多延迟 PPO vs. 0ms-Only PPO 在 0–80 ms 静态延迟下的表现（单种子原型，512 环境/点）。<i>左：</i>稳态前倾角单调下降（24.79&deg; &rarr; 21.04&deg;），安全裕度扩大 4.8 倍；<i>中：</i>20 秒存活率在 0–55 ms 维持 94–100%，80 ms 降至 68.2%；<i>右：</i>平均回报平滑下降。",
        styles,
    ))

    # 5. 多策略配对评估与逐包审计
    story.append(Paragraph("5. 三种子配对评估、逐包事件队列审计与突发度诊断", styles["h1"]))
    story.append(Paragraph(
        "我们在 3 个独立训练种子（42, 123, 777；各 300 次 PPO 更新）上训练同等容量的 <b>Static-Unified PPO</b> 与 <b>Jitter-DR PPO</b>（在三类抖动混合分布上直接训练），并在锁定配对环境种子（2026）下测试三类均值匹配（~30 ms）的抖动族：有界周期 <b>Sinusoidal</b>（30 &plusmn; 15 ms）、时间相关 <b>AR(1)</b>（[10, 50] ms）与重尾 <b>Log-Normal</b>（<i>p</i><sub>95</sub> &approx; 55 ms）。",
        styles["body"],
    ))

    t2_headers = ["信道 / 分布族", "控制器与缓冲", "回报 (Mean &plusmn; SD)", "存活率 (%)", "迟到率", "有效均龄 / p95"]
    t2_rows = [
        ["确定性 30 ms", "Static-PPO (目标对照)", "2813.1 &plusmn; 110.1", "93.4 &plusmn; 3.9", "0.0%", "30.0 / 30.0 ms"],
        ["确定性 45 ms", "Static-PPO (目标对照)", "2683.7 &plusmn; 69.1", "93.4 &plusmn; 2.5", "0.0%", "45.0 / 45.0 ms"],
        ["确定性 60 ms", "Static-PPO (目标对照)", "2264.8 &plusmn; 218.6", "81.1 &plusmn; 12.4", "0.0%", "60.0 / 60.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Static-PPO (未缓冲)", "1335.2 &plusmn; 229.9", "21.0 &plusmn; 7.2", "—", "30.0 / 45.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Jitter-DR PPO (无缓冲)", "1249.1 &plusmn; 934.2", "29.8 &plusmn; 33.1", "—", "30.0 / 45.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Static-PPO + Buf 45 ms", "2683.7 &plusmn; 69.1", "93.4 &plusmn; 2.5", "0.0%", "45.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Static-PPO (未缓冲)", "1708.7 &plusmn; 203.2", "36.3 &plusmn; 8.4", "—", "30.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Jitter-DR PPO (无缓冲)", "1279.1 &plusmn; 966.4", "32.7 &plusmn; 33.1", "—", "30.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Static-PPO + Buf 45 ms", "2660.0 &plusmn; 68.5", "92.2 &plusmn; 2.4", "3.9%", "45.2 / 45.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO (未缓冲)", "1366.3 &plusmn; 147.4", "20.2 &plusmn; 3.2", "—", "30.0 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Jitter-DR PPO (无缓冲)", "1083.0 &plusmn; 671.2", "21.1 &plusmn; 18.4", "—", "30.0 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO + Buf 45 ms", "2076.3 &plusmn; 70.5", "58.3 &plusmn; 2.2", "7.8%", "46.3 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO + Buf 60 ms", "2081.5 &plusmn; 227.3", "71.1 &plusmn; 13.0", "2.7%", "60.5 / 60.0 ms"],
    ]
    story.append(make_table(t2_headers, t2_rows, [1.50*inch, 1.48*inch, 1.22*inch, 0.98*inch, 0.66*inch, 1.22*inch], styles, left_cols=(0, 1), highlight_rows=(5, 8, 12)))
    story.append(Paragraph(
        "<b>表 2（第二阶段 3 种子配对评估，读取年龄模型）：</b>正弦 Buf 45 ms 与确定性 45 ms 完全一致（2683.7, 93.4%），以 15 ms 延迟代价（-129.4）换取 +1348.5 净回报与 +72.4 pp 存活率提升；重尾 Log-Normal 从 45 加至 60 ms 存活率提高 +12.8 pp，但回报仅增 +5.2。",
        styles["caption"],
    ))
    story.append(make_figure(
        os.path.join(FIG_DIR_S2, "fig3_rebuttal_p0_p1_p2.png"), CONTENT_W, 3.438,
        "<b>图 4（第二阶段三类抖动族缓冲扫频）：</b>左/中/右依次为 Sinusoidal、AR(1)、Log-Normal 的平均回报（蓝实线）与帧级迟到包率（橙虚线）随缓冲深度 <i>B</i> 的变化。",
        styles,
    ))

    story.append(Paragraph("5.1 逐包事件队列审计、2&times;2 因子补全与等分位数突发度诊断", styles["h2"]))
    t3_headers = ["实验 / 信道", "条件", "Static (读取年龄)", "Static (逐包队列)", "Jitter-DR (逐包)", "逐包均龄 / 保持率"]
    t3_rows = [
        ["Sinusoidal (30 &plusmn; 15 ms)", "未缓冲", "1335.2", "1372.2", "1254.5", "30.0 ms / 3.0%"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Buf 45 ms (逐帧一致)", "2683.7", "2683.7", "1179.2", "45.0 ms / 0.0%"],
        ["AR(1) (&mu; &approx; 30 ms)", "Buf 45 ms", "2660.0", "2655.4", "1180.4", "45.2 ms / 0.9%"],
        ["Log-Normal (p95 &approx; 55 ms)", "Buf 45 ms", "2076.3", "2257.7", "1163.5", "46.0 ms / 5.1%"],
        ["Log-Normal (p95 &approx; 55 ms)", "Buf 60 ms", "2081.5", "2147.0", "501.5", "60.3 ms / 2.0%"],
        ["突发度诊断 (Log-Normal B=45)", "Shuffled (孤立迟到, 7.79%)", "—", "2637.0 &plusmn; 90.1", "—", "45.4 ms (孤立)"],
        ["突发度诊断 (Log-Normal B=45)", "Original AR (迟到 7.79%)", "—", "2257.7 &plusmn; 91.1", "—", "46.0 ms (突发)"],
        ["突发度诊断 (Log-Normal B=45)", "Clustered (块状聚集, 7.79%)", "—", "2257.3 &plusmn; 91.1", "—", "46.1 ms (连续簇)"],
    ]
    story.append(make_table(t3_headers, t3_rows, [1.54*inch, 1.48*inch, 0.94*inch, 1.04*inch, 0.94*inch, 1.12*inch], styles, left_cols=(0, 1), highlight_rows=(1, 3, 5)))
    story.append(Paragraph(
        "<b>表 3（逐包队列审计、2&times;2 因子补全与等分位数突发度诊断，3 种子平均回报）：</b>(1) 全覆盖下逐包队列与读取年龄逐帧完全一致（最大差 0）；重尾 Log-Normal 下逐包队列因最新包覆盖旧包反而提升至 2257.7（+181.4）。(2) 给 Jitter-DR 加上缓冲仍无法追平 Static+Buffer（1163–1180 vs 2257–2683）。(3) 相同 Log-Normal 延迟多重集仅改变时间排列，孤立迟到（2637.0）与连续突发簇（2257.3）相差 <b>379.7 分</b>，证明边缘分位数本身不足以决定最优缓冲深度。",
        styles["caption"],
    ))

    # 6. 结论与后续方向
    story.append(Paragraph("6. 总结与后续研究路线", styles["h1"]))
    story.append(Paragraph(
        "本工作在 200Hz 两阶段仿真控制任务中系统验证了 <i>Be Friends With Latency</i> 原则：在有限策略容量与训练预算下，将时序稳定化（确定性播放缓冲）与策略学习（静态多延迟条件化训练）解耦，在 Sinusoidal、AR(1) 与 Log-Normal 三类抖动族及真实逐包事件队列下均显著优于未缓冲控制与 Jitter-DR PPO。"
        "等分位数突发度重排实验进一步揭示：<b>连续超期簇长度</b>是独立于 <i>p</i><sub>95</sub>/<i>p</i><sub>99</sub> 的核心退化因子。后续工作将围绕<b>突发感知在线自适应缓冲选择算法（Burst-Aware Adaptive Buffer）</b>、8–10 种子统计扩展以及多自由度 MuJoCo / 真实网络 Trace 回放展开。",
        styles["body"],
    ))

    story.append(Paragraph("参考文献", styles["h1"]))
    for r in [
        "[1] Hespanha, J. P., Naghshtabrizi, P., &amp; Xu, Y. (2007). A survey of recent results in networked control systems. <i>Proceedings of the IEEE</i>, 95(1), 138–162.",
        "[2] Cervin, A., et al. (2004). The jitter margin and its application in the design of real-time control systems. <i>RTCSA 2004</i>.",
        "[3] Ramstedt, S., et al. (2021). Reinforcement learning with random delays (DCAC). <i>ICLR 2021</i>. arXiv:2010.02966.",
        "[4] Black, K., Galliker, M. Y., &amp; Levine, S. (2025). Real-time execution of action chunking flow policies (RTC). <i>NeurIPS 2025</i>. arXiv:2506.07339.",
    ]:
        story.append(Paragraph(r, styles["ref"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print("Generated:", OUT_PDF)


if __name__ == "__main__":
    build_pdf()
