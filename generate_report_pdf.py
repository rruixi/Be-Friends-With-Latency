import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    KeepTogether, PageBreak, HRFlowable
)

OUT_PDF = r"E:\BeFriendsWithLatency\Be_Friends_With_Latency_Technical_Report.pdf"

FIG_DIR_S1 = r"E:\BeFriendsWithLatency\FlappyTransformer_Archive\figures"
FIG_DIR_S2 = r"E:\BeFriendsWithLatency\WindPendulum_Stage2\results"

# Academic palette
NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
ACCENT = colors.HexColor("#2563EB")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F1F5F9")
HIGHLIGHT_BG = colors.HexColor("#EFF6FF")

PAGE_W, PAGE_H = letter
MARGIN_L = 0.75 * inch
MARGIN_R = 0.75 * inch
MARGIN_T = 0.75 * inch
MARGIN_B = 0.75 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R


def build_styles():
    s = {}
    s["title"] = ParagraphStyle(
        "Title",
        fontName="Times-Bold",
        fontSize=17.5,
        leading=21.5,
        alignment=TA_CENTER,
        textColor=NAVY,
        spaceAfter=6,
    )
    s["subtitle"] = ParagraphStyle(
        "Subtitle",
        fontName="Times-Italic",
        fontSize=10.5,
        leading=13.5,
        alignment=TA_CENTER,
        textColor=SLATE,
        spaceAfter=10,
    )
    s["author"] = ParagraphStyle(
        "Author",
        fontName="Times-Bold",
        fontSize=11,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.black,
        spaceAfter=2,
    )
    s["affiliation"] = ParagraphStyle(
        "Affiliation",
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12.5,
        alignment=TA_CENTER,
        textColor=MUTED,
        spaceAfter=12,
    )
    s["abstract_head"] = ParagraphStyle(
        "AbstractHead",
        fontName="Times-Bold",
        fontSize=10,
        leading=13,
        alignment=TA_LEFT,
        textColor=NAVY,
        spaceAfter=4,
    )
    s["abstract_body"] = ParagraphStyle(
        "AbstractBody",
        fontName="Times-Roman",
        fontSize=9.3,
        leading=12.8,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#1E293B"),
    )
    s["h1"] = ParagraphStyle(
        "H1",
        fontName="Times-Bold",
        fontSize=12.5,
        leading=16,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "H2",
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=SLATE,
        spaceBefore=8,
        spaceAfter=3.5,
        keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "Body",
        fontName="Times-Roman",
        fontSize=9.8,
        leading=13.4,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=5.5,
    )
    s["bullet"] = ParagraphStyle(
        "Bullet",
        fontName="Times-Roman",
        fontSize=9.6,
        leading=13.0,
        alignment=TA_JUSTIFY,
        leftIndent=14,
        firstLineIndent=-9,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=3.5,
    )
    s["eq"] = ParagraphStyle(
        "Equation",
        fontName="Times-Italic",
        fontSize=9.8,
        leading=13.5,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=4,
        spaceAfter=5,
    )
    s["caption"] = ParagraphStyle(
        "Caption",
        fontName="Times-Roman",
        fontSize=8.6,
        leading=11.4,
        alignment=TA_JUSTIFY,
        textColor=SLATE,
        spaceBefore=3,
        spaceAfter=8,
    )
    s["th"] = ParagraphStyle(
        "TH",
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.0,
        alignment=TA_CENTER,
        textColor=colors.white,
    )
    s["td"] = ParagraphStyle(
        "TD",
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.0,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0F172A"),
    )
    s["td_left"] = ParagraphStyle(
        "TDLeft",
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.0,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#0F172A"),
    )
    s["td_bold"] = ParagraphStyle(
        "TDBold",
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.0,
        alignment=TA_CENTER,
        textColor=NAVY,
    )
    s["ref"] = ParagraphStyle(
        "Ref",
        fontName="Times-Roman",
        fontSize=8.7,
        leading=11.6,
        alignment=TA_JUSTIFY,
        leftIndent=16,
        firstLineIndent=-16,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3.5,
    )
    return s


def add_header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    if page_num > 1:
        canvas.setFont("Times-Italic", 8.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_L, PAGE_H - 0.50 * inch, "Be Friends With Latency: Deterministic Buffering vs. Stochastic Jitter in 200Hz Control")
        canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 0.50 * inch, "Wang Zuozhi  |  Technical Report")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_L, PAGE_H - 0.56 * inch, PAGE_W - MARGIN_R, PAGE_H - 0.56 * inch)

    canvas.setFont("Times-Roman", 8.5)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(PAGE_W / 2.0, 0.45 * inch, f"— {page_num} —")
    canvas.restoreState()


def make_figure(img_path, width, aspect_w_over_h, caption_text, styles):
    height = width / aspect_w_over_h
    img = Image(img_path, width=width, height=height)
    img.hAlign = "CENTER"
    cap = Paragraph(caption_text, styles["caption"])
    return KeepTogether([Spacer(1, 3), img, cap])


def make_side_by_side_figures(img1_path, aspect1, img2_path, aspect2, caption_text, styles, gap=0.14 * inch):
    w_each = (CONTENT_W - gap) / 2.0
    h1 = w_each / aspect1
    h2 = w_each / aspect2
    h_target = min(h1, h2)
    im1 = Image(img1_path, width=h_target * aspect1, height=h_target)
    im2 = Image(img2_path, width=h_target * aspect2, height=h_target)
    tbl = Table([[im1, "", im2]], colWidths=[w_each, gap, w_each])
    tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    cap = Paragraph(caption_text, styles["caption"])
    return KeepTogether([Spacer(1, 3), tbl, cap])


def make_styled_table(headers, rows, col_widths, styles, left_cols=(0,), highlight_rows=()):
    data = [[Paragraph(h, styles["th"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        styled_row = []
        for c_idx, cell in enumerate(row):
            if r_idx in highlight_rows:
                st = styles["td_bold"]
            elif c_idx in left_cols:
                st = styles["td_left"]
            else:
                st = styles["td"]
            styled_row.append(Paragraph(cell, st))
        data.append(styled_row)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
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
        OUT_PDF,
        pagesize=letter,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Be Friends With Latency: Deterministic Buffering vs. Stochastic Jitter in 200Hz Real-Time Control",
        author="Wang Zuozhi",
    )

    story = []

    # ── Title Block ──
    story.append(Paragraph(
        "Be Friends With Latency: Deterministic Buffering vs. Stochastic Jitter<br/>in 200Hz Real-Time Closed-Loop Control",
        styles["title"],
    ))
    story.append(Paragraph(
        "An Empirical Study Across Predictable Discrete Dynamics and Perturbed Continuous Unstable Systems",
        styles["subtitle"],
    ))
    story.append(Paragraph("Wang Zuozhi", styles["author"]))
    story.append(Paragraph("Technical Report  |  Working Draft for Advisor Review  |  December 2026", styles["affiliation"]))

    # ── Abstract Box ──
    abs_text = (
        "Real-time learning-based controllers rarely operate over zero-latency channels, yet conventional system "
        "design prioritizes minimizing mean end-to-end latency over controlling timing variance. In this technical "
        "report, we present a two-stage empirical study at 200Hz (<i>dt</i> = 5 ms) examining when receiver-side "
        "deterministic buffering outperforms unbuffered stochastic jitter and jitter-randomized reinforcement learning "
        "under finite policy capacity and training budgets. "
        "In <b>Stage 1</b> (200Hz vectorized Flappy Bird with a lossless action-delay channel), a 0.95M-parameter "
        "AdaLN-Zero Causal Transformer achieves 200.0/200 pipes across all 15 static delay levels from 0 to 70 ms, yet "
        "degrades sharply once delay fluctuation amplitude exceeds ~12 ms. Without online delay oracle knowledge, "
        "lagged-RTT and EMA estimators drop to ~17 pipes, and jitter-randomized PPO fine-tuning (up to ~55M steps) "
        "remained far below the buffered baseline at the tested budgets; by contrast, a 60 ms fixed playout buffer "
        "requiring no online delay estimation maintains 200.0 &plusmn; 0.0 pipes across all tested intervals. "
        "In <b>Stage 2</b> (200Hz Wind Pendulum: a continuous unstable inverted pendulum with superlinear sprint "
        "rewards and unpredictable Poisson wind gusts), a unified multi-latency PPO policy exhibits a smooth "
        "conservative policy shift as static delay increases from 0 to 80 ms, reducing steady-state tilt from "
        "24.79&deg; to 21.04&deg; (expanding safety margin 4.8&times;). Under an observation-age buffer model "
        "<i>D</i><sub>eff</sub>(<i>t</i>) = max(<i>D</i>(<i>t</i>), <i>B</i>) evaluated across three independent "
        "training seeds and three jitter families (Sinusoidal, AR(1), and heavy-tailed Log-Normal), a 45 ms buffer "
        "increased mean 20 s survival from 21.0% to 93.4% under bounded sinusoidal delays (matching the deterministic "
        "45 ms control) and from 36.3% to 92.2% under AR(1) delays. Under heavy-tailed Log-Normal delays, increasing "
        "the target from 45 to 60 ms raised mean survival from 58.3% to 71.1%, while mean return changed by only 5.2 "
        "points across three training seeds—highlighting that buffer selection depends explicitly on the chosen "
        "return-versus-survival objective rather than a unique universal depth."
    )
    abs_box = Table(
        [[Paragraph("<b>Abstract.</b> " + abs_text, styles["abstract_body"])]],
        colWidths=[CONTENT_W],
    )
    abs_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(abs_box)
    story.append(Spacer(1, 6))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 1: INTRODUCTION
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("1. Introduction", styles["h1"]))
    story.append(Paragraph(
        "Closed-loop neural controllers deployed over wireless networks, cloud-edge links, or variable-compute "
        "inference pipelines inevitably experience end-to-end latency. When designing such systems, engineering "
        "effort overwhelmingly targets reducing the <i>average</i> latency—for example, by aggressively pruning "
        "models or disabling transport-layer buffering. However, real-world channels rarely exhibit constant delay: "
        "network congestion, packet retransmission, and variable inference batching introduce stochastic "
        "<b>latency jitter</b>, causing observations or actions to arrive with time-varying age.",
        styles["body"],
    ))
    story.append(Paragraph(
        "This report investigates a counterintuitive systems-and-control hypothesis we term <b>Be Friends With "
        "Latency</b>: <i>for a latency-conditioned controller operating in a high-frequency (200Hz) feedback loop, "
        "absorbing bounded stochastic jitter into a slightly larger, deterministic playout buffer can substantially "
        "outperform both unbuffered low-mean jitter channels and reinforcement learning policies trained directly "
        "under jitter domain randomization.</i> While playout buffering is a classical technique in networked control "
        "systems (Hespanha et al., 2007), its quantitative interaction with modern latency-conditioned neural "
        "policies—and its failure modes under unpredictable external disturbances and heavy-tailed delay "
        "distributions—remains under-characterized.",
        styles["body"],
    ))
    story.append(Paragraph(
        "To isolate the causal mechanisms without overclaiming universality, we structure our study in two "
        "complementary simulation stages at 200Hz (<i>dt</i> = 5 ms):",
        styles["body"],
    ))
    story.append(Paragraph(
        "&bull; <b>Stage 1 — Predictable Discrete Benchmark (200Hz Flappy Bird):</b> A high-precision discrete "
        "control task with fully predictable obstacle geometry. This stage establishes a clean static-delay ceiling "
        "(0–70 ms), quantifies the sharp degradation threshold under sinusoidal jitter, compares blind buffering "
        "against online delay estimators, and tests 55M-step PPO fine-tuning.",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "&bull; <b>Stage 2 — Perturbed Continuous Unstable System (200Hz Wind Pendulum):</b> A continuous inverted "
        "pendulum with a superlinear sprint reward and unpredictable Poisson wind gusts. Because gusts cannot be "
        "anticipated from past states, extra buffer latency carries a real physical penalty. We analyze both the "
        "conservative policy shift under static delay and the exact causal buffering trade-off across three "
        "independent training seeds and three distinct jitter distribution families (Sinusoidal, AR(1), Log-Normal).",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "<b>Scope and Claims Discipline.</b> We explicitly frame our findings as controlled simulation studies under "
        "well-defined channel and observation-age semantics. We distinguish between (i) reducing timing variance and "
        "(ii) increasing nominal effective delay, evaluate an observation-age buffer "
        "<i>D</i><sub>eff</sub>(<i>t</i>) = max(<i>D</i>(<i>t</i>), <i>B</i>) alongside deterministic "
        "target-depth controls, and refrain from extrapolating our numerical thresholds to unverified physical "
        "hardware or vision-language-action (VLA) deployments.",
        styles["body"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 2: CHANNEL MODEL & CAUSAL BUFFER SEMANTICS
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("2. Problem Formulation and Exact Causal Buffer Semantics", styles["h1"]))
    story.append(Paragraph(
        "A common pitfall in delayed-control simulations is ambiguous channel semantics—specifically, silently "
        "dropping in-flight commands when delay decreases, or approximating a playout buffer as a constant delay "
        "even when packets arrive late. We formalize both our discrete-time channel and causal buffer below.",
        styles["body"],
    ))

    story.append(Paragraph("2.1 Discrete-Time Control Loop and Lossless Channel", styles["h2"]))
    story.append(Paragraph(
        "Both environments run at <i>f</i> = 200 Hz (<i>dt</i> = 5 ms). In Stage 1 (Flappy Bird), we model "
        "<b>action-side delay</b> using a <i>LosslessDelayChannel</i>: an action <i>a</i><sub><i>t</i></sub> emitted "
        "at step <i>t</i> with channel delay <i>D</i>(<i>t</i>) is scheduled for execution at step "
        "<i>t</i> + round(<i>D</i>(<i>t</i>)/<i>dt</i>) without dropping in-flight <i>flap</i>=1 commands when "
        "<i>D</i>(<i>t</i>) shrinks. In Stage 2 (Wind Pendulum), we model <b>observation-side delay</b> via a "
        "ring buffer of length <i>K</i><sub>max</sub> = 32 steps (160 ms): at step <i>t</i>, the policy receives "
        "the delayed state <i>s</i><sub><i>t</i>&minus;<i>d</i>(<i>t</i>)</sub> together with the history of "
        "in-flight actions already committed to the actuator, and outputs a continuous cart acceleration "
        "<i>a</i><sub><i>t</i></sub> &isin; [&minus;1, 1] scaled by <i>a</i><sub>max</sub> = 22.0 m/s<sup>2</sup>.",
        styles["body"],
    ))

    story.append(Paragraph("2.2 Observation-Age Playout Buffer Semantics", styles["h2"]))
    story.append(Paragraph(
        "Let <i>D</i>(<i>t</i>) &ge; 0 denote the exogenous stochastic observation-age process at decision step "
        "<i>t</i>, and let <i>B</i> &ge; 0 be the target buffer depth. In our Stage 2 observation-age simulation, "
        "holding early observations until age <i>B</i> while unable to accelerate late observations yields the "
        "per-step effective observation age:",
        styles["body"],
    ))
    story.append(Paragraph(
        "D<sub>eff</sub>(t)  =  max( D(t),  B ),     with discrete step lag   d<sub>eff</sub>(t) = round( D<sub>eff</sub>(t) / dt ).",
        styles["eq"],
    ))
    story.append(Paragraph(
        "Note that <i>D</i><sub>eff</sub>(<i>t</i>) equals the constant <i>B</i> if and only if "
        "<i>D</i>(<i>t</i>) &le; <i>B</i> for all <i>t</i>; whenever <i>D</i>(<i>t</i>) > <i>B</i>, a late-packet "
        "event leaks residual jitter into the closed loop. We explicitly distinguish this <i>observation-age "
        "simulation</i> from a full per-packet event-driven network queue (where each packet <i>k</i> has release "
        "time <i>r</i><sub><i>k</i></sub> = max(<i>g</i><sub><i>k</i></sub> + <i>D</i><sub><i>k</i></sub>, "
        "<i>g</i><sub><i>k</i></sub> + <i>B</i>)); auditing the gap between observation-age and packet-level "
        "queues under partial buffering is a key next step (Section 6). In Section 5, we log mean effective delay "
        "E[<i>D</i><sub>eff</sub>], <i>p</i><sub>95</sub>(<i>D</i><sub>eff</sub>), and empirical late-packet rate "
        "<i>P</i>(<i>d</i>(<i>t</i>) > round(<i>B</i>/<i>dt</i>)), and compare each buffered jitter channel against "
        "a deterministic target-depth control at <i>D</i> &equiv; <i>B</i>.",
        styles["body"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 3: STAGE 1 — 200HZ FLAPPY BIRD
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("3. Stage 1: Critical Jitter Threshold and Blind Buffering in 200Hz Flappy Bird", styles["h1"]))

    story.append(Paragraph("3.1 Experimental Setup and Static-Delay Ceiling", styles["h2"]))
    story.append(Paragraph(
        "Stage 1 evaluates a vectorized 200Hz Flappy Bird environment (320 parallel birds per evaluation point, "
        "capped at 200 pipes). We train a 0.95M-parameter 4-layer Pre-LN Causal Transformer "
        "(<i>LatencyTransformer</i>) with <b>AdaLN-Zero</b> conditioning on the nominal delay &tau;<sub>in</sub>, "
        "using 195,055 expert trajectories spanning 15 static delay levels from 0 to 70 ms in 5 ms increments. "
        "As shown in Figure 1 (left), evaluating the resulting policy across the full 15&times;15 matrix of true "
        "static delay &tau;<sub>true</sub> versus conditioned delay &tau;<sub>in</sub> yields a perfectly flat "
        "diagonal: <b>200.0 / 200 pipes at every static delay from 0 to 70 ms</b>. This flat baseline eliminates "
        "Jensen's-inequality artifacts—any degradation under a jittering channel with mean &mu; = 35 ms cannot "
        "be attributed to static-delay incapacity.",
        styles["body"],
    ))

    story.append(make_side_by_side_figures(
        os.path.join(FIG_DIR_S1, "transformer_200_15x15_heatmap.png"), 1.159,
        os.path.join(FIG_DIR_S1, "transformer_200_amplitude_vs_score.png"), 1.405,
        "<b>Figure 1 (Stage 1).</b> <i>Left:</i> 15&times;15 static-delay evaluation matrix (&tau;<sub>true</sub> vs. "
        "&tau;<sub>in</sub>, 20 birds/cell). The diagonal reaches the 200.0/200 pipe cap across 0–70 ms. "
        "<i>Right:</i> Score vs. delay fluctuation amplitude across 150 episodes &times; 40 birds (0.2 s segments). "
        "A Power-Hinge fit (<i>A</i><sub>0</sub> &approx; 12.10 ms, <i>R</i><sup>2</sup> = 0.9749 in the plotted "
        "batch) illustrates a sharp degradation threshold near ~12 ms.",
        styles,
    ))

    story.append(Paragraph("3.2 Sharp Degradation Under Jitter and Failure of Online Estimation", styles["h2"]))
    story.append(Paragraph(
        "Keeping mean delay near 35 ms, we sweep delay fluctuation amplitudes across 150 randomized episodes "
        "(Figure 1, right). Performance remains near-ceiling for small amplitudes, then degrades precipitously "
        "once fluctuation amplitude crosses ~12 ms (<i>A</i><sub>0</sub> &approx; 12.10 ms, <i>R</i><sup>2</sup> = "
        "0.9749 in the plotted batch). Note that we treat this threshold strictly as a controller- and "
        "environment-specific empirical cliff rather than a universal physical constant (jitter margins depend "
        "on plant dynamics and sampling rate; Cervin et al., 2004).",
        styles["body"],
    ))
    story.append(Paragraph(
        "Next, we evaluate realistic deployment without an unrealistic \"oracle\" &tau;<sub>true</sub>. Across six "
        "delay-resampling / jitter intervals (25 ms to 5.0 s, 320 birds/point across 8 runs &times; 40 birds), "
        "Table 1 and Figure 2 compare: (i) <b>BC Fixed35</b> (static policy fed constant 35 ms); (ii) <b>Lag 50ms</b> "
        "and <b>EMA</b> (causal online delay estimators); (iii) <b>Oracle &tau;</b> (instantaneous delay at action "
        "emission, still non-causal with respect to future arrival); (iv) <b>Jitter-Randomized PPO</b> warm-started "
        "from the static Transformer and trained on 0–70 ms mixed jitter for 120 (~2M steps), 620 (~10M steps), and "
        "2000 updates (~55M steps, 256 envs, BF16); and (v) <b>Buf60 (Blind)</b>, a 60 ms playout buffer requiring "
        "no online delay estimation and feeding constant &tau;<sub>in</sub> = 60 ms to the unmodified static policy.",
        styles["body"],
    ))

    # Table 1: Stage 1 Results
    t1_headers = ["Jitter Period", "Buf60 (Blind)", "PPO-2000 (55M)", "PPO-620 (10M)", "PPO-120 (2M)", "Oracle &tau;", "Lag 50ms", "EMA", "BC Fixed35"]
    t1_rows = [
        ["25 ms", "200.0 &plusmn; 0.0", "6.7 &plusmn; 1.3", "8.5", "4.0", "12.7", "0.5", "1.8", "1.3"],
        ["0.2 s", "200.0 &plusmn; 0.0", "4.8 &plusmn; 0.7", "4.4", "3.2", "66.2", "3.0", "4.0", "1.2"],
        ["0.5 s", "200.0 &plusmn; 0.0", "6.0 &plusmn; 0.5", "5.9", "4.4", "124.8", "8.5", "8.4", "0.8"],
        ["1.0 s", "200.0 &plusmn; 0.0", "14.5 &plusmn; 2.4", "13.8", "9.3", "152.7", "17.4", "16.8", "0.8"],
        ["2.0 s", "200.0 &plusmn; 0.0", "25.0 &plusmn; 2.4", "22.2", "13.6", "178.3", "40.4", "32.6", "1.6"],
        ["5.0 s", "200.0 &plusmn; 0.0", "53.1 &plusmn; 9.7", "43.7", "27.4", "188.6", "76.9", "68.4", "3.3"],
    ]
    t1_widths = [0.72*inch, 0.94*inch, 0.94*inch, 0.84*inch, 0.78*inch, 0.72*inch, 0.68*inch, 0.58*inch, 0.80*inch]
    story.append(Spacer(1, 3))
    story.append(make_styled_table(t1_headers, t1_rows, t1_widths, styles, left_cols=(0,)))
    story.append(Paragraph(
        "<b>Table 1 (Stage 1).</b> Mean pipes cleared (200-pipe cap, 320 birds/point) under 35 &plusmn; 25 ms "
        "sinusoidal jitter. Because 60 ms covers the bounded support upper limit of this channel, Buf60 (Blind) "
        "achieves 200.0 &plusmn; 0.0 across all periods without online RTT measurement, whereas Lag 50ms, EMA, "
        "and 55M-step PPO fine-tuning remain far below ceiling.",
        styles["caption"],
    ))

    story.append(make_side_by_side_figures(
        os.path.join(FIG_DIR_S1, "transformer_200_blind_tau.png"), 1.917,
        os.path.join(FIG_DIR_S1, "transformer_200_ppo2000_vs_buffer.png"), 1.855,
        "<b>Figure 2 (Stage 1).</b> <i>Left:</i> Removing oracle &tau; collapses Lag 50ms and EMA estimators to "
        "~17 pipes at 1.0 s period, while blind Buf60 maintains 200.0. <i>Right:</i> Scaling PPO anti-fragile "
        "training from 2M to 55M steps yields diminishing returns (4.8–14.5 pipes at 25 ms–1.0 s periods).",
        styles,
    ))

    story.append(Paragraph(
        "<b>Stage 1 Limitation and Motivation for Stage 2.</b> While Stage 1 cleanly demonstrates that bounded "
        "jitter can be far more damaging than static delay, it has two structural limitations: (1) Flappy Bird "
        "pipes are fully predictable, so static 0–70 ms delay incurs zero performance cost; and (2) 60 ms exactly "
        "equals the upper support bound of 35 &plusmn; 25 ms, meaning Buf60 experiences zero late packets and "
        "zero responsiveness penalty. To test whether \"Be Friends With Latency\" holds when latency genuinely "
        "hurts, we design Stage 2.",
        styles["body"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 4: STAGE 2 — WIND PENDULUM & CONSERVATIVE POLICY SHIFT
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("4. Stage 2: Perturbed Unstable Dynamics and Conservative Policy Shift", styles["h1"]))

    story.append(Paragraph("4.1 The 200Hz Wind Pendulum Environment", styles["h2"]))
    story.append(Paragraph(
        "We construct a vectorized 200Hz continuous inverted pendulum (<i>WindPendulumEnv</i>) with pole length "
        "<i>L</i> = 0.40 m, fall angle &theta;<sub>max</sub> = 0.45 rad (&approx; 25.78&deg;), maximum cart "
        "acceleration <i>a</i><sub>max</sub> = 22.0 m/s<sup>2</sup>, and 20 s episodes (4000 steps). Two design "
        "features create a genuine tension between speed and safety:",
        styles["body"],
    ))
    story.append(Paragraph(
        "&bull; <b>Superlinear Sprint Reward vs. Fall Penalty:</b> At each step, the agent earns a quadratic "
        "forward-tilt reward <i>r</i><sub><i>t</i></sub> = 1.0 &middot; (max(0, &theta;<sub><i>t</i></sub>) / "
        "&theta;<sub>max</sub>)<sup>2</sup> + 0.1 (alive bonus), but incurs a terminal penalty of &minus;35.0 "
        "if |&theta;<sub><i>t</i></sub>| &ge; &theta;<sub>max</sub>. Maximizing return therefore encourages leaning "
        "aggressively toward the 25.78&deg; cliff.",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "&bull; <b>Unpredictable Poisson Wind Gusts:</b> Independent Poisson impulses arrive at rate "
        "&lambda; = 1.5 s<sup>&minus;1</sup> (expected ~30 gusts per full 20 s episode), each lasting 50 ms "
        "(10 steps) with angular acceleration &plusmn;15.0 rad/s<sup>2</sup>. Because gust onset is memoryless, "
        "every additional 15 ms of observation latency adds ~2.2% probability (1 &minus; e<sup>&minus;1.5&times;0.015</sup>) "
        "of an unobserved gust hitting during the feedback blind window.",
        styles["bullet"],
    ))

    story.append(Paragraph("4.2 Native Multi-Latency Training vs. 0ms-Relabeled Offline BC", styles["h2"]))
    story.append(Paragraph(
        "We first tested whether a 1.26M-parameter AdaLN-Zero Causal Transformer could be trained via Stage 1's "
        "offline relabeling recipe (collecting 0 ms expert trajectories and shifting observations to synthesize "
        "delay, Model-A) versus native multi-latency experts trained at each delay level (Model-B). Under "
        "unpredictable wind gusts, 0 ms-relabeled Model-A collapses to <b>0.0% survival</b> (&minus;34.3 return) "
        "at just 10 ms delay, whereas native multi-latency Model-B sustains <b>88.3% survival at 50 ms</b>. "
        "Intuitively, a 0 ms expert leans too close to &theta;<sub>max</sub> to survive when its actions are "
        "delayed by even two frames.",
        styles["body"],
    ))
    story.append(Paragraph(
        "To eliminate offline distribution shift and per-delay seed noise, we train a <b>Unified Multi-Latency "
        "Closed-Loop PPO</b> policy (<i>LatencyConditionedActorCritic</i>, 256-dim MLP conditioned on delayed "
        "state, in-flight action history, and &tau;<sub>in</sub>) simultaneously across all 17 static delay "
        "levels (0–80 ms, step 5 ms), alongside an identical-capacity <b>0ms-Only PPO</b> baseline.",
        styles["body"],
    ))

    story.append(make_figure(
        os.path.join(FIG_DIR_S2, "fig1_smooth_phase_transition.png"),
        CONTENT_W, 3.37,
        "<b>Figure 3 (Stage 2 — Prototype Static Delay Sweep).</b> Unified Multi-Latency PPO vs. 0ms-Only PPO "
        "across 0–80 ms static delay (single prototype checkpoint, 512 parallel environments per point). "
        "<i>Left:</i> Steady-state forward tilt decreases monotonically from 24.79&deg; to 21.04&deg;, expanding "
        "the safety margin to &theta;<sub>max</sub> = 25.78&deg; by 4.8&times; (0.99&deg; &rarr; 4.74&deg;). "
        "<i>Center:</i> 20 s survival rate remains 94–100% from 0 to 55 ms before declining to 68.2% at 80 ms "
        "(0ms-Only PPO drops to 4.3% at 15 ms and 0.0% at &ge;20 ms). <i>Right:</i> Episode return degrades "
        "smoothly with static delay. (Note: Figure 3 plots a single-seed prototype; Section 5 reports 3-seed "
        "independent evaluations.)",
        styles,
    ))

    story.append(Paragraph("4.3 Conservative Policy Shift Under High Static Latency", styles["h2"]))
    story.append(Paragraph(
        "Figure 3 reveals a smooth, monotonic <b>conservative policy shift</b> as static delay increases from 0 "
        "to 80 ms: the unified policy reduces its steady-state forward tilt from <b>24.79&deg;</b> (0.99&deg; "
        "safety margin) down to <b>21.04&deg;</b> (4.74&deg; safety margin, a 4.8&times; expansion). Evaluating the "
        "quadratic sprint term at these representative mean angles gives 1 &minus; (21.04/24.79)<sup>2</sup> "
        "&approx; 28.0% lower instantaneous sprint reward in exchange for avoiding the &minus;35.0 fall penalty "
        "and lost future return. Rather than claiming an intrinsic risk-aversion preference or formal optimality, "
        "we describe this shift as <i>consistent with a return-versus-survival trade-off</i> under a wider gust "
        "blind window.",
        styles["body"],
    ))

    story.append(make_figure(
        os.path.join(FIG_DIR_S2, "fig2_smooth_jitter_and_pareto.png"),
        CONTENT_W, 2.667,
        "<b>Figure 4 (Stage 2 — Preliminary Jitter &amp; Buffer Depth Scan).</b> <i>Left:</i> Amplitude scan under "
        "mean 30 ms sinusoidal jitter. <i>Right:</i> Preliminary buffer-depth return scan illustrating the "
        "responsiveness-vs-determinism trade-off (shallow buffers leak jitter; deep buffers increase gust "
        "exposure). Section 5 replaces this preliminary scan with a 3-seed paired evaluation across three jitter "
        "families under observation-age buffering <i>D</i><sub>eff</sub> = max(<i>D</i>, <i>B</i>).",
        styles,
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 5: MULTI-SEED PAIRED EVALUATION ACROSS JITTER FAMILIES
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("5. Multi-Seed Paired Evaluation Across Jitter Families", styles["h1"]))
    story.append(Paragraph(
        "To systematically disentangle (i) jitter reduction from nominal delay increase under "
        "<i>D</i><sub>eff</sub>(<i>t</i>) = max(<i>D</i>(<i>t</i>), <i>B</i>), (ii) deterministic buffering "
        "versus equal-capacity jitter-randomized PPO across multiple training seeds, and (iii) bounded periodic "
        "jitter versus temporally correlated and heavy-tailed delay distributions, we run a locked, paired-seed "
        "evaluation suite.",
        styles["body"],
    ))

    story.append(Paragraph("5.1 Protocol: 3 Seeds, Paired Trajectories, and Three Jitter Families", styles["h2"]))
    story.append(Paragraph(
        "We train <b>3 independent random seeds</b> (42, 123, 777; 300 PPO updates each) for two equal-capacity "
        "policies: (1) <b>Static-Unified PPO</b>, trained on static delays 0–80 ms; and (2) <b>Jitter-DR PPO</b>, "
        "trained with identical architecture, observation/action interface, and step budget on a balanced mixture "
        "of all three jitter families. All evaluations use a locked paired environment seed (2026) so that every "
        "controller and buffer depth faces the exact same sequence of wind gusts and initial conditions. We test "
        "three mean-matched (&mu; &approx; 30 ms) jitter families:",
        styles["body"],
    ))
    story.append(Paragraph(
        "&bull; <b>Sinusoidal (Bounded Periodic):</b> <i>D</i>(<i>t</i>) = 30 + 15 sin(2&pi;<i>t</i>/<i>T</i>) ms "
        "(support [15, 45] ms, <i>p</i><sub>95</sub> &approx; 44.8 ms).",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "&bull; <b>AR(1) (Temporally Correlated):</b> Clipped autoregressive process with &mu; = 30 ms, "
        "&phi; = 0.92, and bounded innovations (support [10, 50] ms, <i>p</i><sub>95</sub> &approx; 45 ms).",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "&bull; <b>Log-Normal (Heavy-Tailed / Unbounded Spikes):</b> Mean &approx; 30 ms with right-skewed tail "
        "(<i>p</i><sub>95</sub> &approx; 55 ms, spikes exceeding 60–80 ms), explicitly testing out-of-bound "
        "late-packet leakage where <i>D</i>(<i>t</i>) > <i>B</i>.",
        styles["bullet"],
    ))

    # Table 2: Deterministic Target-Depth Controls + 3 Jitter Families
    t2_headers = ["Channel / Distribution", "Controller & Buffer", "Return (Mean &plusmn; SD)", "Survival (%)", "Late Rate", "Eff. Mean / p95"]
    t2_rows = [
        ["Deterministic 30 ms", "Static-PPO (Target Control)", "2813.1 &plusmn; 110.1", "93.4 &plusmn; 3.9", "0.0%", "30.0 / 30.0 ms"],
        ["Deterministic 35 ms", "Static-PPO (Target Control)", "2772.7 &plusmn; 181.6", "94.2 &plusmn; 6.4", "0.0%", "35.0 / 35.0 ms"],
        ["Deterministic 45 ms", "Static-PPO (Target Control)", "2683.7 &plusmn; 69.1", "93.4 &plusmn; 2.5", "0.0%", "45.0 / 45.0 ms"],
        ["Deterministic 60 ms", "Static-PPO (Target Control)", "2264.8 &plusmn; 218.6", "81.1 &plusmn; 12.4", "0.0%", "60.0 / 60.0 ms"],
        ["Deterministic 80 ms", "Static-PPO (Target Control)", "1466.5 &plusmn; 109.7", "38.6 &plusmn; 9.4", "0.0%", "80.0 / 80.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Static-PPO (Unbuffered)", "1335.2 &plusmn; 229.9", "21.0 &plusmn; 7.2", "—", "30.0 / 45.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Jitter-DR PPO (No Buf)", "1249.1 &plusmn; 934.2", "29.8 &plusmn; 33.1", "—", "30.0 / 45.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Static-PPO + Buf 40 ms", "2702.0 &plusmn; 119.9", "94.1 &plusmn; 4.6", "18.6%", "40.9 / 45.0 ms"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Static-PPO + Buf 45 ms", "2683.7 &plusmn; 69.1", "93.4 &plusmn; 2.5", "0.0%", "45.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Static-PPO (Unbuffered)", "1708.7 &plusmn; 203.2", "36.3 &plusmn; 8.4", "—", "30.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Jitter-DR PPO (No Buf)", "1279.1 &plusmn; 966.4", "32.7 &plusmn; 33.1", "—", "30.0 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Static-PPO + Buf 40 ms", "2671.0 &plusmn; 95.7", "92.5 &plusmn; 4.0", "10.3%", "40.7 / 45.0 ms"],
        ["AR(1) (&mu; &approx; 30 ms)", "Static-PPO + Buf 45 ms", "2660.0 &plusmn; 68.5", "92.2 &plusmn; 2.4", "3.9%", "45.2 / 45.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO (Unbuffered)", "1366.3 &plusmn; 147.4", "20.2 &plusmn; 3.2", "—", "30.0 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Jitter-DR PPO (No Buf)", "1083.0 &plusmn; 671.2", "21.1 &plusmn; 18.4", "—", "30.0 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO + Buf 45 ms", "2076.3 &plusmn; 70.5", "58.3 &plusmn; 2.2", "7.8%", "46.3 / 55.0 ms"],
        ["Log-Normal (p95 &approx; 55 ms)", "Static-PPO + Buf 60 ms", "2081.5 &plusmn; 227.3", "71.1 &plusmn; 13.0", "2.7%", "60.5 / 60.0 ms"],
    ]
    t2_widths = [1.45*inch, 1.48*inch, 1.22*inch, 0.98*inch, 0.65*inch, 1.22*inch]
    story.append(Spacer(1, 3))
    story.append(make_styled_table(
        t2_headers, t2_rows, t2_widths, styles,
        left_cols=(0, 1), highlight_rows=(8, 12, 16),
    ))
    story.append(Paragraph(
        "<b>Table 2 (Stage 2 — 3 Seeds, Paired Eval, <i>D</i><sub>eff</sub> = max(<i>D</i>, <i>B</i>)).</b> "
        "Mean &plusmn; SD across 3 independent training seeds (512 parallel environments per checkpoint). "
        "Under Sinusoidal jitter, Buf 45 ms matches Deterministic 45 ms (2683.7, 93.4%, 0.0% late rate), while "
        "Buf 40 ms trades 18.6% frame-level late rate for slightly higher mean return (2702.0) and higher cross-seed "
        "SD (&plusmn;119.9 vs. &plusmn;69.1). Under heavy-tailed Log-Normal jitter, increasing <i>B</i> from 45 to "
        "60 ms raises mean survival by +12.8 pp (58.3% &rarr; 71.1%) while mean return changes by only +5.2 points.",
        styles["caption"],
    ))

    story.append(make_figure(
        os.path.join(FIG_DIR_S2, "fig3_rebuttal_p0_p1_p2.png"),
        CONTENT_W, 3.438,
        "<b>Figure 5 (Stage 2 — Multi-Seed Buffer Sweep Across Three Jitter Families).</b> 3-seed paired evaluation "
        "for <i>Left:</i> Sinusoidal (30 &plusmn; 15 ms), <i>Center:</i> AR(1) (&mu; &approx; 30 ms), and "
        "<i>Right:</i> heavy-tailed Log-Normal (<i>p</i><sub>95</sub> &approx; 55 ms) under "
        "<i>D</i><sub>eff</sub> = max(<i>D</i>, <i>B</i>). Each panel plots episode return (blue solid, left axis) "
        "and empirical frame-level late-packet rate (orange dashed, right axis) versus target buffer depth <i>B</i>, "
        "alongside unbuffered Static-PPO, Jitter-DR PPO, and Deterministic 45 ms references (full survival rates "
        "are reported in Table 2).",
        styles,
    ))

    story.append(Paragraph("5.2 Key Findings from the Multi-Seed Paired Analysis", styles["h2"]))
    story.append(Paragraph(
        "Table 2 and Figure 5 yield four concrete observations (noting that with 3 training seeds, SDs reflect "
        "pilot cross-seed spread rather than formal hypothesis-test significance):",
        styles["body"],
    ))
    story.append(Paragraph(
        "1. <b>Mechanism Accounting Under Bounded Jitter:</b> Under Sinusoidal 30 &plusmn; 15 ms jitter, "
        "Static-PPO + Buf 45 ms achieves <b>2683.7 &plusmn; 69.1</b> return (93.4% survival), matching the "
        "Deterministic 45 ms control (<b>2683.7 &plusmn; 69.1</b>, 93.4%) with 0.0% late packets. This confirms "
        "that buffering trades 15 ms of deterministic latency (costing &minus;129.4 return relative to Det 30 ms) "
        "to eliminate a &minus;1477.9-return jitter drop—a net gain of <b>+1348.5 return (+72.4 pp survival)</b>.",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "2. <b>Jitter-DR PPO Exhibits High Cross-Seed Variance:</b> At the tested 300-update budget, Jitter-DR PPO "
        "remains well below buffered static control across all three families (29.8% &plusmn; 33.1% Sinusoidal, "
        "32.7% &plusmn; 33.1% AR(1), 21.1% &plusmn; 18.4% Log-Normal) with large cross-seed spread "
        "(&plusmn;671–966 return), whereas Static-Unified + Buf 45 ms is tightly concentrated (&plusmn;69 return).",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "3. <b>Correlated and Heavy-Tailed Jitter Expose an Objective Trade-Off:</b> Under AR(1) jitter, Buf 45 ms "
        "achieves <b>2660.0 &plusmn; 68.5</b> (92.2% survival, 3.9% late rate). Under heavy-tailed Log-Normal "
        "jitter (<i>p</i><sub>95</sub> &approx; 55 ms), deepening <i>B</i> from 45 ms to 60 ms narrows the gap to "
        "the deterministic baseline by 424.1 points (607.4 &rarr; 183.3) while the deterministic baseline itself "
        "drops by 418.9 points (2683.7 &rarr; 2264.8), yielding only <b>+5.2 net return</b> yet <b>+12.8 pp higher "
        "20 s survival</b> (58.3% &rarr; 71.1%).",
        styles["bullet"],
    ))
    story.append(Paragraph(
        "4. <b>No Single Universal Buffer Depth:</b> Comparing Buf 40 ms vs. Buf 45 ms (Sinusoidal/AR(1)) and "
        "Buf 45 ms vs. Buf 60 ms (Log-Normal) shows that the preferred buffer depth depends explicitly on whether "
        "the practitioner prioritizes expected return, cross-seed stability, or a 20 s survival-rate constraint.",
        styles["bullet"],
    ))

    story.append(Paragraph("5.3 Packet-Level Event Queue Audit, 2&times;2 Factorial, and Burstiness Diagnostic", styles["h2"]))
    story.append(Paragraph(
        "To verify that our findings are not artifacts of the observation-age model, we implement an exact "
        "<b>per-packet event-driven receiver</b>: each packet <i>k</i> generated at step <i>k</i> arrives at "
        "<i>a</i><sub><i>k</i></sub> = <i>k</i> + <i>D</i><sub><i>k</i></sub>, is released at "
        "<i>r</i><sub><i>k</i></sub> = max(<i>a</i><sub><i>k</i></sub>, <i>k</i> + <i>B</i>), and the controller "
        "reads <i>k</i>*(<i>t</i>) = max{<i>k</i> &le; <i>t</i> : <i>r</i><sub><i>k</i></sub> &le; <i>t</i>} "
        "(verified with automated causality <i>r</i><sub><i>k</i>*(<i>t</i>)</sub> &le; <i>t</i> and monotonicity "
        "<i>k</i>*(<i>t</i>) &ge; <i>k</i>*(<i>t</i>&minus;1) assertions). On the exact same 3-seed checkpoints, "
        "Table 3 reports (i) Packet-Level Queue vs. Observation-Age, (ii) the missing <b>Jitter-DR + Buffer</b> "
        "cell of the 2&times;2 factorial design, and (iii) an <b>equal-quantile burstiness diagnostic</b>.",
        styles["body"],
    ))

    t3_headers = ["Experiment / Channel", "Condition", "Static (Obs-Age)", "Static (Pkt Queue)", "Jitter-DR (Pkt Q)", "Pkt Mean Age / Hold"]
    t3_rows = [
        ["Sinusoidal (30 &plusmn; 15 ms)", "Unbuffered", "1335.2", "1372.2", "1254.5", "30.0 ms / 3.0%"],
        ["Sinusoidal (30 &plusmn; 15 ms)", "Buf 45 ms (Exact Match)", "2683.7", "2683.7", "1179.2", "45.0 ms / 0.0%"],
        ["AR(1) (&mu; &approx; 30 ms)", "Unbuffered", "1708.7", "1720.1", "1288.5", "29.9 ms / 21.3%"],
        ["AR(1) (&mu; &approx; 30 ms)", "Buf 45 ms", "2660.0", "2655.4", "1180.4", "45.2 ms / 0.9%"],
        ["Log-Normal (p95 &approx; 55 ms)", "Unbuffered", "1366.3", "1515.8", "1197.7", "29.2 ms / 24.9%"],
        ["Log-Normal (p95 &approx; 55 ms)", "Buf 45 ms", "2076.3", "2257.7", "1163.5", "46.0 ms / 5.1%"],
        ["Log-Normal (p95 &approx; 55 ms)", "Buf 60 ms", "2081.5", "2147.0", "501.5", "60.3 ms / 2.0%"],
        ["Burstiness (Log-Normal B=45)", "Shuffled (i.i.d., Late 7.79%)", "—", "2637.0 &plusmn; 90.1", "—", "45.4 ms (isolated)"],
        ["Burstiness (Log-Normal B=45)", "Original AR (Late 7.79%)", "—", "2257.7 &plusmn; 91.1", "—", "46.0 ms (bursty)"],
        ["Burstiness (Log-Normal B=45)", "Clustered (Late 7.79%)", "—", "2257.3 &plusmn; 91.1", "—", "46.1 ms (contiguous)"],
    ]
    t3_widths = [1.52*inch, 1.48*inch, 0.92*inch, 1.05*inch, 0.93*inch, 1.10*inch]
    story.append(Spacer(1, 3))
    story.append(make_styled_table(
        t3_headers, t3_rows, t3_widths, styles,
        left_cols=(0, 1), highlight_rows=(1, 5, 7),
    ))
    story.append(Paragraph(
        "<b>Table 3 (Packet-Level Queue Audit, 2&times;2 Factorial, and Burstiness Diagnostic; 3-Seed Mean Return).</b> "
        "Under full coverage (Sinusoidal Buf 45 ms), Packet-Level Queue matches Observation-Age identically "
        "(max frame difference = 0, return 2683.7). Under heavy-tailed Log-Normal Buf 45 ms, latest-packet "
        "superseding raises Static return from 2076.3 to 2257.7. Adding a buffer to Jitter-DR PPO does not close "
        "the gap (1163.5–1180.4). Crucially, permuting the exact same Log-Normal delay multiset (identical mean "
        "29.83 ms, <i>p</i><sub>95</sub> = 55.0 ms, late rate 7.79%) separates shuffled i.i.d. delays (2637.0) "
        "from bursty/clustered delays (2257.3) by <b>379.7 points</b>, proving that marginal quantiles alone are "
        "insufficient to predict buffering performance.",
        styles["caption"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 6: DISCUSSION, LIMITATIONS & FUTURE WORK
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("6. Discussion, Limitations, and Future Work", styles["h1"]))
    story.append(Paragraph(
        "<b>Relation to Classical Networked Control and Delayed RL.</b> Equalizing variable network delay into a "
        "fixed worst-case delay via receiver-side buffering is a classical principle in networked control theory "
        "(Hespanha et al., 2007; Cervin et al., 2004). Our contribution is empirical and specific to modern "
        "high-frequency neural policies: we show that latency-conditioned neural controllers (both AdaLN-Zero "
        "Transformers and unified multi-latency PPO) remain remarkably strong under deterministic latency yet "
        "fragile under stochastic jitter, and that end-to-end jitter domain randomization struggles with high "
        "optimization variance compared to decoupling timing stabilization (playout buffer) from policy learning "
        "(static multi-latency training). Related delayed-RL methods such as DCAC (Ramstedt et al., 2021) and "
        "asynchronous action-chunking frameworks such as RTC (Black et al., 2025) address complementary facets "
        "of random delays and multi-step inference; integrating causal playout buffering with action-chunking "
        "controllers is a promising direction.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Limitations.</b> (1) <i>Simulation Scope:</i> Both environments are 200Hz simulations; we do not "
        "claim direct numerical transfer to physical robots or VLA systems without hardware timing validation. "
        "(2) <i>Queueing Semantics:</i> Our Stage 2 buffer models per-step observation age "
        "<i>D</i><sub>eff</sub>(<i>t</i>) = max(<i>D</i>(<i>t</i>), <i>B</i>); real UDP/TCP stacks with FIFO "
        "actuator queues, packet drops, or clock drift introduce additional dynamics that must be audited at the "
        "timestamp level. (3) <i>Adaptive Buffering:</i> Our buffers use fixed depths <i>B</i>; for non-stationary "
        "channels whose tail shifts over time, slowly adapting <i>B</i> via quantile tracking (e.g., online "
        "<i>p</i><sub>97</sub> estimation) could combine zero-jitter stability with responsiveness.",
        styles["body"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 7: CONCLUSION
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("7. Conclusion", styles["h1"]))
    story.append(Paragraph(
        "Across two 200Hz closed-loop control benchmarks—predictable discrete Flappy Bird and gust-perturbed "
        "continuous Wind Pendulum—we find consistent empirical support for the <i>Be Friends With Latency</i> "
        "design principle. In our tested regimes, stochastic latency jitter degrades neural control far more "
        "severely than a moderately higher deterministic delay, and direct jitter-randomized RL exhibits high "
        "seed variance and low survival. By pairing a static multi-latency policy with an exact causal playout "
        "buffer sized to the channel's upper delay quantile, we recover 200.0/200 pipes in Stage 1 and boost "
        "survival from 20–36% to 71–93% across Sinusoidal, AR(1), and Log-Normal jitter in Stage 2.",
        styles["body"],
    ))

    # ══════════════════════════════════════════════════════════════════════════
    # REFERENCES
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("References", styles["h1"]))
    refs = [
        "[1] Hespanha, J. P., Naghshtabrizi, P., &amp; Xu, Y. (2007). A survey of recent results in networked control systems. <i>Proceedings of the IEEE</i>, 95(1), 138–162.",
        "[2] Cervin, A., Lincoln, B., Eker, J., &Aring;rz&eacute;n, K.-E., &amp; Buttazzo, G. (2004). The jitter margin and its application in the design of real-time control systems. <i>Proceedings of RTCSA 2004</i>.",
        "[3] Ramstedt, S., Bouteiller, Y., Beltrame, G., Pal, C., &amp; Binas, J. (2021). Reinforcement learning with random delays. <i>International Conference on Learning Representations (ICLR)</i>. arXiv:2010.02966.",
        "[4] Black, K., Galliker, M. Y., &amp; Levine, S. (2025). Real-time execution of action chunking flow policies. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>. arXiv:2506.07339.",
        "[5] Peebles, W., &amp; Xie, S. (2023). Scalable diffusion models with transformers (AdaLN-Zero). <i>Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)</i>.",
        "[6] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., &amp; Klimov, O. (2017). Proximal policy optimization algorithms. <i>arXiv preprint arXiv:1707.06347</i>.",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["ref"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print("Generated:", OUT_PDF)


if __name__ == "__main__":
    build_pdf()
