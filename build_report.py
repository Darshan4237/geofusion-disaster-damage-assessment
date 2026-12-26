from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    PageBreak, KeepTogether, Table, TableStyle, Image, Flowable, NextPageTemplate)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.utils import ImageReader
from PIL import Image as PILImage
import math
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "pdf" / "DARSHAN_N_GeoFusion_Project_Report_2026-2027.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
NIE_LOGO = ROOT / "tmp" / "pdfs" / "ref2" / "nie_logo.png"
PAGE_W, PAGE_H = A4

class GeoFusionDoc(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                      id="normal", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id="main", frames=frame, onPage=self.page_decor)])
        self._chapter_count = 0

    def page_decor(self, canvas, doc):
        n = canvas.getPageNumber()
        if n == 1:
            canvas.saveState()
            canvas.setStrokeColor(colors.HexColor("#17212b"))
            canvas.setLineWidth(0.9)
            canvas.rect(17*mm, 17*mm, PAGE_W-34*mm, PAGE_H-34*mm)
            canvas.setLineWidth(0.35)
            canvas.rect(20*mm, 20*mm, PAGE_W-40*mm, PAGE_H-40*mm)
            canvas.restoreState()
        elif n >= 10:
            canvas.saveState()
            canvas.setFont("Times-Roman", 8.5)
            canvas.setFillColor(colors.HexColor("#252525"))
            canvas.drawString(25*mm, PAGE_H-17*mm, "Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images")
            canvas.drawRightString(PAGE_W-25*mm, PAGE_H-17*mm, "2026-2027")
            canvas.setLineWidth(0.45)
            canvas.line(25*mm, PAGE_H-19*mm, PAGE_W-25*mm, PAGE_H-19*mm)
            canvas.line(25*mm, 18*mm, PAGE_W-25*mm, 18*mm)
            canvas.line(25*mm, 16.5*mm, PAGE_W-25*mm, 16.5*mm)
            canvas.setFont("Times-Roman", 8)
            canvas.drawString(25*mm, 12*mm, "Department of Master of Computer Applications, NIE")
            canvas.drawRightString(PAGE_W-25*mm, 12*mm, str(n-9))
            canvas.restoreState()
        elif n >= 3:
            roman = {3:"i", 4:"ii", 5:"iii", 6:"iv", 7:"v", 8:"vi", 9:"vii"}.get(n, "")
            canvas.saveState()
            canvas.setFont("Times-Roman", 9)
            canvas.drawCentredString(PAGE_W/2, 13*mm, roman)
            canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and getattr(flowable, "toc_level", None) is not None:
            level = flowable.toc_level
            text = flowable.getPlainText()
            key = "toc-" + re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=False)
            display_page = self.page - 9 if self.page >= 10 else self.page
            self.notify("TOCEntry", (level, text, display_page, key))

class Heading(Paragraph):
    def __init__(self, text, style, level=0):
        super().__init__(text, style)
        self.toc_level = level

class BoxDiagram(Flowable):
    def __init__(self, title, boxes, arrows=None, width=470, height=210):
        super().__init__(); self.title=title; self.boxes=boxes; self.arrows=arrows or []; self.width=width; self.height=height
    def draw(self):
        c=self.canv; c.setFont("Times-Bold",12); c.drawCentredString(self.width/2,self.height-18,self.title)
        for box in self.boxes:
            x,y,w,h,label=box
            c.setFillColor(colors.HexColor("#f3f6f2")); c.setStrokeColor(colors.HexColor("#384a42")); c.roundRect(x,y,w,h,5,fill=1)
            c.setFillColor(colors.HexColor("#16231e")); c.setFont("Times-Roman",9)
            lines=label.split("\n"); start=y+h/2+(len(lines)-1)*5
            for i,line in enumerate(lines): c.drawCentredString(x+w/2,start-i*11,line)
        c.setStrokeColor(colors.HexColor("#526b60")); c.setFillColor(colors.HexColor("#526b60")); c.setLineWidth(1)
        for x1,y1,x2,y2 in self.arrows:
            c.line(x1,y1,x2,y2); ang=math.atan2(y2-y1,x2-x1); s=5
            p=c.beginPath(); p.moveTo(x2,y2); p.lineTo(x2-s*math.cos(ang-.45),y2-s*math.sin(ang-.45)); p.lineTo(x2-s*math.cos(ang+.45),y2-s*math.sin(ang+.45)); p.close()
            c.drawPath(p,fill=1,stroke=0)

class ConfusionMatrix(Flowable):
    def __init__(self, matrix, labels, width=390, height=235):
        super().__init__(); self.matrix=matrix; self.labels=labels; self.width=width; self.height=height
    def draw(self):
        c=self.canv; left=95; bottom=38; cell=72
        c.setFont("Times-Bold",11); c.drawCentredString(self.width/2,self.height-14,"Adaptive Swin-Tiny Confusion Matrix")
        for i,row in enumerate(self.matrix):
            for j,v in enumerate(row):
                intensity=v/260; c.setFillColor(colors.Color(.90-.72*intensity,.95-.65*intensity,1-.35*intensity))
                c.setStrokeColor(colors.white); c.rect(left+j*cell,bottom+(2-i)*cell,cell,cell,fill=1)
                c.setFillColor(colors.white if v>140 else colors.HexColor("#24313d")); c.setFont("Times-Bold",11)
                c.drawCentredString(left+j*cell+cell/2,bottom+(2-i)*cell+cell/2-4,str(v))
        c.setFillColor(colors.HexColor("#222")); c.setFont("Times-Roman",8)
        for i,name in enumerate(self.labels):
            c.drawRightString(left-5,bottom+(2-i)*cell+cell/2-3,name)
            c.drawCentredString(left+i*cell+cell/2,bottom-13,name)
        c.setFont("Times-Italic",8); c.drawCentredString(left+cell*1.5,bottom-26,"Predicted class")
        c.saveState(); c.translate(16,bottom+cell*1.5); c.rotate(90); c.drawCentredString(0,0,"Actual class"); c.restoreState()

def add_cell_table(data, widths, fontsize=8):
    t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6ece7")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#17251e")),
        ("FONTNAME",(0,0),(-1,0),"Times-Bold"),
        ("FONTNAME",(0,1),(-1,-1),"Times-Roman"),
        ("FONTSIZE",(0,0),(-1,-1),fontsize),
        ("LEADING",(0,0),(-1,-1),fontsize+2),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#819187")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8faf8")]),
    ])); return t

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="Body",parent=styles["BodyText"],fontName="Times-Roman",fontSize=10.5,leading=15.2,alignment=TA_JUSTIFY,spaceAfter=8,firstLineIndent=15))
styles.add(ParagraphStyle(name="BodyNoIndent",parent=styles["BodyText"],fontName="Times-Roman",fontSize=10.5,leading=15.2,alignment=TA_JUSTIFY,spaceAfter=7))
styles.add(ParagraphStyle(name="Chapter",fontName="Times-Bold",fontSize=15,leading=20,alignment=TA_CENTER,spaceBefore=8,spaceAfter=10,textColor=colors.HexColor("#111")))
styles.add(ParagraphStyle(name="Section",fontName="Times-Bold",fontSize=12,leading=15,spaceBefore=10,spaceAfter=6,textColor=colors.HexColor("#111")))
styles.add(ParagraphStyle(name="Subsection",fontName="Times-Bold",fontSize=10.5,leading=14,spaceBefore=7,spaceAfter=4))
styles.add(ParagraphStyle(name="Caption",fontName="Times-Italic",fontSize=9,leading=12,alignment=TA_CENTER,spaceBefore=4,spaceAfter=8))
styles.add(ParagraphStyle(name="Small",fontName="Times-Roman",fontSize=8.6,leading=11.5,alignment=TA_JUSTIFY,spaceAfter=5))
styles.add(ParagraphStyle(name="CoverTitle",fontName="Times-Bold",fontSize=20,leading=27,alignment=TA_CENTER))
styles.add(ParagraphStyle(name="CoverText",fontName="Times-Roman",fontSize=12,leading=18,alignment=TA_CENTER))
styles.add(ParagraphStyle(name="CoverBold",fontName="Times-Bold",fontSize=12,leading=18,alignment=TA_CENTER))
styles.add(ParagraphStyle(name="FrontHead",fontName="Times-Bold",fontSize=14,leading=18,alignment=TA_CENTER,spaceAfter=18))
styles.add(ParagraphStyle(name="TOCHeading",fontName="Times-Bold",fontSize=12,leading=15,leftIndent=0,firstLineIndent=0,spaceBefore=4))
styles.add(ParagraphStyle(name="TOCSub",fontName="Times-Roman",fontSize=9.5,leading=12,leftIndent=18,firstLineIndent=0))

story=[]
def P(text,style="Body"): story.append(Paragraph(text,styles[style]))
def H(text,level=0): story.append(Heading(text,styles["Chapter" if level==0 else "Section" if level==1 else "Subsection"],level))
def chapter(num,title):
    story.append(PageBreak()); H(f"CHAPTER {num}<br/>{title}",0)
def section(title): H(title,1)
def subsection(title): H(title,2)
def bullet(text): story.append(Paragraph("&#8226;&nbsp; "+text,styles["BodyNoIndent"]))
def caption(text): P(text,"Caption")

# Cover page follows the layout and institutional identity shown in the supplied NIE report.
story += [Spacer(1,15*mm), Paragraph("PROJECT REPORT",styles["FrontHead"])]
story += [Paragraph("Multimodal Disaster Damage Assessment<br/>Using Satellite and Street-Level Images",styles["CoverTitle"]),Spacer(1,8*mm)]
story += [Paragraph("A project report submitted in partial fulfillment of academic requirements for the award of the degree of",styles["CoverText"]),Spacer(1,5*mm),Paragraph("MASTER OF COMPUTER APPLICATIONS",styles["CoverBold"]),Spacer(1,7*mm)]
story += [Paragraph("Submitted by",styles["CoverText"]),Paragraph("DARSHAN N",styles["CoverBold"]),Paragraph("4NI25MC012",styles["CoverBold"]),Spacer(1,5*mm)]
story += [Paragraph("Under the guidance of",styles["CoverText"]),Paragraph("Pavan G",styles["CoverBold"]),Spacer(1,5*mm)]
if NIE_LOGO.exists():
    story += [Image(str(NIE_LOGO), width=24*mm, height=31*mm), Spacer(1,4*mm)]
story += [Paragraph("Department of Master of Computer Applications<br/>The National Institute of Engineering<br/><font size='9'>(An Autonomous Institute under Visvesvaraya Technological University, Belagavi)</font><br/><font size='9'>NIE North Campus No.50 (Part), Koorgalli Village, Hootagalli Industrial Area,<br/>Mysuru - 570018</font><br/><br/>2026-2027",styles["CoverBold"]),PageBreak()]

# Certificate page styled after the supplied NIE certificate: crest at upper left,
# institutional heading, centered department, certificate text, then three officials.
if NIE_LOGO.exists():
    cert_logo = Image(str(NIE_LOGO), width=18*mm, height=21*mm)
    cert_heading = Paragraph("<b>The National Institute of Engineering</b><br/><font size='8.5'>(An Autonomous Institute under Visvesvaraya Technological University, Belagavi)</font><br/><font size='8.5'>NIE North Campus No.50 (Part), Koorgalli Village, Hootagalli Industrial Area, Mysuru - 570018</font>", styles["CoverText"])
    cert_header = Table([[cert_logo, cert_heading]], colWidths=[27*mm,143*mm], rowHeights=[24*mm])
    cert_header.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(0,0),(0,0),"LEFT"),("ALIGN",(1,0),(1,0),"CENTER"),("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(-1,-1),0)]))
    story.append(cert_header)
else:
    P("The National Institute of Engineering<br/><font size='9'>(An Autonomous Institute under Visvesvaraya Technological University, Belagavi)</font>","CoverBold")
story.append(Spacer(1,5*mm)); P("Department of Master of Computer Applications","CoverBold"); story.append(Spacer(1,5*mm)); P("<u>CERTIFICATE</u>","FrontHead")
P("Certified that the project work entitled <b>Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images</b> is carried out by <b>DARSHAN N (USN: 4NI25MC012)</b> under the guidance of <b>Pavan G</b>, in partial fulfillment of the requirements for the award of <b>Master of Computer Applications</b> during the academic year <b>2026-2027</b>. The project report is submitted for evaluation in accordance with the academic requirements of The National Institute of Engineering.")
officials = Table([[Paragraph("<b>Pavan G</b><br/>Project Guide<br/>Department of MCA",styles["CoverText"]),Paragraph("<b>Dr. Ananth G S</b><br/>Head of the Department<br/>Department of MCA, NIE",styles["CoverText"]),Paragraph("<b>Dr. Nagendra Parashar</b><br/>Principal<br/>NIE, Mysuru",styles["CoverText"])]],colWidths=[56*mm,56*mm,56*mm])
officials.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("ALIGN",(0,0),(-1,-1),"CENTER"),("LEFTPADDING",(0,0),(-1,-1),2),("RIGHTPADDING",(0,0),(-1,-1),2)]))
story += [Spacer(1,22*mm),officials,Spacer(1,20*mm)]; P("External Viva:<br/>Sl. No. &nbsp;&nbsp;&nbsp; Name of the examiners &nbsp;&nbsp;&nbsp; Signature with date<br/><br/>1. __________________________________________________________<br/><br/>2. __________________________________________________________","BodyNoIndent"); story.append(PageBreak())

# Acknowledgement and declaration
P("ACKNOWLEDGEMENT","FrontHead")
P("I express my sincere gratitude to The National Institute of Engineering for providing the opportunity and facilities to complete this project. I thank Principal Dr. Nagendra Parashar and Head of the Department Dr. Ananth G S for their support and encouragement.")
P("I am especially grateful to my project guide, Pavan G, for guidance, feedback, and continued support throughout the project. I also thank the creators and maintainers of the CVIAN dataset and the developers of the open-source machine-learning and geospatial tools used in this work.")
P("Finally, I thank my family, classmates, and everyone who contributed directly or indirectly to the completion of this work.")
story.append(Spacer(1,20*mm)); P("DARSHAN N<br/>4NI25MC012","CoverBold"); story.append(PageBreak())
P("DECLARATION","FrontHead")
P("I, <b>DARSHAN N</b>, bearing USN <b>4NI25MC012</b>, declare that the project work entitled <b>Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images</b> is carried out by me under the guidance of <b>Pavan G</b>. This work is submitted to The National Institute of Engineering in partial fulfillment of the requirements for the award of <b>Master of Computer Applications</b> during the academic year <b>2026-2027</b>. The contents of this report have not been submitted elsewhere for an academic award.")
story.append(Spacer(1,30*mm)); P("Place: Mysuru","BodyNoIndent"); P("Date: __________________","BodyNoIndent"); story.append(Spacer(1,12*mm)); P("Signature of the student<br/>DARSHAN N<br/>4NI25MC012","CoverBold"); story.append(PageBreak())

# Abstract, table of contents, and lists
P("ABSTRACT","FrontHead")
P("Rapid disaster response depends on timely information about where damage has occurred and how severe it may be. This project develops and evaluates a paired-image deep-learning workflow for classifying disaster damage from street-level panoramas and satellite images. The experiments use the CVIAN dataset, which contains 4,121 matched street/satellite image pairs labelled as Minor, Moderate, or Severe Damage. Images are enhanced with Contrast Limited Adaptive Histogram Equalization (CLAHE), resized to 224 x 224, and normalized using ImageNet statistics. The training and test sets are separated by sequence to reduce spatial leakage; 3,283 pairs are used for fitting and 838 pairs for final testing, with no sequence overlap reported.")
P("Several pretrained backbones are compared. The selected multimodal model uses separate Swin-Tiny feature encoders and an adaptive reliability fusion module that assigns sample-specific weights to street and satellite evidence. On the held-out test split, Adaptive Swin-Tiny GeoFusion achieves 73.75% accuracy, 74.06% macro precision, 73.45% macro recall, and 73.70% Macro-F1. A street-only Swin-Tiny baseline reaches 76.13% accuracy, so the adaptive model is presented as the strongest evaluated multimodal system rather than the highest-accuracy system of any input type. The project also produces prediction maps and exploratory spatial analyses, including DBSCAN clusters, kernel-density surfaces, and Getis-Ord Gi* categories. These spatial outputs describe model predictions and are not independent ground-truth damage surveys.")
P("A local demonstration application supports paired image upload, automatic CLAHE enhancement, account sign-in, prediction display, reliability weights, and history-based mapping. The report documents the data, methods, software design, experiments, results, limitations, and future work. Model probabilities are reported as softmax scores and are not calibrated confidence estimates.","BodyNoIndent")
P("Keywords: multimodal learning, disaster damage assessment, satellite imagery, street-level imagery, Swin Transformer, CLAHE, spatial analysis.","Small")
P("TABLE OF CONTENTS","FrontHead")
toc=TableOfContents(); toc.levelStyles=[styles["TOCHeading"],styles["TOCSub"],ParagraphStyle("TOC3",fontName="Times-Roman",fontSize=8.5,leading=10,leftIndent=32)]
story.append(toc)
story.append(PageBreak()); P("LIST OF FIGURES","FrontHead")
figs=["Figure 3.1  System context diagram","Figure 4.1  End-to-end methodology","Figure 6.1  GeoFusion model architecture","Figure 6.2  Data-flow diagram","Figure 6.3  Adaptive fusion sequence","Figure 7.1  Example paired CVIAN images","Figure 9.1  Adaptive Swin-Tiny confusion matrix","Figure 10.1  Example paired-image prediction","Figure 10.2  Adaptive Swin-Tiny test confusion matrix"]
story.append(add_cell_table([["Figure","Title"]]+[[x.split("  ")[0],x.split("  ",1)[1]] for x in figs],[28*mm,142*mm],9)); story.append(PageBreak())
P("LIST OF TABLES","FrontHead")
tabs=["Table 2.1  Summary of compared approaches","Table 3.1  Functional requirements","Table 3.2  Hardware and software requirements","Table 4.1  Sequence-disjoint fit/test split","Table 5.1  Feasibility study","Table 7.1  Dataset class distribution","Table 7.2  Application modules","Table 8.1  Functional test scenarios","Table 8.2  Model and data checks","Table 9.1  Representative model comparison","Table 9.2  Adaptive Swin-Tiny per-class results","Table 9.3  Spatial analysis summary","Table 10.1  Example prediction output and reliability weights","Table A.1  Complete backbone comparison"]
story.append(add_cell_table([["Table","Title"]]+[[x.split("  ")[0],x.split("  ",1)[1]] for x in tabs],[28*mm,142*mm],9))

# Chapter 1
chapter("1","INTRODUCTION")
section("1.1 Background")
P("Disaster damage assessment is a time-sensitive task. Field inspections provide detailed observations but may be slow or difficult when roads, utilities, or access to affected areas are disrupted. Remote sensing provides broad-area coverage, while street-level imagery captures local visual context. The project investigates whether the two views can be combined to classify damage severity for matched locations.")
P("The CVIAN collection was created for cross-view geolocalization and disaster mapping after Hurricane Ian. It contains street-view and very-high-resolution satellite pairs from Florida and three damage labels. The project treats each paired location as a three-class classification example: Minor, Moderate, or Severe Damage [1].")
section("1.2 Problem Statement")
P("A single image perspective may miss damage cues that are visible in another view. Satellite imagery can show roof and parcel patterns, while street-level panoramas expose road-side structures and ground context. The problem addressed is to build a reproducible model that uses both paired inputs, evaluates damage classes on a sequence-disjoint test set, and presents its predictions with their spatial context.")
section("1.3 Objectives")
for x in ["Prepare matched street and satellite records with consistent labels and geographic metadata.","Apply the same CLAHE and image normalization pipeline to both modalities.","Train and compare multiple pretrained image backbones under a shared split and class-label scheme.","Implement an adaptive fusion model and measure performance using accuracy and macro-averaged metrics.","Generate georeferenced prediction outputs and exploratory spatial summaries.","Provide a local demonstration application for paired upload and prediction viewing."]: bullet(x)
section("1.4 Scope")
P("The scope is limited to the three CVIAN damage labels and the available paired imagery. The model performs image-level classification; it does not delineate damaged pixels, identify individual damaged buildings, estimate monetary loss, or replace field verification. Spatial analysis is applied to model predictions from the held-out set and is intended for exploration.")
section("1.5 Report Organization")
P("Chapter 2 reviews related methods and project technologies. Chapter 3 specifies requirements. Chapter 4 analyses feasibility and constraints. Chapter 5 presents system and model design. Chapter 6 describes implementation. Chapter 7 reports experiments, metrics, and testing scenarios. Chapter 8 concludes and lists future enhancements.")

# Chapter 2
chapter("2","LITERATURE SURVEY")
section("2.1 Cross-View Disaster Assessment")
P("Cross-view disaster assessment studies how observations from different sensors or perspectives can complement one another. CVIAN was introduced as a paired street-view and very-high-resolution satellite dataset for geolocalization and damage perception in the Hurricane Ian case study [1]. Its paired structure supports controlled comparison of street-only, satellite-only, and fused models. The present project uses the provided class labels and imagery for three-class classification; it does not claim to reproduce the original paper's complete framework.")
section("2.2 Convolutional and Transformer Backbones")
P("Residual networks, grouped convolutions, densely connected networks, and efficient convolutional architectures are used as pretrained feature extractors. The experiments also include Swin-Tiny, a hierarchical vision transformer that computes attention within local windows and shifts windows between layers to connect neighboring regions [2]. This hierarchical representation is suitable for image classification while retaining multi-scale spatial structure.")
P("The project compares ResNet-101, ResNeXt-50 32x4d, EfficientNet-B2, DenseNet-121, Swin-Tiny, and RemoteCLIP RN50. The models were trained in separate notebooks with a common project dataset/split convention. These results are experimental comparisons from this workflow; they are not an exhaustive benchmark of each architecture.")
section("2.3 Image Enhancement")
P("CLAHE performs local histogram equalization while limiting contrast amplification. In the project pipeline, RGB inputs are converted to LAB, CLAHE is applied to the L channel with clip limit 2.0 and an 8 x 8 tile grid, and the image is converted back to RGB. The enhanced image is resized to 224 x 224 and normalized with ImageNet channel statistics. This operation is used consistently for both modalities and for local demo inference.")
section("2.4 Multimodal Fusion")
P("Early fusion combines inputs before the feature extractor; late fusion combines independent predictions; feature-level fusion combines encoded representations. GeoFusion follows feature-level fusion: each image encoder produces a spatial feature map, cross-modal attention permits interaction between street and satellite features, and an adaptive reliability module computes sample-dependent modality weights. The weights sum to one and indicate the model's learned allocation between the two feature streams for a given input.")
section("2.5 Spatial Analysis")
P("Spatial clustering and hotspot statistics provide descriptive views of model outputs. DBSCAN groups nearby points according to density [3]. Kernel-density estimation produces a smoothed surface from point locations. The Getis-Ord Gi* statistic identifies local concentrations or coldspots relative to a spatial-weights structure [4]. These analyses depend on coordinate accuracy, neighborhood definition, and statistical assumptions; they do not establish that a predicted cluster is a verified disaster impact zone.")
section("2.6 Comparative Summary")
story.append(add_cell_table([["Approach","Use in this project","Reported role"],["CNN backbones","ResNet-101, ResNeXt-50, EfficientNet-B2, DenseNet-121","Image feature baselines and fusion encoders"],["Swin-Tiny","Hierarchical window transformer","Best evaluated multimodal adaptive model"],["RemoteCLIP RN50","Remote-sensing-oriented contrastive checkpoint","Additional representation comparison"],["Spatial statistics","DBSCAN, KDE, Getis-Ord Gi*","Exploratory summaries of predictions"]],[36*mm,73*mm,61*mm],8.3))

# Chapter 3
chapter("3","SYSTEM REQUIREMENTS SPECIFICATION")
section("3.1 System Overview")
P("The system accepts a matched street-level image and satellite image. Both images are validated, enhanced with CLAHE, resized, normalized, passed through separate trained Swin-Tiny encoders, and fused by an adaptive reliability layer. The output contains three class scores, a predicted label, and street/satellite reliability weights. When coordinates are provided through the local app or joined from the dataset, the prediction can be displayed in a spatial view.")
story.append(BoxDiagram("Figure 3.1 System context diagram",[(15,75,105,54,"Street-level\nimage"),(180,75,120,54,"GeoFusion\nprediction service"),(350,75,105,54,"Satellite\nimage"),(180,5,120,42,"User result and\nspatial view")],[(120,102,180,102),(350,102,300,102),(240,75,240,47)],width=470,height=155)); caption("Figure 3.1  Context of paired-image classification and result presentation.")
section("3.2 Functional Requirements")
reqs=[["ID","Requirement"],["FR-01","The system shall allow a user to register, sign in, and sign out."],["FR-02","The system shall validate image type, size, and readability before inference."],["FR-03","The system shall accept one street-level and one satellite image for a paired prediction."],["FR-04","The system shall apply CLAHE and model-specific image preprocessing automatically."],["FR-05","The system shall display predicted class, class scores, and learned modality weights."],["FR-06","The system shall retain the signed-in user's prediction history locally."],["FR-07","The system shall show a spatial plot when valid coordinates are available."],["FR-08","The system shall provide aggregate experiment metrics and the held-out confusion matrix."]]
story.append(add_cell_table(reqs,[22*mm,148*mm],8.5))
section("3.3 Non-Functional Requirements")
for x in ["Usability: show clear upload, processing, and result states.","Reliability: reject unreadable or unsupported files with an understandable message.","Privacy: keep the classroom demo local and separate uploaded records by account.","Maintainability: keep model loading, preprocessing, account routes, and presentation layers separated.","Reproducibility: record split counts, model identity, preprocessing, and evaluation metrics.","Performance: use CUDA when available and fall back to CPU for local demonstration."]: bullet(x)
section("3.4 Hardware and Software")
story.append(add_cell_table([["Item","Experiment / demo configuration"],["Training runtime","Google Colab; Tesla T4 GPU reported for model experiments"],["Deep-learning framework","PyTorch and Torchvision"],["Image input","RGB, 224 x 224 pixels; ImageNet normalization"],["Image enhancement","OpenCV CLAHE on LAB lightness channel"],["Geospatial processing","GeoPandas, PyProj, scikit-learn, PySAL / libpysal"],["Local application","Python, Flask, SQLite, HTML/CSS/JavaScript"],["Operating mode","Local desktop demonstration; optional CUDA inference"]],[40*mm,130*mm],8.5))
section("3.5 User Roles")
P("The primary user is a student or demonstrator who signs into the local application, uploads paired images, reviews a prediction, and inspects saved results. A project administrator can maintain the local environment and place the matching trained checkpoint files in the configured checkpoint directory. The application is a research demonstration, not a public emergency-management service.")

# Chapter 4
chapter("4","METHODOLOGY")
section("4.1 Research Workflow")
P("The work follows a controlled image-classification workflow: inspect the CVIAN dataset, match street and satellite observations by image identifier, attach class and location information, split by sequence, preprocess both image views, train individual backbones and fusion variants, evaluate on the held-out sequences, and generate spatial summaries from test-set predictions. The same held-out image IDs and class ordering are used for meaningful cross-model comparisons wherever the corresponding notebook outputs are available.")
story.append(BoxDiagram("Figure 4.1 End-to-end methodology",[(5,108,80,42,"CVIAN data"),(103,108,90,42,"Pair IDs and\nsequence split"),(210,108,85,42,"CLAHE and\nnormalization"),(312,108,78,42,"Backbone and\nfusion training"),(407,108,60,42,"Test metrics"),(210,35,85,42,"Spatial\nanalysis"),(312,35,78,42,"Report and\ndemonstration")],[(85,129,103,129),(193,129,210,129),(295,129,312,129),(390,129,407,129),(437,108,250,77),(295,56,312,56)],width=475,height=175)); caption("Figure 4.1  Methodology from paired-data preparation through held-out evaluation and spatial presentation.")
section("4.2 Dataset Collection and Pair Preparation")
P("The archive provides three relevant components: street-view imagery under 00_SVI, satellite imagery under 01_Satellite, and location and sequence metadata under 02_Position. For each damage folder, the numeric image filename is used as the matching key. The pipeline verifies that a street image and satellite image share an image ID and that a class label and geographic record can be associated with the pair. The audit reported 4,121 matched pairs, 4,121 geometry-linked records, no duplicate street or satellite IDs, and zero conflicting labels for the same image ID.")
section("4.3 Sequence-Based Dataset Split")
P("Nearby observations can share scene appearance and location context. To reduce the chance that related observations appear in both fitting and testing, records are grouped by sequence identifier before splitting. The reported split contains 155 fit sequences and 39 test sequences, with no sequence overlap. The resulting fit set has 3,283 pairs and the test set has 838 pairs. The same observed split counts were used by the independent model notebooks.")
story.append(add_cell_table([["Class","Fit samples","Test samples","Total"],["Minor Damage","1,169","238","1,407"],["Moderate Damage","1,242","296","1,538"],["Severe Damage","872","304","1,176"],["Total","3,283","838","4,121"]],[58*mm,39*mm,39*mm,34*mm],8.7)); caption("Table 4.1  Sequence-disjoint fit and test class counts.")
section("4.4 Image Preprocessing")
P("Each image is decoded as RGB. CLAHE is applied to the LAB lightness channel using a clip limit of 2.0 and an 8 by 8 tile grid; the image is then converted to RGB, resized to 224 by 224 pixels, transformed to a tensor, and normalized using ImageNet channel means and standard deviations. The street panorama is resized directly to the same square model input as the satellite image. This makes the tensors compatible with the pretrained image encoders while retaining the original street panorama view in the displayed examples.")
section("4.5 Model Training Procedure")
P("The image-only baselines are trained separately for the street and satellite modalities. The reported recipe uses ImageNet-pretrained weights, a three-class output head, ten epochs, batch size 16 for the baseline loaders, and learning rate 0.0001. Fusion-stage datasets use the paired batch loader (batch size 8 in the reported runs); separately trained image encoders supply the feature representations, and trainable fusion/classification layers are optimized for ten epochs. Adaptive and three-branch model variants are evaluated as distinct methods. Checkpoints and training histories are saved per backbone to avoid overwriting model families.")
section("4.6 Evaluation and Spatial-Analysis Procedure")
P("The test predictions are assessed using accuracy and macro-averaged precision, recall, and F1. Confusion matrices are shown with actual labels in rows and predicted labels in columns. Reliability weights are summarized across test records and may be inspected per sample. For spatial analysis, geographic coordinates are projected from EPSG:4326 to UTM zone 17N (EPSG:32617) before distance-based clustering. DBSCAN and KDE summarize the predicted severe locations; Getis-Ord Gi* provides local hot/cold classifications, followed by false-discovery-rate correction. These procedures analyze outputs from the classifier and do not substitute for verified post-disaster ground observations.")

# Chapter 5
chapter("5","SYSTEM ANALYSIS")
section("5.1 Existing Approach")
P("A single-view classifier evaluates one image perspective at a time. Separate models are useful baselines, but they cannot use cues available only in the other modality. Manual spatial review may also be needed to connect separate image predictions to their geographic context.")
section("5.2 Proposed Approach")
P("The proposed workflow aligns image pairs by image identifier, retains class labels and geographic metadata, applies a common preprocessing pipeline, and uses two separately trained feature encoders. The adaptive fusion head estimates reliability weights per sample and produces a unified class prediction. The same test split is used for model comparison. Spatial analyses are then generated from model predictions joined to coordinates.")
section("5.3 Feasibility Study")
story.append(add_cell_table([["Dimension","Assessment"],["Technical","Feasible using PyTorch/Torchvision, OpenCV, and the available Colab GPU; local inference requires matching checkpoints and sufficient memory."],["Economic","Uses open-source software and an existing dataset; cloud accelerator availability can vary by account and time."],["Operational","A local browser app can demonstrate paired uploads and results; the workflow still depends on correct matching of the image pair."],["Legal / ethical","Dataset use and redistribution should follow the dataset's license and attribution requirements. Model outputs should not be presented as verified field assessments."],["Schedule","Backbone comparisons were run in separate notebooks, then the selected Swin-Tiny model was connected to spatial analysis and the local interface."]],[32*mm,138*mm],8.2))
section("5.4 Data Limitations")
P("The dataset is a single regional case study and has three categorical severity labels. Class frequencies are not equal. The 838-example test set is geographically structured and is not a random collection of independent neighborhoods. Model performance may change under other storms, regions, sensors, seasons, or image qualities. The project results should therefore be interpreted as held-out performance on this dataset split.")

# Chapter 6
chapter("6","SYSTEM DESIGN")
section("6.1 Overall Architecture")
P("The design separates data preparation, image processing, feature extraction, fusion, classification, spatial analysis, and user presentation. The training notebooks create model checkpoints and test outputs. The local application loads the selected adaptive model and performs inference for uploaded image pairs.")
story.append(BoxDiagram("Figure 6.1 GeoFusion model architecture",[(10,112,100,50,"Street image\nCLAHE + resize"),(10,42,100,50,"Satellite image\nCLAHE + resize"),(145,112,105,50,"Swin-Tiny\nstreet encoder"),(145,42,105,50,"Swin-Tiny\nsatellite encoder"),(285,77,95,55,"Adaptive\nreliability fusion"),(405,77,58,55,"3-class\noutput")],[(110,137,145,137),(110,67,145,67),(250,137,285,104),(250,67,285,104),(380,104,405,104)],width=475,height=180)); caption("Figure 6.1  Paired encoders and adaptive feature fusion.")
section("6.2 Data-Flow Design")
story.append(BoxDiagram("Figure 6.2 Level-1 data-flow diagram",[(5,108,88,42,"Input files"),(122,108,108,42,"Validate and\npreprocess"),(265,108,90,42,"Model\ninference"),(390,108,80,42,"Prediction"),(122,35,108,42,"Account and\nhistory store"),(265,35,90,42,"Spatial\nprocessing")],[(93,129,122,129),(230,129,265,129),(355,129,390,129),(185,108,176,77),(230,56,265,56),(310,98,310,77)],width=475,height=175)); caption("Figure 6.2  Main data flow from image upload to prediction and spatial output.")
section("6.3 Adaptive Fusion Design")
P("For each input pair, the encoders produce feature tensors with reported shape [batch, 768, 7, 7]. The adaptive module forms cross-modal representations and estimates two reliability weights. A softmax operation over the modality dimension ensures the weights sum to one. The fusion head maps the combined representation to three logits corresponding to Minor, Moderate, and Severe Damage. The logged average test weights for the selected model were approximately 0.601 for street-level evidence and 0.399 for satellite evidence; individual weights vary by sample.")
section("6.4 Database Design")
P("The local SQLite database stores account records, hashed passwords, prediction metadata, and references to uploaded media. Password values are not stored in plain text. Each history record belongs to an account. Uploaded media is served through authenticated routes. The data model can be summarized as User (one) to Prediction (many), with each prediction linked to street and satellite image files and its output fields.")
section("6.5 Sequence of Prediction")
story.append(BoxDiagram("Figure 6.3 Prediction sequence",[(5,112,90,40,"User"),(125,112,100,40,"Web interface"),(265,112,100,40,"Flask service"),(400,112,70,40,"Model")],[(95,132,125,132),(225,122,265,122),(365,122,400,122),(400,113,365,113),(265,113,225,113),(125,113,95,113)],width=475,height=175)); caption("Figure 6.3  User uploads a pair; the service validates, enhances, predicts, stores, and returns results.")
section("6.6 Spatial Data Model")
P("Each prediction may be joined to its image identifier and coordinate record. Latitude and longitude are retained in EPSG:4326 for web maps and transformed to EPSG:32617 for distance-based clustering. The spatial export contains actual class, predicted class, score columns, coordinates, and, where computed, cluster or hotspot labels. Predicted severity and statistical significance are represented as separate attributes.")

# Chapter 7
chapter("7","SYSTEM IMPLEMENTATION")
section("7.1 Dataset and Pair Construction")
P("The CVIAN folder contains 00_SVI, 01_Satellite, and 02_Position. Matching image identifiers pair the street and satellite views. The resulting master table contains 4,121 records with 4,121 paired image rows and corresponding GeoJSON records. Class labels are derived from the three class folders.")
story.append(add_cell_table([["Damage class","Paired locations","Share"],["Minor Damage","1,407","34.14%"],["Moderate Damage","1,538","37.32%"],["Severe Damage","1,176","28.54%"],["Total","4,121","100.00%"]],[64*mm,55*mm,51*mm],9)); caption("Table 7.1  Dataset class distribution for paired image records.")
P("A sequence-grouped split places 155 sequences in the fit set and 39 in the test set, with no sequence overlap. The fit set contains 3,283 pairs and the test set contains 838. Test class counts are 238 Minor, 296 Moderate, and 304 Severe. The split is kept consistent across backbone comparisons where available.")
section("7.2 CLAHE Image Processing")
P("Each image is opened as RGB, converted to LAB, and CLAHE is applied to the lightness channel. The operation uses clipLimit 2.0 and tileGridSize (8, 8). The enhanced image is converted back to RGB, resized to 224 x 224, converted to a tensor, and normalized using ImageNet mean and standard deviation. The same procedure is performed during local inference so uploaded images follow the model's training input path.")
section("7.3 Training and Checkpoint Management")
P("The notebooks use pretrained model weights, replace the classification head with three outputs, and train for ten epochs using a learning rate of 0.0001 in the reported original recipe. Street and satellite baselines are trained separately. Fusion experiments initialize from the trained encoders; encoders are frozen for the fusion stages described in the experiment logs. Model checkpoints and CSV histories are saved to separate Google Drive folders for each backbone.")
section("7.4 Selected Model Runtime")
P("The local application rebuilds the Swin-Tiny feature extractors and the adaptive reliability fusion layers, then loads the three matching checkpoint files: street_swin_tiny_clahe.pth, satellite_swin_tiny_clahe.pth, and swin_tiny_adaptive_reliability.pth. If the files do not match the model architecture, inference should fail with an explicit checkpoint error rather than silently substituting a different model.")
section("7.5 Application Modules")
story.append(add_cell_table([["Module","Implementation role"],["Account and access","Registration, login/logout, form validation, and per-user session handling."],["Image upload","Paired street and satellite image selection, file checks, and upload feedback."],["Enhancement","Automatic CLAHE on LAB lightness, resize, and model normalization."],["Prediction","Load the adaptive Swin-Tiny checkpoint, return three class scores and learned modality weights."],["History","Store and display a user's previous predictions in the local demonstration."],["Spatial results","Show mapped results when coordinates are available and provide class filters and map layers."]],[39*mm,131*mm],8.3)); caption("Table 7.2  Implemented application modules and their responsibilities.")
for x in ["Account module: registration, sign-in, sign-out, server-side validation, and password hashing.","Upload module: paired image upload with allowed-format and file-size checks.","Preprocessing module: automatic LAB-lightness CLAHE and model normalization.","Inference module: adaptive Swin-Tiny model load, class scores, and modality reliability weights.","History module: local per-account prediction records and image access.","Spatial module: coordinates and map display when coordinates are supplied or joined from known dataset records."]: bullet(x)
section("7.6 Example Dataset Pair")
try:
    p1=ROOT/"CVIAN_demo_image_pairs"/"Street-Level"/"1000505234720283.png"
    p2=ROOT/"CVIAN_demo_image_pairs"/"Satellite"/"1000505234720283.png"
    if p1.exists() and p2.exists():
        im1=Image(str(p1),width=80*mm,height=40*mm); im2=Image(str(p2),width=55*mm,height=55*mm)
        t=Table([[im1,im2],[Paragraph("Street-level image",styles["Caption"]),Paragraph("Satellite image",styles["Caption"])]],colWidths=[90*mm,75*mm])
        t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(0,0),(-1,-1),"CENTER"),("BOX",(0,0),(-1,-1),0.4,colors.HexColor("#87958c"))])); story.append(t); caption("Figure 7.1  Example matched CVIAN image pair (image ID 1000505234720283).")
except Exception: pass

# Chapter 8
chapter("8","SYSTEM TESTING")
section("8.1 Unit-Level Checks")
P("The notebook workflow includes shape and consistency checks at the data and model boundaries. The paired loader produced street and satellite tensors with shape [8, 3, 224, 224] and labels with shape [8]. The Swin-Tiny encoders produced [2, 768, 7, 7] feature maps, the adaptive classifier returned [batch, 3] class scores, and the reliability head returned [batch, 2] values whose row sums were one. These checks verify input, output, and fusion-weight dimensions; they are not a substitute for code-coverage testing.")
section("8.2 Integration Checks")
P("The model workflow connects matched file paths, class labels, image transformations, pretrained encoders, fusion weights, metric calculation, and prediction export. In the local application, the account, upload, enhancement, inference, history, and map-display components are intended to operate as one workflow. The project interaction reviewed in the browser demonstrated the upload interface and map presentation, while the experiment notebooks provide the recorded model-level evaluation results.")
section("8.3 Evaluation Protocol")
P("The 838-pair test set is held out from model fitting. Predictions are compared with the supplied class labels using accuracy, macro precision, macro recall, and Macro-F1. Macro averages give equal weight to the three damage classes. Confusion matrix rows correspond to actual class and columns to predicted class. Scores in this report are transcribed from the experiment outputs supplied by the project author.")
section("8.4 Functional Test Scenarios")
P("The following acceptance scenarios define the expected behavior of the demonstration application. They describe the planned verification coverage; no automated test-suite results are claimed here.","BodyNoIndent")
story.append(add_cell_table([["Test","Input / action","Expected behavior"],["T1","Open homepage while signed out","Show project overview and sign-in/register controls"],["T2","Submit invalid registration fields","Reject invalid data and display validation feedback"],["T3","Upload an unsupported or unreadable file","Reject upload before model inference"],["T4","Upload valid street and satellite images","Enhance both inputs, run paired inference, and show class scores/weights"],["T5","Review a saved prediction while signed in","Display the current user's history record"],["T6","Provide valid coordinates","Show the prediction in a spatial view"],["T7","Sign out and revisit a protected route","Require authentication again"]],[14*mm,66*mm,90*mm],8.0)); caption("Table 8.1  Functional acceptance scenarios for the local demonstration.")
section("8.5 Model Evaluation Tests")
story.append(add_cell_table([["Check","Expected / observed result"],["Test-set size","838 paired examples; support is 238 Minor, 296 Moderate, and 304 Severe."],["Class-output shape","Three logits per sample, corresponding to the three damage labels."],["Reliability output","Two modality weights per sample; values sum to one."],["Prediction export","One prediction row per test image ID; reported selected-model export contains 838 records."],["Spatial projection","EPSG:4326 coordinates projected to EPSG:32617 before distance-based analysis."]],[44*mm,126*mm],8.3)); caption("Table 8.2  Model and data integration checks recorded in the experiment workflow.")

# Chapter 9
chapter("9","RESULT ANALYSIS")
section("9.1 Backbone Comparison")
P("The all-backbone comparison contains image-only, cross-modal, adaptive, and three-branch runs for six model families. The Adaptive Swin-Tiny GeoFusion run is the strongest multimodal result by Macro-F1 (0.7370); Street Swin-Tiny is the strongest reported row overall by accuracy (0.7613) and Macro-F1 (0.7588), but uses only street imagery. Results compare complete experimental pipelines, so they should not be interpreted as an architecture-only controlled study.")
rows=[["Model","Accuracy","Macro-F1"],["Street Swin-Tiny + CLAHE","76.13%","75.88%"],["Adaptive Swin-Tiny GeoFusion","73.75%","73.70%"],["Three-Branch Swin-Tiny GeoFusion","72.67%","72.87%"],["Cross-Modal Swin-Tiny GeoFusion","72.67%","72.80%"],["Adaptive DenseNet-121 GeoFusion","71.24%","70.59%"],["Adaptive EfficientNet-B2 GeoFusion","70.88%","70.65%"],["Three-Branch ResNet-101 GeoFusion","70.29%","69.62%"],["Three-Branch ResNeXt-50 32x4d","69.93%","69.38%"],["Three-Branch DenseNet-121 GeoFusion","68.50%","66.44%"],["Three-Branch RemoteCLIP RN50","63.01%","63.65%"]]
story.append(add_cell_table(rows,[95*mm,37*mm,38*mm],8.1)); caption("Table 9.1  Representative results on the reported 838-example test split.")
section("9.2 Adaptive Swin-Tiny Results")
P("Adaptive Swin-Tiny GeoFusion achieved 73.75% accuracy and 73.70% Macro-F1. Macro precision was 74.06% and macro recall was 73.45%. The learned average reliability allocation was 60.12% to street-level imagery and 39.88% to satellite imagery. The weights varied substantially across samples, so the average is descriptive rather than a fixed rule.")
story.append(ConfusionMatrix([[167,62,9],[49,205,42],[7,51,246]],["Minor","Moderate","Severe"])); caption("Figure 9.1  Adaptive Swin-Tiny confusion matrix (actual classes by predicted classes).")
story.append(add_cell_table([["Class","Precision","Recall","F1-score","Support"],["Minor Damage","0.7489","0.7017","0.7245","238"],["Moderate Damage","0.6447","0.6926","0.6678","296"],["Severe Damage","0.8283","0.8092","0.8186","304"],["Macro average","0.7406","0.7345","0.7370","838"]],[45*mm,31*mm,31*mm,31*mm,32*mm],8.4)); caption("Table 9.2  Per-class metrics for Adaptive Swin-Tiny GeoFusion.")
section("9.3 Confusion Matrix Interpretation")
P("The model correctly classified 167 of 238 Minor examples, 205 of 296 Moderate examples, and 246 of 304 Severe examples. The most frequent confusions were Minor predicted as Moderate (62 examples) and Moderate predicted as Minor (49 examples) or Severe (42 examples). Severe Damage has the highest class F1-score in this run, while Moderate Damage has the lowest. This indicates that adjacent severity levels remain difficult to separate.")
section("9.4 Spatial Analysis Results")
P("The predicted test locations were projected from EPSG:4326 to EPSG:32617 for distance analysis. DBSCAN identified seven clusters among 297 locations predicted Severe Damage, with 12 marked as noise/isolated in the reported adaptive Swin-Tiny run. The spatial workflow also generated a KDE surface, region-wise severity summaries, and Getis-Ord Gi* categories. The initial Gi* tally reported 166 Hotspot (99%), 71 Hotspot (95%), 179 Coldspot (99%), 67 Coldspot (95%), and 355 Not Significant records. A later false-discovery-rate (FDR) correction reduced the number of statistically significant locations from 528 to 429. These are distinct outputs: the category tally above is the initial threshold-based result, while 429 is the corrected significant count.")
P("These categories characterize the spatial distribution of predicted scores/labels under the chosen neighborhood setup. A predicted hotspot should not be interpreted as independently verified severe damage. Disconnected spatial weights and warnings reported in the notebook indicate that some neighborhoods were not connected under the chosen distance rule; this should be disclosed alongside any map used in a presentation.")
story.append(add_cell_table([["Spatial analysis","Reported adaptive Swin-Tiny result"],["Severe predictions","297 of 838 test examples"],["DBSCAN","7 clusters; 12 isolated/noise locations"],["KDE","200 x 200 density grid"],["Initial Getis-Ord categories","166 hotspot 99%; 71 hotspot 95%; 179 coldspot 99%; 67 coldspot 95%; 355 not significant"],["FDR correction","Significant locations reduced from 528 to 429"],["Region summaries","57 projected grid regions summarized"]],[50*mm,120*mm],8.3)); caption("Table 9.3  Summary of spatial outputs for adaptive Swin-Tiny predictions.")
section("9.5 Discussion and Limitations")
for x in ["The test set is one region and one event; external geographic generalization is not established.","The fusion model's accuracy is below the street-only Swin-Tiny baseline, even though it is the best reported multimodal run.","Softmax outputs near 100% are not calibrated probabilities and can be overconfident when wrong.","Image-level labels do not identify precise damaged objects or damage boundaries.","Spatial hot/cold categories depend on projected coordinates, neighborhood choices, and multiple-testing correction.","The local demonstration requires checkpoint files and currently binds to the local machine; it is not a production service."]: bullet(x)

# Chapter 10
chapter("10","SCREEN SHOTS AND PREDICTION EXAMPLES")
section("10.1 Paired-Image Prediction Example")
P("The figure below uses a known held-out CVIAN example to show how the paired inputs and adaptive model output are presented. For image ID 1000505234720283, the supplied test record is Minor Damage; the adaptive Swin-Tiny output predicts Minor Damage. The model's softmax score and modality weights are reported as outputs of the model, not as calibrated certainty.")
try:
    p1=ROOT/"CVIAN_demo_image_pairs"/"Street-Level"/"1000505234720283.png"
    p2=ROOT/"CVIAN_demo_image_pairs"/"Satellite"/"1000505234720283.png"
    if p1.exists() and p2.exists():
        im1=Image(str(p1),width=77*mm,height=39*mm); im2=Image(str(p2),width=48*mm,height=48*mm)
        t=Table([[im1,im2],[Paragraph("Street-level input",styles["Caption"]),Paragraph("Satellite input",styles["Caption"])]],colWidths=[88*mm,75*mm])
        t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(0,0),(-1,-1),"CENTER"),("BOX",(0,0),(-1,-1),0.4,colors.HexColor("#87958c"))])); story.append(t)
        caption("Figure 10.1  Matched street and satellite images for a held-out prediction example.")
except Exception: pass
story.append(add_cell_table([["Output field","Example output"],["Image ID","1000505234720283"],["Actual class","Minor Damage"],["Predicted class","Minor Damage"],["Top class score","Minor Damage: 99.999% (rounded from the saved prediction row)"],["Street reliability weight","0.6214"],["Satellite reliability weight","0.3786"]],[55*mm,115*mm],8.5)); caption("Table 10.1  Representative adaptive Swin-Tiny prediction and reliability output; scores are not calibrated probabilities.")
section("10.2 Result and Spatial Views")
P("The demonstration presents three kinds of outputs: a per-image class prediction with class-score bars and modality weights; an interactive map where coordinate information is available; and aggregate spatial summaries such as predicted-severity clusters, hotspot categories, and region-level counts. Base-map tiles can be unavailable when a tile provider blocks access or requires a key. The underlying prediction CSV/GeoJSON exports remain separate from the online map tiles and can be inspected independently.")
story.append(ConfusionMatrix([[167,62,9],[49,205,42],[7,51,246]],["Minor","Moderate","Severe"])); caption("Figure 10.2  Test-set summary view: adaptive Swin-Tiny confusion matrix.")

# Chapter 11
chapter("11","CONCLUSION AND FUTURE ENHANCEMENT")
section("11.1 Conclusion")
P("This project implemented a paired-image disaster damage classification workflow using CVIAN street-level and satellite imagery. The experiments compared multiple pretrained backbones and fusion strategies under a sequence-disjoint split. Adaptive Swin-Tiny GeoFusion achieved the highest reported test accuracy among the evaluated multimodal configurations at 73.75%, with a Macro-F1 of 73.70%. The street-only Swin-Tiny baseline reached 76.13% accuracy, so the multimodal contribution should be judged on its ability to use both views and learned reliability rather than on a claim that it exceeds every single-view result.")
P("The project also connected model predictions to geographic records and produced exploratory clustering, density, hotspot, and region summaries. A local application supports paired-image prediction demonstration with automatic CLAHE preprocessing, user accounts, prediction history, and map display. The outputs are useful for research presentation and triage exploration, but require field validation and calibration before operational interpretation.")
section("11.2 Future Enhancements")
for x in ["Evaluate on additional disaster events, regions, and independent external datasets.","Use repeated sequence-group splits or grouped cross-validation to estimate variability.","Calibrate class probabilities and report uncertainty, including abstention for uncertain cases.","Improve Moderate-versus-adjacent-class discrimination with class-aware analysis and validated training procedures.","Add object-level damage localization or segmentation with expert annotations.","Validate geospatial hotspots against independent ground survey records and conduct sensitivity analysis on spatial weights.","Package checkpoint versioning, model metadata, and inference audit logs in the local application.","Complete security, accessibility, and usability review before any wider deployment."]: bullet(x)

# References and appendix
story.append(PageBreak()); H("REFERENCES",0)
refs=[
"[1] H. Li, F. Deuser, W. Yina, X. Luo, P. Walther, G. Mai, W. Huang, and M. Werner, \"Cross-View Geolocalization and Disaster Mapping with Street-View and VHR Satellite Imagery: A Case Study of Hurricane Ian,\" arXiv:2408.06761, 2024. Available: https://arxiv.org/abs/2408.06761.",
"[2] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo, \"Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows,\" in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), 2021, pp. 10012-10022.",
"[3] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, \"A density-based algorithm for discovering clusters in large spatial databases with noise,\" in Proc. Second International Conference on Knowledge Discovery and Data Mining (KDD), 1996, pp. 226-231.",
"[4] A. Getis and J. K. Ord, \"The Analysis of Spatial Association by Use of Distance Statistics,\" Geographical Analysis, vol. 24, no. 3, pp. 189-206, 1992. doi:10.1111/j.1538-4632.1992.tb00261.x.",
"[5] K. Zuiderveld, \"Contrast Limited Adaptive Histogram Equalization,\" in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA: Academic Press Professional, 1994, pp. 474-485.",
"[6] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep Residual Learning for Image Recognition,\" in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778.",
"[7] S. Xie, R. Girshick, P. Dollár, Z. Tu, and K. He, \"Aggregated Residual Transformations for Deep Neural Networks,\" in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017, pp. 1492-1500.",
"[8] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, \"Densely Connected Convolutional Networks,\" in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017, pp. 4700-4708.",
"[9] M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,\" in Proc. International Conference on Machine Learning (ICML), PMLR, vol. 97, 2019, pp. 6105-6114.",
"[10] F. Liu, D. Chen, Z. Guan, X. Zhou, J. Zhu, Q. Ye, L. Fu, and J. Zhou, \"RemoteCLIP: A Vision Language Foundation Model for Remote Sensing,\" arXiv:2306.11029, 2023.",
"[11] PyTorch contributors, \"PyTorch Documentation,\" https://pytorch.org/docs/.",
"[12] Torchvision contributors, \"Torchvision Models Documentation,\" https://pytorch.org/vision/stable/models.html.",
"[13] OpenCV contributors, \"Image Processing: Histograms,\" OpenCV Documentation, https://docs.opencv.org/.",
"[14] GeoPandas contributors, \"GeoPandas Documentation,\" https://geopandas.org/.",
"[15] Project experiment notebooks and result files: RESNET_101_original_recipe (2).ipynb, Swin-Tiny.ipynb, RemoteCLIP_RN50.ipynb, and the per-backbone comparison, checkpoint, and prediction outputs supplied by the project author."
]
for r in refs: P(r,"BodyNoIndent")

story.append(PageBreak()); H("APPENDIX",0)
section("A.1 Acronyms")
story.append(add_cell_table([["Acronym","Meaning"],["CLAHE","Contrast Limited Adaptive Histogram Equalization"],["CVIAN","Hurricane Ian cross-view street and satellite image dataset"],["DBSCAN","Density-Based Spatial Clustering of Applications with Noise"],["FDR","False Discovery Rate"],["GIS","Geographic Information System"],["Gi*","Getis-Ord local spatial statistic"],["KDE","Kernel Density Estimation"],["Macro-F1","Unweighted mean of class-level F1 scores"],["SVI","Street-View Imagery"],["VHR","Very High Resolution"]],[32*mm,138*mm],8.6))
section("A.2 Metric Definitions")
P("Accuracy is the proportion of test predictions that match their labels. For each class, precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is 2PR/(P+R), where TP, FP, and FN denote true positives, false positives, and false negatives for that class. Macro precision, macro recall, and Macro-F1 are arithmetic averages of the three class-specific scores. The report's rounded confusion counts are [ [167, 62, 9], [49, 205, 42], [7, 51, 246] ] in actual-class row order Minor, Moderate, Severe and predicted-class column order Minor, Moderate, Severe.")
section("A.3 Selected Model Artifacts")
story.append(add_cell_table([["Artifact","Purpose"],["street_swin_tiny_clahe.pth","Street-image Swin-Tiny baseline encoder and classifier checkpoint."],["satellite_swin_tiny_clahe.pth","Satellite-image Swin-Tiny baseline encoder and classifier checkpoint."],["swin_tiny_adaptive_reliability.pth","Adaptive fusion/reliability checkpoint used by the selected multimodal model."],["swin_tiny_adaptive_test_predictions.csv","Per-test-record predictions, scores, and modality weights."],["swin_tiny_adaptive_georeferenced_predictions.csv","Prediction records joined to geographic coordinates."],["swin_tiny_adaptive_spatial_results.geojson","Georeferenced spatial-analysis output."],["swin_tiny_adaptive_region_statistics.csv","Grid-region class totals, severe ratios, and priority labels."]],[83*mm,87*mm],8.1))
section("A.4 Demo Startup Notes")
P("The local demonstration requires the matching three Swin-Tiny checkpoint files in the application's configured checkpoint folder. The server is intended to run on 127.0.0.1. Account records and prediction history use a local SQLite database. A fresh machine or runtime may need dataset-independent checkpoint setup before inference. The demo page should clearly state that predicted labels are model outputs and are not verified damage assessments.")
section("A.5 Submission Review Notes")
for x in ["Verify that the academic year 2026-2027 and the names/designations on the certificate match current department instructions.","Obtain the required certificate approvals and physical signatures from the guide, Head of the Department, and Principal.","Confirm that the included institutional emblem and campus address match the department's current official format.","Confirm dataset citation, license, and bibliography formatting with the project guide.","Review all scores against the source notebooks before final submission."]: bullet(x)
story.append(PageBreak())
section("A.6 Complete Reported Backbone Comparison")
P("This table consolidates every image-only, cross-modal, adaptive, and three-branch result reported by the project author. Values are rounded to four decimal places. The rows compare full experimental configurations and should not be interpreted as an architecture-only controlled benchmark.","BodyNoIndent")
full_runs=[
 ["Street Swin-Tiny + CLAHE","0.7613","0.7595","0.7584","0.7588"],
 ["Adaptive GeoFusion Swin-Tiny","0.7375","0.7406","0.7345","0.7370"],
 ["Three-Branch GeoFusion Swin-Tiny","0.7267","0.7361","0.7248","0.7287"],
 ["Cross-Modal GeoFusion Swin-Tiny","0.7267","0.7344","0.7244","0.7280"],
 ["Street EfficientNet-B2 + CLAHE","0.7088","0.7070","0.7065","0.7066"],
 ["Adaptive GeoFusion EfficientNet-B2","0.7088","0.7099","0.7051","0.7065"],
 ["Adaptive GeoFusion DenseNet-121","0.7124","0.7065","0.7103","0.7059"],
 ["Three-Branch GeoFusion EfficientNet-B2","0.7088","0.7123","0.7024","0.7055"],
 ["Street ResNeXt-50 32x4d + CLAHE","0.7005","0.7145","0.6979","0.7025"],
 ["Three-Branch GeoFusion ResNet-101","0.7029","0.6960","0.6992","0.6962"],
 ["Adaptive GeoFusion ResNet-101","0.7029","0.6949","0.6994","0.6957"],
 ["Three-Branch GeoFusion ResNeXt-50 32x4d","0.6993","0.6971","0.6926","0.6938"],
 ["Cross-Modal GeoFusion EfficientNet-B2","0.6933","0.6954","0.6905","0.6923"],
 ["Cross-Modal GeoFusion DenseNet-121","0.7017","0.7002","0.6984","0.6912"],
 ["Street ResNet-101 + CLAHE","0.6921","0.6939","0.6842","0.6839"],
 ["Cross-Modal GeoFusion ResNeXt-50 32x4d","0.6874","0.6885","0.6805","0.6821"],
 ["Street DenseNet-121 + CLAHE","0.6921","0.6957","0.6877","0.6814"],
 ["Cross-Modal GeoFusion ResNet-101","0.6838","0.6818","0.6777","0.6769"],
 ["Three-Branch GeoFusion DenseNet-121","0.6850","0.6813","0.6875","0.6644"],
 ["Adaptive GeoFusion ResNeXt-50 32x4d","0.6527","0.6600","0.6467","0.6496"],
 ["Three-Branch GeoFusion RemoteCLIP RN50","0.6301","0.6908","0.6282","0.6365"],
 ["Cross-Modal GeoFusion RemoteCLIP RN50","0.6265","0.6432","0.6344","0.6342"],
 ["Adaptive GeoFusion RemoteCLIP RN50","0.6205","0.6543","0.6192","0.6277"],
 ["Satellite DenseNet-121 + CLAHE","0.5859","0.5850","0.5829","0.5832"],
 ["Satellite ResNeXt-50 32x4d + CLAHE","0.5788","0.5770","0.5802","0.5753"],
 ["Satellite EfficientNet-B2 + CLAHE","0.5728","0.5788","0.5714","0.5725"],
 ["Satellite Swin-Tiny + CLAHE","0.5537","0.5709","0.5552","0.5584"],
 ["Satellite ResNet-101 + CLAHE","0.5334","0.5610","0.5373","0.5429"],
 ["Satellite RemoteCLIP RN50 + CLAHE","0.5621","0.5686","0.5628","0.5418"],
 ["Street RemoteCLIP RN50 + CLAHE","0.5060","0.6252","0.5358","0.4894"],
]
story.append(add_cell_table([["Model run","Accuracy","Macro precision","Macro recall","Macro-F1"]]+full_runs,[76*mm,23*mm,24*mm,24*mm,23*mm],6.8)); caption("Table A.1  Complete reported test metrics for all 30 model configurations.")

doc=GeoFusionDoc(str(OUT),pagesize=A4,rightMargin=25*mm,leftMargin=25*mm,topMargin=26*mm,bottomMargin=25*mm,title="Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images",author="DARSHAN N")
print("none flowables", [(i, story[max(0,i-2):i+3]) for i, item in enumerate(story) if item is None])
doc.multiBuild(story,maxPasses=5)
print(OUT)
print(f"pages={doc.page}")
