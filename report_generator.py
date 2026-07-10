import os
import json
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

class ReportGenerator:
    def __init__(self):
        pass

    def _parse_html_to_story(self, text: str, story: list, h2_style: ParagraphStyle, body_style: ParagraphStyle):
        """
        Parses custom <h3>Header</h3> body text patterns in the database fields
        and appends them to the PDF story as separate styled headings and paragraphs.
        """
        if not text:
            return
            
        # Clean any raw newlines around HTML tags
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        
        # Split by <h3> tags
        sections = text.split("<h3>")
        
        # The first part is text before any <h3> (if any)
        first_part = sections[0].strip()
        if first_part:
            story.append(Paragraph(first_part.replace("\n", "<br/>"), body_style))
            story.append(Spacer(1, 6))
            
        for sec in sections[1:]:
            if "</h3>" in sec:
                header, content = sec.split("</h3>", 1)
                header = header.strip()
                content = content.strip()
                
                # Append section header
                story.append(Paragraph(header, h2_style))
                story.append(Spacer(1, 4))
                
                # Append section content (replace newlines with HTML breaks)
                content_html = content.replace("\n", "<br/>")
                story.append(Paragraph(content_html, body_style))
                story.append(Spacer(1, 10))
            else:
                story.append(Paragraph(sec.replace("\n", "<br/>"), body_style))
                story.append(Spacer(1, 6))

    def generate_report(self, paper, summary, keywords, output_pdf_path) -> bool:
        """
        Generates a professional PDF report containing the detailed summary sections,
        citations, and keywords of the paper.
        """
        try:
            # Initialize document
            doc = SimpleDocTemplate(
                output_pdf_path,
                pagesize=letter,
                rightMargin=54,
                leftMargin=54,
                topMargin=54,
                bottomMargin=54
            )
            
            styles = getSampleStyleSheet()
            
            # Colors (professional corporate dark slate theme)
            primary_color = colors.HexColor("#0F172A")    # Dark slate
            secondary_color = colors.HexColor("#4F46E5")  # Indigo accent
            text_color = colors.HexColor("#334155")       # Muted slate
            bg_light = colors.HexColor("#F8FAFC")
            border_color = colors.HexColor("#E2E8F0")
            
            styles['Normal'].textColor = text_color
            styles['Normal'].fontSize = 10
            styles['Normal'].leading = 14
            
            title_style = ParagraphStyle(
                'ReportTitle',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=18,
                leading=22,
                textColor=primary_color,
                spaceAfter=12
            )
            
            h1_style = ParagraphStyle(
                'ReportH1',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=13,
                leading=16,
                textColor=secondary_color,
                spaceBefore=14,
                spaceAfter=6,
                keepWithNext=True
            )
            
            h2_style = ParagraphStyle(
                'ReportH2',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=11,
                leading=14,
                textColor=primary_color,
                spaceBefore=8,
                spaceAfter=4,
                keepWithNext=True
            )
            
            meta_label_style = ParagraphStyle(
                'MetaLabel',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=9,
                leading=12,
                textColor=secondary_color
            )
            
            meta_val_style = ParagraphStyle(
                'MetaVal',
                parent=styles['Normal'],
                fontSize=9,
                leading=12,
                textColor=text_color
            )
            
            body_style = ParagraphStyle(
                'ReportBody',
                parent=styles['Normal'],
                fontSize=9.5,
                leading=13.5,
                spaceAfter=6
            )
            
            citation_style = ParagraphStyle(
                'ReportCitation',
                parent=styles['Normal'],
                fontName='Helvetica-Oblique',
                fontSize=8.5,
                leading=12,
                textColor=colors.HexColor("#475569")
            )
            
            keyword_tag_style = ParagraphStyle(
                'KeywordTag',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=8,
                leading=10,
                textColor=colors.white
            )

            story = []
            
            # 1. Header Banner
            story.append(Paragraph("PROFESSIONAL AI RESEARCH ASSISTANT REPORT", ParagraphStyle(
                'SubBanner', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=8, leading=10, textColor=secondary_color, spaceAfter=4
            )))
            story.append(Paragraph(paper.title or "Untitled Research Paper", title_style))
            story.append(Spacer(1, 6))
            
            # 2. Metadata Box
            meta_data = [
                [
                    Paragraph("Authors:", meta_label_style),
                    Paragraph(paper.authors or "Unknown", meta_val_style),
                    Paragraph("Year:", meta_label_style),
                    Paragraph(paper.year or "Unknown", meta_val_style)
                ],
                [
                    Paragraph("Venue/Domain:", meta_label_style),
                    Paragraph(paper.venue_or_domain or "Unknown", meta_val_style),
                    Paragraph("File Name:", meta_label_style),
                    Paragraph(paper.filename or "Unknown", meta_val_style)
                ]
            ]
            
            meta_table = Table(meta_data, colWidths=[80, 180, 60, 180])
            meta_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), bg_light),
                ('BOX', (0,0), (-1,-1), 1, border_color),
                ('INNERGRID', (0,0), (-1,-1), 0.5, border_color),
                ('TOPPADDING', (0,0), (-1,-1), 6),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('LEFTPADDING', (0,0), (-1,-1), 8),
                ('RIGHTPADDING', (0,0), (-1,-1), 8),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ]))
            
            story.append(meta_table)
            story.append(Spacer(1, 10))
            
            # 3. Paper Overview (Executive Summary, Novelty, etc.)
            story.append(Paragraph("1. Paper Overview & Analysis", h1_style))
            self._parse_html_to_story(summary.abstract, story, h2_style, body_style)
            
            # 4. Methodology & Design
            story.append(Paragraph("2. Technical Methodology", h1_style))
            self._parse_html_to_story(summary.methodology, story, h2_style, body_style)
            
            # 5. Experimental Results & Discussion
            story.append(Paragraph("3. Empirical Results & Future Directions", h1_style))
            self._parse_html_to_story(summary.findings, story, h2_style, body_style)
            
            # 6. Takeaways
            takeaways = []
            if summary.key_takeaways:
                try:
                    takeaways = json.loads(summary.key_takeaways)
                except Exception:
                    pass
            if takeaways:
                story.append(Paragraph("4. Key Takeaways", h1_style))
                for t in takeaways:
                    story.append(Paragraph(f"• {t}", body_style))
                story.append(Spacer(1, 8))
                
            # 7. Citations
            story.append(Paragraph("5. Bibliographic Citation Formats", h1_style))
            authors_str = paper.authors or "Unknown Authors"
            year_str = paper.year or "n.d."
            title_str = paper.title or "Untitled Paper"
            venue_str = paper.venue_or_domain or "Unknown Venue"
            
            apa_cit = f"{authors_str} ({year_str}). {title_str}. {venue_str}."
            ieee_cit = f"{authors_str}, \"{title_str},\" {venue_str}, {year_str}."
            
            citation_text = f"<b>APA:</b> {apa_cit}<br/><br/><b>IEEE:</b> {ieee_cit}"
            story.append(Paragraph(citation_text, citation_style))
            story.append(Spacer(1, 10))
            
            # 8. Keywords
            if keywords:
                story.append(Paragraph("6. Research Keywords", h1_style))
                kw_elements = []
                for kw in keywords[:8]:
                    tag_bg = secondary_color
                    cat = (kw.category or "").lower()
                    if 'nlp' in cat or 'language' in cat:
                        tag_bg = colors.HexColor("#0D9488")
                    elif 'vision' in cat or 'image' in cat:
                        tag_bg = colors.HexColor("#CA8A04")
                    elif 'machine' in cat or 'deep' in cat:
                        tag_bg = colors.HexColor("#7C3AED")
                    elif 'optimization' in cat:
                        tag_bg = colors.HexColor("#EA580C")
                        
                    kw_cell = Table([[Paragraph(kw.word or "", keyword_tag_style)]], colWidths=[None])
                    kw_cell.setStyle(TableStyle([
                        ('BACKGROUND', (0,0), (-1,-1), tag_bg),
                        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
                        ('TOPPADDING', (0,0), (-1,-1), 3),
                        ('LEFTPADDING', (0,0), (-1,-1), 5),
                        ('RIGHTPADDING', (0,0), (-1,-1), 5),
                    ]))
                    kw_elements.append(kw_cell)
                
                kw_row = [kw_elements[i:i+4] for i in range(0, len(kw_elements), 4)]
                for row in kw_row:
                    while len(row) < 4:
                        row.append(Paragraph("", styles['Normal']))
                
                kw_table = Table(kw_row)
                kw_table.setStyle(TableStyle([
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ]))
                story.append(kw_table)
                
            doc.build(story)
            return True
        except Exception as e:
            print(f"[Report Generator] Error generating PDF report: {e}")
            return False

    def generate_markdown_summary(self, paper, summary, keywords, output_md_path) -> bool:
        """
        Generates an editable markdown summary report.
        """
        try:
            takeaways = []
            if summary.key_takeaways:
                try:
                    takeaways = json.loads(summary.key_takeaways)
                except Exception:
                    pass
                    
            def strip_html_tags(text):
                # Simple markdown converter for HTML tags
                if not text:
                    return ""
                text = text.replace("<h3>", "\n### ").replace("</h3>", "\n")
                return text

            md_content = []
            md_content.append(f"# AI Research Summary Report: {paper.title}\n")
            md_content.append(f"**Authors:** {paper.authors}")
            md_content.append(f"**Year:** {paper.year}")
            md_content.append(f"**Venue:** {paper.venue_or_domain}\n")
            
            md_content.append("## 1. Paper Overview & Analysis")
            md_content.append(strip_html_tags(summary.abstract))
            
            md_content.append("\n## 2. Technical Methodology")
            md_content.append(strip_html_tags(summary.methodology))
            
            md_content.append("\n## 3. Experimental Results & Future Scope")
            md_content.append(strip_html_tags(summary.findings))
            
            if takeaways:
                md_content.append("\n## 4. Key Takeaways")
                for t in takeaways:
                    md_content.append(f"- {t}")
                    
            # Citations
            authors_str = paper.authors or "Unknown Authors"
            year_str = paper.year or "n.d."
            title_str = paper.title or "Untitled Paper"
            venue_str = paper.venue_or_domain or "Unknown Venue"
            apa_cit = f"{authors_str} ({year_str}). {title_str}. {venue_str}."
            ieee_cit = f"{authors_str}, \"{title_str},\" {venue_str}, {year_str}."
            
            md_content.append("\n## 5. Citations")
            md_content.append(f"- **APA:** {apa_cit}")
            md_content.append(f"- **IEEE:** {ieee_cit}")
                
            if keywords:
                md_content.append("\n## 6. Keywords")
                for kw in keywords:
                    md_content.append(f"- {kw.word} ({kw.category})")
                    
            with open(output_md_path, "w", encoding="utf-8") as f:
                f.write("\n".join(md_content))
                
            return True
        except Exception as e:
            print(f"[Report Generator] Error generating Markdown report: {e}")
            return False
