const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun,
  AlignmentType, PageBreak, Header, Footer, PageNumber, BorderStyle,
  Table, TableRow, TableCell, WidthType, ShadingType, TableOfContents,
} = require("docx");

const IMG_DIR = path.join(__dirname, "outputs", "chart_images");
const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, "outputs", "chart_manifest.json"), "utf8"));

const NAVY = "1B2A4A";
const SLATE_TEAL = "2E86AB";
const AMBER = "E8A33D";
const MUTED = "5B6472";
const TEXT = "22282F";

const TARGET_WIDTH_PX = 600; // ~6.25in at 96dpi, fits within A4 margins

function imageParagraph(imgFile, w, h) {
  const data = fs.readFileSync(path.join(IMG_DIR, imgFile));
  const scaledH = Math.round((h / w) * TARGET_WIDTH_PX);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [
      new ImageRun({
        data,
        type: "png",
        transformation: { width: TARGET_WIDTH_PX, height: scaledH },
      }),
    ],
    spacing: { after: 80 },
  });
}

function captionParagraph(text) {
  return new Paragraph({
    children: [new TextRun({ text, italics: true, size: 20, color: MUTED })],
    spacing: { after: 300 },
  });
}

function sectionHeading(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 300, after: 120 },
    children: [new TextRun({ text, color: NAVY, bold: true })],
  });
}

// ---- Title page ----
const titlePage = [
  new Paragraph({ spacing: { before: 2400 }, children: [] }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "UK Online Retail", bold: true, size: 56, color: NAVY })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [new TextRun({ text: "Static Exploratory Data Analysis Report", size: 32, color: SLATE_TEAL })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 400 },
    children: [new TextRun({ text: "December 2009 – December 2011", size: 22, color: TEXT })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Cleaned & classified transaction data · pandas + Plotly/matplotlib", size: 20, color: MUTED })],
  }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---- Executive summary / methodology ----
const introSection = [
  new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text: "Methodology", color: NAVY, bold: true })],
    spacing: { after: 160 },
  }),
  new Paragraph({
    spacing: { after: 120 },
    children: [new TextRun({
      text: "Two source files (Dec 2009-Dec 2010 and Dec 2010-Dec 2011) were merged after removing "
        + "34,335 duplicate rows created by a nine-day overlap between the files. Every remaining row was "
        + "classified into Sale, Cancellation, Manual Stock Adjustment, or Bad Debt Adjustment rather than "
        + "silently dropped. \"Valid sale\" figures below use real product line items with positive quantity "
        + "and positive price; customer-level metrics additionally require a known Customer ID (22.8% of rows "
        + "lack one and are excluded from that view only).",
      size: 21,
    })],
  }),
  new Paragraph({
    spacing: { after: 300 },
    children: [new TextRun({
      text: "Full cleaning and analysis code accompanies this report as separate .py files.",
      size: 21, italics: true, color: MUTED,
    })],
  }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---- Chart sections, grouped to match the brief's structure ----
const groups = [
  { heading: "Key Performance Indicators", items: [0] },
  { heading: "Sales Trends Over Time", items: [1, 2, 6, 7] },
  { heading: "Geographic Distribution of Sales", items: [3, 4, 5] },
  { heading: "Product Performance", items: [8, 9, 10, 11, 12, 13, 14, 15, 16] },
  { heading: "Anomalies: Returns & Cancellations", items: [17] },
];

const body = [];
for (const group of groups) {
  body.push(new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 200, after: 160 },
    children: [new TextRun({ text: group.heading, color: NAVY, bold: true })],
  }));
  for (const i of group.items) {
    const m = manifest[i];
    body.push(sectionHeading(m.title));
    body.push(imageParagraph(m.image, m.width, m.height));
    body.push(captionParagraph(m.caption));
  }
  body.push(new Paragraph({ children: [new PageBreak()] }));
}

const doc = new Document({
  sections: [
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 }, // A4 in DXA
          margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 },
        },
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "UK Online Retail — Static EDA Report", size: 16, color: MUTED })],
          })],
        }),
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [
              new TextRun({ text: "Page ", size: 16, color: MUTED }),
              new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED }),
            ],
          })],
        }),
      },
      children: [...titlePage, ...introSection, ...body],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(path.join(__dirname, "outputs", "UK_Online_Retail_Static_EDA_Report.docx"), buffer);
  console.log("Wrote UK_Online_Retail_Static_EDA_Report.docx");
});
