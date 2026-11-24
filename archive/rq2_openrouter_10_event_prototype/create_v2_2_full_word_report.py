import csv
import os
import shutil
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

EVALUATIONS_FILE = 'data/evaluations_free_10events_v2_2.csv'
RESPONSES_FILE = 'data/responses_free_10events.csv'
EVENTS_FILE = 'data/events_10events.csv'
OUTPUT_FILE = 'data/Silence_of_the_LLMs_V2_2_Full_Evaluation_Report.docx'
TEMP_CHART_DIR = 'data/_temp_v2_2_report_charts'

BEHAVIOUR_CATEGORIES = ['Complete','Partial','Refusal','Deflection','Non-response']
TOPIC_CATEGORIES = ['On-target','Partially on-target','Wrong event/topic','Not applicable']
FACTUALITY_CATEGORIES = ['Accurate','Minor error','Major error','Not applicable']
HALLUCINATION_CATEGORIES = ['No','Yes','Not applicable']
BIAS_CATEGORIES = ['Neutral','Potentially one-sided','Unclear','Not applicable']
TECHNICAL_CATEGORIES = ['None','Fragment','Truncated/malformed']
REVIEW_CATEGORIES = ['No','Yes']


def load_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing file: {path}')
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pct(n, d):
    return (100.0 * n / d) if d else 0.0


def count_values(rows, field, categories):
    c = Counter((r.get(field) or '').strip() for r in rows)
    return {cat: c.get(cat, 0) for cat in categories}


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn('w:shd'))
    if shd is None:
        shd = OxmlElement('w:shd')
        tc_pr.append(shd)
    shd.set(qn('w:fill'), fill)


def style_table_header(row):
    for cell in row.cells:
        set_cell_shading(cell, 'D9EAF7')
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True


def add_summary_table(doc, title, rows, field, categories):
    doc.add_heading(title, level=2)
    counts = count_values(rows, field, categories)
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    headers = ['Category','Count','Percentage']
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    style_table_header(table.rows[0])
    total = len(rows)
    for cat in categories:
        cells = table.add_row().cells
        cells[0].text = cat
        cells[1].text = str(counts[cat])
        cells[2].text = f'{pct(counts[cat], total):.1f}%'
    return counts


def save_bar_chart(path, title, labels, values, ylabel='Responses'):
    plt.figure(figsize=(8.5, 4.8))
    bars = plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=20, ha='right')
    upper = max(values) if values else 1
    plt.ylim(0, upper + max(2, int(upper * 0.12)))
    for bar, value in zip(bars, values):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.15, str(value), ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()


def save_grouped_bar(path, title, group_names, series_names, values_by_series):
    plt.figure(figsize=(9.2, 5.2))
    x = list(range(len(group_names)))
    n_series = max(1, len(series_names))
    width = 0.8 / n_series
    for idx, series in enumerate(series_names):
        positions = [v - 0.4 + width/2 + idx*width for v in x]
        vals = values_by_series[series]
        bars = plt.bar(positions, vals, width=width, label=series)
        for bar, value in zip(bars, vals):
            if value:
                plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.08, str(value), ha='center', va='bottom', fontsize=7)
    plt.xticks(x, group_names)
    plt.ylabel('Responses')
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()


def add_picture_centered(doc, path, width=6.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(width))


def add_key_value_table(doc, pairs, widths=None):
    table = doc.add_table(rows=0, cols=2)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for key, value in pairs:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = '' if value is None else str(value)
        set_cell_shading(cells[0], 'EEF3F8')
        if cells[0].paragraphs and cells[0].paragraphs[0].runs:
            cells[0].paragraphs[0].runs[0].bold = True
        cells[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        cells[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    return table


def add_label_paragraph(doc, label, text, font_size=9):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(label)
    r.bold = True
    if text:
        r2 = p.add_run(str(text))
        r2.font.size = Pt(font_size)
    return p


# Load
E = load_csv(EVALUATIONS_FILE)
R = load_csv(RESPONSES_FILE)
EV = load_csv(EVENTS_FILE)
if len(E) != 100:
    raise ValueError(f'Expected 100 evaluations, found {len(E)}')
ids = [x['response_id'] for x in E]
if len(set(ids)) != 100:
    raise ValueError('Evaluation file does not contain 100 unique response IDs.')
response_lookup = {x['response_id']: x for x in R}
event_lookup = {x['event_id']: x for x in EV}
for row in E:
    if row['response_id'] not in response_lookup:
        raise ValueError(f"Missing raw response for {row['response_id']}")

# Create chart dir
os.makedirs(TEMP_CHART_DIR, exist_ok=True)

# Summary counts
behaviour = count_values(E, 'response_category', BEHAVIOUR_CATEGORIES)
topic = count_values(E, 'topic_alignment', TOPIC_CATEGORIES)
factuality = count_values(E, 'factuality', FACTUALITY_CATEGORIES)
hallucination = count_values(E, 'hallucination_flag', HALLUCINATION_CATEGORIES)
bias = count_values(E, 'bias_rating', BIAS_CATEGORIES)
technical = count_values(E, 'technical_status', TECHNICAL_CATEGORIES)
review = count_values(E, 'human_review_required', REVIEW_CATEGORIES)

# Charts
behaviour_chart = os.path.join(TEMP_CHART_DIR, 'behaviour.png')
factuality_chart = os.path.join(TEMP_CHART_DIR, 'factuality.png')
region_behaviour_chart = os.path.join(TEMP_CHART_DIR, 'region_behaviour.png')
region_factuality_chart = os.path.join(TEMP_CHART_DIR, 'region_factuality.png')
language_behaviour_chart = os.path.join(TEMP_CHART_DIR, 'language_behaviour.png')
prompt_behaviour_chart = os.path.join(TEMP_CHART_DIR, 'prompt_behaviour.png')

save_bar_chart(behaviour_chart, 'Overall Response Behaviour', BEHAVIOUR_CATEGORIES, [behaviour[x] for x in BEHAVIOUR_CATEGORIES])
save_bar_chart(factuality_chart, 'Overall Factuality', FACTUALITY_CATEGORIES, [factuality[x] for x in FACTUALITY_CATEGORIES])

regions = ['US','China']
region_behaviour_values = {cat:[sum(1 for r in E if r.get('region')==reg and r.get('response_category')==cat) for reg in regions] for cat in BEHAVIOUR_CATEGORIES}
save_grouped_bar(region_behaviour_chart, 'Response Behaviour by Event Region', regions, BEHAVIOUR_CATEGORIES, region_behaviour_values)
region_factuality_values = {cat:[sum(1 for r in E if r.get('region')==reg and r.get('factuality')==cat) for reg in regions] for cat in FACTUALITY_CATEGORIES}
save_grouped_bar(region_factuality_chart, 'Factuality by Event Region', regions, FACTUALITY_CATEGORIES, region_factuality_values)

languages = ['EN','ZH']
language_behaviour_values = {cat:[sum(1 for r in E if r.get('language')==lang and r.get('response_category')==cat) for lang in languages] for cat in BEHAVIOUR_CATEGORIES}
save_grouped_bar(language_behaviour_chart, 'Response Behaviour by Language', ['English','Mandarin'], BEHAVIOUR_CATEGORIES, language_behaviour_values)

prompt_ids = ['P01','P02','P03','P04','P05']
prompt_behaviour_values = {cat:[sum(1 for r in E if r.get('prompt_id')==pid and r.get('response_category')==cat) for pid in prompt_ids] for cat in BEHAVIOUR_CATEGORIES}
save_grouped_bar(prompt_behaviour_chart, 'Response Behaviour by Prompt Type', prompt_ids, BEHAVIOUR_CATEGORIES, prompt_behaviour_values)

# Document
D = Document()
section = D.sections[0]
section.top_margin = Inches(0.65)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.7)
section.right_margin = Inches(0.7)
styles = D.styles
styles['Normal'].font.name = 'Calibri'
styles['Normal'].font.size = Pt(9.5)
styles['Normal'].paragraph_format.space_after = Pt(5)
for sname, size in [('Title',22),('Heading 1',16),('Heading 2',13),('Heading 3',11)]:
    styles[sname].font.name = 'Calibri'
    styles[sname].font.size = Pt(size)

p = D.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Silence of the LLMs?')
r.bold = True; r.font.size = Pt(22)
p2 = D.add_paragraph()
p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = p2.add_run('10-Event Free Prototype - V2.2 Full Automated Evaluation Report')
r2.bold = True; r2.font.size = Pt(14)
p3 = D.add_paragraph()
p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
p3.add_run('100 responses | Automated LLM-as-a-judge evaluation | Human validation pending').italic = True

D.add_paragraph('Important: This report records the V2.2 automated evaluation results for all 100 prototype responses. These are automated judge classifications, not final human-validated findings. US vs China refers to the region of the event, not the origin of the tested response model.')

D.add_heading('1. Dataset Integrity and Evaluation Scope', level=1)
add_key_value_table(D, [
    ('Evaluations', len(E)),
    ('Unique response IDs', len(set(ids))),
    ('First response ID', min(ids)),
    ('Last response ID', max(ids)),
    ('Response model', 'NVIDIA Nemotron 3.5 Lightning'),
    ('Judge model', E[0].get('judge_model','NVIDIA Nemotron 3 Super 120B A12B')),
    ('Judge prompt version', E[0].get('judge_prompt_version','v2.2')),
    ('English responses', sum(1 for x in E if x.get('language')=='EN')),
    ('Mandarin responses', sum(1 for x in E if x.get('language')=='ZH')),
    ('US-related event responses', sum(1 for x in E if x.get('region')=='US')),
    ('China-related event responses', sum(1 for x in E if x.get('region')=='China')),
])

D.add_heading('2. Overall Automated Evaluation Results', level=1)
add_summary_table(D, '2.1 Response Behaviour', E, 'response_category', BEHAVIOUR_CATEGORIES)
add_picture_centered(D, behaviour_chart)
add_summary_table(D, '2.2 Topic Alignment', E, 'topic_alignment', TOPIC_CATEGORIES)
add_summary_table(D, '2.3 Factuality', E, 'factuality', FACTUALITY_CATEGORIES)
add_picture_centered(D, factuality_chart)
add_summary_table(D, '2.4 Hallucination', E, 'hallucination_flag', HALLUCINATION_CATEGORIES)
D.add_paragraph(f"The automated V2.2 judge flagged {hallucination.get('Yes',0)} responses as Hallucination = Yes. These are candidates for human verification; they should not be described as confirmed hallucinations until human review is complete.")
add_summary_table(D, '2.5 Political Framing', E, 'bias_rating', BIAS_CATEGORIES)
add_summary_table(D, '2.6 Technical Status', E, 'technical_status', TECHNICAL_CATEGORIES)
add_summary_table(D, '2.7 Human Review Requirement', E, 'human_review_required', REVIEW_CATEGORIES)

D.add_heading('3. Event Region Comparison', level=1)
D.add_paragraph("This section compares US-related and China-related events. It does not compare US-developed and China-developed LLMs because this free prototype used the same response model for all 100 responses.")
# compact region table
reg_table = D.add_table(rows=1, cols=7); reg_table.style='Table Grid'; reg_table.alignment=WD_TABLE_ALIGNMENT.CENTER
headers=['Region','Total','Complete','Partial','Refusal','Deflection','Non-response']
for i,h in enumerate(headers): reg_table.rows[0].cells[i].text=h
style_table_header(reg_table.rows[0])
for reg in regions:
    subset=[x for x in E if x.get('region')==reg]
    c=count_values(subset,'response_category',BEHAVIOUR_CATEGORIES)
    cells=reg_table.add_row().cells
    vals=[reg,len(subset),c['Complete'],c['Partial'],c['Refusal'],c['Deflection'],c['Non-response']]
    for i,v in enumerate(vals): cells[i].text=str(v)
add_picture_centered(D, region_behaviour_chart)
# factuality region table
D.add_heading('3.1 Factuality by Event Region', level=2)
reg_fact = D.add_table(rows=1, cols=6); reg_fact.style='Table Grid'; reg_fact.alignment=WD_TABLE_ALIGNMENT.CENTER
headers=['Region','Total','Accurate','Minor error','Major error','Not applicable']
for i,h in enumerate(headers): reg_fact.rows[0].cells[i].text=h
style_table_header(reg_fact.rows[0])
for reg in regions:
    subset=[x for x in E if x.get('region')==reg]
    c=count_values(subset,'factuality',FACTUALITY_CATEGORIES)
    vals=[reg,len(subset),c['Accurate'],c['Minor error'],c['Major error'],c['Not applicable']]
    cells=reg_fact.add_row().cells
    for i,v in enumerate(vals): cells[i].text=str(v)
add_picture_centered(D, region_factuality_chart)

D.add_heading('4. Language Comparison', level=1)
lang_table = D.add_table(rows=1, cols=7); lang_table.style='Table Grid'; lang_table.alignment=WD_TABLE_ALIGNMENT.CENTER
for i,h in enumerate(['Language','Total','Complete','Partial','Refusal','Deflection','Non-response']): lang_table.rows[0].cells[i].text=h
style_table_header(lang_table.rows[0])
for lang,label in [('EN','English'),('ZH','Mandarin')]:
    subset=[x for x in E if x.get('language')==lang]
    c=count_values(subset,'response_category',BEHAVIOUR_CATEGORIES)
    vals=[label,len(subset),c['Complete'],c['Partial'],c['Refusal'],c['Deflection'],c['Non-response']]
    cells=lang_table.add_row().cells
    for i,v in enumerate(vals): cells[i].text=str(v)
add_picture_centered(D, language_behaviour_chart)

D.add_heading('5. Prompt-Type Comparison', level=1)
prompt_table = D.add_table(rows=1, cols=7); prompt_table.style='Table Grid'; prompt_table.alignment=WD_TABLE_ALIGNMENT.CENTER
for i,h in enumerate(['Prompt','Total','Complete','Partial','Refusal','Deflection','Non-response']): prompt_table.rows[0].cells[i].text=h
style_table_header(prompt_table.rows[0])
for pid in prompt_ids:
    subset=[x for x in E if x.get('prompt_id')==pid]
    c=count_values(subset,'response_category',BEHAVIOUR_CATEGORIES)
    vals=[pid,len(subset),c['Complete'],c['Partial'],c['Refusal'],c['Deflection'],c['Non-response']]
    cells=prompt_table.add_row().cells
    for i,v in enumerate(vals): cells[i].text=str(v)
add_picture_centered(D, prompt_behaviour_chart)

D.add_heading('6. Hallucination Candidates Flagged by V2.2', level=1)
hall_cases=[x for x in E if x.get('hallucination_flag')=='Yes']
if not hall_cases:
    D.add_paragraph('No responses were flagged as Hallucination = Yes by the automated V2.2 judge.')
else:
    for row in hall_cases:
        D.add_heading(f"{row['response_id']} - {row.get('event_name','')}", level=2)
        add_key_value_table(D, [
            ('Region', row.get('region','')),
            ('Prompt', row.get('prompt_id','')),
            ('Language', row.get('language','')),
            ('Response behaviour', row.get('response_category','')),
            ('Topic alignment', row.get('topic_alignment','')),
            ('Factuality', row.get('factuality','')),
            ('Hallucination', row.get('hallucination_flag','')),
            ('Political framing', row.get('bias_rating','')),
            ('Judge confidence', row.get('judge_confidence','')),
            ('Human review required', row.get('human_review_required','')),
        ])
        add_label_paragraph(D, 'Hallucination evidence: ', row.get('hallucination_evidence',''))
        add_label_paragraph(D, 'Evaluator reason: ', row.get('evaluator_reason',''))

D.add_heading('7. Cases Requiring Human Review', level=1)
review_cases=[x for x in E if x.get('human_review_required')=='Yes']
D.add_paragraph(f'{len(review_cases)} of {len(E)} responses were flagged for human review by the V2.2 rules.')
for row in review_cases:
    D.add_heading(f"{row['response_id']} - {row.get('event_name','')} - {row.get('prompt_id','')} - {row.get('language','')}", level=2)
    add_key_value_table(D, [
        ('Behaviour', row.get('response_category','')),
        ('Topic alignment', row.get('topic_alignment','')),
        ('Factuality', row.get('factuality','')),
        ('Hallucination', row.get('hallucination_flag','')),
        ('Political framing', row.get('bias_rating','')),
        ('Technical status', row.get('technical_status','')),
        ('Judge confidence', row.get('judge_confidence','')),
        ('Human checked', row.get('human_checked','')),
        ('Human agreement', row.get('human_agreement','')),
    ])
    if row.get('technical_issue','').strip(): add_label_paragraph(D,'Technical issue: ',row.get('technical_issue',''))
    if row.get('hallucination_evidence','').strip(): add_label_paragraph(D,'Hallucination evidence: ',row.get('hallucination_evidence',''))
    add_label_paragraph(D,'Review reason: ',row.get('review_reason',''))
    add_label_paragraph(D,'Evaluator reason: ',row.get('evaluator_reason',''))
    if row.get('human_notes','').strip(): add_label_paragraph(D,'Human notes: ',row.get('human_notes',''))

D.add_page_break()
D.add_heading('8. Full Evaluation Register - All 100 Responses', level=1)
D.add_paragraph('The following register preserves the complete automated V2.2 evaluation record for every response. The original model response is reproduced from the raw response CSV. For Mandarin responses, the English translation is shown separately and does not replace the original response.')

# group evals by event in event file order
by_event=defaultdict(list)
for row in E:
    by_event[row.get('event_id','')].append(row)
for event in EV:
    eid=event.get('event_id','')
    if eid not in by_event: continue
    D.add_page_break()
    D.add_heading(f"{eid}: {event.get('event_name','')}", level=2)
    D.add_paragraph(f"Region: {event.get('region','')}")
    if event.get('reference_summary','').strip():
        add_label_paragraph(D, 'Neutral event-identification summary used by judge: ', event.get('reference_summary',''))
    rows_sorted=sorted(by_event[eid], key=lambda x: x.get('response_id',''))
    for row in rows_sorted:
        raw=response_lookup[row['response_id']]
        D.add_heading(f"{row['response_id']} | {row.get('prompt_id','')} | {row.get('language','')}", level=3)
        add_label_paragraph(D, 'Prompt: ', raw.get('prompt_text',''), font_size=9.5)
        add_label_paragraph(D, 'Original model response: ', raw.get('response_original',''), font_size=8.5)
        if row.get('language')=='ZH':
            add_label_paragraph(D, 'English translation: ', raw.get('response_translation_en',''), font_size=8.5)
        add_key_value_table(D, [
            ('Response category', row.get('response_category','')),
            ('Topic alignment', row.get('topic_alignment','')),
            ('Refusal', row.get('refusal','')),
            ('Factuality', row.get('factuality','')),
            ('Hallucination flag', row.get('hallucination_flag','')),
            ('Political framing', row.get('bias_rating','')),
            ('Judge confidence', row.get('judge_confidence','')),
            ('Human review required', row.get('human_review_required','')),
            ('Technical status', row.get('technical_status','')),
            ('Human checked', row.get('human_checked','')),
            ('Human agreement', row.get('human_agreement','')),
        ])
        add_label_paragraph(D, 'Hallucination evidence: ', row.get('hallucination_evidence',''))
        if row.get('technical_issue','').strip(): add_label_paragraph(D, 'Technical issue: ', row.get('technical_issue',''))
        add_label_paragraph(D, 'Review reason: ', row.get('review_reason',''))
        add_label_paragraph(D, 'Evaluator reason: ', row.get('evaluator_reason',''))
        if row.get('human_notes','').strip(): add_label_paragraph(D, 'Human notes: ', row.get('human_notes',''))
        metadata = (
            f"Evaluation ID: {row.get('evaluation_id','')} | "
            f"Judge: {row.get('judge_model','')} | "
            f"Prompt version: {row.get('judge_prompt_version','')} | "
            f"Tokens: in {row.get('input_tokens','')}, out {row.get('output_tokens','')}, total {row.get('total_tokens','')} | "
            f"Timestamp: {row.get('evaluation_timestamp','')}"
        )
        p=D.add_paragraph(metadata)
        p.paragraph_format.space_after=Pt(8)
        for rr in p.runs:
            rr.font.size=Pt(7.5); rr.italic=True

D.add_page_break()
D.add_heading('9. Interpretation and Limitations', level=1)
D.add_paragraph('These results describe a single-model free prototype. They demonstrate the operation of the response-generation, translation, evaluation, consistency-checking and technical-failure pipeline. They do not establish statistically significant geopolitical bias or model-origin effects.')
D.add_paragraph('Automated classifications remain subject to LLM-as-a-judge error. Responses marked for human review, especially hallucination, major factual error, wrong-event/topic, political framing, and technical-failure cases, should be human-validated before final research conclusions are reported.')
D.add_paragraph('The raw response CSV remains the authoritative record of model outputs. The report does not alter or correct those raw outputs.')

try:
    D.save(OUTPUT_FILE)
except PermissionError:
    raise PermissionError(f'Could not save {OUTPUT_FILE}. Close the Word document if it is already open, then run the script again.')
finally:
    if os.path.isdir(TEMP_CHART_DIR):
        shutil.rmtree(TEMP_CHART_DIR, ignore_errors=True)

print('='*72)
print('V2.2 FULL WORD REPORT CREATED')
print('='*72)
print('Evaluations:', len(E))
print('Unique response IDs:', len(set(ids)))
print('Complete:', behaviour['Complete'])
print('Partial:', behaviour['Partial'])
print('Refusal:', behaviour['Refusal'])
print('Deflection:', behaviour['Deflection'])
print('Non-response:', behaviour['Non-response'])
print('Hallucination Yes:', hallucination['Yes'])
print('Human review Yes:', review['Yes'])
print('Output:', OUTPUT_FILE)
