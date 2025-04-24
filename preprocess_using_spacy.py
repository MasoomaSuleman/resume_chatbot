import spacy
import re
import pandas as pd

nlp = spacy.load("en_core_web_sm")

SECTION_HEADERS = {
    "overview": ["objective", "summary", "career objective", "profile"],
    "experience": ["experience", "work experience", "professional experience", "employment history", "projects"],
    "education": ["education","certifications"],
    "skills": ["skills", "technical skills","strengths"],
    "additional": ["languages","achievements","interests","publications"]
}

def clean_text(text):
    return re.sub(r'[^\x00-\x7F]+', ' ', text).strip().lower()

def extract_sections_spacy(text, section_map=SECTION_HEADERS):
    doc = nlp(text)
    lines = [sent.text.strip() for sent in doc.sents]
    
    sections = {}
    current_section = None
    section_content = []

    for line in lines:
        clean_line = line.lower()
        found_section = False

        for section, keywords in section_map.items():
            for keyword in keywords:
                print(clean_line)
                if re.fullmatch(rf"{keyword}", clean_line.strip()):
                    if current_section:
                        sections[current_section] = " ".join(section_content).strip()
                    current_section = section
                    section_content = []
                    found_section = True
                    break
            if found_section:
                break
        else:
            if current_section:
                section_content.append(line)

    if current_section:
        sections[current_section] = " ".join(section_content).strip()

    return sections

df = pd.read_csv("cleaned_resume.csv")
resume_text = df['Resume'][0]  

sections = extract_sections_spacy(resume_text)

# Display extracted sections
for sec, content in sections.items():
    print(f"\n--- {sec.upper()} ---\n{content}")  
