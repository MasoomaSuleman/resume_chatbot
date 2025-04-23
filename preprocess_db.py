from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import google.generativeai as genai
import pandas as pd

GOOGLE_API_KEY = "AIzaSyDn1fk7-dbl1a9SzJPZYTGcM8ws8myDbvM"
genai.configure(api_key=GOOGLE_API_KEY)


llm = genai.GenerativeModel("gemini-1.5-flash")


EXTRACTION_PROMPT = """
You are an information extraction assistant.

Extract the following sections from this resume:
1. Name: The name of the person the resume belongs to.
2. Experience: All the professional experience, work experience, employment, experience that is mentioned in the resume.
3. Skills: All the skills that are mentioned in the resume.
4. Education: The education or degrees the person has obtained.

Return the output in this JSON format:
{{
  "Name": "...",
  "Experience": "...",
  "Skills": "...",
  "Education": "..."
}}

Resume:
\"\"\"
{resume_text}
\"\"\"
"""



df = pd.read_csv("cleaned_resume.csv")
extracted_sections = []

for resume in df["Resume"]:
    prompt = EXTRACTION_PROMPT.format(resume_text=resume)  # Gemini has token limits, so truncate if needed
    print(prompt)
    try:
        response = llm.generate_content(prompt)
        extracted_sections.append(eval(response.text))  # convert JSON string to dict
    except Exception as e:
        print("Error:", e)
        extracted_sections.append({"Name": "", "Experience": "", "Skills": "", "Education": ""})

print(extracted_sections)
# df_extracted = pd.DataFrame(extracted_sections)
# df_final = pd.concat([df, df_extracted], axis=1)